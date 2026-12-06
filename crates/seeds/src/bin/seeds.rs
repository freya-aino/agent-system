//! The seed-set tool: build the batch, write it, verify a directory, import it,
//! and print the config that searches over it.
//!
//! ```text
//! agent-seeds build <dir>              build the first batch and write it there
//! agent-seeds verify <dir>             read a directory and check every hash
//! agent-seeds show <dir>               print the manifest
//! agent-seeds import <dir> <data-dir>  load it into a local-disk store
//! agent-seeds recipe <dir> <data-dir>  print the s1.toml that searches over it
//! ```
//!
//! **`<data-dir>` is a data directory, not an object root**, and the distinction
//! cost an afternoon. One disk backend rooted at `R` holds objects under
//! `R/objects/` and logs under `R/log/`; a node opens two of them, objects at
//! `<data-dir>/store` and the log at `<data-dir>/log`, which is exactly what
//! `Config::dev` does and exactly what `import` below writes. So `[store].root` is
//! `<data-dir>/store`. Set it to `<data-dir>` and the service starts against an
//! empty object space and fails at its first dereference, far from the mistake.
//! Three things keep that from happening again: `import` refuses a directory that
//! is itself an object root, it prints the two config lines its layout implies, and
//! `recipe` writes them so nobody has to.
//!
//! `import` used to be absent, and the note here said importing "needs a store,
//! which is S1's". That was the wrong conclusion from a true premise: a seed set is
//! a first-class *input*, and a tool that can only check one leaves a population
//! that cannot be started. The store is C4's, not S1's, so this command opens one
//! directly — and only the disk backend, because a tool that could write to a
//! production Postgres from a shell is a tool that will.
//!
//! **Idempotent.** Objects already present are skipped and a set already committed
//! is a no-op, both answered from the store rather than from bookkeeping.

use agent_seeds::{batch, format, import};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("build"), Some(dir)) => build(dir),
        (Some("verify"), Some(dir)) => verify(dir),
        (Some("show"), Some(dir)) => show(dir),
        (Some("import"), Some(dir)) => match args.get(3) {
            Some(data) => import_to_store(dir, data),
            None => {
                eprintln!("usage: agent-seeds import <dir> <data-dir>");
                2
            }
        },
        (Some("recipe"), Some(dir)) => match args.get(3) {
            Some(data) => recipe(dir, data, args.get(4).map(String::as_str)),
            None => {
                eprintln!("usage: agent-seeds recipe <dir> <data-dir> [web-root]");
                2
            }
        },
        _ => {
            eprintln!(
                "usage: agent-seeds build|verify|show <dir> | import <dir> <data-dir> | \
                 recipe <dir> <data-dir> [web-root]"
            );
            2
        }
    };
    std::process::exit(code);
}

/// Print the config that searches over this set.
///
/// The whole point of the command: before it, bringing up a populated node meant
/// reading `objects/*.json` by eye and sorting them by `kind` — and the Evaluation
/// and the price table carry no `kind` field, so the sort was a guess. The roles
/// are derived from the set here, once, in code with tests.
fn recipe(dir: &str, data_dir: &str, web_root: Option<&str>) -> i32 {
    let loaded = match format::load(std::path::Path::new(dir)) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("agent-seeds: {dir}: {error}");
            return 1;
        }
    };
    let roles = match agent_seeds::recipe::roles(&loaded) {
        Ok(roles) => roles,
        Err(error) => {
            eprintln!("agent-seeds: {dir} cannot be configured: {error}");
            return 1;
        }
    };
    let deployment = agent_seeds::recipe::Deployment {
        data_dir: data_dir.to_owned(),
        web_root: web_root.map(str::to_owned),
        ..agent_seeds::recipe::Deployment::default()
    };
    print!("{}", agent_seeds::recipe::render(&roles, &deployment));
    // On stderr, so it is seen when the file is redirected and never lands in it
    // twice. The one unresolved field, named every time rather than once in a doc.
    eprintln!(
        "agent-seeds: [search].config_ref is the placeholder {} — nothing dereferences it, \
         and minting an object for it would record a provenance that looks checkable and \
         is not (crates/seeds/src/recipe.rs)",
        agent_seeds::recipe::placeholder_config_ref()
    );
    0
}

/// Where a data directory keeps its two halves, and the config lines that say so.
///
/// Printed after every import, because the mistake this prevents is invisible until
/// the first dereference: a node pointed at the data directory rather than at its
/// `store/` opens an empty object space, starts cleanly, and then refuses every
/// candidate with "object ... is not present in this zone".
fn report_layout(data_dir: &str) {
    let dir = data_dir.trim_end_matches('/');
    println!("objects  {dir}/store/objects/<zone>/...");
    println!("log      {dir}/log/log/<zone>/...");
    println!("config   [store]   root = \"{dir}/store\"");
    println!("config   [control] dsn  = \"{dir}/log\"");
    println!("         (`agent-seeds recipe <dir> {dir}` writes the whole file)");
}

/// Refuse a data directory that is itself an object root.
///
/// The shape of the mistake made backwards: a directory holding `objects/` at its
/// top level is what a *backend root* looks like, so it is almost certainly a
/// `[store].root` being passed where a data directory belongs — and importing into
/// it would nest a second store at `<root>/store` that nothing reads.
fn refuse_an_object_root(data_dir: &str) -> bool {
    let dir = std::path::Path::new(data_dir);
    if !dir.join("objects").is_dir() || dir.join("store").exists() {
        return false;
    }
    eprintln!(
        "agent-seeds: {data_dir} holds objects/ at its top level, so it is a store backend \
         root and not a data directory"
    );
    eprintln!(
        "agent-seeds: this command takes the directory that *contains* store/ and log/ — the \
         one `agent-s1 --dev` takes — and `[store].root` is its store/ subdirectory"
    );
    true
}

/// Import a verified set into a local-disk store.
fn import_to_store(dir: &str, store_dir: &str) -> i32 {
    use agent_contracts::store::Zone;
    use agent_seeds::store_sink::StoreSink;
    use agent_store::backend::Split;
    use agent_store::backend::any::{AnyLog, AnyObjects};
    use agent_store::backend::disk::DiskBackend;
    use agent_store::{Identity, Store};

    if refuse_an_object_root(store_dir) {
        return 2;
    }
    let loaded = match format::load(std::path::Path::new(dir)) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("agent-seeds: {dir}: {error}");
            return 1;
        }
    };
    // The shard a seed set lands in. One per set, named after the set, so two
    // imports never interleave in one log.
    let shard = format!(
        "seeds-{}",
        &loaded.manifest.id.as_str().replace(':', "-")[..24]
    );

    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("agent-seeds: no runtime: {error}");
            return 1;
        }
    };
    runtime.block_on(async move {
        let root = std::path::Path::new(store_dir);
        let objects = match DiskBackend::open(root.join("store")) {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("agent-seeds: {store_dir}: {error}");
                return 1;
            }
        };
        let log = match DiskBackend::open(root.join("log")) {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("agent-seeds: {store_dir}: {error}");
                return 1;
            }
        };
        let store = Store::new(
            Split::new(AnyObjects::Disk(objects), AnyLog::Disk(log)),
            Identity::inbound("agent-seeds"),
        );
        // A commit is a write to the shard's log, so it takes the lease like any
        // other write.
        let fence = match store.lease(Zone::Inbound, &shard, 60_000).await {
            Ok(fence) => fence,
            Err(error) => {
                eprintln!("agent-seeds: cannot take the lease on {shard}: {error}");
                return 1;
            }
        };
        let mut sink = StoreSink::new(&store, shard.clone(), fence, "agent-seeds");
        match import::import(&loaded, &mut sink).await {
            Ok(report) if report.no_op => {
                println!(
                    "already imported: {} object(s) present",
                    report.objects_present
                );
                report_layout(store_dir);
                0
            }
            Ok(report) => {
                println!(
                    "imported {} seed(s) into {shard}: {} object(s) put, {} already present",
                    report.seeds_committed, report.objects_put, report.objects_present
                );
                report_layout(store_dir);
                0
            }
            Err(error) => {
                eprintln!("agent-seeds: import failed: {error}");
                1
            }
        }
    })
}

fn build(dir: &str) -> i32 {
    match batch::first_batch().and_then(|batch| {
        format::write(std::path::Path::new(dir), &batch.loaded)?;
        Ok(batch)
    }) {
        Ok(batch) => {
            println!(
                "wrote {} objects and {} seeds to {dir}",
                batch.loaded.objects.len(),
                batch.loaded.manifest.seeds.len()
            );
            println!("set {}", batch.loaded.manifest.id);
            0
        }
        Err(error) => {
            eprintln!("seeds: {error}");
            1
        }
    }
}

fn verify(dir: &str) -> i32 {
    match format::load(std::path::Path::new(dir)) {
        Ok(loaded) => match import::validate(&loaded) {
            Ok(()) => {
                println!(
                    "{dir}: {} objects verified, {} seeds, set {}",
                    loaded.objects.len(),
                    loaded.manifest.seeds.len(),
                    loaded.manifest.id
                );
                0
            }
            Err(error) => {
                eprintln!("seeds: {error}");
                1
            }
        },
        Err(error) => {
            eprintln!("seeds: {error}");
            1
        }
    }
}

fn show(dir: &str) -> i32 {
    match format::load(std::path::Path::new(dir)) {
        Ok(loaded) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&loaded.manifest).unwrap()
            );
            for seed in &loaded.manifest.seeds {
                println!("  {} — {}", seed.unit, seed.purpose);
            }
            0
        }
        Err(error) => {
            eprintln!("seeds: {error}");
            1
        }
    }
}
