//! Emit the real archive grid as JSON, for design work to render against.
//!
//! A frontend showing an archive has to answer a question the data decides and no
//! mock can: the default L2 descriptor has **four** axes over 1920 cells, and the
//! bins are not uniform — counts are Fibonacci-ish, cost is logarithmic, class axes
//! are one class per bin. A comp drawn against an invented 2-axis heatmap with even
//! cells would be answering an easier question than the one the service asks.
//!
//! So the fixture comes from `spec::default_spec` and `spec::cell_id` rather than
//! from a hand-written file: the axis names, the bin edges, the cell count and the
//! key format are the running system's, and they cannot drift from it while this
//! example still compiles.
//!
//! The occupancy is invented, and is the one part that is: a plausible fill rather
//! than a measured one. It is biased the way a real search is — dense in the cheap,
//! few-node corner where selection spends most of its budget, sparse in the
//! expensive and the rare-failure regions — because a uniformly random fill would
//! make the coverage problem look easier than it is.
//!
//! `cargo run -p agent-archive --example fixture > archive.json`

use std::collections::BTreeMap;

use agent_archive::spec::{self, default_spec};
use serde_json::{Value, json};

/// A seeded LCG, so two runs of this example produce the same fixture. A design
/// review that moved under us would not be a review.
struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn main() {
    let spec = default_spec(2, 3).expect("L2 has a default descriptor");
    let total = spec::cell_count(&spec);
    let axes: Vec<(String, Vec<f64>)> = spec
        .descriptor
        .axes
        .iter()
        .map(|axis| {
            let name = axis.name().to_owned();
            let edges = spec.grid.bins.get(&name).cloned().unwrap_or_default();
            (name, edges)
        })
        .collect();

    let mut rng = Rng(0x5EED);
    let mut cells: Vec<Value> = Vec::new();
    let mut occupied = 0u64;

    // Walk the grid in axis order, so the emitted cells are in the same order the
    // spec enumerates them.
    let lengths: Vec<usize> = axes.iter().map(|(_, e)| e.len()).collect();
    let mut index = vec![0usize; lengths.len()];
    loop {
        // The descriptor at this cell's lower edge: `cell_id` discretises it back to
        // exactly this cell, which is the point — the key is the service's, not ours.
        let descriptor: BTreeMap<String, f64> = axes
            .iter()
            .zip(&index)
            .map(|((name, edges), i)| (name.clone(), edges[*i]))
            .collect();
        let cell = spec::cell_id(&spec, &descriptor);

        // Dense where a search actually spends: few nodes, low cost. Sparse in the
        // expensive and the rare-failure regions.
        let nodes = index[0] as f64 / (lengths[0] - 1) as f64;
        let cost = index[1] as f64 / (lengths[1] - 1) as f64;
        let rare = index[3] as f64 / (lengths[3] - 1) as f64;
        let pressure = (1.0 - nodes * 0.55) * (1.0 - cost * 0.8) * (1.0 - rare * 0.45);

        if rng.next_f64() < pressure {
            occupied += 1;
            // `n` is deliberately thin in places: a cell measured three times and one
            // measured three hundred are different claims, and the interface has to
            // be able to show that difference rather than average it away.
            let n = match rng.next_f64() {
                r if r < 0.22 => 2 + (rng.next_f64() * 9.0) as u64,
                r if r < 0.6 => 20 + (rng.next_f64() * 60.0) as u64,
                _ => 80 + (rng.next_f64() * 240.0) as u64,
            };
            let mean = 0.35 + pressure * 0.4 + rng.next_f64() * 0.2;
            // A bootstrap interval that widens as `n` shrinks, which is the whole
            // reason `n` travels with the figure.
            let half = (1.0 / (n as f64).sqrt()) * 0.9;
            let dwell = (rng.next_f64() * 40.0) as u64;
            let history = (rng.next_f64() * 8.0) as u64;
            cells.push(json!({
                "cell": cell,
                "bins": index,
                "elite": format!("sha256:{:064x}", rng.next_f64().to_bits()),
                "island": (rng.next_f64() * 3.0) as u64,
                "since": 120u64.saturating_sub(dwell),
                "dwell": dwell,
                "history": history,
                "fitness": {
                    "mean": (mean * 1000.0).round() / 1000.0,
                    "n": n,
                    "bootstrap_ci": {
                        "lo": ((mean - half).max(0.0) * 1000.0).round() / 1000.0,
                        "hi": ((mean + half).min(1.0) * 1000.0).round() / 1000.0,
                    },
                },
            }));
        }

        // Odometer over the axes, least significant last.
        let mut carry = lengths.len();
        loop {
            if carry == 0 {
                break;
            }
            carry -= 1;
            index[carry] += 1;
            if index[carry] < lengths[carry] {
                break;
            }
            index[carry] = 0;
            if carry == 0 {
                carry = usize::MAX;
                break;
            }
        }
        if carry == usize::MAX {
            break;
        }
    }

    let out = json!({
        "spec": {
            "id": spec.id.as_str(),
            "version": spec.version,
            "axes": axes
                .iter()
                .map(|(name, edges)| json!({"name": name, "bins": edges, "cells": edges.len()}))
                .collect::<Vec<Value>>(),
            "islands": spec.islands.n,
        },
        "generation": 120,
        "coverage": {
            "occupied": occupied,
            "total": total,
            "fraction": (occupied as f64 / total as f64 * 10_000.0).round() / 10_000.0,
        },
        // Units with no record yet: reachable only by the novelty strategy, never
        // admitted to a pool, and never to be drawn as a zero.
        "unscored": 14,
        "rebuilt": false,
        "as_of": 1_796_418_000_000i64,
        "cells": cells,
    });
    println!("{}", serde_json::to_string_pretty(&out).expect("encodable"));
}
