#!/bin/sh
# Bring up an S1 with a population, from a clean checkout.
#
#   deploy/dev/seeded-s1.sh <data-dir> [--import-only]
#
# Three steps, none of them hand-work:
#
#   1. verify the committed seed set, so a corrupted object is caught by its own
#      file name before anything is written;
#   2. import it into a local-disk store under <data-dir>, which is idempotent —
#      the set's id is the hash of its content, so a second run is a no-op;
#   3. render <data-dir>/s1.toml from the set with `agent-seeds recipe` and start
#      the node on it.
#
# **No absolute paths and no credentials.** Every path is derived from <data-dir>,
# the only provider is the in-process deterministic fake (`inproc://fake`), and the
# four dev tokens are the literals the binary prints. A generation therefore reaches
# no network and spends nothing.
#
# This replaces the `s1.toml` that docs/roadmap.md described as "verified by hand"
# and never committed. The hashes a `[search]` section needs are derived from the
# set by `agent-seeds recipe`, not read off `objects/*.json` by eye — two of them
# carry no `kind` field, so reading them by eye was a guess that happened to work.
set -eu

usage() {
	echo "usage: deploy/dev/seeded-s1.sh <data-dir> [--import-only]" >&2
	exit 2
}

[ $# -ge 1 ] || usage
DATA_DIR=$1
shift
IMPORT_ONLY=no
case "${1-}" in
"") ;;
--import-only) IMPORT_ONLY=yes ;;
*) usage ;;
esac

# The repository root, from this script's own location, so the script works from
# any working directory and names nothing outside the checkout.
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
SEEDS=$ROOT/seeds

mkdir -p "$DATA_DIR"
# Absolute, because it goes into the config as `[store].root` and a node started
# from another directory would otherwise resolve it somewhere else.
DATA_DIR=$(CDPATH= cd -- "$DATA_DIR" && pwd)
CONFIG=$DATA_DIR/s1.toml

cargo build --release -p agent-seeds --bin agent-seeds
cargo build --release -p agent-s1 --bin agent-s1
SEEDS_BIN=$ROOT/target/release/agent-seeds
S1_BIN=$ROOT/target/release/agent-s1

echo "==> verifying $SEEDS"
"$SEEDS_BIN" verify "$SEEDS"

# Idempotent: objects already present are skipped and a set already committed is a
# no-op, both answered from the store rather than from bookkeeping.
echo "==> importing into $DATA_DIR"
"$SEEDS_BIN" import "$SEEDS" "$DATA_DIR"

echo "==> writing $CONFIG"
"$SEEDS_BIN" recipe "$SEEDS" "$DATA_DIR" >"$CONFIG"

if [ "$IMPORT_ONLY" = yes ]; then
	echo "==> ready: $S1_BIN --config $CONFIG"
	exit 0
fi

echo "==> starting agent-s1"
exec "$S1_BIN" --config "$CONFIG"
