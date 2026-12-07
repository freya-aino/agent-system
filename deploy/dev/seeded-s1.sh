#!/bin/sh
# Bring up an S1 with a population, from a clean checkout.
#
#   deploy/dev/seeded-s1.sh <data-dir> [--import-only] [--debug]
#
# Four steps, none of them hand-work:
#
#   1. verify the committed seed set, so a corrupted object is caught by its own
#      file name before anything is written;
#   2. import it into a local-disk store under <data-dir>, which is idempotent —
#      the set's id is the hash of its content, so a second run is a no-op;
#   3. render <data-dir>/s1.toml from the set with `agent-seeds recipe` — with
#      `web/dist` as the web root, so the scripted path serves the same interface
#      `docker compose up` serves on 58080 instead of leaving S1 headless;
#   4. start the node on it.
#
# **The UI is not built here.** This script reaches no network, and `npm install`
# does, so a reader who has not built `web/` is told so and told what to run rather
# than having a download started for them. The web root is configured either way:
# S1 answers a page request with `assets::UNBUILT_PAGE`, which says what to run, and
# that is a better thing for a reader to land on than a 404 or a blank screen.
#
# **Members, the capacity series and live fitness are not produced by any of this.**
# They are a projection of a signed telemetry envelope and of nothing else, and only
# a deployed S2 instance pushes one — so the node this script starts has a
# population and a filling archive, and an empty Swarms view and an empty Capacity
# view until `agent-s1-telemetry-fixture` has pushed. The script
# builds that binary and prints the command; it cannot run it itself, because it
# hands the process over to the node.
#
# **Nothing absolute and no credential is committed.** Every path in the rendered
# config is derived — from <data-dir>, or from this script's own location for the
# web root — and nothing in the repository carries one. The only provider is the
# in-process deterministic fake (`inproc://fake`), so a generation reaches no
# network and spends nothing. The two secrets the config holds are dev-profile
# literals: the four dev tokens the binary prints, and the telemetry instance key,
# which is an HMAC shared with a loopback fixture and authorises nothing else.
#
# This replaces the `s1.toml` that docs/roadmap.md described as "verified by hand"
# and never committed. The hashes a `[search]` section needs are derived from the
# set by `agent-seeds recipe`, not read off `objects/*.json` by eye — two of them
# carry no `kind` field, so reading them by eye was a guess that happened to work.
set -eu

usage() {
	echo "usage: deploy/dev/seeded-s1.sh <data-dir> [--import-only] [--debug]" >&2
	exit 2
}

[ $# -ge 1 ] || usage
DATA_DIR=$1
shift
IMPORT_ONLY=no
# Release by default, because a generation a developer waits on is the point of the
# script. `--debug` exists for CI, where the `workspace` job has already filled the
# cache with the dev profile and a release build would be a full rebuild inside a
# ten-minute job.
PROFILE=release
PROFILE_FLAG=--release
while [ $# -gt 0 ]; do
	case $1 in
	--import-only) IMPORT_ONLY=yes ;;
	--debug)
		PROFILE=debug
		PROFILE_FLAG=
		;;
	*) usage ;;
	esac
	shift
done

# The repository root, from this script's own location, so the script works from
# any working directory and names nothing outside the checkout.
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
SEEDS=$ROOT/seeds

mkdir -p "$DATA_DIR"
# Absolute, because it goes into the config as `[store].root` and a node started
# from another directory would otherwise resolve it somewhere else.
DATA_DIR=$(CDPATH= cd -- "$DATA_DIR" && pwd)
CONFIG=$DATA_DIR/s1.toml

# shellcheck disable=SC2086 # PROFILE_FLAG is empty for the dev profile, by design.
cargo build $PROFILE_FLAG -p agent-seeds --bin agent-seeds
cargo build $PROFILE_FLAG -p agent-s1 --bin agent-s1
# The fixture is behind `dev-fixture` so that no ordinary build produces something
# that pushes numbers nobody measured. Asking for it here is the deliberate act the
# feature exists to require.
cargo build $PROFILE_FLAG -p agent-s1 --features dev-fixture --bin agent-s1-telemetry-fixture
SEEDS_BIN=$ROOT/target/$PROFILE/agent-seeds
S1_BIN=$ROOT/target/$PROFILE/agent-s1
FIXTURE_BIN=$ROOT/target/$PROFILE/agent-s1-telemetry-fixture

# The built interface, if there is one. Relative to the checkout, so nothing
# absolute reaches the config but the data directory the caller named.
WEB_ROOT=$ROOT/web/dist
if [ -f "$WEB_ROOT/index.html" ]; then
	echo "==> serving the interface from $WEB_ROOT"
else
	echo "==> the interface is NOT built: $WEB_ROOT/index.html does not exist."
	echo "    S1 will answer a page request with its \"not built yet\" page."
	echo "    To build it:  cd web && npm install && npm run build"
fi

echo "==> verifying $SEEDS"
"$SEEDS_BIN" verify "$SEEDS"

# Idempotent: objects already present are skipped and a set already committed is a
# no-op, both answered from the store rather than from bookkeeping.
echo "==> importing into $DATA_DIR"
"$SEEDS_BIN" import "$SEEDS" "$DATA_DIR"

echo "==> writing $CONFIG"
"$SEEDS_BIN" recipe "$SEEDS" "$DATA_DIR" "$WEB_ROOT" >"$CONFIG"

# Printed in both modes, because a node with no telemetry is the case that looks
# like a broken interface: two of its views are empty and nothing on screen says
# why.
echo "==> for members, capacity and live fitness, push telemetry once the node is up:"
echo "    $FIXTURE_BIN $CONFIG"

if [ "$IMPORT_ONLY" = yes ]; then
	echo "==> ready: $S1_BIN --config $CONFIG"
	exit 0
fi

echo "==> starting agent-s1"
exec "$S1_BIN" --config "$CONFIG"
