#!/usr/bin/env bash
# Build the baseline revision and current checkout through the configured
# compiler cache, then measure both on the same host.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source-path=SCRIPTDIR
# shellcheck source=benchmark-common.sh
source "$script_dir/benchmark-common.sh"
if [[ $# -lt 2 ]]; then
    echo "usage: $0 BASE_REVISION WORK_DIRECTORY [WORKLOAD ...]" >&2
    exit 2
fi
repo=$(cd -- "$script_dir/.." && pwd)
work=$(benchmark_scratch "$2" paired-release)
cleanup() {
    if [[ -d "$work/base/.git" || -f "$work/base/.git" ]]; then
        git -C "$repo" worktree remove --force "$work/base"
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
git -C "$repo" worktree add --detach "$work/base" "$1"
git -C "$repo" rev-parse "$1" HEAD
shift 2
(
    cd "$work/base"
    cargo build --release --locked --target-dir "$work/base-target"
)
(
    cd "$repo"
    cargo build --release --locked --target-dir "$work/candidate-target"
)
"$repo/tools/benchmark-study.sh" "$work/base-target/release/gpsdo_wind_tunnel" "$work/candidate-target/release/gpsdo_wind_tunnel" "$work" "$@"
