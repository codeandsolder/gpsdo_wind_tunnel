#!/usr/bin/env bash
# Paired station-data qualification. Source products and decoded RINEX
# files remain on the host; no network access or archive redistribution.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source-path=SCRIPTDIR
# shellcheck source=benchmark-common.sh
source "$script_dir/benchmark-common.sh"
if [[ $# -lt 9 ]]; then
    echo "usage: $0 BASE_BINARY CANDIDATE_BINARY SCRATCH_DIR SP3 CLK BIA ANTEX OPTIONS_JSON RINEX..." >&2
    exit 2
fi
base=$(realpath "$1")
candidate=$(realpath "$2")
root=$3
sp3=$4
clk=$5
bia=$6
antex=$7
options=$8
shift 8
observations=("$@")
for input in "$sp3" "$clk" "$bia" "$antex" "$options" "${observations[@]}"; do
    if [[ ! -f $input ]]; then
        echo "missing input: $input" >&2
        exit 2
    fi
done
work=$(benchmark_scratch "$root" paired-station)
trap 'rm -rf -- "$work"' EXIT
first=$(jq -er '.signals[0]' "$options")
second=$(jq -er '.signals[1]' "$options")
period=$(jq -er '.period_s' "$options")
printf 'STATION_BENCH,workload,revision,repeat,elapsed_s,user_s,system_s,peak_rss_kib\n'
run() {
    local workload=$1 revision=$2 repeat=$3 bin=$4
    local output="$work/$revision-$workload"
    local -a args
    mkdir -p "$output"
    case "$workload" in
        station) args=(station-observations "$sp3" "$clk" "$bia" "$antex" "$options" "$output");;
        profile) args=(station-signal-profile "$sp3" "$clk" "$options" "$output/profile.json");;
        calibration) args=(calibrate-rinex "$first" "$second" "$period" "1,2,5,10,30,60" "$output/calibration.json");;
        *) return 2;;
    esac
    benchmark_measure STATION_BENCH "$workload" "$revision" "$repeat" "$work/timing" \
        "$bin" "${args[@]}" "${observations[@]}"
    if [[ $repeat == 1 ]]; then
        (cd "$output" && sha256sum -- * | sed "s/^/STATION_SHA256,$workload,$revision,/")
    else
        rm -rf -- "$output"
    fi
}
for repeat in 1 2 3; do
    for workload in station profile calibration; do
        benchmark_pair run "$workload" "$repeat" "$base" "$candidate"
        if [[ $repeat == 1 ]]; then
            # Explicitly report output equality, but keep timings available
            # for qualified numerical changes that legitimately alter rounding.
            if diff -qr "$work/base-$workload" "$work/candidate-$workload" >/dev/null; then
                printf 'STATION_EQUAL,%s,true\n' "$workload"
            else
                status=$?
                if (( status != 1 )); then
                    exit "$status"
                fi
                printf 'STATION_EQUAL,%s,false\n' "$workload"
            fi
            rm -rf -- "$work/base-$workload" "$work/candidate-$workload"
        fi
    done
done
