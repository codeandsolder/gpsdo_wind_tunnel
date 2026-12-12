#!/usr/bin/env bash
# Compare two release binaries using deterministic paired simulation workloads.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: $0 BASE_BINARY CANDIDATE_BINARY WORK_DIRECTORY" >&2
    exit 2
fi
base=$(realpath "$1")
candidate=$(realpath "$2")
root=$(realpath "$3")
mkdir -p "$root"
work=$(mktemp -d "$root/paired-study.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
jq -n '{duration_s:200000,warmup_s:20000}' > "$work/l1.json"
jq '.duration_s=86400 | .warmup_s=7200' "$repo/examples/multiband.json" > "$work/multiband.json"
jq -n '{seeds:[1,2,3,4],taus_s:[1,2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000],interventions:[],pair_interactions:false,grid:[],pareto_metrics:[]}' > "$work/study.json"
jq '.seeds=[1,2]' "$work/study.json" > "$work/multi-study.json"
printf 'BENCH,workload,revision,repeat,elapsed_s,user_s,system_s,peak_rss_kib\n'
run() {
    local workload=$1 revision=$2 repeat=$3 bin=$4 study=$5
    local output="$work/output-$revision"
    /usr/bin/time -f "BENCH,$workload,$revision,$repeat,%e,%U,%S,%M" -o "$work/timing" \
        "$bin" study "$work/$workload.json" "$work/$study.json" "$output" >/dev/null
    cat "$work/timing"
    if [[ $repeat == 1 ]]; then
        jq -c --arg workload "$workload" --arg revision "$revision" \
            '{workload:$workload,revision:$revision,baseline:[.baseline[]|{phase_rms_s,frequency_rms,fix_availability,stability:[.stability[]|{tau_s,overlapping_adev}]}]}' "$output/results.json" | sed 's/^/METRICS /'
    fi
    rm -rf -- "$output"
}
# Alternate ordering to reduce warm-machine and background-load bias.
for repeat in 1 2 3; do
    for workload in l1 multiband; do
        study=study
        [[ $workload != multiband ]] || study=multi-study
        if (( repeat % 2 == 1 )); then
            run "$workload" base "$repeat" "$base" "$study"
            run "$workload" candidate "$repeat" "$candidate" "$study"
        else
            run "$workload" candidate "$repeat" "$candidate" "$study"
            run "$workload" base "$repeat" "$base" "$study"
        fi
    done
done
