#!/usr/bin/env bash
# Compare two release binaries using deterministic paired simulation workloads.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source-path=SCRIPTDIR
# shellcheck source=benchmark-common.sh
source "$script_dir/benchmark-common.sh"
if [[ $# -lt 3 ]]; then
    echo "usage: $0 BASE_BINARY CANDIDATE_BINARY WORK_DIRECTORY [WORKLOAD ...]" >&2
    exit 2
fi
base=$(realpath "$1")
candidate=$(realpath "$2")
root=$3
shift 3
supported=(l1 kalman-l1 kalman-replay multiband position recorded recorded-model replay replay-grid recorded-grid single-seed-grid run-l1 run-replay spectrum-l1 spectrum-replay)
workloads=("${supported[@]}")
if [[ $# -gt 0 ]]; then
    workloads=("$@")
fi
for workload in "${workloads[@]}"; do
    known=false
    for name in "${supported[@]}"; do
        if [[ $workload == "$name" ]]; then
            known=true
            break
        fi
    done
    if [[ $known == false ]]; then
        echo "unknown workload: $workload" >&2
        exit 2
    fi
done
work=$(benchmark_scratch "$root" paired-study)
trap 'rm -rf -- "$work"' EXIT
repo=$(cd -- "$script_dir/.." && pwd)
jq -n '{duration_s:200000,warmup_s:20000}' > "$work/l1.json"
jq '.duration_s=86400 | .warmup_s=7200' "$repo/examples/multiband.json" > "$work/multiband.json"
# Joint position solve with a surveyed-position offset, using the same
# three-band front end and nominal constellation.
jq '.rx.estimate_position=true | .site.survey_error_m=[15,-20,10]' "$work/multiband.json" > "$work/position.json"
# Generate synthetic sampled ECEF products. This exercises the recorded
# interpolation path without downloading or redistributing station data.
jq -n '
    def tau: 6.283185307179586;
    def orbit($id; $t):
        ((($id / 4 | floor) * tau) / 6) as $node
        | (($id % 4) * tau / 4 + ($id / 4 | floor) * tau / 24 + $t * (tau / 43082)) as $a
        | ($node - $t * 7.2921151467e-5) as $theta
        | (26560000 * ($a | cos)) as $x
        | (26560000 * ($a | sin) * (55 * tau / 360 | cos)) as $y
        | [$x * ($theta | cos) - $y * ($theta | sin),
           $x * ($theta | sin) + $y * ($theta | cos),
           26560000 * ($a | sin) * (55 * tau / 360 | sin)];
    {duration_s:21600,warmup_s:1800,sky:{recorded:{
        epoch_label:"synthetic benchmark ECEF",start_offset_s:1,
        tracks:[range(0;24) as $id |
            {name:("G" + (("0" + (($id+1)|tostring))[-2:])),
             truth:{orbit:[range(-900;22501;300) as $t |
                          {time_s:$t,position_m:orbit($id;$t)}],
                    clock:[range(-900;22501;300) as $t |
                           {time_s:$t,clock_s:0}],
                    max_orbit_gap_s:300,max_clock_gap_s:300,
                    apply_relativistic_correction:true},
             model:{kind:"truth"}}]
    }}}' > "$work/recorded.json"
# Distinct precise-model product, including small orbit and clock offsets.
jq '.sky.recorded.tracks |= map(.model={kind:"precise",track:(.truth
    | .orbit |= map(.position_m[0] += 0.5)
    | .clock |= map(.clock_s += 1e-10))})' "$work/recorded.json" > "$work/recorded-model.json"
# Explicitly synthetic receiver-output replay, including deterministic gaps.
jq -n '
    def phase($t): 1e-9 * ($t / 60 | sin);
    {duration_s:86400,warmup_s:7200,rx:{source:{kind:"replay",trace:{
        label:"synthetic benchmark replay",reference:"synthetic clock",
        epoch_label:"synthetic seconds",provenance:"generated sine and gaps",
        period_s:1,start_s:0,phase_sigma_s:1e-9,rate_sigma:1e-11,
        samples:[range(0;86401) as $t |
            if $t % 300 == 0 then {kind:"missing"}
            elif $t % 300 == 1 then {kind:"phase",error_s:phase($t)}
            else {kind:"phase_and_rate",error_s:phase($t),
                  rate_error:(phase($t)-phase($t-1))} end]
    }}}}' > "$work/replay.json"
# Empty OU priors exercise the conventional controller on both revisions.
# Replay isolates estimator cost; synthetic L1 includes nominal propagation.
jq '.duration_s=43200 | .warmup_s=3600 | .controller.mode="kalman"' "$work/l1.json" > "$work/kalman-l1.json"
jq '.controller.mode="kalman"' "$work/replay.json" > "$work/kalman-replay.json"
jq -n '{seeds:[1,2,3,4],taus_s:[1,2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000],interventions:[],pair_interactions:false,grid:[],pareto_metrics:[]}' > "$work/study.json"
jq '.seeds=[1,2]' "$work/study.json" > "$work/multi-study.json"
jq '.taus_s |= map(select(. <= 5000))' "$work/multi-study.json" > "$work/recorded-study.json"
# Intervention-heavy studies retain the full recording while changing small
# controller or covariance parameters. Dense clock samples exercise real
# product sizes independently of the shorter orbit interpolation cadence.
cp "$work/replay.json" "$work/replay-grid.json"
jq '.sky.recorded.tracks |= map(
    .truth.clock=[range(-900;22501;5) as $t | {time_s:$t,clock_s:0.0}]
    | .truth.max_clock_gap_s=5
    | .model.track.clock=[range(-900;22501;5) as $t | {time_s:$t,clock_s:1e-10}]
    | .model.track.max_clock_gap_s=5)' "$work/recorded-model.json" > "$work/recorded-grid.json"
jq '.grid=[{path:"/controller/natural_period_s",values:[900,1800,3600]},
           {path:"/rx/source/trace/phase_sigma_s",values:[1e-9,2e-9]}]
    | .interventions=[{name:"sample edit",changes:[{operation:"set",path:"/rx/source/trace/samples/1/error_s",value:0}]}]'     "$work/multi-study.json" > "$work/replay-grid-study.json"
jq '.grid=[{path:"/controller/natural_period_s",values:[900,1800]},
           {path:"/sky/ephemeris_sigma_m",values:[0.5,1.0]}]'     "$work/recorded-study.json" > "$work/recorded-grid-study.json"
# A single-seed grid exposes idle worker capacity in the former scheduler.
jq '.duration_s=43200 | .warmup_s=3600' "$work/l1.json" > "$work/single-seed-grid.json"
jq '.seeds=[1] | .taus_s |= map(select(. <= 10000)) |
    .grid=[{path:"/controller/natural_period_s",values:[900,1200,1800,3600]},
           {path:"/oscillator/white_fm_1s",values:[1e-11,2e-11]}]'     "$work/study.json" > "$work/single-seed-grid-study.json"
printf 'BENCH,workload,revision,repeat,elapsed_s,user_s,system_s,peak_rss_kib\n'
run() {
    local workload=$1 revision=$2 repeat=$3 bin=$4 study=$5
    local output="$work/output-$revision"
    local report
    local -a args
    if [[ $workload == spectrum-* ]]; then
        args=(spectrum "$work/${workload#spectrum-}.json" 1024 "$output")
        report=spectrum.json
    elif [[ $workload == run-* ]]; then
        args=(run "$work/${workload#run-}.json" "$output")
        report=metrics.json
    else
        args=(study "$work/$workload.json" "$work/$study.json" "$output")
        report=results.json
    fi
    benchmark_measure BENCH "$workload" "$revision" "$repeat" "$work/timing" "$bin" "${args[@]}"
    if [[ $repeat == 1 ]]; then
        if [[ $workload == run-* ]]; then
            printf 'TRACE_SHA256,%s,%s,%s\n' "$workload" "$revision" "$(sha256sum "$output/trace.csv" | cut -d ' ' -f1)"
            printf 'TRACE_BYTES,%s,%s,%s\n' "$workload" "$revision" "$(wc -c < "$output/trace.csv")"
        elif [[ $workload != spectrum-* ]]; then
            jq -c --arg workload "$workload" --arg revision "$revision" \
                '{workload:$workload,revision:$revision,baseline:[.baseline[]|{phase_rms_s,frequency_rms,fix_availability,stability:[.stability[]|{tau_s,overlapping_adev}]}]}' "$output/$report" | sed 's/^/METRICS /'
        fi
        printf 'RESULT_SHA256,%s,%s,%s\n' "$workload" "$revision" "$(jq -cS . "$output/$report" | sha256sum | cut -d ' ' -f1)"
        cp "$output/$report" "$work/$workload-$revision-results.json"
    fi
    rm -rf -- "$output"
}
# Alternate ordering to reduce warm-machine and background-load bias.
for repeat in 1 2 3; do
    for workload in "${workloads[@]}"; do
        case "$workload" in
            l1|replay) study=study ;;
            recorded|recorded-model) study=recorded-study ;;
            replay-grid|recorded-grid|single-seed-grid) study="$workload-study" ;;
            *) study=multi-study ;;
        esac
        benchmark_pair run "$workload" "$repeat" "$base" "$candidate" "$study"
        if [[ $repeat == 1 ]]; then
            # A numerical algorithm change may legitimately alter rounding.
            # Report shape equality and the largest relative metric differences
            # separately from exact canonical digests.
            if [[ $workload == spectrum-* ]]; then
                jq -cs --arg workload "$workload" '
                    def scaled_error($x;$y):
                        ([$x[], $y[]]|map(fabs)|max) as $scale |
                        if $scale==0 then 0 else
                            ([range(0; $x|length) as $i |
                                (($x[$i]-$y[$i])|fabs)/$scale]|max)
                        end;
                    def compare($a;$b):
                        {candidate_segments:[$a.candidate_segments,$b.candidate_segments],
                         accepted_segments:[$a.accepted_segments,$b.accepted_segments],
                         max_auto_error:([range(0;$a.auto|length) as $i |
                            scaled_error($a.auto[$i].density;$b.auto[$i].density)]|max),
                         max_cross_error:([range(0;$a.cross|length) as $i |
                            scaled_error(($a.cross[$i].real+$a.cross[$i].imaginary);
                                         ($b.cross[$i].real+$b.cross[$i].imaginary))]|max)};
                    {workload:$workload,plant:compare(.[0].plant;.[1].plant),
                     receiver:(if .[0].receiver==null and .[1].receiver==null then null
                               elif .[0].receiver==null or .[1].receiver==null then "coverage differs"
                               else compare(.[0].receiver;.[1].receiver) end)}' \
                    "$work/$workload-base-results.json" "$work/$workload-candidate-results.json" |
                    sed 's/^/SPECTRUM_DIFF /'
            else
            jq -cs --arg workload "$workload" '
                .[0] as $a | .[1] as $b |
                {workload:$workload,
                 shape_equal:(($a|walk(if type=="number" then 0 else . end))==
                              ($b|walk(if type=="number" then 0 else . end))),
                 differences: ([$a|paths(numbers) as $p |
                     ($a|getpath($p)) as $x | ($b|getpath($p)) as $y |
                     select(($y|type)=="number" and $x!=$y) |
                     {path:$p,base:$x,candidate:$y,
                      relative:((($x-$y)|fabs)/([($x|fabs),($y|fabs)]|max))}
                 ]|sort_by(.relative)|reverse|.[:5])}' \
                "$work/$workload-base-results.json" "$work/$workload-candidate-results.json" |
                sed 's/^/RESULT_DIFF /'
            fi
            rm -f "$work/$workload-base-results.json" "$work/$workload-candidate-results.json"
        fi
    done
done
