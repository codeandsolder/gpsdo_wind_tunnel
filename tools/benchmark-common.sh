# shellcheck shell=bash
# Shared mechanics for paired release and real-station measurements.

benchmark_scratch() {
    local root=$1 prefix=$2
    mkdir -p -- "$root"
    mktemp -d "$(realpath -- "$root")/$prefix.XXXXXXXX"
}

benchmark_measure() {
    local prefix=$1 workload=$2 revision=$3 repeat=$4 timing=$5
    shift 5
    /usr/bin/time -f "$prefix,$workload,$revision,$repeat,%e,%U,%S,%M" \
        -o "$timing" "$@" >/dev/null
    cat -- "$timing"
}

# Both callers use the same callback signature. Additional arguments
# (such as the study fixture) are forwarded unchanged.
benchmark_pair() {
    local callback=$1 workload=$2 repeat=$3 base=$4 candidate=$5
    shift 5
    if (( repeat % 2 == 1 )); then
        "$callback" "$workload" base "$repeat" "$base" "$@"
        "$callback" "$workload" candidate "$repeat" "$candidate" "$@"
    else
        "$callback" "$workload" candidate "$repeat" "$candidate" "$@"
        "$callback" "$workload" base "$repeat" "$base" "$@"
    fi
}
