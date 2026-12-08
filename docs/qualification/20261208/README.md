# Initial simulator qualification — 2026-12-08

Model revision e71a3fa. Native Rust on Acer, pinned nightly and configured sccache. All 15 behavioral tests passed. Default study: 24 h at a 1 s step, 2 h warmup, seeds 1/2/3, baseline + 11 interventions (36 virtual days). Individual intervention factors are 0.5. Inputs are illustrative, not measurements of the target hardware.

| Metric | Baseline mean | Best intervention | Modified mean | Improvement |
|---|---:|---|---:|---:|
| OADEV 1 s | 2.723e-11 | Oscillator noise | 1.962e-11 | 28.0% |
| OADEV 5 s | 4.037e-11 | Actuation | 2.332e-11 | 42.2% |
| OADEV 10 s | 3.830e-11 | Actuation | 2.551e-11 | 33.4% |
| OADEV 100 s | 1.345e-11 | Atmosphere | 9.277e-12 | 31.0% |
| OADEV 1000 s | 4.675e-12 | Atmosphere | 3.486e-12 | 25.4% |
| OADEV 10000 s | 6.242e-13 | Atmosphere | 4.682e-13 | 25.0% |
| Phase RMS | 3.876 ns | Atmosphere | 2.913 ns | 24.8% |

Pair study: 21 virtual days, three individual improvements and all three pairs. Better oscillator plus slower discipline produced 1.65 ns positive interaction on phase RMS, paired standard error 0.27 ns. Interaction denotes improvement beyond the sum of individual effects, not necessarily total improvement. Runtime 36.22 s wall on Acer, including serialization, with parallel seeds; not a controlled benchmark.

Nominal GPSDO PI crossover 0.948 mHz, phase margin 69.0 degrees; oven crossover 9.48 mHz, phase margin 93.0 degrees. These are isolated sampled loop diagnostics.

Two-hour GNSS outage example: 7205 s longest no-fix interval, phase RMS 93.3 ns, peak absolute phase 522 ns, valid-fix availability 90.9%; includes 1-epoch receiver latency and reacquisition dwell. CSV checked: 86402 rows including header, 22 fields each.

Qualification limits: synthetic defaults; no hardware calibration or real SP3 replay experiment yet. SP3 ingestion/interpolation covered by synthetic fixtures. Shared strict CI queued/pending at initial qualification; strict pedantic/nursery lint inventory identified outstanding findings, and automatic cargo clippy --fix is blocked by the configured sccache cargo launcher passing unsupported --unit-graph to cargo fix. Normal build and tests succeeded without bypassing the cache. See repository issues for follow-up.

Files here preserve compact results; full outputs are reproducible using the README commands and resolved input files. Long trace and sampled response data are not committed.
