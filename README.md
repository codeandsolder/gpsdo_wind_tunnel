# gpsdo_wind_tunnel

A GPSDO engineering wind tunnel: simulate a complete observation-domain signal chain at multiple time scales, then ask which design improvement actually reduces the clock's time/frequency error. No RF-cycle transient over a virtual day.

## Run

```sh
cargo run --release --locked -- default > examples/baseline.json
cargo run --release --locked -- default-study > examples/study.json
cargo run --release --locked -- run examples/baseline.json results/baseline
cargo run --release --locked -- response examples/baseline.json results/response
cargo run --release --locked -- budget examples/baseline.json results/budget
cargo run --release --locked -- spectrum examples/baseline.json 8192 results/spectrum
cargo run --release --locked -- study examples/baseline.json examples/study.json results/study
cargo run --release --locked -- study examples/baseline.json examples/controller-grid.json results/grid
```

All configuration fields use SI units unless the name indicates otherwise. Partial JSON objects inherit defaults; unknown fields fail rather than silently changing the experiment. Output includes resolved configuration, trace.csv and metrics.json or results.json/ranking.csv. The run command streams trace rows while accumulating metrics; completed output files are staged before publication. The spectrum command accumulates overlapping windows directly, with memory bounded by window dimensions and receiver latency rather than trace length. Study changes use typed JSON-pointer operations: `{"operation":"scale","path":"/oscillator/white_fm_1s","factor":0.5}` or `{"operation":"set","path":"/controller/mode","value":"kalman"}`. They can target numeric, categorical or composite configuration values, including a particular RF stage. The sign of an improvement is baseline minus intervention; a negative value means the intervention made things worse. Compare rankings at each tau, not just a scalar aggregate. Set pair_interactions to true to measure synergy or antagonism between changes. The study field `max_parallel_simulations` (default 4) limits total concurrent simulations across seeds and intervention variants, also bounded by available CPUs; variant batches share immutable recorded data and retain declaration order. Concurrent simulations with identical nominal geometry and time grids also share bounded blocks of satellite propagation, rotating block ownership between workers. Each simulation retains independent noise, tracking, plant and controller state; incompatible geometry and replay simulations run independently.

## Modeling boundary

- GPS SP3-c/d orbit and independent RINEX CLK truth/model import, causal RINEX 3 GPS LNAV model, or synthetic Kepler orbits, ECEF geometry, receive/transmit time, separate ephemeris and satellite clock residuals, common reference errors, correlated ionosphere/troposphere and multipath.
- Configurable RF cascade with Friis noise figure, implementation loss, delay and temperature drift. Independent frequency-specific C/N0, acquisition/lock, DLL/PLL response and noise, cycle slips, code and carrier residuals, carrier-derived Doppler and Hatch smoothing; dynamically selected ionosphere-free combinations.
- Surveyed position or joint position-clock generalized least squares with correlated atmospheric errors, timestamp jitter, quantization and latency.
- White/flicker/random-walk FM with exact stochastic interval integration, aging, temperature polynomial, supply pushing, quantized bounded actuator with first-order dynamics, two-node thermal plant and oven PI.
- Shared measured or stochastic disturbance ports with direct gain and first-order transfer poles; separate core phase, receiver delay and output delay.
- PI, Kalman with optional stationary colored-frequency states, and free-running alternatives, no true phase or frequency leakage into the control law.
- OADEV, MDEV, TDEV, MTIE, absolute time error, holdover, availability, frequency RMS, thermal RMS and saturation.
- Deterministic independent random streams per source/channel/epoch, paired multi-seed sensitivity experiments, uncertainty of the paired mean, pair interactions.
- Sampled PI and thermal frequency response including actuator, steady common-mode DLL/PLL/Hatch and measurement latency. Conditional linear phase-noise and Allan variance budgets account for multirate aliases and correlated temperature paths; empirical Welch auto/cross spectra retain correlations and missing epochs. Margins are sampled diagnostics, not a proof of stability.

See [model equations and limitations](docs/model.md). The defaults are illustrative priors, not characterized hardware. The Rust traits ClockPlant, TimingReceiver and Discipline support alternate implementations. The scenario and results are intended to be reproducible and usable with bench measurements and circuit characterization.

## Measured inputs and coupling

Use `import-products TRUTH.sp3 SCENARIO.json --truth-clock TRUTH.clk --broadcast NAV.rnx --site-ecef X Y Z` for causal GPS LNAV model replay against precise truth, or `--model-orbit MODEL.sp3 --model-clock MODEL.clk` for retrospective precise-product comparisons. Clock and orbit files can have independent sample rates. Precise products must use GPS time and matching reference frames. The convenience `import-sp3 TRUTH.sp3 [MODEL.sp3] SCENARIO.json` uses embedded SP3 clocks. See `examples/coupled.json` for one measured disturbance driving several transfer functions, and `examples/interactions.json` for paired factorial studies.

## Multi-frequency receiver and observation calibration
The decoding helper requires gzip and the upstream RNXCMP crx2rnx executable on PATH.

`rx.signals` lists independent signal chains by carrier frequency; the default is L1. Two or more configured frequencies use an ionosphere-free combination of simultaneously tracked bands (at least two); no single-frequency fallback. `sky.multipath` describes signed code/carrier loadings on independent OU modes. It can describe bands absent from a receiver design, permitting paired comparisons with identical environmental disturbances. See `examples/multiband.json` and `examples/signal-grid.json`.

```sh
cargo run --release --locked -- study examples/multiband.json examples/signal-grid.json results/signal-grid
tools/decode_rinex.sh /path/to/observations/*.crx.gz | cargo run --release --locked -- calibrate-rinex 1C 2W 1 1,2,5,10,30,60,120,300 calibration.json -
cargo run --release --locked -- fit-variogram calibration.json auto fit.json
cargo run --release --locked -- export-wroc-reference /path/to/wroc-archive reference.json dual_rts
cargo run --release --locked -- import-replay reference.json scenario.json
cargo run --release --locked -- run scenario.json results/replay
```

The observation calibration reports geometry-free code/carrier variograms and cross-band covariance, not separately identified multipath and thermal processes. The empirical receiver source replays exact-grid reference-product errors and available interval carrier-rate errors without filling gaps. Its reference is explicitly a comparison product, not UTC truth. The importer disables additional receiver delay/jitter; these may subsequently be configured.

Configuration change: former flat signal tracking parameters belong inside `rx.signals`; former scalar multipath and fixed cross-band correlation parameters are replaced by `sky.multipath`. Historical qualification inputs belong to their recorded revisions.

## Surveyed station calibration

`station-observations SP3 CLK BIA ANTEX OPTIONS.json OUTPUT_DIR FILE...` processes raw RINEX 3 GPS code/carrier observations at a fixed surveyed station. It validates station metadata, uses precise CLK station coordinates and exact published receiver-clock epochs, applies signal-specific Bias-SINEX OSBs, ANTEX 1.4 antenna PCO/PCV, ARP offsets, transmit-time geometry, Earth rotation, relativistic satellite-clock corrections, nominal yaw and carrier wind-up, and an approximate pressure/wet atmosphere. See `examples/wroc-station.json` and [WROC qualification](docs/qualification/20261211-station/README.md).

`station-signal-profile SP3 CLK OPTIONS.json OUTPUT.json FILE...` characterizes conditional received C/N0 without requiring OSBs. `apply-station-profile BASE.json MIN_BIN_COUNT OUTPUT_DIR REPORT.json...` turns training-only profiles into per-band elevation gain tables and reports held-out bin-mean discrepancies. `station-replay REPORT.json EPOCHS.csv VARIANT PERIOD_S preserve|remove_offset OUTPUT_DIR` exports exact-clock residuals and complete-interval carrier rate errors at the reference cadence. Use `import-replay` to simulate those errors; sparse station clocks are never silently interpolated to 1 Hz.

## Fractional actuator tuning

`oscillator.actuator_modulation` selects nearest, error_feedback, dithered_feedback or stochastic code selection. Clocked modes specify update_period_s independently of plant cadence; every analog subinterval is integrated exactly. The physical LSB remains actuator_step. The optional signed actuator_switch_phase_s_per_lsb models an equivalent phase increment for each absolute code movement. Use the isolated `actuator-probe SCENARIO.json OPTIONS.json OUTPUT_DIR` to resolve phase ripple and tones at a finer cadence than the long-time GNSS simulation. See [paired actuator and controller qualification](docs/qualification/20261211-actuator/README.md).

## Bench calibration and colored-clock priors

The same exact interval-integrated OU model is used for the plant and the
Kalman estimator. Configure independent controller priors in
`controller.kalman_ou_modes`, each with `correlation_s` and stationary
fractional-frequency `sigma` (up to 32 modes). An empty list is the two-state
phase/frequency estimator. Delayed observations condition the state at their
measurement epoch; carrier rate is the preceding interval average. The next
command uses the predicted free frequency averaged over the next receiver
interval. The controller does not use simulated plant truth.

The bench fitters write a training/held-out report and an updated scenario:

```sh
cargo run --release --locked -- calibrate-dac BASE.json OPTIONS.json SETTLED.csv OUTPUT_DIR
cargo run --release --locked -- fit-dac-transient BASE.json OPTIONS.json PHASE_STEPS.csv OUTPUT_DIR
cargo run --release --locked -- fit-thermal BASE.json OPTIONS.json TEMPERATURES.csv OUTPUT_DIR
cargo run --release --locked -- fit-oscillator BASE.json examples/oscillator-fit.json PHASE.csv OUTPUT_DIR
```

Oscillator identification fits white phase observation noise, white FM,
Brownian FM and stationary OU amplitudes to phase samples with a uniform
time grid and explicit gaps. The options require an `application` value:
`plant_only`, `controller_prior_only`, or `plant_and_controller_prior`.
The destinations are independent. Reference phase noise and removed
deterministic drift are never implicitly applied; selecting controller priors
does not change the controller mode or measurement floor. See
[model equations and limitations](docs/model.md).

## Validation

```sh
cargo test --locked --all-targets
```

The integration suite in tests/behavior is organized by subsystem; its shared scenario fixtures are in tests/behavior/fixtures.rs. Tests use behavioral reference cases: free run integration, lock and holdover, different receiver cadences, surveyed geometry and position recovery, RF noise cascade, OU variance/correlation, deterministic intervention effects, and analytically known stability/transfer-function cases.

## Paired performance measurement

The benchmark scripts require Bash, jq and GNU time. Use the same locked release compiler and cache configuration for both revisions,
and execute them on the same machine:

```sh
tools/benchmark-revisions.sh BASE_COMMIT /path/to/benchmark-scratch [WORKLOAD ...]
```

For already-built release binaries, use
`tools/benchmark-study.sh BASE_BINARY CANDIDATE_BINARY /path/to/benchmark-scratch`.
The harness runs fifteen deterministic workloads three times each, alternating
revision order: four-seed 200,000-step L1, two-seed 86,400-step three-band,
the same three-band workload with joint position estimation, two-seed
21,600-step sampled ECEF orbit/clock products (with both identical and
distinct model products), and four-seed 86,400-step
receiver replay with gaps. Two additional grid studies vary controller and
measurement parameters while retaining a full-day replay or dense five-second
clock products. A single-seed eight-variant grid measures study-level
parallelism. Standalone L1 and replay runs measure full CSV output, and
conventional Kalman runs exercise both L1 and replay (without colored priors so older revisions are comparable), and standalone spectrum runs use 1,024-sample Welch windows and compare
normalized auto/cross spectral differences.
Recorded and replay fixtures are synthetic and
generated in the scratch directory. It prints
elapsed/user/system seconds, peak RSS in KiB, and representative physical
metrics for each seed, plus a canonical results digest covering all trials.
An optional list of workload names selects a subset for focused comparisons.
Compare medians on an otherwise quiet host; physical
metrics are reported separately because numerical/model changes can affect
the simulated result. Temporary traces, targets and detached worktrees are
removed on completion. No benchmark is part of routine CI.

### Real-station workloads

For paired real-station measurements, use already-built release binaries and
the same local decoded RINEX 3 observations and precise products:

```sh
tools/benchmark-station.sh BASE_BINARY CANDIDATE_BINARY SCRATCH_DIR \
  truth.sp3 truth.clk biases.bia antenna.atx station-options.json observations.rnx
```

Pass additional chronological RINEX files as needed. The options must describe
the selected signals, sampling period, training boundary and station. The
script measures full station reconstruction, geometry-only signal profiles,
and geometry-free multipath calibration with six sample lags. It alternates
revisions, reports elapsed/CPU time and peak RSS, hashes each result file and
reports byte equality. Compact Hatanaka decoding is deliberately outside the
timed interval; do not redistribute external observations or products. All
generated output is confined to a temporary directory removed on exit.

## License and data attribution

Original software and documentation are dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Third-party GNSS data excerpts retain their original terms; see [fixture provenance](tests/fixtures/README.md) and the qualification directories. IGS data and products are openly available under the [IGS terms of use](https://connect.igs.org/wp-content/uploads/2020/09/IGS-Data-and-Product-Disclaimer-and-Terms-of-Use-200805.pdf). Credit the original station operators and analysis centers, including CODE (orbit DOI 10.48620/97772; clock DOI 10.48620/97773).
