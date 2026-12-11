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

All configuration fields use SI units unless the name indicates otherwise. Partial JSON objects inherit defaults; unknown fields fail rather than silently changing the experiment. Output includes resolved configuration, trace.csv and metrics.json or results.json/ranking.csv. Study changes use typed JSON-pointer operations: `{"operation":"scale","path":"/oscillator/white_fm_1s","factor":0.5}` or `{"operation":"set","path":"/controller/mode","value":"kalman"}`. They can target numeric, categorical or composite configuration values, including a particular RF stage. The sign of an improvement is baseline minus intervention; a negative value means the intervention made things worse. Compare rankings at each tau, not just a scalar aggregate. Set pair_interactions to true to measure synergy or antagonism between changes.

## Modeling boundary

- GPS SP3-c/d orbit and independent RINEX CLK truth/model import, causal RINEX 3 GPS LNAV model, or synthetic Kepler orbits, ECEF geometry, receive/transmit time, separate ephemeris and satellite clock residuals, common reference errors, correlated ionosphere/troposphere and multipath.
- Configurable RF cascade with Friis noise figure, implementation loss, delay and temperature drift. Independent frequency-specific C/N0, acquisition/lock, DLL/PLL response and noise, cycle slips, code and carrier residuals, carrier-derived Doppler and Hatch smoothing; dynamically selected ionosphere-free combinations.
- Surveyed position or joint position-clock generalized least squares with correlated atmospheric errors, timestamp jitter, quantization and latency.
- White/flicker/random-walk FM with exact stochastic interval integration, aging, temperature polynomial, supply pushing, nonlinear calibrated DAC with switching transients, two-node thermal plant and oven PI.
- Shared measured or stochastic disturbance ports with direct gain and first-order transfer poles; separate core phase, receiver delay and output delay.
- PI, Kalman with optional stationary colored-frequency states, and free-running alternatives, no true phase or frequency leakage into the control law.
- OADEV, MDEV, TDEV, MTIE, absolute time error, holdover, availability, frequency RMS, thermal RMS and saturation.
- Deterministic independent random streams per source/channel/epoch, paired multi-seed sensitivity experiments, uncertainty of the paired mean, pair interactions.
- Sampled PI and thermal frequency response including actuator, steady common-mode DLL/PLL/Hatch and measurement latency. Conditional linear phase-noise and Allan variance budgets account for multirate aliases and correlated temperature paths; empirical Welch auto/cross spectra retain correlations and missing epochs. Margins are sampled diagnostics, not a proof of stability.

See [model equations and limitations](docs/model.md). The defaults are illustrative priors, not characterized hardware. The Rust traits ClockPlant, TimingReceiver and Discipline support alternate implementations. The scenario and results are intended to be reproducible and usable with bench measurements and circuit characterization.

## Measured inputs and coupling

Use `import-products TRUTH.sp3 SCENARIO.json --truth-clock TRUTH.clk --broadcast NAV.rnx --site-ecef X Y Z` for causal GPS LNAV model replay against precise truth, or `--model-orbit MODEL.sp3 --model-clock MODEL.clk` for retrospective precise-product comparisons. Clock and orbit files can have independent sample rates. Precise products must use GPS time and matching reference frames. The convenience `import-sp3 TRUTH.sp3 [MODEL.sp3] SCENARIO.json` uses embedded SP3 clocks. See `examples/coupled.json` for one measured disturbance driving several transfer functions, and `examples/interactions.json` for paired factorial studies.

## Multi-frequency receiver and observation calibration

`rx.signals` lists independent signal chains by carrier frequency; the default is L1. Two or more configured frequencies use an ionosphere-free combination of simultaneously tracked bands (at least two); no single-frequency fallback. `sky.multipath` describes signed code/carrier loadings on independent OU modes. It can describe bands absent from a receiver design, permitting paired comparisons with identical environmental disturbances. See `examples/multiband.json` and `examples/signal-grid.json`.

```sh
cargo run --release --locked -- study examples/multiband.json examples/signal-grid.json results/signal-grid
uv run tools/decode_rinex.py /path/to/observations/*.crx.gz | cargo run --release --locked -- calibrate-rinex 1C 2W 1 1,2,5,10,30,60,120,300 calibration.json -
cargo run --release --locked -- fit-variogram calibration.json auto fit.json
uv run tools/export_wroc_reference.py /path/to/wroc-archive reference.json --mode dual_rts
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

## Bench calibration

Each fitter takes a base scenario, explicit experiment options, and numeric CSV data, then writes a held-out qualification report and an updated scenario. See [calibration experiments](docs/qualification/20261211-calibration/README.md) for executable examples and controlled validation data generators.

```sh
cargo run --release --locked -- calibrate-dac BASE.json OPTIONS.json SETTLED.csv OUTPUT_DIR
cargo run --release --locked -- fit-dac-transient BASE.json OPTIONS.json PHASE_STEPS.csv OUTPUT_DIR
cargo run --release --locked -- fit-thermal BASE.json OPTIONS.json TEMPERATURES.csv OUTPUT_DIR
cargo run --release --locked -- fit-oscillator BASE.json OPTIONS.json PHASE.csv OUTPUT_DIR
```

- Static DAC: settled fractional frequency at integer codes, sparse or dense knots, endpoint gain, INL, observed adjacent DNL, repeatability, direction differences. The physical transfer and monotonic controller calibration are separate.
- DAC dynamics: timestamp, applied code and phase immediately before each code change, with all transitions logged. Select the analog pole from a training-only grid and identify signed/rectified impulses and exponential tails. Controller-known dynamics are independent of the physical response.
- Thermal: timestamp, ambient temperature, heater power held until the next timestamp, and oven/crystal temperature observations. Missing temperature samples are allowed. Crystal time constant is identified only with crystal observations.
- Oscillator: uniformly sampled phase relative to an external reference, with gaps preserved. Fit white phase measurement noise, white FM, random-walk FM and independently weighted OU modes using exact Allan-variance kernels. Apply the fit to the plant, controller priors, or both explicitly; do not silently apply observation noise or detrended drift as oscillator noise.

All fits use chronological training/held-out segments. Unmodeled reference noise, environmental correlations, inadequate excitation and extrapolation remain measurement-design limitations; a small residual does not prove a physical decomposition is unique.

## Validation

```sh
cargo test --locked --all-targets
```

Tests use behavioral reference cases: free run integration, lock and holdover, different receiver cadences, surveyed geometry and position recovery, RF noise cascade, OU variance/correlation, deterministic intervention effects, and analytically known stability/transfer-function cases.
