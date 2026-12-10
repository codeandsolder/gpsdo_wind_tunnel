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
- Configurable RF cascade with Friis noise figure, implementation loss, delay and temperature drift. Per-channel C/N0, acquisition/lock, DLL/PLL reduced-order response and noise, cycle slips, code and carrier residuals, carrier-derived Doppler and Hatch smoothing.
- Surveyed position or joint position-clock weighted least squares, timestamp jitter, quantization and latency.
- White/flicker/random-walk FM with exact stochastic interval integration, aging, temperature polynomial, supply pushing, quantized bounded actuator with first-order dynamics, two-node thermal plant and oven PI.
- Shared measured or stochastic disturbance ports with direct gain and first-order transfer poles; separate core phase, receiver delay and output delay.
- PI, two-state Kalman and free-running alternatives, no true phase or frequency leakage into the control law.
- OADEV, MDEV, TDEV, MTIE, absolute time error, holdover, availability, frequency RMS, thermal RMS and saturation.
- Deterministic independent random streams per source/channel/epoch, paired multi-seed sensitivity experiments, uncertainty of the paired mean, pair interactions.
- Sampled PI and thermal frequency response including actuator, steady common-mode DLL/PLL/Hatch and measurement latency. Conditional linear phase-noise and Allan variance budgets account for multirate aliases and correlated temperature paths; empirical Welch auto/cross spectra retain correlations and missing epochs. Margins are sampled diagnostics, not a proof of stability.

See [model equations and limitations](docs/model.md). The defaults are illustrative priors, not characterized hardware. The Rust traits ClockPlant, TimingReceiver and Discipline support alternate implementations. The scenario and results are intended to be reproducible and usable with bench measurements and circuit characterization.

## Measured inputs and coupling

Use `import-products TRUTH.sp3 SCENARIO.json --truth-clock TRUTH.clk --broadcast NAV.rnx --site-ecef X Y Z` for causal GPS LNAV model replay against precise truth, or `--model-orbit MODEL.sp3 --model-clock MODEL.clk` for retrospective precise-product comparisons. Clock and orbit files can have independent sample rates. Precise products must use GPS time and matching reference frames. The convenience `import-sp3 TRUTH.sp3 [MODEL.sp3] SCENARIO.json` uses embedded SP3 clocks. See `examples/coupled.json` for one measured disturbance driving several transfer functions, and `examples/interactions.json` for paired factorial studies.

## Validation

```sh
cargo test --locked --all-targets
```

Tests use behavioral reference cases: free run integration, lock and holdover, different receiver cadences, surveyed geometry and position recovery, RF noise cascade, OU variance/correlation, deterministic intervention effects, and analytically known stability/transfer-function cases.
