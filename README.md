# gpsdo_wind_tunnel

A GPSDO engineering wind tunnel: simulate a complete observation-domain signal chain at multiple time scales, then ask which design improvement actually reduces the clock's time/frequency error. No RF-cycle transient over a virtual day.

## Run

```sh
cargo run --release --locked -- default > examples/baseline.json
cargo run --release --locked -- default-study > examples/study.json
cargo run --release --locked -- run examples/baseline.json results/baseline
cargo run --release --locked -- response examples/baseline.json results/response
cargo run --release --locked -- study examples/baseline.json examples/study.json results/study
```

All configuration fields use SI units unless the name indicates otherwise. Partial JSON objects inherit defaults; unknown fields fail rather than silently changing the experiment. Output includes resolved configuration, trace.csv and metrics.json or results.json/ranking.csv. The study's JSON pointer changes are multiplicative, and can target any numeric parameter, including a particular RF stage. The sign of an improvement is baseline minus intervention; a negative value means the intervention made things worse. Compare rankings at each tau, not just a scalar aggregate. Set pair_interactions to true to measure synergy or antagonism between changes.

## Modeling boundary

- Kepler orbits, ECEF geometry, receive/transmit time, separate ephemeris and satellite clock residuals, common reference errors, correlated ionosphere/troposphere and multipath.
- Configurable RF cascade with Friis noise figure, implementation loss, delay and temperature drift. Per-channel C/N0, acquisition/lock, DLL/PLL reduced-order response and noise, cycle slips, code and carrier residuals, carrier-derived Doppler and Hatch smoothing.
- Surveyed position or joint position-clock weighted least squares, timestamp jitter, quantization and latency.
- White/flicker/random-walk FM, aging, temperature polynomial, supply pushing, quantized bounded actuator with first-order dynamics, two-node thermal plant and oven PI.
- PI, two-state Kalman and free-running alternatives, no true phase or frequency leakage into the control law.
- OADEV, MDEV, TDEV, MTIE, absolute time error, holdover, availability, frequency RMS, thermal RMS and saturation.
- Deterministic independent random streams per source/channel/epoch, paired multi-seed sensitivity experiments, uncertainty of the paired mean, pair interactions.
- Nominal sampled PI and thermal frequency response including actuator and measurement latency. Margins are sampled diagnostics, not a proof of stability.

See [model equations and limitations](docs/model.md). The defaults are illustrative priors, not characterized hardware. The Rust traits ClockPlant, TimingReceiver and Discipline support alternate implementations. The scenario and results are intended to be reproducible and usable with bench measurements and circuit characterization.

## Validation

```sh
cargo test --locked --all-targets
```

Tests use behavioral reference cases: free run integration, lock and holdover, different receiver cadences, surveyed geometry and position recovery, RF noise cascade, OU variance/correlation, deterministic intervention effects, and analytically known stability/transfer-function cases.
