# Fractional DAC control with measured GNSS reference replay

## Inputs

Use the WROC 2026-332 exact-reference replay in [station qualification](../20261211-station/README.md). The common scenario uses the 300 s reference cadence, the default illustrative 26 MHz oscillator, 2.4e-10 fractional-frequency tuning LSB (6.24 mHz), a 2 s first-order tuning pole, 1 s plant integration, and a 6000 s PI natural period. Measured reference error is same-product station-clock disagreement, not independent UTC truth; oscillator and tuning parameters remain synthetic. Seeds 1–3 are used for sensitivity and controller design; robustness reuses the reference record with separate seeds 4–8.

The original actuator implementation at 8f83a6c is used for the paired long-duration studies. The probe at 26cde80 analyzes fine sample grids independently of the GNSS loop. The configuration, per-seed metrics, paired rankings and Pareto summaries are retained. The result files contain the per-seed metrics rather than duplicated effect calculations. Full time traces and PSD bins are reproducible and not retained.

Run from repository root with a built simulator executable and an appropriate writable output directory:

```sh
simulator study docs/qualification/20261211-actuator/base.json docs/qualification/20261211-actuator/comparison-study.json "$out/comparison"
simulator study docs/qualification/20261211-actuator/base.json docs/qualification/20261211-actuator/switching-study.json "$out/switching"
for name in residual controllers robustness; do
  simulator study docs/qualification/20261211-actuator/fractional-base.json "docs/qualification/20261211-actuator/$name-study.json" "$out/$name"
done
```

## Actuator tradeoff

| Variant | Phase RMS (ns) | OADEV 1 s | OADEV 1000 s | Code activity (LSB/s) |
| --- | ---: | ---: | ---: | ---: |
| Nearest, original | 18.545 | see per-seed baseline | see per-seed baseline | 0.00140 |
| Nearest, 2× resolution | 9.615 | 2.020e-11 | 1.474e-11 | 0.00208 |
| Nearest, 8× resolution | 4.320 | 2.012e-11 | 5.459e-12 | 0.00149 |
| Nearest, 64× resolution | 4.104 | 2.012e-11 | 4.244e-12 | 0.00269 |
| Ideal continuous | 4.031 | 2.012e-11 | 4.135e-12 | 0 |
| Feedback, 0.303 Hz | 4.040 | 3.059e-11 | 4.166e-12 | 0.128 |
| Feedback, 1 Hz | 4.034 | 2.677e-11 | 4.134e-12 | 0.422 |
| Feedback, 10 Hz | 4.031 | 2.015e-11 | 4.135e-12 | 4.221 |
| Feedback, 100 Hz | 4.031 | 2.012e-11 | 4.135e-12 | 42.211 |
| Stochastic, 1 Hz | 4.493 | 2.743e-11 | 5.418e-12 | 0.308 |
| Stochastic, 10 Hz | 4.073 | 2.135e-11 | 4.269e-12 | 3.092 |
| Stochastic, 100 Hz | 4.037 | 2.024e-11 | 4.153e-12 | 30.895 |

For the original physical DAC, 1 Hz error feedback removes almost all of the difference from the ideal continuous tuning path (78.25% reduction in phase RMS), but causes a 33% increase in 1 s OADEV vs the ideal path. 10 Hz is within 0.14% of ideal OADEV at 1 s under these assumptions. 100 Hz has ten times the switching activity and little further benefit on the one-second grid. Activity in LSB/s is a code-domain proxy for the same DAC, not electrical power and not a comparable cost across different resolutions.

A rectified phase-kick sensitivity sweep uses 0, 10 fs, 100 fs and 1 ps per absolute LSB change. At 100 Hz and 1 ps/LSB the phase RMS is 5.239 ns and the mean equivalent switching frequency offset is 3.171e-11. The control loop compensates much of a steady offset. Small improvements for some hypothetical kick coefficients arise from interactions with this realization, not a physical advantage of glitches. No measured switching coefficient is assumed.

## Short-time phase ripple

Use the independent `actuator-probe` command with the base scenario, selecting modulation from the report's modulation field and the probe options from its options field. The command is constant and only the DAC/analog tuning path is simulated. Sample rate is 20 times the DAC update rate. For the 26 MHz oscillator and nominal 2 s pole:

| DAC update | Phase ripple RMS, half code (ps) | Phase ripple RMS, 0.01 code (ps) | Integrated small-angle SSB power at 0.01 code (dBc) |
| --- | ---: | ---: | ---: |
| 1 Hz | 5.409 | 65.089 | -42.48 |
| 10 Hz | 0.05477 | 3.5569 | -67.73 |
| 100 Hz | 0.000548 | 0.04458 | -105.76 |

At half code the main tone is half the DAC update frequency. At 0.01 code it is near 1% of the update frequency. Thus a high update rate and analog filtering help substantially, but small fractional duty cycles create low-frequency spurs. Independent stochastic rounding removes periodicity at the cost of integrated phase random walk. The reported small-angle power is total one-side integrated phase-modulation power, not a single line or density; PSD peaks and their resolution are in the report. Phase detrending removes mean frequency offset separately. The actual oscillator noise, DAC transfer and phase-kick behavior need bench measurement.

## Remaining bottleneck and revised controller

With 10 Hz error feedback and the 6000 s PI period, mean phase RMS is 4.031 ns. Halving random-walk FM diffusion reduces it to 2.740 ns (32.0%); halving flicker FM gives 3.701 ns (8.19%). Halving the DAC step gives no further meaningful improvement. Halving GNSS replay error changes phase RMS by only 0.06% (less than paired standard error). These findings are conditional on the synthetic oscillator and reference cadence.

Controller sweep (three paired seeds, same reference):
- PI 3600 s: 2.044 ns RMS; PI 6000 s: 4.031 ns.
- Interval-aware Kalman 1800 s, phase + rate and 0.3 ns measurement floor: 1.290 ns RMS, OADEV 1000 s 2.268e-12 and 10000 s 2.252e-13.
- Phase-only Kalman 1200 s: 1.317 ns; phase + rate Kalman 900 s unstable. Do not equate faster correction with better stability.

Robustness on five new oscillator seeds (same held-out WROC reference, no independent reference data). Outage is 28800..36000 s, 2 h. Mean whole-run post-warmup phase RMS:

| Controller | No latency | 300 s latency | 900 s latency | No latency + outage | 300 s + outage | 900 s + outage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PI 3600 s | 1.915 ns | 196.9 µs | 589.2 µs | 12.818 ns | 2.072 ms | 2.279 ms |
| Kalman 1200 s | 1.425 ns | 3.119 ns | 7.298 ns | 9.502 ns | 13.402 ns | 26.753 ns |
| Kalman 1800 s | 1.316 ns | 2.871 ns | 6.680 ns | 13.096 ns | 18.443 ns | 29.901 ns |
| Kalman 3600 s | 1.479 ns | 3.065 ns | 6.728 ns | 13.461 ns | 16.999 ns | 24.966 ns |

The interval-aware Kalman formulation remains effective under substantial measurement latency, unlike the unretuned PI. Best setting depends on holdover and latency objectives, not only nominal phase RMS. The 300 s reference grid is a constraint of the precise station comparison and does not imply the hardware receiver must operate at 300 s. No hardware controller defaults were changed.

## Randomized error feedback

The additional bounded randomized quantizer at 297ee0a uses stochastic rounding of the residual-adjusted command instead of directly rounding the requested command. The residual stays within one LSB at all times, including rail saturation. Its cumulative digital phase error is bounded on the DAC grid; this is not true of independent stochastic rounding. Known digital randomness is reproducible and is shared with the nominal controller model. Analog noise, gain errors and switching phase are not known to the estimator.

| Update rate | Deterministic RMS at half code (ps) | Randomized RMS at half code (ps) | Deterministic RMS at 0.01 code (ps) | Randomized RMS at 0.01 code (ps) |
| --- | ---: | ---: | ---: | ---: |
| 1 Hz | 5.409 | 39.177 | 65.089 | 47.749 |
| 10 Hz | 0.05477 | 1.327 | 3.557 | 1.762 |
| 100 Hz | 0.000548 | 0.04016 | 0.04458 | 0.05356 |

The randomized variant suppresses the deterministic half-code line but spreads modulation energy into other frequencies. It is not uniformly better: it raises integrated phase modulation at half code, and at very small duty increases switching activity substantially because residual compensation may generate bipolar code excursions. At 10 Hz and 0.01 code, deterministic activity is 0.2 LSB/s vs randomized 6.53 LSB/s. The choice needs a measured phase-noise/spur mask and switching response.

Three-seed measured-reference replay gives 4.032, 4.031, 4.031 ns RMS for randomized error feedback at 1, 10 and 100 Hz, with 1 s OADEV 3.070e-11, 2.018e-11, 2.012e-11 and mean activities 0.731, 7.300, 73.000 LSB/s. Run the dither study on base.json in the same way as comparison. All 43 behavioral tests passed, including bounded code area across variable requests and both rails, unaligned plant/DAC clocks, exact analog filtering, isolated spectral probe, deterministic and randomized ripple, and coarse-reference closed-loop convergence.
