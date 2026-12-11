# Surveyed WROC station timing reconstruction

## Input and procedure

GPS day 2026-332 (November 28, 2026). Original compressed RINEX observation files and precise products are retained on Asus at /home/jan/data/gnss/2026-332-timing. All inputs are hashed in inputs.sha256. The processor uses CODE final SP3 and 5 s CLK, CODE rapid daily absolute GPS OSBs and the matching IGS20_2444 ANTEX release. The final and rapid products are not the same solution; the declared GPS C1W/C2W code clock convention agrees. Surveyed WROC ECEF from the final CLK header is [3835750.923, 1177250.306, 4941605.437] m.

The compact reports were generated at 408c31e. Binary built through configured distributed sccache. Run the following in a shell with the archive path and simulator executable defined, using a fresh experiment output directory:

```sh
uv run tools/decode_rinex.py "$archive"/WROC*30S_MO.crx.gz | simulator station-observations <(zcat "$archive"/COD0OPSFIN*ORB.SP3.gz) <(zcat "$archive"/COD0OPSFIN*CLK.CLK.gz) <(zcat "$archive"/COD0OPSRAP*OSB.BIA.gz) "$archive/igs20_2444.atx" wroc-daily.json daily -
uv run tools/decode_rinex.py "$archive"/WROC*01S_MO.crx.gz | simulator station-observations <(zcat "$archive"/COD0OPSFIN*ORB.SP3.gz) <(zcat "$archive"/COD0OPSFIN*CLK.CLK.gz) <(zcat "$archive"/COD0OPSRAP*OSB.BIA.gz) "$archive/igs20_2444.atx" wroc-station.json highrate -
```

All variants use matched observations with both code biases and antenna calibration available, 15-degree elevation and 30 dB-Hz weaker-band masks. The first 6 h train relative residual weights and constant comparison offsets. The remaining 18 h are held out. Reference values are used only at exact published CLK station epochs (300 s); learned weights are independent of these reference values, and the final frozen weights are used to estimate the training offset.

## Results

High-rate record: 86400 epochs, 86399 code fixes, 86303 carrier-rate fixes, 650190 matched observations; 11 missing geometry observations, zero missing OSB/ANTEX corrections on selected masks and zero median-relative carrier outliers. The first epoch has no transmit-time product coverage. File boundaries reset the carrier arcs (96 high-rate files); no stitching across gaps.

| Variant | Held-out raw RMS disagreement (ns) | Centered RMS (ns) | After removal of training offset (ns) |
| --- | ---: | ---: | ---: |
| Raw antenna and code biases | 4.594 | 0.872 | 1.617 |
| Code bias corrected | 4.680 | 0.759 | 1.467 |
| Antenna and bias corrected | 0.528 | 0.509 | 1.195 |
| Learned weights | 0.495 | 0.491 | 1.055 |
| Learned weights + wet prior | 0.506 | 0.500 | 1.102 |

216 exact held-out reference epochs for each variant. Correcting the antenna model is the largest effect. The training offset is not stable over the day and removing it does not necessarily improve agreement; the corrected training mean error is -0.942 ns and held-out mean +0.139 ns. Do not select a correction merely because it minimizes retrospective bias.

For carrier interval integration, high-rate held-out RMS difference from the exact published station clock changes is 12.31 ps across 144 complete 300 s intervals (approximately 4.10e-14 average fractional frequency disagreement). The daily 30 s observations produce 12.82 ps across 215 complete intervals. Same-product clock consistency, not independent UTC accuracy. The orbit/clock and bias data are retrospective. Nominal satellite yaw/wind-up, approximate atmosphere, and phase calibration as a code antenna correction omit detailed GNSS antenna group-delay variation, satellite maneuvers, station motion and tides, real weather, higher-order ionosphere and receiver hardware effects. WROC CODE rapid GPS OSBs do not contain C5Q; absolute L5 timing cannot be qualified with this bias file.

The large epoch CSV files are reproducible and intentionally not committed.

## Conditional link-budget calibration

At 9f1b71c, the profile-only L1/L5 report was generated with `station-signal-profile` using the same precise products and one-second observations, with wroc-l5.json as the options. The scenario and validation report were generated with `apply-station-profile examples/multiband.json 100 calibrated wroc-highrate-report.json l5-profile.json`. All three bands have eight held-out elevation bins. Count-weighted errors of the held-out C/N0 bin means are 0.435, 0.571 and 0.198 dB RMS for L1, L2 and L5 respectively; these are not the scatter of individual observations. The inferred near-zenith C/N0 values are 52.52, 52.05 and 57.02 dB-Hz. Missing signals and unobserved satellites cannot be interpreted as a complete tracking capability or acquisition probability model.

Single-seed, four-hour paired simulation with identical oscillator/environment draws. For each receiver subset, select the corresponding signals from examples/multiband.json (nominal) and calibrated-scenario.json (calibrated), then run the simulator. The only profile intervention is the C/N0 law and reference strength.

| Receiver subset | Nominal phase RMS (ns) | Calibrated phase RMS (ns) | Nominal ADEV 1000 s | Calibrated ADEV 1000 s |
| --- | ---: | ---: | ---: | ---: |
| L1 | 2.177 | 2.168 | 2.701e-12 | 2.683e-12 |
| L1/L2 | 1.687 | 1.670 | 2.043e-12 | 2.007e-12 |
| L1/L5 | 1.676 | 1.667 | 2.023e-12 | 2.005e-12 |
| L1/L2/L5 | 1.670 | 1.661 | 2.007e-12 | 1.990e-12 |

This sensitivity run holds the synthetic orbit, band availability and residual-process assumptions fixed. The profile refinement changes phase RMS only slightly; it is not an independent hardware timing validation.

## Exact-reference replay

`station-replay highrate-profile/report.json highrate-profile/epochs.csv learned_weights 300 preserve replay-300` produces 216 phase records and 144 complete held-out rate records. The training priors are 0.304 ns phase sigma and 4.34e-14 rate sigma. Preserve the observed phase bias rather than forcing the training mean to zero. The first record is an epoch anchor at simulation time zero; simulation fixes begin at the following receiver interval. The rate samples are interval averages.

Using the original imported scenario, vary only controller.natural_period_s:

| PI natural period (s) | Simulated phase RMS (ns) | ADEV 1000 s |
| --- | ---: | ---: |
| 1800 | 69852.5 | 1.241e-7 |
| 3600 | 16.00 | 2.187e-11 |
| 6000 | 16.25 | 1.894e-11 |
| 7200 | 16.89 | 2.037e-11 |
| 14400 | 504.98 | 5.294e-11 |

The 1800 s default was designed for much faster measurements and is unstable on the coarse reference cadence. The 6000 s run gives the measured response at the new cadence-dependent import default. Long periods can have significant startup error with the default warmup. These are output errors of the default *simulated oscillator*, not errors of the measured WROC reference itself.

## Delayed and interval-average measurement estimator

Paired replay, same original imported scenario, with controller.mode=kalman and controller.natural_period_s=6000. Vary rx.latency_epochs between 0, 1 and 3. Phase-only variants replace each phase_and_rate record with its phase record, leaving missing samples unchanged. Compare the 9f1b71c binary (file prefix final-kalman) and the 838d58e estimator (prefix kalman-kalman).

| Latency | Observations | Old phase RMS (ns) | Updated phase RMS (ns) |
| --- | --- | ---: | ---: |
| 0 s | Phase | 16.81 | 16.81 |
| 0 s | Phase + rate | 28.32 | 26.57 |
| 300 s | Phase | 392519.76 | 32.80 |
| 300 s | Phase + rate | 220121.54 | 36.08 |
| 900 s | Phase | 392519.76 | 53.51 |
| 900 s | Phase + rate | 509100.38 | 54.28 |

The previous controller discarded delayed phase-only measurements and treated the interval-average rate as endpoint instantaneous frequency. The new controller conditions a joint endpoint/interval-mean process prior at the observation epoch, removes the integrated nominal actuator contribution and predicts to the arrival epoch. It remains a nominal actuator model and does not model measurement-error correlations. The coarse-reference phase-only runs are better than phase+rate for these controller priors, demonstrating the need to identify the oscillator and reference covariance rather than indiscriminately trusting rate measurements. The 300 s cadence and default synthetic oscillator dominate this comparison; it is not measured GPSDO hardware performance.

## Paired oscillator sensitivity on the measured reference trace

Three seeds, PI 6000 s, 300 s measurements; each intervention halves one amplitude while retaining the same random draws. Reference intervention halves recorded phase and rate errors and their priors without changing missingness. The paired mean phase RMS is 18.545 ns. Halving the assumed 2.4e-10 actuator tuning step yields 9.615 ns (48.15% improvement, paired improvement standard error 0.479 ns). Halving RW FM yields 17.248 ns (6.99%), flicker FM 17.993 ns (2.97%), linear temperature coefficient 18.230 ns (1.69%), white FM 18.275 ns (1.45%), and reference error 18.460 ns (0.46%, paired improvement standard error 0.126 ns). The controller update cadence and assumed tuning quantization dominate this run; measured oscillator noise and actual actuator parameters are required for hardware conclusions. Reproduce from replay-300-sensitivity-scenario.json and replay-300-sensitivity-study.json; full results and ranking are retained.
