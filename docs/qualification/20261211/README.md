# GNSS multi-band and empirical replay qualification, 2026-12-11

Observation data: WROC, GPS day 2026-332 (2026-11-28). The archive is on Asus at /home/jan/data/gnss/2026-332-timing. The compressed source checksums are in rinex-inputs.sha256; reference-reduction checksums are in the export reports. Raw observations, expanded traces and executables are not committed.

## Native calibration

Initial reports were generated at 987637b with the following commands (simulator denotes its Cargo-built binary). Files are passed in chronological order.

    uv run tools/decode_rinex.py "$archive"/WROC*30S_MO.crx.gz | simulator calibrate-rinex 1C 2W 30 1,2,5,10,20,40 daily-l1-l2.json -
    uv run tools/decode_rinex.py "$archive"/WROC*01S_MO.crx.gz | simulator calibrate-rinex 1C 2W 1 1,2,5,10,30,60,120,300 highrate-l1-l2.json -
    uv run tools/decode_rinex.py "$archive"/WROC*01S_MO.crx.gz | simulator calibrate-rinex 1C 5Q 1 1,2,5,10,30,60,120,300 highrate-l1-l5.json -

The 1 Hz input contains 96 files; file boundaries intentionally terminate arcs. The L1/L2 and L1/L5 reports use different matched subsets. Their mean secondary-minus-primary C/N0 offsets are -1.60 and +2.86 dB respectively. The covariance combines code noise, carrier contributions and multipath over mixed elevations; it is not a direct measurement of antenna-specific zenith multipath. The high-rate single-OU fits hit the 3000 s upper limit; long poles are poorly identifiable from 300 s lags.

## Differential reference replay

The archive already contains matched reference reductions (NPZ). For each mode broadcast, rapid, rts, dual_broadcast, dual_rts:

    uv run tools/export_wroc_reference.py "$archive" "$mode-trace.json" --mode "$mode"
    simulator import-replay "$mode-trace.json" "$mode-scenario.json"
    simulator run "$mode-scenario.json" "$mode-run"

The first 21600 seconds estimate centered covariance priors; the remaining 64800 samples are replayed (duration 64799 s, 6479.9 s warmup, seed 1). Default PI oscillator/thermal/discipline, with extra RF delay and timestamp noise disabled by the importer. Different matched signal sets have slightly different masks. RTS L1 uses the existing rotated IRTG ionosphere reduction. Rapid and final products are retrospective, not real-time alternatives.

For the broadcast and dual_rts Kalman runs set controller.mode to kalman, holding every other setting fixed. For the corresponding phase-only ablations replace each phase_and_rate sample by a phase sample with the same error_s and set rate_sigma to 0; preserve every missing sample.

The metrics are simulated output relative to the chosen differential-reference experiment, not measured absolute station timing. Errors shared between model and comparison cancel before replay. Carrier-rate errors are available for the broadcast and dual_rts reductions only. The reported uncertainty prior is centered; held-out reference bias is preserved rather than removed. A single observed day and one oscillator seed do not establish the population distribution.

## Example design grid

examples/multiband.json uses a four-hour synthetic Wrocław-site scenario, with measured relative C/N0 offsets as illustrative inputs. The L5 code bandwidth is an assumed design parameter; neither the absolute C/N0 nor the multipath model is calibrated to the WROC receiver. examples/signal-grid.json changes the signal array only, keeping environmental model and seeds fixed.

## Joint covariance refits

At 86472ff, `fit-variogram REPORT.json auto REPORT-joint-fit.json` converged for all three saved reports. Relative Frobenius RMS residuals: 4.999% daily L1/L2, 12.928% high-rate L1/L2, 6.449% high-rate L1/L5. The residuals are fit discrepancies rather than parameter uncertainties; time constants outside the measured lag span remain poorly constrained. All 30 behavioral tests passed with `cargo test --locked --offline --all-targets` through the configured sccache runtime.

The grid executed on Asus (debug binary at 86472ff) in 14.55 s: 4 variants plus baseline, 3 paired seeds, 60 virtual hours including warmup. Mean phase RMS was 3.006 ns L1, 1.383 ns L1/L2, 1.382 ns L1/L5 and 1.381 ns three-band. Mean OADEV at 1000 s was respectively 3.126e-12, 1.570e-12, 1.556e-12 and 1.558e-12. Additional third-band benefit was below paired uncertainty in this synthetic scenario; no unavailable fixes. This does not establish real-world L5 availability or calibrated performance. Complete resolved scenario, study, results and ranking are retained.
