# WROC real-product replay

GPS day 2026-332 (2026-11-28), WROC00POL. Source archive on Asus: `/home/jan/data/gnss/2026-332-timing/`. See its `sources.json` for the upstream URLs, and `wroc-inputs.sha256` for the exact five product files used here. Site ECEF in metres: `(3835750.923, 1177250.306, 4941605.437)`.

Use the executable built through the configured sccache toolchain. Decompress the named product files into a temporary directory, then run:

```sh
gpsdo_wind_tunnel import-products COD0OPSFIN_20263320000_01D_05M_ORB.SP3 broadcast.json \
  --truth-clock COD0OPSFIN_20263320000_01D_05S_CLK.CLK \
  --broadcast WROC00POL_R_20263320000_01D_GN.rnx \
  --site-ecef 3835750.923 1177250.306 4941605.437
gpsdo_wind_tunnel import-products COD0OPSFIN_20263320000_01D_05M_ORB.SP3 rapid.json \
  --truth-clock COD0OPSFIN_20263320000_01D_05S_CLK.CLK \
  --model-orbit COD0OPSRAP_20263320000_01D_05M_ORB.SP3 \
  --model-clock COD0OPSRAP_20263320000_01D_30S_CLK.CLK \
  --site-ecef 3835750.923 1177250.306 4941605.437
gpsdo_wind_tunnel run broadcast.json broadcast-results
gpsdo_wind_tunnel run rapid.json rapid-results
```

The importer chooses the union of usable satellite coverage, allows one second for transmit-time iteration, caps duration at a day, chooses up to two hours warmup, and disables synthetic independent satellite orbit and clock errors. Other default plant/receiver/environment parameters are unchanged. Broadcast navigation message availability uses the RINEX transmission timestamp and 30 s decode delay; precise products are retrospective. The final product is a comparison reference, not independent UTC truth. The output is simulated GPSDO phase, not a reconstruction of the measured WROC receiver clock. The previous WROC observation analysis and its independent comparison metrics live alongside the raw archive.

Raw products, expanded scenario JSON and full traces are intentionally not committed; the input manifest and commands are sufficient to reproduce them.

## Results

The updated simulator's debug binary successfully imported both full-day products and executed both replays. The exact input and output metadata are retained in the metrics files. `wroc-common-interval.json` aligns the two output traces to the common post-warmup grid, so the final 30-second coverage difference is not a confounder. This is a one-seed comparison with fixed synthetic receiver/plant noise and real product differences, not a measured station-clock fit.

The linear noise budget and cross-spectral analyzer were also exercised on the default synthetic scenario. `default-linear-budget.json` retains all Allan variance contributions. `default-spectrum-summary.json` verifies the measured PSD identity `S_core = S_free + S_applied + 2 Re(S_free,applied)` across all bins, demonstrating that closed-loop cancellation is retained rather than incorrectly summing independent powers. Full spectra and large traces are reproducible and omitted from Git.

## Independent time-domain / linear-budget comparison

`linear-validation-scenario.json` disables nonlinear quantization, deterministic aging and daily temperature, geometry-dependent stochastic GNSS errors and lock slips; it raises C/N0 to an artificial 100 dB-Hz to isolate the linear terms. All remaining noise assumptions are the default. For receiver periods 1, 5 and 10 s and seeds 1–3, `linear-validation.json` compares the analytic Allan deviation against the square root of the mean of the three simulated Allan variances on matching averaging intervals. A finite record and seed sample make this an empirical check rather than a proof of equality.

### Controller design-space demonstration

The categorical controller grid was evaluated with 16 variants plus the baseline, three paired seeds, four virtual hours per run and one hour of warmup (51 runs, 8.5 virtual days; 126 seconds wall time). A shorter scenario was selected because both hosts were heavily loaded. The three objectives are phase RMS, ADEV at 10 s and ADEV at 1000 s. The Pareto set retains ties, including the grid variant identical to the baseline. This is a demonstration of the optimizer, not a final controller tuning recommendation: the synthetic assumptions, settling duration and three seeds limit generalization. Inputs and compact results are in `controller-grid-{scenario,study,summary}.json`.
