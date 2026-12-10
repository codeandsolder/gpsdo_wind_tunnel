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
