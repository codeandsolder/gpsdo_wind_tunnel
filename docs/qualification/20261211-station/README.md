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
