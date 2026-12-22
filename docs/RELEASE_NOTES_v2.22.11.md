# Spot Price Predictor v2.22.11 — the per-k coverage charts show day counts

The two per-k coverage charts in the DtACI view drew one line and nothing else. Their bars showed measured coverage, which is `null` until 12 days have been scored. The line was the level the calibrator aims for, which stays near 90 % at every k. Once the bars appeared, a percentage of 7 days would have moved in steps of 14 points.

- **New diagnostic `coverage_days_inside`** per statistic in `dtaci_diagnostics`: on how many of the `coverage_days` the actual D(k) fell inside the band. It is published from the first day with a live band. `coverage` is unchanged and still waits for 7 such days.
- **D_cheap and D_peak charts** now stack the days inside and outside the band for each k, over the last 30 days at most. At the 90 % target about 1 day in 10 should be outside.
- **New chart, band half-width by k**: how uncertain the forecast is at each k, in ± consumer c/kWh, for D_cheap and D_peak.
- **The aimed-at level is no longer charted.** It remains available as `adaptive_level`.

| scored days | what appears in the charts |
|---|---|
| 1 | band half-width |
| 6 | days inside / outside the band |
| 12 | measured coverage in the key figures |

## Upgrade notes

- **No model change and no calibration reset.** Days already recorded are counted.
- **Paste the DtACI view of `docs/yaml_examples/spp_dashboard.yaml` again** to get the new charts. On an older release the half-width chart works, and the day counts stay empty until coverage is measured.

## Tests

- `tests/test_dtaci_realised_coverage.py`: the counts start with the first live band and agree with the percentage once it exists; the dashboard charts the counts and not the aimed-at level.
