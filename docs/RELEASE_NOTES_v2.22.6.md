# Spot Price Predictor v2.22.6 — the forecast keeps today's elapsed hours across restarts

The integration keeps the last 24 hours of forecast rows, so the forecast can start at the beginning of the day. Those rows were kept only in memory, so a Home Assistant restart lost them:

- **The forecast began at the restart,** not at the start of the day, so the hours already past had no forecast to compare with the published price.
- **Today's daily cost with PV was missing until the next day.** It needs all of today's hours, including those already past. The "with PV" cost chart therefore started a day later than the chart without PV.

**Fix:** the rows are now saved to `.storage/spot_price_predictor_forecast_history.json` after every update and loaded at startup.
- Rows older than 24 hours are dropped.
- Each published hour keeps the forecast as issued before publication.
- A missing or damaged file starts empty, as before.

## Example dashboard (`docs/yaml_examples/spp_dashboard.yaml`)

- **Forecast view:** the forecast series leave out hours whose only forecast was computed after the price was published (`forecast_origin: "recomputed"`, for example after a fresh install). Where forecast and published price overlap, the gap is always a real forecast error.
- **DtACI view:** each coverage chart also draws the band level DtACI is aiming for, as a grey line named "band level aimed at (not measured)".
  - The line exists from the first update, so the chart is not empty while measured coverage builds up (7 warm days per k).
  - Measured coverage stays as bars, and the figures above the charts still report only measured coverage.

## Upgrade notes

- **No model change and no calibration reset.**
- **The first restart after upgrading still starts without history,** because nothing was saved before this release. From then on, restarts keep it.
- **Paste the dashboard again** to get the view changes.

## Tests

- `tests/test_forecast_history_restart.py` runs the coordinator's own load and save across a simulated restart. It checks that:
  - the history survives, with each hour's issued forecast intact;
  - rows older than 24 hours are dropped;
  - a damaged file starts empty.
- `tests/test_dtaci_realised_coverage.py` allows the band level only in a series labelled "not measured", and never in the figures above the charts.
