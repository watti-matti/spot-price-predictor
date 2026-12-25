# Spot Price Predictor v2.23.1 — the DtACI view hides charts that have no data yet

After a fresh start DtACI needs days of scored forecasts before its charts mean anything. Until then the dashboard drew empty charts, and a mean band width although no band was in use. Both looked like results.

## Changed

- **Charts and tables without data are hidden.** They appear by themselves when their data exists.
- **A "Collecting data" table shows the progress**: how many scored days each part needs, how many there are, and the earliest date it can appear.
- **Realized coverage and mean width say "collecting data"** until there is a real value.
- **The bias chart stays visible**, because it is measured from the first day. It is marked provisional until the correction is applied to the forecast.

| Scored days | What appears |
|---|---|
| 5 | band half-width chart, diagnostics table, mean width |
| 6 | charts of days inside and outside the band |
| 7 | bias correction applied to the forecast |
| 12 | realized coverage in % |

## New

- **Sensor `DtACI Scored Days`** (`sensor.spot_price_predictor_dtaci_scored_days`): days scored since the last restart of DtACI's history. The dashboard uses it to show and hide the charts. It is unavailable while DtACI is off.

## Upgrade notes

- **No price model change and no calibration reset.**
- **Install this release first, then paste `docs/yaml_examples/spp_dashboard.yaml` again.** On an older release the new dashboard keeps the DtACI charts hidden and says why.

## Tests

- `tests/test_dtaci_realised_coverage.py` steps through the warm-up one day at a time: each card is shown exactly when its data exists, on the date the table announced.
- `tests/test_spot_price_forecast_fi.py`: the new sensor's value, and that it is unavailable without DtACI.
