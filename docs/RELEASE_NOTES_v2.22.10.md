# Spot Price Predictor v2.22.10 — the DtACI warm-up status counts scored days

After a single scored day the DtACI status line said "48/48 warm", although no calibrated band is published before the fifth. The status guessed that a statistic was warm from a non-zero `half_width`, which is already non-zero after the first day.

- **The warm count is now DtACI's own**: a statistic is warm once it has enough scored days for a band. After one scored day the status reads `cold start (0/48 warm; scored days still needed: 4 for the first band, 6 for bias correction)`.
- **New attribute `dtaci_coverage_expected_date`** on the duration sensor: the earliest day a measured coverage can appear. It moves later if a day cannot be scored, and is empty once coverage is measured or while there is no day to count from.
- **The DtACI view shows that date** in its small status line.

What to expect after a fresh start or a model change, if no day is missed:

| scored days | what appears |
|---|---|
| 5 | the first calibrated bands |
| 7 | bias correction |
| 12 | measured coverage (`coverage`, `mean_coverage`); `null` until then |

## Upgrade notes

- **No model change and no calibration reset.** Scored days and recorded forecasts are kept.
- **Dashboard:** the corrected warm count needs no change. Paste `docs/yaml_examples/spp_dashboard.yaml` again to see the coverage date.

## Correction to the v2.22.9 notes

Those notes called the publication bug the likely reason the update counter stayed at 0. A simulation of the full update cycle showed that it only delayed the first scored day by one day. The rest of the wait is normal: a day is scored only after its forecast has been recorded and the day has begun.

## Tests

- `tests/test_dtaci_ui_wiring.py`: runs the calibrator day by day and checks the warm count and that coverage appears on the predicted date.
- `tests/test_spot_price_forecast_fi.py`: the duration sensor reports the status and the date after one scored day.
- `tests/test_dtaci_realised_coverage.py`: the card shows the date, and leaves it out when the attribute is missing.
