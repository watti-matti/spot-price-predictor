# Spot Price Predictor v2.22.15 — changing the SE1 setting keeps the calibration

Turning the FI–SE1 term `on` changes the forecast, so DtACI and the hourly calibration have to learn it separately. Until now, switching to or from `on` deleted what had been learned, so trying the setting and switching back cost weeks of learning twice.

## Changed

- **`on` and `shadow`/`off` have a calibration history each.** `shadow` and `off` share one, because their forecast is the same.
- **The first switch to `on` starts a new history.** The old one is kept.
- **Switching back restores the earlier history**: DtACI's scored days, forecasts waiting for their price, the hourly bias correction and the fan chart. `dtaci_cold_started_at` then shows that history's own date again.

## What still restarts the calibration

- A release with a new price model, or your own retraining. This deletes both histories. The last release with a new model was v2.21.0.

## Upgrade notes

- **No price model change and no calibration reset.**
- **Install this release before you change the SE1 setting.** Earlier versions still delete the history, and a deleted history cannot be restored.
- **A history that is not in use does not learn.** After a long time on the other setting it needs some days to catch up.

## Tests

- `tests/test_pipeline.py` and `tests/test_dtaci_pending_restart.py` cover switching back and forth, a new model, an unreadable SE1 model file and a switch interrupted by a power cut.
