# Spot Price Predictor v2.22.14 — a restart loses no learned history

DtACI and the hourly calibration need weeks to warm up, and only a new price model should restart them. Updates without a new model already kept them, but every update needs a Home Assistant restart, and a restart could lose data in three ways. This release closes them.

## Fixed

- **A model file that cannot be read at startup no longer resets the calibration.** It was taken for a new model, and the DtACI history and the hourly calibration were deleted. Now they are kept, and nothing is learned until the file can be read again.
- **Hourly forecasts waiting for their published price are kept over a restart.** They were only in memory, so the hourly bias correction and the fan chart missed those hours.
- **A shutdown during a save no longer damages the hourly calibration files.** The previous state stays.
- **`retrain_models` uses your SE1 setting when it reloads the model.** With the SE1 term on, it could restart the hourly calibration once more than needed.

## What still restarts the calibration

- A release with a new price model, or your own retraining. The last release with a new model was v2.21.0.
- Turning the SE1 term on or off, because that changes the forecast.

The release notes say so when a release restarts it. `dtaci_cold_started_at` on the duration-forecast sensor is the time of the last restart of DtACI's history.

## Upgrade notes

- **No price model change and no calibration reset.**
- **Hours waiting for their price during this update are still missed once**, because the installed version has not saved them. DtACI's daily history is not affected.

## Tests

- A test fails if a release would restart the calibration without saying so.
- `tests/test_pipeline.py` and `tests/test_dtaci_pending_restart.py` cover unreadable model files, interrupted saves and forecasts kept over a restart.
