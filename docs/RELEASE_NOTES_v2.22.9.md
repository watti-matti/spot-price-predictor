# Spot Price Predictor v2.22.9 — a day counts as published only when all its hours are

Nord Pool delivery days run midnight to midnight CET, which is 01:00 to 01:00 in Finland. The 00–01 hour of each Finnish day is therefore published a day before its other 23 hours.

The integration marked a Finnish date as published as soon as any one of its hours was known. Every afternoon, at about 13:45, the day after tomorrow was marked as published on the strength of that one hour. For that day:

- **DtACI stopped recording the forecast a day early.** It kept a forecast made two days ahead instead of the intended one. After a fresh install, or a restart that lost the stored forecasts, the first scored day also came a day later than it should have. This is the likely reason the update counter stayed at 0.
- **The calibrated bands and bias-corrected D(k) were missing** from that afternoon until the prices were really published.
- **`prices_published` was true** although 23 of the 24 prices were still forecasts.
- **The PV-aware cost risk used zero price uncertainty**, and the per-lead price verifier skipped the day.

A date now counts as published only when every one of its forecast hours has a published price.

## Upgrade notes

- **No model change and no calibration reset.** Forecasts already recorded are kept and scored.
- **The dashboard does not change.**
- The first update comes at the first refresh after midnight on a day whose forecast was recorded. Refreshes run every 6 hours. If nothing is recorded yet when you install in the afternoon or evening, the first day that can be scored is the day after tomorrow.
- The recorded D(k) of a day now includes its one price that is already published, the 00–01 hour. The other 23 hours are forecasts.

## Tests

- `tests/test_known_window.py`: rebuilds the Helsinki/CET offset and checks which dates count as published before and after the 13:45 publication.
