# Spot Price Predictor v2.23.0 — the SE1 term is on by default

The FI–SE1 term pulls the Finnish price forecast towards a forecast for northern Sweden (SE1), except when Finland is clearly short of power. Since v2.22.0 it has been computed and scored, but not applied unless you switched it on. It is now applied by default.

## Why

| Change in average error with the term | Study (507 forecasts) | Live score (about two weeks) | Limit |
|---|--:|--:|--:|
| All hours | −5.1 % | −2.2 % | below 0 % |
| Expensive hours (≥ 123.5 EUR/MWh) | +1.8 % | +1.2 % | at most +2 % |

- **This is earlier than planned.** The plan asked for four weeks of live scores, and the live figures come from one installation.
- **The live forecast is slightly lower on average with the term:** 4.1 EUR/MWh below the published price, against 2.5 without it.
- **Expensive hours are still forecast too low,** with or without the term.

## What happens when you update

| Your installation | After the update |
|---|---|
| New | `on` |
| The SE1 setting was never saved | Moves to `on`. DtACI and the hourly calibration start a new history, and the earlier one is kept |
| The SE1 setting was saved | Keeps its value |

Saving the Configure screen also saves this setting, so `shadow` may be saved even if you never chose it. To use the term, select `on` under Configure.

**To go back,** select `shadow` or `off`. The earlier calibration is then restored (v2.22.15).

## Also changed

- The example dashboard's view "SE1 shadow" is now "SE1 term", and its table shows whether the term helps. The score runs in `on` and `shadow` alike. Copy the dashboard again if you want the new texts; the old one keeps working.

## Not changed

- The model files are the same as in v2.21.0 and v2.22.0.

## Tests

- `tests/test_se1_coordinator_wiring.py`: a missing setting gives `on`, and every saved value is kept.
