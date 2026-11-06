# v2.20.0 — weather-independent seasonality, weekend profiles, nuclear service breaks

## Summary

A new forecast model. On the months after its training data, the real
pipeline is **12.1 % more accurate than v2.19.0** (MAE 24.61 → 21.63
EUR/MWh). It is better at every lead day, and the top-decile price hours
improve 78.8 → 59.2.

This is a **model release**: the artifacts and the model fingerprint
change, so the per-hour bias corrector and the DtACI fan chart cold-start
once (see Upgrade notes).

## What changed

1. **The seasonal baseline no longer carries weather.** The FI calendar
   curve was 53 weekly bin means on 3–4 years of data. About a third of its
   amplitude was weather noise: whatever the wind did in one week of 2024
   was applied to every future year. It is now fitted on the price minus
   the weather and nuclear terms, iterated with the regression, and the
   weekly curve is smoothed over 9 weeks.
2. **Weekends get their own intraday shape.** One 24-hour profile was
   shared by every day, so Saturday and Sunday forecasts carried the
   workday morning peak. The real weekend price is flat in the morning and
   peaks in the evening. There is now one profile each for workdays,
   Saturdays, and Sundays plus public holidays, on the local clock.
   Saturday morning peak: model +24 → +7 against an actual +8 EUR/MWh.
3. **The daily shape follows the price level.** Cheap days flatten and
   expensive days deepen: one shape per day type at 10 / 45 / 100 EUR/MWh,
   blended by the day's own forecast level.
4. **Wind and solar scale with installed capacity.** The terms are now GW
   of potential generation (Fingrid 268 / 267). The fleet grew +74 % (wind)
   and +226 % (PV) over the training years.
5. **Nuclear service breaks raise the forecast when they bind.** The term
   is `deficit_GW × 24.8 × σ((P_base − 60)/15)`. A flat EUR/MWh per GW was
   tested and rejected, because outages are scheduled into the spring
   flood, when the lost capacity does not matter. The deficit is
   *sustained* (the 24 h maximum output below the fleet's recent
   capability). That way, the fleet curtailing in cheap and negative hours
   is not mistaken for an outage, a confusion that made an hourly measure
   12.5 % worse.

The L3 AR(1) momentum layer is unchanged and is worth about 4 % to both
models.

## Measured improvement

The real `Pipeline.compute_forecast`, called as the coordinator calls it,
on identical rows (`studies/score_production_model.py`):

| window | v2.19.0 | v2.20.0 | gain | DM t |
|---|--:|--:|--:|--:|
| 2026-07-16 … 2026-11-02, v2.20 trained to 2026-07-15 (out-of-sample for both) | 24.61 | **21.63** | **+12.1 %** | +1.97 |
| same, the monthly-refit backtest equivalent | 24.61 | 21.93 | +10.9 % | +2.38 |
| 2024-07 … 2026-11, monthly refit (v2.19 largely in-sample) | 24.91 | 22.52 | +9.6 % | +4.54 |

By lead day (2024-07 … 2026-11), MAE:

| | D+1 | D+2 | D+4 | D+7 | D+8 |
|---|--:|--:|--:|--:|--:|
| v2.19.0 | 20.45 | 24.65 | 25.59 | 26.25 | 31.73 |
| v2.20.0 equivalent | **18.87** | **22.26** | **23.20** | **23.51** | **28.34** |

## Training window

The shipped artifacts are trained on **2023-01-01 … 2026-11-02**. Training
on the full five years (from 2021-11) was tested and rejected: it was worse
in every evaluation year and worse than v2.19.0 (30.72 vs 21.93 on the
recent window). The 2021–2022 crisis prices (mean 144–154 EUR/MWh) teach
crisis-sized sensitivities.

## What does NOT improve, stated plainly

- **The 60–120 EUR/MWh band is about 1.3 EUR/MWh worse** than with the
  day-type profile alone; the level-based shape stage costs it there and
  gains everywhere else.
- **Expensive weekends still have too small an evening peak** (Saturday
  evening ≈ +20 vs actual +40). That peak is specific to the day
  (correlation with the level 0.27) and is not learnable as a calendar
  shape from 42 training days.
- **Bias.** Over the long window the equivalent ran −2.3 to −2.8 EUR/MWh
  against v2.19.0's +0.4. On the recent window it is +1.3. The bias
  corrector absorbs most of it once warm.
- **No winter outage was in the data**, so the nuclear term's behaviour in
  a cold-weather service break is untested.

## Runtime changes

- Fingrid **268** (wind capacity), **267** (PV capacity) and a 25 h window
  of **188** (nuclear) are fetched. A failed fetch leaves the value
  absent. Capacity then falls back to the artifact's `capacity_reference`,
  and the nuclear term stays off.
- `Pipeline.nuclear_deficit_gw()` keeps a 180-day reference of the fleet's
  daily maxima in `nuclear_reference.json` in the integration's storage
  directory.
- **The retrain service now uses the new trainer.** `seasonal` and `spike`
  are refitted together by `studies/build_weather_free_model.py` and
  validated before install. Previously the spike layer ran the v2.5.13
  trainer, which wrote a five-feature model over the shipped one.
- All new terms are gated on artifact blocks. An older artifact runs
  byte-identically to v2.19.0, fingerprint included.
- `studies/backtest_harness.py` re-implements the v2.17-style model only
  and now refuses v2.20 artifacts. Score them through the real pipeline
  with `studies/score_production_model.py --candidate`.

## Upgrade notes

- **Calibrators reset once.** The bias corrector re-warms in about 2 days
  per hour bin (3-day half-life); the DtACI fan chart takes 1–3 weeks.
- **A Fingrid API key is recommended.** Without it the capacity terms use
  the train-time capacity and the nuclear term is off. The forecast is
  still valid, but it no longer tracks fleet growth or service breaks.
- No configuration, entity or service changes.

## Evidence

- `studies/results/exp_weather_free_l1.md`: the full study, including the
  rejected variants (Fourier annual basis, linear nuclear term, hourly
  nuclear measure, 5-year training).
- `docs/HA_SPP_WEATHER_FREE_L1_ANALYSIS.md`: the starting analysis.
