# v2.21.0 — wind in Sweden and Estonia enters the forecast

## Summary

When Finland's own wind is weak, Finland imports, and its price follows the neighbours. The forecast now reads the wind forecast in northern Sweden, southern Sweden and Estonia.

**Accuracy.** A model trained to 2025-11-01 was scored on the next 13 months through the real pipeline, with the weather as it was forecast at the time. Against the same model without neighbour wind:

- MAE 28.23 → **26.76 EUR/MWh (−5.2 %, t 4.5)**
- top-10 % price hours: **−5.1 %**
- every lead day is better, most of all at 2–3 days ahead (−8.5 %)

**Winter improves least:** −2.8 %, not statistically significant. Tight winter days are still the model's weak spot.

This is a **model release**. The model files and the model fingerprint change, so the per-hour bias corrector and the DtACI fan chart cold-start once (see Upgrade notes).

## What changed

1. **Neighbour wind, three areas.** Each area's sites come in one keyless Open-Meteo request:

   | area | zones | sites |
   |---|---|--:|
   | northern Sweden | SE1 + SE2 | 5 |
   | southern Sweden | SE3 + SE4 | 7 |
   | Estonia | EE | 3 |

   - **The feature:** for each area, the same turbine-curve proxy as for Finnish wind, multiplied by how calm Finland is: `1 − σ((FI wind − 7.5) / 1.5)`. The model also had a plain neighbour-wind term for each area, but the fit set it to zero.
   - **The effect:** more wind in Sweden or Estonia on a calm Finnish day lowers the forecast. On a windy Finnish day it has no effect.
   - **Coefficients** (EUR/MWh per unit of the wind proxy at full calm): SE north −42.3, SE south −32.7, EE −19.6. All neighbour-wind coefficients are constrained ≤ 0.
2. **Training and inference use the same sites.** The model file carries the site list (`neighbour_wind` block) and the integration fetches exactly those sites. Training uses analysis weather; the evaluation used the forecast as issued for each lead day.
3. **Retrained shipped model:** 2023-01-01 … 2026-11-26, data snapshot `012c89513bb743dd`.
4. **Retrain service and data store:**
   - `python src/data_store.py update` now also fetches the neighbour weather (`market_neighbour_weather.parquet`, no key).
   - The retrain service trains with neighbour wind whenever that file exists, and the install check validates the new block.
5. **UMM outage fetch:** it now asks for nuclear messages of the last 400 days. The bare endpoint returned only the newest messages of every fuel and area. Only the legacy duration model uses this.

## Evidence

**Real pipeline, out of sample.** Two models trained identically to 2025-11-01, one with and one without neighbour wind, scored on 2025-11-01 … 2026-11-25 (393 forecasts, MAE in EUR/MWh):

| | without | with | change | DM t |
|---|--:|--:|--:|--:|
| all hours | 28.23 | 26.76 | −5.2 % | 4.5 |
| winter (Nov–Feb) | 33.57 | 32.62 | −2.8 % | 1.7 |
| top-10 % price hours | 61.20 | 58.08 | −5.1 % | 3.5 |
| November 2026 | 44.20 | 42.97 | −2.8 % | 1.1 |
| lead days 1 / 2 / 3 | 19.5 / 24.2 / 26.0 | 18.5 / 22.1 / 23.8 | −5.1 / −8.5 / −8.5 % | 3.6–5.2 |
| lead days 4 / 5 / 6 / 7 | 27.6 / 31.0 / 32.8 / 35.2 | 25.7 / 29.6 / 31.7 / 34.5 | −6.9 / −4.4 / −3.3 / −1.8 % | 1.6–4.4 |

- **Peaks.** At the forecast's own highest hours, the under-forecast shrinks from −19.3 to −13.8 EUR/MWh, so the model does not exaggerate peaks.
- **v2.19.0, for reference:** 29.12 on the same window (−8.1 % for the neighbour-wind model, t 2.35). That comparison favours v2.19.0, which was trained on part of those months.
- **Study harness:** a monthly refit from 2024-07 gave −3.5 % overall (t 4.8) and −4.9 % on the top-10 % hours.
- **Details:** [studies/results/step1_neighbour_wind.md](../studies/results/step1_neighbour_wind.md).

**The shipped model** is trained on the same data to 2026-11-26, so it has no out-of-sample window yet.

## What was tested and not shipped

- **Other data sources.** ENTSO-E prices, loads and reservoirs, and outage messages from Swedish nuclear plants, were tested as corrections and added nothing ([studies/results/exp_source_value.json](../studies/results/exp_source_value.json)). ENTSO-E day-ahead prices are identical to the current sources.
- **The UMM outage schedule in the nuclear term.**
  - It fixes the stale deficit when units return: +6 % in those hours, +11 % on a holdout.
  - But the term over-reacts when an outage starts, and the top-10 % price hours get worse. Even a returns-only version made them 1.9 % worse.
  - Details: [studies/results/step1_umm_nuclear.md](../studies/results/step1_umm_nuclear.md).

## Upgrade notes

- **Cold start.** The model fingerprint changes, so the per-hour bias corrector and the fan chart cold-start once. Expect about two weeks before the bias correction is back to full strength.
- **One extra Open-Meteo request per cycle**, for 15 sites. No new key.
- **If the neighbour-wind fetch fails,** the forecast runs with seasonal-normal neighbour wind and logs `Neighbour wind unavailable`. On a calm day with unusual neighbour wind, this can shift the forecast by tens of EUR/MWh: in a live test the largest hourly difference was 25 EUR/MWh.
- **Older model files** (v2.20 and earlier) run exactly as before.

## Tests

- 736 passed.
- New: `tests/test_neighbour_wind.py` and `tests/test_nuclear_schedule.py`.
