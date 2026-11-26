# Step 1: neighbour wind in L2

## What was added

There are three neighbour areas, each built from Open-Meteo wind and temperature at the sites in `studies/fetch_neighbour_weather.py`:

- **SE north:** SE1 and SE2, 5 sites.
- **SE south:** SE3 and SE4, 7 sites.
- **EE:** Estonia, 3 sites.

**Feature form.** Each area uses the same turbine-curve wind proxy as Finland (sigmoid(wind) × air density), deseasonalised with its own P_hour + P_week. The proxy enters L2 in two ways:

- alone (`Y_nw_<area>`)
- multiplied by Finnish calm (`Y_nw_<area>_calm`, where calm = 1 − sigmoid((FI wind − 7.5)/1.5))

All six coefficients are bounded ≤ 0, because more neighbour wind can only lower the price.

**Weather used.**
- Training uses analysis weather.
- Scoring uses the forecast as issued `ceil(lead_h/24)` days before each hour.

**Fitted coefficients.** In every fit, the plain terms go to 0 and only the calm interactions are active. Neighbour wind moves the Finnish price only when Finland's own wind is low, which is when Finland imports. Fit to 2025-11-01:

| area | coefficient |
|---|--:|
| SE north | −30.9 |
| SE south | −35.7 |
| EE | −19.1 |

## Evidence

### Study harness

`studies/exp_weather_free_l1.py` was run with the arms `WN+gate_cap_s9_dtl_b3_nw` and `_nwc`, using a monthly expanding refit and issued weather. The baseline is `WN+gate_cap_s9_dtl_b3|P+ARp`. The evaluation runs from 2024-10 to 2026-11, 874 origins.

| segment | baseline MAE | `_nwc` MAE | change | DM t |
|---|--:|--:|--:|--:|
| all | 27.09 | 26.15 | +3.5 % | 4.8 |
| winter (Nov–Feb) | 29.95 | 29.47 | +1.6 % | 1.3 |
| top-10 % hours | 67.50 | 64.21 | +4.9 % | 4.9 |
| lead day 1 | 19.44 | 18.65 | +4.1 % | 5.0 |
| lead day 2 | 23.13 | 21.47 | +7.2 % | 6.5 |
| lead day 3 | 24.67 | 23.01 | +6.7 % | 6.0 |
| lead day 7 | 33.88 | 34.01 | −0.4 % | −0.5 |

The linear-only arm `_nw` reaches +2.8 % overall. Results are in `exp_weather_free_l1_nw.json`.

### Real Pipeline, out of sample

Both models were trained with `studies/build_weather_free_model.py` on the same window, 2023-01-01 to 2025-11-01, with and without `--neighbour-wind`. Both were scored through `Pipeline.compute_forecast` (`studies/score_production_model.py --candidate`) with issued weather, on targets from 2025-11-01 (13 months, 2 winters' worth of Nov–Feb hours).

| segment | without | with | change | DM t |
|---|--:|--:|--:|--:|
| all | 28.23 | 26.76 | **+5.2 %** | 4.5 |
| winter | 33.57 | 32.62 | +2.8 % | 1.7 |
| top-10 % hours | 61.20 | 58.08 | **+5.1 %** | 3.5 |
| November 2026 | 44.20 | 42.97 | +2.8 % | 1.1 |
| lead day 1 | 19.51 | 18.52 | +5.1 % | 3.6 |
| lead day 2 | 24.20 | 22.14 | +8.5 % | 4.9 |
| lead day 3 | 25.97 | 23.75 | +8.5 % | 5.2 |
| lead day 4 | 27.60 | 25.68 | +6.9 % | 4.4 |
| lead day 5 | 30.97 | 29.59 | +4.4 % | 3.2 |
| lead day 6 | 32.83 | 31.73 | +3.3 % | 2.6 |
| lead day 7 | 35.16 | 34.52 | +1.8 % | 1.6 |

**Peak exaggeration.** At the model's own top-10 % forecast hours, the bias moves from −19.3 to −13.8 EUR/MWh. The model under-forecasts its own peaks less and does not exaggerate them. Results are in `score_neighbour_wind.json`.

## Against the plan gates

| gate | result |
|---|---|
| overall no worse | **pass** (+5.2 %) |
| no lead day worse by more than 2 % | **pass** (all improve) |
| peaks not exaggerated | **pass** |
| winter MAE −10 % | **fail** (−2.8 %) |
| top-10 % −15 % | **fail** (−5.1 %) |
| DM t > 2 in winter | **fail** (t 1.7) |

The largest gain on overall MAE so far comes from neighbour wind. It does not fix tight winter days, which still need the Step 2–3 drivers: outages, residual load and coupling.

## Runtime

- The artifact carries a `neighbour_wind` block with the sites and weights, so the live fetch uses exactly the trained sites.
- The coordinator fetches all 15 sites in one Open-Meteo request (no key).
- If the fetch fails, or an area or hour is missing, that area contributes zero, which means seasonal-normal wind.
- Artifacts without the block behave exactly as before.
- Tests: `tests/test_neighbour_wind.py`.
