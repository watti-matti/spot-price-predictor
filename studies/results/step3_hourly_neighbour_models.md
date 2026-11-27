# Step 3: hourly SE1 / SE3 / EE price models and the FI coupling mixture

> **Correction (2026-11-27).** The FI mixture numbers below are not valid. The coupling probabilities π came from `exp_coupling_state.py`, which scored its test rows with the weather ANALYSIS at the target hour. That is effectively the realised weather, not known at the origin. Re-scored with the weather as issued for each lead (`exp_coupling_state.py --issued`):
>
> - **Coupling model:** log-loss skill against climatology falls from +3.2 % to −3.7 % overall, and to −26.8 % in November 2026.
> - **Mixture with the hourly models:** +2.0 % overall, +2.0 % in winter and +3.7 % on the top-10 % hours, against the recipe. The claimed gain disappears.
> - **The ORACLE line:** with actual neighbour prices and issued-weather π, the bound is −42.7 % rather than −50.7 %.
>
> The neighbour price models themselves are unaffected: they use issued weather throughout. See `step3_price_mixture_fit.md` for the honest fitted combination.

**Result:**

- **The neighbour models work.** Each zone's hourly model beats last week's price by 23–28 %, and by 30–33 % in winter during large Swedish outages.
- **The unfitted FI mixture is the first variant to improve the Finnish forecast clearly:** −6.1 % overall, −7.4 % in winter, −14.8 % in November 2026.
- **It doesn't pass the gates yet:**
  - winter is −7.4 % against a −10 % target, and the top-10 % hours −3.3 % against −15 %
  - lead days 1–2 get worse by 3.5–4 %
  - peaks are more exaggerated

## The neighbour models (`exp_neighbour_hourly_model.py`)

One ridge model per zone, refit monthly and scored from 2024-07 on hours not yet published at the origin. Inputs, all known at the 06 UTC origin:

- **Price anchors:** the origin day's mean, the 7-day mean by lead day, the held same-hour shape with a lead decay, and last week's price if published.
- **Weather:** target-hour wind proxy and temperature for FI, SE north, SE south and EE, plus their change from the origin day. This is the forecast as issued for each lead; training uses analysis weather.
- **Swedish nuclear outage:** GW at the target hour from the UMM schedule as known at the origin, and its change from the origin.
- **Reservoir:** the SE1+SE2 level, at least 7 days old.
- **Calendar:** local hour × day type, and annual terms.
- **Tightness products:** weather changes and outage terms × the 7-day price level.

MAE in EUR/MWh; the share is the improvement against last week's price (`lag168`):

| | SE1 | SE3 | EE |
|---|--:|--:|--:|
| last week's price, all hours | 23.2 | 34.2 | 55.8 |
| **model, all hours** | **17.0 (26.7 %)** | **24.6 (28.0 %)** | **43.0 (22.9 %)** |
| model, winter | 22.7 (25.9 %) | 31.5 (29.6 %) | 47.1 (23.6 %) |
| model, winter with SE out ≥ 2 GW | 20.8 (29.4 %) | 50.8 (33.4 %) | 69.5 (30.5 %) |
| model, outage starts (known at origin) | 17.9 (26.2 %) | 24.0 (16.8 %) | 40.1 (23.1 %) |
| model, lead days 1 / 2 / 3 | 12.2 / 14.6 / 15.7 | 18.1 / 21.1 / 22.8 | 35.6 / 39.8 / 41.4 |

The improvement over holding the latest published day is 14–16 % at lead day 1 and 27–35 % at lead day 3. Against persistence, this is close to the day-level model's share, now at hourly resolution.

## The FI mixture (`score_price_mixture.py`)

    FI(h) = π_SE1 · P_SE1 + π_EE · P_EE + π_OWN · P_OWN

- `P_OWN` is the v2.21 recipe.
- `π` comes from the coupling-state model, trained once to 2025-07 on analysis weather.
- The window is 2025-07 … 2026-11: 506 origins and 78,271 forecast hours (published hours excluded).
- Nothing in the combination is fitted.

MAE, the change against the recipe, and DM t (positive is better):

| segment | recipe | mixture, hourly models | mixture, actual neighbours (ORACLE) | recipe + L3 |
|---|--:|--:|--:|--:|
| all hours | 27.07 | **−6.1 % (t 2.1)** | −50.7 % | −1.8 % |
| winter | 33.51 | **−7.4 % (t 1.7)** | −50.8 % | −2.9 % |
| top-10 % hours | 61.69 | −3.3 % (t 0.7) | −54.3 % | +0.6 % |
| November 2026 | 47.29 | **−14.8 % (t 3.6)** | −46.2 % | −1.8 % |
| winter, SE out ≥ 2 GW | 45.52 | **−13.4 % (t 2.3)** | −45.2 % | −1.4 % |
| summer, SE out ≥ 2 GW | 22.57 | +3.1 % | −54.3 % | +0.3 % |
| lead day 1 / 2 / 3 | 17.4 / 21.8 / 23.4 | +4.0 / +3.5 / +1.1 % | −45 to −48 % | −1.3 to −2.7 % |
| lead day 4 / 5 / 6 / 7 | 25.6 / 29.1 / 31.2 / 34.0 | −4.0 / −8.2 / −11.0 / −13.7 % | −49 to −56 % | |

**Bias** (EUR/MWh):

| | recipe | mixture, hourly models | mixture, ORACLE |
|---|--:|--:|--:|
| overall | 0.0 | +2.5 | +0.6 |
| at the forecast's own top-10 % hours | +2.8 | **+9.8** | +7.0 |
| at the actual top-10 % hours | −47.9 | −38.4 | −15.5 |

## Against the plan's gates

| gate | mixture | |
|---|---|---|
| winter −10 % | −7.4 % | not met |
| top-10 % −15 % | −3.3 % | not met |
| overall no worse | −6.1 % | met |
| DM t > 2 in winter | 1.7 | not met |
| no lead day worse by more than 2 % | lead days 1–2 +3.5 to +4 % | not met |
| no more peak exaggeration | own-peak bias +9.8 vs +2.8 | not met |

## What it means

- **Your hypothesis holds.**
  - Better Swedish and Estonian price forecasts carry into the Finnish forecast. The gain is largest exactly where you expected: Swedish outages in winter (−13 %) and November 2026 (−15 %).
  - SPP's simplified neighbour terms are the weak link: in the mixture, last week's prices make Finland worse, not better.
- **What a fitted combination should fix.** The mixture is a fixed average, so three faults have one cause:
  - the recipe already partly contains the neighbours, and its trained level is double-counted
  - there is no lead-dependent weighting (the recipe is better at lead days 1–3)
  - the coupling probabilities were trained once on analysis weather
- **Next:** fit the combination itself, `FI ≈ Σ_k w_k(lead) · π_k · P_k`, with a monthly refit. Train π with issued weather and a monthly refit too, and add the Swedish outage and the neighbour forecasts as π inputs.

## Reproduce

```
python studies/exp_coupling_state.py --data-store data_store --dump PROBS.parquet
python studies/exp_neighbour_hourly_model.py --coupling PROBS.parquet
python studies/score_price_mixture.py PROBS.parquet
```

Results: `exp_neighbour_hourly_model.json`. The rows parquets are not committed.
