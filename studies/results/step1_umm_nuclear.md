# Step 1: the UMM outage schedule in the nuclear term

**Decision:** not wired into the live forecast. The production nuclear term keeps the measured sustained deficit, held flat over the horizon.

## The input

Today the spot model holds the measured Finnish deficit flat for all seven days. The deficit is the 180-day reference minus the trailing-24 h maximum of Fingrid dataset 188.

The schedule replaces it with:

    d(h) = max(0, d_now + u(h) − u(now))

Here `u` is the unavailable FI nuclear MW in the Nord Pool UMM messages, taken as known at the origin. For each message, the latest version published by then is used and cancelled messages are dropped. Each unit counts once, at its largest overlapping value, and the total is capped at 4.4 GW. Implementation: `custom_components/spot_price_predictor/nuclear_schedule.py`, which matches the study's `src/umm_history.py` (tests in `tests/test_nuclear_schedule.py`).

The schedule is used as a change because the UMM level differs from the measured deficit by about 0.1 GW.

**Skill at forecasting the realised sustained deficit** (2024-10 to 2026-11, 131k hours), MAE in GW:

| input | MAE (GW) | lead day 1 | lead day 7 |
|---|--:|--:|--:|
| held (P) | 0.165 | 0.076 | 0.227 |
| UMM level alone | 0.173 | 0.163 | 0.185 |
| **held + UMM change (Q)** | **0.132** | 0.080 | 0.160 |

## Price forecast: averaged over all hours

The study model is `WN+gate_cap_s9_dtl_b3_nwc`, with issued weather and a monthly expanding refit. Each input below is compared with the held deficit P, using the same fitted models:

| input | all hours | winter | top-10 % hours |
|---|--:|--:|--:|
| Q, held + change | +0.1 % | +0.2 % | −1.6 % (t −2.7) |
| O, perfect realised deficit (upper bound) | +0.3 % | −0.1 % | −0.5 % |
| Z, no nuclear term | −0.9 % | −0.1 % | −9.5 % |

## By section

The sections are chosen only from the schedule as known at the origin. Changes are vs P.

**July 2024 to November 2026:**

| section | hours | origins | Q | R, returns only | O |
|---|--:|--:|--:|--:|--:|
| outage ends after origin | 13,262 | 143 | +5.8 % (t 4.5) | +5.8 % (t 4.6) | +4.4 % |
| outage starts after origin | 5,991 | 87 | −6.6 % (t −2.4) | −0.9 % | −4.7 % |

**Holdout, January to June 2024.** R was chosen from the window above, so this is the period it wasn't chosen from:

| section | hours | origins | Q | R | O |
|---|--:|--:|--:|--:|--:|
| all hours | 30,373 | 182 | +1.3 % | +1.1 % (t 1.7) | +0.7 % |
| outage ends | 3,531 | 38 | +11.1 % | +11.0 % (t 2.5) | +4.3 % |
| outage starts | 1,143 | 18 | +1.4 % | +0.1 % | −1.1 % |

**What the bias shows** (mean forecast − actual, EUR/MWh, July 2024 onwards):

- **Outage ends:** P over-forecasts by +7.4, because it keeps the deficit after the unit returns. Q brings this to +0.3.
- **Outage starts:** P is about −0.6. Q over-forecasts by +6.0, and even the perfect deficit O by +4.9. So the price rises less at an outage start than the fitted coefficient implies (up to about +28 EUR/MWh per GW with the gate open).

## Returns-only against the plan gates

R uses production L3 (ARp). Window: January 2024 to November 2026.

| | P | R | change |
|---|--:|--:|--:|
| all hours | 26.83 | 26.67 | +0.6 % (t 3.3) |
| winter | 30.48 | 30.42 | +0.2 % |
| top-10 % hours | 68.61 | 69.94 | **−1.9 %** (t −4.2) |
| lead day 1 | | | −0.2 % |
| lead days 4–7 | | | +0.7 to +1.2 % |
| bias at the forecast's own top-10 % hours | +3.2 | +1.7 | |

The deficit P keeps holding after units return was partly covering high-price hours the model under-forecasts for other reasons. Removing it exposes those hours, and the top-10 % hours get worse.

## Conclusion

The schedule carries real information. It fixes the stale deficit after units return (+6 to +11 % in those sections). The nuclear term as built cannot use it:

- its coefficient over-reacts at outage starts;
- the held deficit was masking peak under-forecasts.

Both belong to the Step 2 redesign, where available nuclear capacity enters residual load and import margin. `nuclear_schedule.py` and the corrected UMM fetch are kept for that step.

## Reproduce

```
python studies/exp_weather_free_l1.py --dump --tag _ret --eval-start 2024-01-01 \
  --fits WN+gate_cap_s9_dtl_b3_nwc --ar-fits RAW,WN+gate_cap_s9_dtl_b3_nwc \
  --issued-weather data_store/fi_weather_issued.parquet \
  --umm data_store/market_umm_nuclear.parquet
```

Results: `exp_weather_free_l1_umm_ret.json`.
