# Step 3.1: forecasting the SE1 and EE price level

> **Correction (2026-11-27):** the FI mixture figures in this file use coupling probabilities scored with analysis (realised) weather, which is not known at the origin. With issued weather, the coupling model has no skill and the mixture gains vanish. See `step3_hourly_neighbour_models.md`. The neighbour price figures are unaffected.

**Result: below the plan's gate, and no gain inside the Finnish forecast.** The gate is to remove ≥ 50 % of the persistence error at D+1..D+3. The models remove 35 % (EE) and 30 % (SE1) of it overall, and 42 % and 31 % in winter.

## Setup

- **Target:** the local-day mean price of EE and of SE1, for days D+1..D+7 after a 06 UTC origin.
- **Inputs (known at the origin):**
  - the origin day's price for SE1, SE3, EE, FI, LT, DE-LU and PL
  - the zone's 7-day mean and its price on the same weekday last week
  - target-day wind and temperature means for FI, SE north, SE south and EE, plus their change from the origin day
  - calendar terms
- **Weather:** training uses analysis weather; scoring uses the forecast as issued for each hour's lead. Origin-day hours after 06 UTC also use the issued forecast.
- **Models:** ridge on (target − persistence), refit monthly, scored from 2024-07.
  - `lin`: linear in the inputs.
  - `lvl`: adds each weather change × the 7-day price level.

## Results

MAE of the day-mean price (EUR/MWh). The share is how much of the persistence error is removed.

| zone | segment | persistence D+1..3 | best model D+1..3 | removed | D+1 | D+2 | D+3 |
|---|---|--:|--:|--:|--:|--:|--:|
| EE | all | 42.1 | 27.4 (lin) | 34.9 % | 21.8 % | 39.1 % | 40.2 % |
| EE | winter | 49.3 | 28.6 (lin) | 41.9 % | 29.0 % | 46.2 % | 46.7 % |
| SE1 | all | 18.3 | 12.8 (lvl) | 29.8 % | 17.8 % | 32.9 % | 34.9 % |
| SE1 | winter | 25.5 | 17.5 (lvl) | 31.3 % | 15.3 % | 35.4 % | 37.7 % |

**What the numbers show:**

- **The model barely degrades with lead.** Persistence gets much worse after D+1, but the EE model holds 26–29 EUR/MWh through D+3. Much of its skill is reversion towards the recent level plus the weather change.
- **D+1 gains least.** The origin-day price is already a good guess for tomorrow.
- **Last week's same weekday** is no better than persistence.

## What it means

The 50 % gate is an approximation. It came from a linear daily-mean oracle in which a share of the persistence error was removed with actual prices. Whether the gain is enough to help the Finnish forecast should be tested directly. The next step feeds these forecasts into the Finnish harness in place of the held neighbour levels, through the `NB_q000` arm, and scores winter and the top-10 % hours.

## Test inside the Finnish forecast

- **Method:** issued weather, monthly expanding refit, scored 2024-07 … 2026-11 (876 origins, 148,724 hours).
- **Base:** the v2.21 recipe `WN+gate_cap_s9_dtl_b3_nwc`, with the held nuclear deficit.
- **Arms:** both add the SE1/SE3/EE level and level × FI calm to L2.
  - `nl3`: the held level, as in Step 0's `NB_q000`.
  - `nf3`: the SE1 and EE levels from this model. Training uses the day-ahead (k = 1) out-of-sample forecast. Scoring uses the published level for today and the forecast made at the origin for later days.
- **Forecast history:** the neighbour forecasts start in 2023-07. Before 2024-03 they use analysis weather, which affects training only.

Changes are against the recipe. A positive t means better.

| segment | recipe | nl3 (held) | nf3 (forecast) | nf3 + L3 vs recipe + L3 |
|---|--:|--:|--:|--:|
| all hours | 26.77 | +0.1 % | +0.1 % | +0.4 % |
| winter | 30.92 | +0.5 % | +0.7 % | +1.6 % |
| top-10 % hours | 65.69 | +3.0 % (t −2.7) | +1.6 % | +0.5 % |
| November 2026 | 47.69 | +5.0 % (t −2.6) | +4.6 % | +6.7 % (t −2.3) |
| price < 20 | 18.82 | −3.7 % (t 3.5) | −2.6 % (t 2.7) | |
| lead day 1 | 20.67 | −1.2 % | −2.7 % (t 3.1) | |
| lead days 4–5 | | +1.2 to +1.9 % | +1.3 to +1.9 % | |

**Bias at the forecast's own top-10 % hours** (EUR/MWh): recipe +0.7, nl3 +3.5, nf3 +2.3. At the actual top-10 % hours, every arm under-forecasts by about 55–57.

**Result: no gain.**

- **Forecast vs held levels:** the forecast levels are better than the held ones at the top-10 % hours and on lead day 1.
- **Against the recipe:** neither beats the recipe on winter or the top-10 % hours.
- **Why:** as the plan noted for the oracle in November, a linear daily-level term is the wrong form. Finland couples to EE on some hours of a day and decouples on others. The level enters at the same strength everywhere, scaled only by FI calm.
- **What's left:** the coupling mixture (Step 3.2), in which the coupling probability decides how much of the neighbour price passes through. The plan gates it on coupling-state log-loss skill of at least +15 % in winter. Today's skill is +10 %.

Reproduce:

```
python studies/exp_neighbour_price_model.py --eval-start 2023-07-01 --tag _from2023
python studies/exp_weather_free_l1.py --dump --tag _nf \
  --fits WN+gate_cap_s9_dtl_b3_nwc,WN+gate_cap_s9_dtl_b3_nwc_nl3,WN+gate_cap_s9_dtl_b3_nwc_nf3 \
  --ar-fits WN+gate_cap_s9_dtl_b3_nwc,WN+gate_cap_s9_dtl_b3_nwc_nl3,WN+gate_cap_s9_dtl_b3_nwc_nf3 \
  --issued-weather data_store/fi_weather_issued.parquet \
  --neighbour-forecast studies/results/exp_neighbour_price_model_from2023_rows.parquet
```

Results: `exp_weather_free_l1_nf.json`.

## Reproduce (neighbour model alone)

```
python studies/exp_neighbour_price_model.py
```

Results: `exp_neighbour_price_model.json`. The per-row parquet is not committed.

## Step 3.2 bound check: the price mixture

The user's design: SE1 and EE each get their own price forecast, driven by their own markets. The Finnish forecast is then the coupling-weighted combination

    FI(h) = π_SE1(h) · P_SE1(h) + π_EE(h) · P_EE(h) + π_OWN(h) · P_OWN(h)

- `P_OWN` is the v2.21 recipe forecast.
- `π` is the coupling-state model (`exp_coupling_state.py --dump`).

**Window:** the coupling model's test period, 2025-07 … 2026-11 (506 origins). π is trained once, to 2025-07, on analysis weather, so it is somewhat optimistic for long leads. Nothing in the combination is fitted.

MAE, with the change against the recipe:

| P_SE1, P_EE | π | all | winter | top-10 % | Nov 2026 | lead 1 | lead 2–3 | lead 4–7 |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| (recipe alone) | | 26.66 | 33.16 | 60.68 | 47.22 | 20.50 | 22.60 | 30.15 |
| **actual (ORACLE)** | forecast | 13.32 (−50 %) | −50 % | −54 % | −46 % | −43 % | −45 % | −53 % |
| actual (ORACLE) | climatology | −33 % | −24 % | −19 % | 0 % | | | |
| held (latest published day, same hour) | forecast | +13 % | +7 % | +24 % | −9 % | | | |
| **day-level forecast + held hourly shape** | forecast | +0.3 % | **−5.4 %** | −0.4 % | **−9.9 %** | +1.8 % | +12.4 % | −4.3 % |

**What this shows:**

1. **The design has a large ceiling.** With perfect SE1 and EE hourly prices, today's coupling forecast already halves the error, including the top-10 % hours (−54 %). Even a seasonal-only π gives −33 %.
2. **The neighbour price forecast is the bottleneck,** not the coupling probability. Held prices make the combination worse than the recipe.
3. **A crude, unfitted version already beats the recipe in winter.** That version is today's day-level forecast with yesterday's hourly shape. It gives −5.4 % in winter and −9.9 % in November 2026, the first input this session to do so. It is worse at lead days 2–3, where a stale hourly shape probably hurts.

**Next:** build proper hourly SE1 and EE models, each with its own market's drivers and an hourly profile. Re-fit π with issued weather and a monthly refit, then score the combination inside the harness.
