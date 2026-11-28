# Step 3: the fitted FI coupling mixture, with honest inputs

**Result: does not pass. Not adopted.**

- **Overall and winter:** the fitted combination of the hourly SE1 / EE price models and the Finnish recipe gives −1.3 % overall (t 0.8) and −0.4 % in winter.
- **Peaks and lead day 1:** the top-10 % hours get 23 % worse, and lead day 1 7.5 % worse.
- **Against production:** the production recipe with L3 beats it overall (−1.8 %).

## Setup (`exp_price_mixture_fit.py`)

- **Inputs:** all out of sample and known at the 06 UTC origin.
  - hourly SE1 / EE / SE3 forecasts (`exp_neighbour_hourly_model.py`)
  - the v2.21 recipe P_OWN (harness rows)
  - FI calm from the wind as issued for the lead
  - Swedish nuclear out from UMM as known
  - the latest published day's coupling state and shares
  - calendar and lead
- **Coupling probabilities π:** multinomial logistic, with degree-2 terms of the price forecasts, their spreads, FI calm and the outage.
- **Combination:** `FI = c0 + c1·l + Σ_k (a_k + b_k·l)·π_k·P_k`, with l = lead/168, fitted by least squares. Within each training window, the fit uses out-of-fold π.
- **Refit:** both are refit monthly on rows realised before the month, starting from 2024-07.
- **Scoring:** 2025-01 … 2026-11, 688 origins, 94,025 forecast hours. Hours already published at the origin are excluded.

## Results

Change against the recipe; positive DM t means better:

| segment | recipe | recipe + L3 (production) | mixture, fixed π·P | **mixture, fitted** | fitted, no SE3 in π |
|---|--:|--:|--:|--:|--:|
| all hours | 26.64 | −1.8 % (t 2.0) | +3.9 % | **−1.3 % (t 0.8)** | −1.6 % |
| winter | 30.60 | −3.1 % | +6.1 % | **−0.4 %** | −0.3 % |
| top-10 % hours | 58.66 | −0.3 % | +13.3 % | **+23.3 % (t −5.1)** | +20.0 % |
| November 2026 | 44.38 | −3.2 % | +9.8 % | +6.2 % | −0.1 % |
| winter, SE out ≥ 2 GW | 42.24 | −2.3 % | +9.6 % | +7.1 % | +0.8 % |
| price < 20 | 18.81 | −3.7 % | +6.6 % | −10.1 % (t 3.9) | −10.2 % |
| lead day 1 | 17.33 | +0.7 % | +7.0 % | +7.5 % | +6.6 % |
| lead day 7 | 34.40 | −2.0 % | +0.3 % | −6.0 % (t 2.7) | −6.2 % |

**Bias at the actual top-10 % hours** (EUR/MWh): recipe −45.9, fitted mixture −67.2. The fitted combination shrinks towards the mean. It wins on cheap hours and loses the peaks.

## Why the design doesn't pay off with honest inputs

1. **The coupling state can't be forecast from forecast-time inputs.**
   - The old coupling model's skill came from analysis (realised) weather at the target hour.
   - With issued weather its skill is negative (−3.7 % vs climatology).
   - The refit model here uses the price forecasts and spreads, and still doesn't separate EE hours from SE1 hours.
2. **The neighbour models' gains overlap with what the FI model already knows.**
   - They beat last week's price by 23–28 %, mostly through the same wind and temperature forecasts that the FI recipe already uses (FI wind, and neighbour wind × FI calm since v2.21).
   - What would help Finland is the part of the neighbour price that its own drivers can't explain. With actual neighbour prices the mixture is −43 % (ORACLE), but the forecasts capture little of that part.
3. **Swedish outages:** the outage input improves the SE3 and EE forecasts (30–33 % better than last week's price in winter outages), but it doesn't reach Finland through this combination.

## Reproduce

```
python studies/exp_neighbour_hourly_model.py
python studies/exp_price_mixture_fit.py
python studies/exp_coupling_state.py --data-store data_store --issued --dump PROBS.parquet
python studies/score_price_mixture.py PROBS.parquet
```

Results: `exp_price_mixture_fit.json`.
