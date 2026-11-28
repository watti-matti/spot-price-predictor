# Step 3: the FI coupling with the improved neighbour models

**Question (the user's):** if the SE1 / SE3 / EE forecasts improve but FI doesn't, the problem is in the coupling. Is it?

**Answer: yes. The loss is in the coupling, and specifically in the EE leg.**

- **Neighbour forecasts carry the gain:** with the `+near+shape` neighbour models, the unfitted π-weighted mixture improves from +3.9 % to −0.4 % overall, and from +6.1 % to −2.1 % in winter.
- **The fitted combination throws it away.** It gets worse, from −1.3 % to +0.6 %, and the top-10 % hours get 31 % worse.
- **The EE leg fails even with perfect coupling.** With the coupling state known (ORACLE), the SE1 leg beats the recipe by 24 %. The EE leg loses to the recipe in the EE-coupled hours, and those are the expensive hours.

## Setup

- **Script:** `exp_price_mixture_fit.py`, run unchanged except for the new `--neighbour-rows` / `--neighbour-col` options.
- **Rows and protocol:** identical in both runs (94,025 hours, 688 origins, 2025-01 … 2026-11; only unpublished hours scored).
- **The only difference:** the neighbour forecasts, `m:base` (equal to v1) vs `m:+near+shape` from `exp_neighbour_hourly_ablation.py`.

## FI results (change against the recipe)

| segment | recipe MAE | mixture, fixed π·P: base → +near+shape | mixture, fitted: base → +near+shape |
|---|--:|--:|--:|
| all hours | 26.64 | +3.9 % → **−0.4 %** | −1.3 % → +0.6 % |
| winter | 30.60 | +6.1 % → **−2.1 %** | −0.4 % → +4.0 % |
| top-10 % hours | 58.66 | +13.3 % → +10.3 % | +23.3 % → +31.5 % |
| winter, SE out ≥ 2 GW | 42.24 | +9.6 % → +4.5 % | +7.2 % → +1.7 % |
| lead day 7 | 34.40 | +0.3 % → −3.7 % | −6.0 % → −3.7 % |

The production recipe with L3 is −1.8 % overall and −3.1 % in winter. None of the mixtures beats it.

## Where the coupling loses (`diag_coupling_loss.py`)

**ORACLE, measurement only:** each hour is split by its *realised* coupling state. The table shows FI MAE in those hours for each candidate forecast, with the `+near+shape` neighbours.

| FI coupled to | share of hours | P_SE1 | P_EE | recipe | fitted mixture |
|---|--:|--:|--:|--:|--:|
| SE1 | 41 % | **16.1** | 53.1 | 20.9 | 19.2 |
| EE | 27 % | 49.7 | 37.1 | **32.8** | 37.5 |
| neither (OWN) | 32 % | 32.1 | 57.1 | **28.9** | 27.6 |

- **The SE1 leg works.** When Finland follows SE1, the SE1 model is 23 % better than the recipe.
- **The EE leg doesn't, even though the EE model improved most** (42.3 → 37.1 in these hours). The recipe still forecasts the EE-coupled Finnish price better than the EE model forecasts Estonia.
- **Why this hits the peaks:**
  - EE-coupled hours are the expensive ones.
  - The EE model is trained on all Estonian hours, including those where Estonia is decoupled and spiking alone.
  - So it isn't a forecast of the common price when the markets are joined.
- **Perfect coupling would still not be enough.**
  - Picking the right raw forecast for each hour (state ORACLE) gives only −3 % overall, −6 % in winter and −3 % on the top-10 % hours.
  - Fitting a least-squares expert per state on the oracle state gives −9 % overall but −3.5 % in winter, and the top-10 % hours get **worse** (61.9 vs 59.6), because least squares shrinks the peaks.
- **Why the fitted combination makes peaks worse:**
  - π is uncertain, so the fitted forecast averages a low SE1 price with a high EE / recipe price.
  - On top of that, the least-squares combination pulls it towards the mean.
  - Bias at the actual top-10 % hours goes from −46 (recipe) to −75 EUR/MWh.

## Consequences for the coupling fix

1. **Use the neighbour model only where it beats Finland's own forecast:**
   - `FI = recipe + π_SE1 · (P_SE1 − recipe)`
   - The recipe stays the default and SE1 replaces it only to the extent the SE1 coupling is expected.
   - This keeps the recipe's peak level in EE and OWN hours.
2. **Don't fit the combination by least squares on all hours,** because it shrinks the peaks. Either use the fixed form above, or fit with the peak guard (top-10 % hours no worse) as the selection criterion.
3. **The EE leg needs a different target:** the price when FI and EE are coupled, not Estonia's price in general. For example, train it on the coupled hours only, or weight by π_EE. Until it beats the recipe in EE-coupled hours, it shouldn't replace the recipe there.

## Reproduce

```
R=studies/results/exp_neighbour_hourly_ablation_rows.parquet
python studies/exp_price_mixture_fit.py --neighbour-rows $R --neighbour-col m:base --tag _abl_base
python studies/exp_price_mixture_fit.py --neighbour-rows $R --neighbour-col "m:+near+shape" --tag _abl_nearshape
python studies/diag_coupling_loss.py studies/results/exp_price_mixture_fit_abl_base_rows.parquet studies/results/exp_price_mixture_fit_abl_nearshape_rows.parquet base near+shape
```

Results: `exp_price_mixture_fit_abl_*.json`, `diag_coupling_loss.json`. The rows parquets are not committed.
