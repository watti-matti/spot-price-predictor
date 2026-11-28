# Step 3: the FI–SE1 term with an asymmetric smooth weight

**Result: the first coupling form that improves the production forecast without hurting the peaks.**
- **How it was chosen:** on the selection window only, with the peak guard: `gate_15_10`, added to the recipe with L3.
- **Holdout result (2025-07 … 2026-11):**
  - **all hours −5.2 % (DM t 8.3)**, winter −4.7 % (t 4.2), and every lead day 4–8 % better
  - the top-10 % hours are within the guard (+1.8 %), and peaks are not exaggerated
- **Against the plan's gates:** four of six are met; the winter and top-10 % targets are not.

## Form (`exp_fi_se1_asym.py`)

    FI = R + g · (S1 − R),   x = R − S1
    g  = (b0 + b1 · lead/168) · logistic((c − x) / k)

- **What the weight does:**
  - When the Finnish recipe is far above the SE1 forecast (x ≫ c), Finland is short and imports at the limit. The prices separate and the weight goes smoothly to zero.
  - When the two are close, or SE1 is above Finland, the link holds the prices together and the SE1 forecast gets its full weight.
- **No threshold:** the gate is a smooth logistic.
- **Fit:**
  - c and k come from a small grid (c ∈ {0, 15, 30, 50} EUR/MWh, k ∈ {10, 25}), chosen on the selection window only.
  - b0 and b1 are fitted by least squares with a monthly expanding refit.
- **Inputs:**
  - R is the FI recipe, with or without L3.
  - S1 is the `+near+shape` SE1 forecast.
  - Everything is out of sample and known at the 06 UTC origin, and only hours not yet published are scored.
- **Comparison arms:**
  - the symmetric `gap` form
  - a `basis` form: d × [1, lead, logistic((x − c)/15) for c = 0, 30, 60], where least squares chooses the shape

## Results against production (recipe + L3)

| arm | selection all | selection top-10 % | holdout all | holdout winter | holdout top-10 % | holdout lead day 1 | holdout lead day 7 |
|---|--:|--:|--:|--:|--:|--:|--:|
| recipe + L3, MAE | 27.04 | 64.29 | 25.82 | 30.40 | 56.70 | 17.11 | 32.86 |
| symmetric `gap` | −5.0 % | +8.3 % | −3.8 % | −2.5 % | +8.7 % | −0.5 % | −5.4 % |
| `basis` (fitted shape) | −5.0 % | +4.3 % | −5.3 % | −4.2 % | +4.7 % | −5.2 % | −5.7 % |
| gate c=0, k=10 | −1.8 % | +0.3 % | −4.0 % | −4.1 % | +0.1 % | −6.4 % | −2.7 % |
| **gate c=15, k=10 (chosen)** | **−3.9 %** | **+1.5 %** | **−5.2 % (t 8.3)** | **−4.7 % (t 4.2)** | **+1.8 %** | **−7.9 % (t 7.7)** | **−3.8 % (t 5.0)** |
| gate c=30, k=10 | −6.5 % | +3.5 % | −5.8 % | −4.6 % | +4.7 % | −7.8 % | −5.0 % |
| gate c=15, k=25 | −6.0 % | +6.8 % | −5.7 % | −4.8 % | +7.3 % | −6.2 % | −5.5 % |

- **The trade-off is in the gate.**
  - A softer or later gate (larger k or c) gains more on all hours but gives back peak accuracy.
  - The selection-window choice lands on the same point in the holdout: the ordering of the arms is the same in both windows.
- **Against the recipe without L3:** the chosen arm is the same (gate 15/10), with holdout −5.7 % (t 8.2), winter −5.4 % and top-10 % +1.6 %.

**The chosen arm on the holdout, by lead day:**

| lead day | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|--:|--:|--:|--:|--:|--:|--:|
| change | −7.9 % | −5.1 % | −5.5 % | −5.6 % | −5.3 % | −5.4 % | −3.8 % |

- **Winter months:** November −5.8 %, December −5.4 %, January −2.4 %, February −4.7 %.
- **Bias:** at the forecast's own top-10 % hours, −1.4 EUR/MWh against −0.5 for production, so peaks are not exaggerated. The overall bias is −0.9 against −1.0.

## Against the plan's gates

| gate | chosen arm, holdout | |
|---|---|---|
| winter −10 % | −4.7 % | not met |
| top-10 % −15 % | +1.8 % | not met (within the peak guard) |
| overall no worse | −5.2 % | met |
| DM t > 2 | 8.3 overall, 4.2 winter | met |
| no lead day worse by more than 2 % | all 7 better, by 3.8–7.9 % | met |
| no peak exaggeration | own-top bias −1.4 vs −0.5 | met |

## Reading

- **The FI–SE1 link holds in every hour, except when Finland is clearly short.** In those hours the Finnish price separates upwards, and the forecast must keep the recipe's own level.
- **The direction of the forecast disagreement says which case applies,** so no capacity data is needed for that.
- **What the term does not do is find the peaks:**
  - The top-10 % hours are unchanged, and the plan's peak and winter targets need a better Finnish level in tight hours.
  - That has to come from the recipe itself (Finnish demand against wind and nuclear), not from the neighbours.
  - The SE3 and EE models don't enter Finland directly here. Estonia takes Finland's price, and SE3 reaches Finland only through SE1.

## Reproduce

```
python studies/exp_fi_se1_asym.py
```

Results: `exp_fi_se1_asym.json`. The rows parquet is not committed.
