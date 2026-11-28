# Step 3: improving the SE1 / SE3 / EE hourly price models

**Script:** `exp_neighbour_hourly_ablation.py`.

**Protocol:**
- Same as the v1 hourly models: 06 UTC origins, 170 h horizon, monthly expanding refit, issued weather in scoring. Only hours not yet published at the origin are scored.
- **Selection window:** 2024-07 … 2025-06. The variant per zone is chosen here.
- **Holdout:** 2025-07 … 2026-11, which the choice is not made on.

## Additions tested (cumulative)

| variant | adds |
|---|---|
| base | the v1 model |
| +near | the latest published day mean (− the zone's own) and 7-day change of the **connected** zones, fixed in advance: SE1 ← FI, SE2, SE3, NO4; SE3 ← SE1, SE2, SE4, FI, DK1, NO4; EE ← FI, LV, LT, SE3, SE4, PL. Their pull fades with lead. |
| +shape | local hour × 7-day price level (the daily profile scales with the level), FI solar as issued × 6-hour block |
| +wt | recency weights, half-life 1 year |
| +asinh | target asinh(y/s) − asinh(a/s), with s = the zone's training median price (≥ 20) |

## Results

Change in MAE against base. Most DM t are 1.5 to 4.

**Selection window** (all hours / top-10 % hours):

| variant | SE1 | SE3 | EE |
|---|--:|--:|--:|
| +near | +2.2 / +1.7 % | −4.3 / −1.7 % | −2.4 / +5.3 % |
| +near+shape | +0.6 / −0.1 % | −7.3 / −1.2 % | −0.7 / +8.3 % |
| +near+shape+wt | −5.0 / +2.1 % | −9.5 / +1.5 % | −0.4 / +7.6 % |
| +near+shape+wt+asinh | **−24.7 / +12.4 %** | −18.5 / +11.5 % | −3.3 / +11.7 % |

**Holdout** (all / winter / top-10 % / winter with SE out ≥ 2 GW):

| variant | SE1 | SE3 | EE |
|---|--:|--:|--:|
| base, MAE | 18.65 / 25.08 / 44.65 / 20.89 | 25.79 / 29.37 / 53.82 / 51.30 | 43.37 / 51.67 / 91.70 / 70.34 |
| +near | +0.9 / +1.5 / −1.9 / +11.2 % | 0.0 / +0.2 / −1.5 / −1.0 % | +2.0 / −6.9 / −6.8 / −7.9 % |
| **+near+shape** | **−2.6 / −8.8 / −0.7 / −1.5 %** | **−4.2 / −14.2 / −3.5 / −8.2 %** | **−7.0 / −13.9 / +2.1 / −10.3 %** |
| +near+shape+wt | −0.6 / −8.2 / +1.7 / −2.9 % | −4.1 / −10.2 / −1.6 / +1.4 % | −9.1 / −12.8 / +1.8 / −4.7 % |
| +near+shape+wt+asinh | −3.2 / +1.1 / +23.5 / −15.1 % | +5.7 / +12.4 / +24.1 / +55.7 % | −10.9 / −4.8 / +16.7 / +24.2 % |

For reference, last week's price (what SPP uses) is 28.74 / 37.34 / 55.21 on all holdout hours for SE1 / SE3 / EE. That is 54 % / 45 % / 27 % worse than base.

## Reading

1. **Picking on all-hours MAE fails.** The rule chose `+near+shape+wt+asinh` for every zone. The transform pulls forecasts towards the median, which wins on all hours but makes the top-10 % hours 12–24 % worse and SE3 / EE winter outages 24–56 % worse. Those are the hours that matter for Finland.
2. **A rule that guards the peaks,** applied to the selection window only: the best all-hours MAE with the top-10 % hours no worse than base by more than 2 %. It would pick:
   - SE1: base
   - SE3: +near+shape+wt (holdout −4.1 % all, −10.2 % winter)
   - EE: base, since every addition made EE's top-10 % hours 5–12 % worse in the selection window
3. **`+near+shape` is the most consistent addition on the holdout.** It gives −3 to −7 % on all hours and −9 to −14 % in winter. In winter Swedish outages it gives −8 % (SE3) and −10 % (EE), and the top-10 % hours stay within ±4 %. That conclusion is read from the holdout, so it is not a clean out-of-sample choice. In the selection window it was neutral for SE1 and EE, and EE's top-10 % hours were 8 % worse.
4. **What none of the variants fixes is the peaks.**
   - All the models still over-forecast at their own top-10 % hours (SE1 +14 to +20 EUR/MWh in the selection window).
   - They miss the real spikes, and the top-10 % hours barely move against base.
   - The most useful next work on the neighbour models is the peak structure, not more average-hour accuracy. Candidates are a convex supply-curve term on the outage and residual-load drivers, and continental gas/CO₂ levels (plan Step 5).

## Reproduce

```
python studies/exp_neighbour_hourly_ablation.py
```

Results: `exp_neighbour_hourly_ablation.json`. The rows parquet is not committed.
