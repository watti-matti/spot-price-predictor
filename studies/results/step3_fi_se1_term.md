# Step 3 (revised coupling): bias-corrected neighbours and a full-time FI–SE1 term

**The user's market model (2026-11-28).**
- All zone prices clear at the same time in one auction, so Finland is not a consequence of SE1 or EE.
- Power flows mostly FI → EE, so Estonia takes Finland's price rather than setting it.
- The FI–SE1 link is two-way and is applied in every hour, not gated by a predicted coupling state.
- The neighbour outputs get the same bias correction that production applies to Finland.

**Result: not adopted yet.**
- **Average hours:** the FI–SE1 term is the first neighbour input that improves Finland consistently in both windows. On the holdout it gives −3.4 to −4.7 % against the recipe and −1.9 to −3.8 % against the recipe with L3 (production), with DM t 3.5–4.8. The gain is largest at long leads: −5 to −7 % at lead day 7.
- **Peak hours:** every form makes the top-10 % hours worse, by 6–17 %, so the peak guard rejects all of them.

## Setup (`exp_fi_se1_term.py`)

- **Neighbour forecasts:** the `+near+shape` hourly models, out of sample, monthly refit.
- **Bias correction:** SPP's production `PerHourBiasCorrector` (24 UTC-hour bins, half-life 3 days, adaptive start, 5× winsorisation).
  - It is updated at issue time: at each origin, each hour already realised is fed once, with the shortest-lead forecast that was issued while that hour was still unpublished (lead 16–39 h).
  - The FI recipe rows already carry the production corrector.
- **FI forecast:** FI = R + g·(S1 − R).
  - R is the FI recipe, with or without L3. S1 is the SE1 forecast, raw or bias-corrected.
  - g is smooth and linear in its coefficients:
    - `lin`: b0 + b1·lead
    - `gap`: adds b2·|S1 − R|/100, so large disagreements are trusted less or more
    - `lvl`: adds b3·R/100, so g varies with Finland's own expected level
  - It is fitted by least squares on act − R, with a monthly expanding refit from 2024-07.
- **Scoring:** only hours not yet published at the origin. The selection window is 2025-01 … 2025-06 and the holdout is 2025-07 … 2026-11. The choice rule is the best all-hours MAE with the top-10 % hours no more than 2 % worse.

## Neighbour bias correction

MAE raw → corrected; bias in brackets:

| zone | window | all hours | winter | top-10 % hours |
|---|---|--:|--:|--:|
| SE1 | selection | 18.12 → **15.82** (+8.2 → +1.9) | 20.97 → 18.96 | 74.9 → 79.0 |
| SE1 | holdout | 18.16 → 18.69 (−2.2 → −0.2) | 22.89 → 23.82 | 44.3 → **40.9** |
| SE3 | selection | 22.71 → 22.01 (+5.7 → −1.7) | 26.64 → 26.36 | 56.1 → 61.8 |
| SE3 | holdout | 24.70 → 24.87 (−6.6 → −1.9) | 25.20 → 26.01 | 51.9 → **46.0** |
| EE | selection | 41.61 → **38.82** (+3.4 → +2.2) | 43.29 → **38.78** | 99.0 → **88.0** |
| EE | holdout | 40.33 → 39.82 (+3.6 → +1.9) | 44.48 → 44.78 | 93.6 → **86.3** |

- **What it does:** the correction removes the level bias in both windows.
- **Where it helps:** it improves all-hours error when the bias is large (selection window), and on the holdout it improves the top-10 % hours (−7 to −11 %).
- **For Finland it changes little:** the corrected SE1 gives about the same FI result as the raw one, within ±1 %.

## FI results, holdout (change against the base, DM t)

| arm | all hours | winter | top-10 % hours | lead day 1 | lead day 7 |
|---|--:|--:|--:|--:|--:|
| recipe, MAE | 26.46 | 31.85 | 57.04 | 17.32 | 33.68 |
| + SE1 term, `lin` | −3.7 % (t 4.3) | −3.7 % | +8.2 % | +1.4 % | −6.5 % |
| + SE1 term, `gap` | −4.7 % (t 4.8) | −3.5 % | +11.7 % | −2.0 % | −6.6 % |
| + corrected SE1, `gap` | −4.1 % (t 4.8) | −3.6 % | +9.7 % | −1.6 % | −5.9 % |
| recipe + L3 (production), MAE | 25.82 | 30.40 | 56.70 | 17.11 | 32.86 |
| + SE1 term, `gap` | **−3.8 % (t 4.5)** | −2.5 % | +8.7 % | −0.5 % | −5.4 % |
| + corrected SE1, `gap` | −3.4 % (t 4.5) | −2.5 % | +7.7 % | −0.8 % | −4.8 % |
| + corrected SE1, `lin` | −1.9 % | −1.8 % | **+5.6 %** | +3.5 % | −4.3 % |

- **The `lvl` form is unstable.** It is the best in the selection window (−6.4 % against the recipe, top-10 % +7 %), but on the holdout it gets worse in winter (+4 to +5 %) and on the top-10 % hours (+16 %). Not usable.
- **Signs agree across windows:** the selection window shows the same pattern as the holdout. Against the recipe, the all-hours change is −3 to −6 % and the top-10 % hours are +7 to +13 %.

## Reading

1. **The FI–SE1 relation carries real information,** mostly at long leads, where the Finnish recipe has the least of its own. That holds in both windows, with DM t near 4–5.
2. **It hurts exactly the expensive hours.**
   - In those hours Finland's own balance is tight and the import capacity from SE1 is full, so the Finnish price separates upwards from SE1.
   - A smooth weight on the forecast gap or level cannot recognise that state from the price forecasts alone. The `lvl` attempt shows this: it overfits.
3. **What is missing is the transfer limit.**
   - A two-way link pulls the prices together only while the lines have spare capacity.
   - The term needs a measure, known at the origin, of how close the SE1→FI (and FI→EE) transfer is to its limit. Candidates are the published capacities, Finland's expected import need (residual load against Finnish nuclear and wind), and the Olkiluoto / Swedish nuclear availability from UMM.
   - The weight g should fall smoothly as that margin shrinks.

## Reproduce

```
python studies/exp_fi_se1_term.py
```

Results: `exp_fi_se1_term.json`. The rows parquet is not committed.
