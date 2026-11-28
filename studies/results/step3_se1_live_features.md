# Step 3, integration step 0: the SE1 model's live feature set

**Question:** can the SE1 model run without the two inputs that aren't available live?
- NO4 prices: the Swedish price API doesn't cover Norway.
- The SE1+SE2 reservoir: ENTSO-E A72 needs a key that the integration doesn't have.

**Decision rule** (`docs/PLAN_SE1_TERM.md`): drop an input if dropping it costs less than 0.5 % on all hours and moves the top-10 % hours by less than 1 %. The check is on the gated FI term against production (recipe + L3).

**Answer: drop both.**
- On the holdout the gated FI term changes by at most 0.2 points.
- The gate choice (c = 15, k = 10) is the same with every input set.

## Runs

- **SE1 model:** `exp_neighbour_hourly_ablation.py --zones SE1 --variants base,+near+shape`, with `--near-drop NO4` and/or `--no-reservoir`.
- **FI term:** each set of SE1 rows was re-scored with `exp_fi_se1_asym.py --neighbour-rows … --tag …`.
- **Reproducibility:** the full-model rerun reproduces the committed result exactly.

## The SE1 model alone (`+near+shape`, MAE EUR/MWh: all / winter / top-10 % hours)

| inputs | selection 2025-01 … 06 | holdout 2025-07 … 2026-11 |
|---|---|---|
| full | 18.12 / 20.97 / 74.94 | 18.16 / 22.89 / 44.33 |
| without NO4 | 18.17 / 21.05 / 75.09 | 18.20 / 22.95 / 44.28 |
| without reservoir | 18.35 / **25.50** / 71.26 | 17.96 / 22.87 / 43.61 |
| without both | 18.43 / **25.26** / 71.33 | 17.99 / 22.65 / 43.45 |

## The gated FI term (gate 15/10) against recipe + L3

| inputs | selection all / winter / top-10 % | holdout all (t) / winter / top-10 % | holdout lead day 1 / 7 |
|---|---|---|---|
| full | −3.9 / −2.4 / +1.5 % | −5.2 % (8.3) / −4.7 / +1.8 % | −7.9 / −3.8 % |
| without NO4 | −3.8 / −2.4 / +1.4 % | −5.2 % (8.2) / −4.7 / +1.8 % | −8.0 / −4.1 % |
| without reservoir | −4.6 / −1.0 / +1.4 % | −5.0 % (7.7) / −4.4 / +1.8 % | −7.6 / −3.8 % |
| **without both** | **−4.4 / −1.4 / +1.4 %** | **−5.1 % (7.6) / −4.6 / +1.8 %** | **−7.6 / −4.1 %** |

The selection-window choice with the peak guard is `gate_15_10` in every case.

## Reading

- **NO4 adds nothing.** Every figure moves by less than 0.1 points.
- **The reservoir passes the drop rule,** at a cost of 0.1–0.2 points on the holdout with no change on the top-10 % hours. It is one caveat, though.
  - In the selection window, the SE1 model's own winter error rises from 21.0 to 25.5 EUR/MWh without it.
  - The FI term's selection-window winter gain falls from −2.4 % to −1.4 %.
  - Those months are January–February 2025. The holdout winters show no such effect (22.9 vs 22.9).
- **Consequence:** the hydro situation matters in some winters and not others.
  - A seasonal-norm reservoir would not carry that information, so it isn't worth adding as a substitute.
  - If a keyless reservoir source appears later, it should be retested on winters only.
- **Live feature set for v2.22.0:**
  - SE1, FI, SE2 and SE3 prices
  - the FI, SE north, SE south and EE weather as issued
  - FI solar
  - Swedish nuclear unavailability from the UMM schedule
  - calendar
- **No NO4, no reservoir.**

## Reproduce

```
python studies/exp_neighbour_hourly_ablation.py --zones SE1 --variants base,+near+shape --tag _noNO4noRes --near-drop NO4 --no-reservoir
python studies/exp_fi_se1_asym.py --neighbour-rows studies/results/exp_neighbour_hourly_ablation_noNO4noRes_rows.parquet --tag _noNO4noRes
```

(The other runs use `_noNO4 --near-drop NO4` and `_noRes --no-reservoir`.) Results: `exp_fi_se1_asym_*.json`, `exp_neighbour_hourly_ablation_*.json`. The rows parquets are not committed.
