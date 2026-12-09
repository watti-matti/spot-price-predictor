# Step 5: which data sources add genuinely new information? (hedged test)

**Result: none.** No candidate source passes the hedge criteria, against either the current model or the live one, and the result holds with a longer training or evaluation window.
- **The sources tested:**
  - ENTSO-E prices (A44), load (A65), reservoirs (A72), border flows (A11) and realised generation (A75, never tested before: Swedish wind, nuclear and hydro, and Estonian oil shale)
  - Nord Pool nuclear and transmission messages (UMM)
- **What happens:**
  - Almost every source gains on the rows it was fitted on: 35 to 36 of the 36 source-and-form tests per run.
  - Only 2 to 6 of the 36 gain out of sample.
  - 18 to 22 of the 36 are significantly *worse* out of sample (DM t ≤ −2).
  - The relations these sources show in the training months do not persist into the next month, so adding them is a fitting risk with no forecasting gain.
- **ENTSO-E's role stays as it is:** a training and research source, not a live input.

Script: `studies/exp_source_hedge.py`. Results: `exp_source_hedge_{on,off,off_longtrain,off_longeval}.json`. Guard: `tests/test_source_hedge.py`.

## Question

Step 1 (2026-11-26, `exp_source_value.py`) found that only neighbour wind weather added value, scored against v2.20. Since then, v2.21 (neighbour wind) and v2.22 (the FI–SE1 term) changed the model. The user asked two things:
- Is ENTSO-E really redundant with Fingrid?
- Do other sources (Swedish wind, other production, consumption factors) carry information the model lacks?

They asked for statistical criteria that hedge against overfitting.

## Method

**Residual test, as in Step 1:**

    e = actual − baseline forecast
    CONTROL   e ~ 1 + u + u²                          u = lead / 168
    SOURCE    e ~ CONTROL + x + x·u                   linear form
              e ~ CONTROL_s + x + x·u + x·lvl + x²    smooth form (lvl = asinh baseline level)

- **Fitting:**
  - robust Huber ridge, refitted monthly on rows whose target hour has elapsed, and scored on the next month
  - only hours not yet published at the 06 UTC origin are scored (lead ≥ 16 h)
- **What the test measures:** CONTROL absorbs the baseline's own bias, so SOURCE − CONTROL is the value of the data.
- **Availability at the origin:**
  - A44 prices: today's, as published
  - A65 load: the day-ahead forecast up to today, otherwise the realised load a week earlier
  - A72 reservoirs: points dated at least 10 days before the origin
  - UMM: the latest message version published by the origin
  - A11 and A75: realised up to 3 h before the origin
  - weather: the forecast as issued

**The hedge criteria were fixed in the script's docstring before the first run.** A source counts as new information only if it passes every one:

| | criterion | what it hedges against |
|---|---|---|
| C1 | all-hours gain > 0, DM t ≥ 2 (per-origin loss differences, HAC 7) | chance |
| C2 | Romano–Wolf step-down family-wise p ≤ 0.05 over all 36 tests (block bootstrap, 14-origin blocks, 2000 draws) | testing many sources and keeping the lucky one |
| C3 | beats all 8 placebos (the same features taken from origins shifted by k/9 of the span) | gains from the extra parameters alone |
| C4 | gain > 0 in both halves of the span and in ≥ 60 % of the months | one lucky episode |
| C5 | winter and top-10 % hours no worse than −1 % | buying the average with the tails |
| C6 | out-of-sample gain ≥ 0.5 × in-sample gain | fitting noise (shrinkage ratio) |
| C7 | survivors fitted jointly; each must still give t ≥ 2 without the others | sources that duplicate each other |

- **Controls:**
  - a pure-noise feature, which must fail
  - the neighbour wind weather the model already uses, which should fail as redundant
- **New ENTSO-E A75 features**, all smooth, with no thresholds:
  - **SE wind capacity scale:** the issued SE wind proxy, rescaled by the realised SE wind per unit of proxy over the 28 days before the origin. It captures capacity growth that the fixed v2.21 coefficient cannot.
  - **SE wind nowcast error:** realised minus proxy over the last 6 h, fading with lead.
  - **SE3 nuclear output:** the deficit against the trailing 365-day maximum, and its 3-day change.
  - **SE1–SE3 + NO4 hydro output:** the 7-day mean against the 28-day mean, and against a year earlier.
  - **Estonian oil shale output:** the level, and the change against the 28-day mean.

**Runs.** All four evaluate on identical rows within a run.

| run | baseline | rows | training from | evaluated | origins | baseline MAE |
|---|---|---|---|---|--:|--:|
| `on` | v2.21 recipe + L3 + FI–SE1 term on (`recipe_L3+gate_15_10`) | `exp_fi_se1_asym_noNO4noRes` (the v2.22.0 holdout rows) | 2025-01 | 2025-03 … 2026-11 | 629 | 24.61 |
| `off` | the same recipe without the term (the live model while the term is in shadow) | same | 2025-01 | 2025-03 … 2026-11 | 629 | 25.97 |
| `off_longtrain` | recipe without the term | `exp_weather_free_l1_nf` (an older dump of the v2.21 recipe) | 2024-07 | 2025-03 … 2026-11 | 633 | 26.68 |
| `off_longeval` | same | same | 2024-07 | 2024-10 … 2026-11 | 784 | 26.70 |

The two row files score the same recipe at different MAE (25.97 and 26.68), because they are different dumps. Compare gains only within a run.

## Results against the current model (`on`)

- **Column key:**
  - The table gives the MAE change against CONTROL, in %; positive is better.
  - "fails" lists the criteria the test does not pass.
  - The last three columns give the all-hours change in the other runs.
- **Romano–Wolf:** p is at least 0.99 for every test in this run, and at least 0.38 in every run.

| source | form | all | t | winter | top-10 % | in-sample | best placebo | fails | off | off, long train | off, long eval |
|---|---|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|
| noise (control) | linear | −0.10 | −1.4 | −0.14 | +0.07 | +0.04 | −0.03 | C1–C4, C6 | −0.08 | −0.04 | −0.04 |
| noise (control) | smooth | −0.11 | −0.7 | −0.45 | +0.03 | +0.14 | +0.05 | C1–C4, C6 | −0.09 | −0.07 | −0.06 |
| SE-north wind weather (in model) | linear | +0.13 | +0.3 | +0.19 | −1.94 | +0.54 | −0.08 | C1, C2, C4–C6 | +0.27 | +0.40 | +0.81 |
| SE-north wind weather (in model) | smooth | −0.10 | −0.4 | +0.49 | −0.61 | +0.49 | −0.21 | C1, C2, C4, C6 | +0.27 | +0.37 | +0.28 |
| A44 prices SE1/SE3/EE today | linear | −0.95 | −2.2 | −2.93 | −1.54 | +0.22 | −0.31 | all | −0.79 | −0.78 | −1.47 |
| A44 prices SE1/SE3/EE today | smooth | −2.37 | −3.7 | −5.54 | −3.57 | +0.58 | −1.27 | all | −1.39 | −1.41 | −3.13 |
| A44 prices SE2/SE4/NO4/DK1 | linear | −1.92 | −2.1 | −8.10 | −4.01 | +0.47 | −0.13 | all | −1.72 | −1.38 | −1.18 |
| A44 prices SE2/SE4/NO4/DK1 | smooth | −3.01 | −2.6 | −10.10 | −6.57 | +1.08 | −0.69 | all | −1.86 | −1.73 | −2.30 |
| A44 prices DE/PL/LT/LV | linear | −0.64 | −2.7 | −1.05 | −0.83 | +0.21 | −0.61 | all | −0.72 | −0.51 | −0.63 |
| A44 prices DE/PL/LT/LV | smooth | −2.29 | −4.4 | −4.35 | −1.69 | +0.29 | −1.05 | all | −2.14 | −1.39 | −2.01 |
| A65 load FI | linear | −0.21 | −1.9 | −0.56 | +0.64 | +0.01 | +0.06 | C1–C4, C6 | −0.07 | −0.05 | −0.15 |
| A65 load FI | smooth | −0.65 | −1.8 | −1.56 | +0.50 | +0.18 | +0.03 | all | −0.57 | −0.14 | −0.26 |
| A65 load SE1–SE4 | linear | −0.14 | −0.7 | −0.93 | +0.15 | +0.24 | −0.18 | C1, C2, C4, C6 | −0.01 | −0.02 | −0.14 |
| A65 load SE1–SE4 | smooth | −0.82 | −2.1 | −1.82 | +0.81 | +0.41 | −0.32 | all | −0.81 | −0.32 | −0.68 |
| A65 load EE | linear | −0.07 | −0.6 | −0.15 | +0.53 | −0.00 | +0.01 | C1–C4, C6 | −0.10 | −0.06 | −0.09 |
| A65 load EE | smooth | +0.15 | +0.8 | +0.51 | +1.22 | +0.25 | +0.04 | C1, C2, C4 | +0.07 | +0.26 | +0.02 |
| A72 reservoirs SE/NO yoy | linear | −2.11 | −2.5 | −1.39 | +1.96 | +0.64 | −0.93 | all | −2.07 | −0.49 | −2.40 |
| A72 reservoirs SE/NO yoy | smooth | −12.31 | −4.2 | −10.95 | −1.84 | +1.06 | −3.19 | all | −11.72 | −3.55 | −10.49 |
| UMM nuclear SE3 | linear | −1.12 | −2.6 | −1.95 | −0.70 | +0.08 | −0.26 | all | −0.74 | −0.70 | −0.61 |
| UMM nuclear SE3 | smooth | −3.84 | −3.3 | −3.84 | −3.64 | +0.24 | −2.16 | all | −3.29 | −2.15 | −1.79 |
| UMM nuclear FI change | linear | −0.14 | −0.8 | +0.34 | −0.32 | +0.04 | −0.03 | C1–C4, C6 | +0.01 | +0.01 | −0.07 |
| UMM nuclear FI change | smooth | −0.62 | −1.5 | +0.43 | +0.08 | +0.19 | −0.16 | C1–C4, C6 | −0.71 | +0.07 | −0.24 |
| UMM transmission FI borders | linear | −6.76 | −2.6 | −0.57 | −5.31 | +0.12 | −0.36 | all | −7.76 | −0.21 | +0.06 |
| UMM transmission FI borders | smooth | −88.48 | −2.1 | −12.22 | −37.24 | +0.49 | −3.68 | all | −73.95 | −1.54 | −2.35 |
| A11 flows, net import into FI | linear | −1.03 | −1.6 | −2.44 | +3.16 | +0.95 | +0.08 | all | −0.77 | −0.69 | −1.13 |
| A11 flows, net import into FI | smooth | −4.00 | −4.0 | −7.36 | +1.39 | +1.42 | −1.06 | all | −3.47 | −1.52 | −3.47 |
| A75 SE wind capacity scale | linear | −0.87 | −2.7 | −0.64 | −0.61 | +0.15 | −0.43 | C1–C4, C6 | −0.52 | −0.70 | −3.03 |
| A75 SE wind capacity scale | smooth | −2.69 | −3.7 | −0.13 | +0.15 | +0.22 | −1.19 | C1–C4, C6 | −2.28 | −1.02 | −1.95 |
| A75 SE wind nowcast error | linear | −0.05 | −1.8 | −0.05 | −0.14 | +0.02 | −0.10 | C1, C2, C4, C6 | −0.04 | −0.04 | −0.05 |
| A75 SE wind nowcast error | smooth | −0.06 | −0.7 | −0.33 | −0.27 | +0.09 | −0.06 | C1, C2, C4, C6 | +0.02 | +0.02 | −0.06 |
| A75 SE3 nuclear output | linear | −1.28 | −3.3 | −1.58 | −0.81 | +0.14 | −0.36 | all | −0.80 | −0.38 | −0.51 |
| A75 SE3 nuclear output | smooth | −3.92 | −4.2 | −3.02 | −3.84 | +0.48 | −2.42 | all | −3.42 | −2.45 | −2.33 |
| A75 SE/NO4 hydro output | linear | −0.69 | −3.1 | −0.63 | −0.45 | +0.16 | +0.00 | C1–C4, C6 | −0.45 | −0.31 | −0.81 |
| A75 SE/NO4 hydro output | smooth | −1.45 | −2.8 | −3.06 | −2.50 | +0.54 | −1.22 | all | −1.02 | −0.16 | −0.68 |
| A75 EE oil shale output | linear | −1.35 | −3.6 | −1.22 | −0.81 | +0.22 | −0.75 | all | −1.12 | −0.56 | −0.80 |
| A75 EE oil shale output | smooth | −2.70 | −3.5 | −1.71 | −1.08 | +0.48 | −2.01 | all | −2.11 | −1.09 | −1.52 |

**Overfitting pattern across runs:**

| run | in-sample gain > 0 | out-of-sample gain > 0 | out-of-sample DM t ≤ −2 | pass C1–C6 |
|---|--:|--:|--:|--:|
| `on` | 35 / 36 | 2 / 36 | 22 / 36 | 0 |
| `off` | 36 / 36 | 5 / 36 | 20 / 36 | 0 |
| `off_longtrain` | 36 / 36 | 6 / 36 | 18 / 36 | 0 |
| `off_longeval` | 36 / 36 | 4 / 36 | 20 / 36 | 0 |

## Reading

1. **ENTSO-E's Finnish data duplicates Fingrid, and its neighbour data is not new information for this model.**
   - **Prices:**
     - The SE1, SE3 and EE prices are already inputs; A44 matches the sources SPP uses (Step 1).
     - The other Nordic and continental prices lose 0.5–3 % in every run.
     - The FI–SE1 term already carries the regional level, through a neighbour price *forecast*.
   - **Load:** neighbour load adds nothing beyond the temperature already in the model.
2. **The never-tested A75 generation series do not help either.**
   - **SE wind capacity scale:** the most plausible idea, since Swedish wind capacity has grown. It loses 0.5–3 % in every run, so the v2.21 coefficient refitted monthly already follows the capacity closely enough.
   - **SE3 nuclear output and the SE3 nuclear messages** both lose, as in Step 1.
   - **Hydro and oil shale output** lose. A plausible reading, not tested here: both respond to price more than they drive it.
3. **The harm is real but small in the linear form; the smooth form is where overfitting shows.**
   - **The smooth form** adds x², x·u and x·lvl. It doubles the parameters and roughly doubles the in-sample gain, but loses three to ten times more out of sample.
   - **Reservoirs (−12 %) and transmission messages (−88 %):** feature values in the evaluation months fall outside the training range, and x² extrapolates. This is the failure C6 and C3 are designed to catch.
4. **Two near misses show why the family-wise criterion is needed.**
   - **Estonian load, smooth form** (in `off_longtrain`):
     - +0.26 % with t 2.11; it passes C1 and C3–C6
     - Romano–Wolf p is 0.43
     - +0.02 to +0.15 % in the other runs
   - **SE-north wind, smooth form** (in `off_longtrain`):
     - +0.37 %, t 2.2; the same pattern (Romano–Wolf p 0.38)
   - **Without the multiplicity correction**, either would have been adopted on one run's evidence.
5. **The in-model wind control behaves as expected.**
   - **Against the current model it is about zero:** +0.13 % and −0.10 %.
   - **Against the older dump it is slightly positive:** +0.3 to +0.8 %, but it never passes C2. Gains are comparable only within a run.
   - **Power:** the same test, in Step 1, detected neighbour wind at +1.9 % (t 5.8) before it was in the model.

## Limitations

- **Short history.**
  - The current-model rows start in 2025-01, so the earliest monthly fits train on two months. The longer-history runs repeat the result with eight more months of training, but only for the model without the term.
  - The store holds four years, so seasonal sources (reservoirs) see few winters.
- **The residual test can only see additive corrections.**
  - A source could still help through structure: as an input to the neighbour price models behind the FI–SE1 term, or as a regime variable inside L2.
  - That is the same caveat as Step 1, and a separate test.
- **The ridge penalty is fixed (α = 1, standardised features), the same as Step 1.**
  - A stronger penalty would shrink the losses towards zero.
  - Whether it could turn any of them into a gain that passes C1–C3 is untested. The in-sample gains (≤ 1.8 %) bound what is available.
- **A69 wind and solar forecasts are not tested.** At the 06 UTC origin they cover only hours whose prices are already published.
- **ENTSO-E keeps only the final version of a load forecast.** Revisions after publication are invisible (as in Step 1).

## Reproduce

    python studies/fetch_market_history.py --key-file <.env> --only generation
    python studies/exp_source_hedge.py --baseline on
    python studies/exp_source_hedge.py --baseline off
    python studies/exp_source_hedge.py --baseline off --rows studies/results/exp_weather_free_l1_nf_rows.parquet --tag _longtrain
    python studies/exp_source_hedge.py --baseline off --rows studies/results/exp_weather_free_l1_nf_rows.parquet --first-eval 2024-10 --tag _longeval
