# Step 5b: candidate sources as inputs to the neighbour price models

**Result: none passes.** No source adds information as an input to the SE1, SE3 or EE hourly price models, or to the Finnish forecast through the FI–SE1 term.
- **The zone forecasts:** 0 of 30 tests pass the hedge criteria.
- **The Finnish forecast:** 0 of 10 pass, and every change is within ±0.5 % (no |t| above 1.8).
- **Why the term dampens differences:** it uses SE1 only through a gated, refitted weight, so even the SE1-level differences reach Finland at a fraction of their size.
- **What this closes:** it closes the structural caveat left open by Step 5 (`step5_source_hedge.md`).

**What the sources were tested as:**
- an additive correction of the Finnish forecast (Step 5)
- an input to the neighbour models (here)

**Neither adds information.** ENTSO-E and Nord Pool UMM stay training and research sources.

Script: `studies/exp_neighbour_sources.py`. Result: `exp_neighbour_sources.json`. Guard: `tests/test_source_hedge.py`.

## Method

**Base: the shipped neighbour model** (v2.22.0 configuration):
- `+near+shape`, with NO4 left out of the connected zones and no reservoir terms
- 06 UTC origins, 170 h, target y − a (a = the origin-day mean)
- ridge, α 10, monthly expanding refit
- analysis weather in training and issued weather in scoring
- scored on hours unpublished at the origin, 2024-07 … 2026-11

**Each candidate adds one block of inputs, all known at the origin:**

| block | inputs |
|---|---|
| load | A65: own zone and FI, the day-ahead forecast up to today, otherwise realised a week earlier; minus the trailing 28-day mean |
| reservoir | A72: SE and NO filling, year on year (points ≥ 10 days old) |
| flows | A11: net import into FI from SE1, SE3, EE and NO4 over the last 24 h, and × slow decay |
| tx | UMM transmission: unavailable import into, and export out of, FI at the target hour |
| wind_scale | A75: SE wind per unit of the model's own wind proxy over 28 days, × the proxy at the target hour (north and south) |
| nuclear | A75: SE3 nuclear output deficit against its 365-day maximum, its 3-day change, and × slow decay. The base already has the UMM schedule. |
| hydro | A75: SE1–SE3 + NO4 hydro output, 7-day minus 28-day mean, and 7-day minus a year earlier |
| oil_shale | A75: Estonian oil shale output, 24 h level, and minus the 28-day mean |
| far_prices | A44: origin-day mean (minus a) and 7-day change of every zone *not* in the connected set |
| noise | control: two pure-noise columns |

- **Criteria:** the same hedge criteria as Step 5, fixed in the docstring before the first run.
  - C1: t ≥ 2
  - C2: Romano–Wolf p ≤ 0.05 over the family
  - C3: beats all 8 placebos
  - C4: both halves positive and ≥ 60 % of months
  - C5: winter and top-10 % hours no worse than −1 %
  - C6: out-of-sample gain ≥ 0.5 × in-sample gain
- **Two families:**
  - the zone forecasts: 10 candidates × 3 zones
  - Finland: 10 candidates through SE1
- **C7 (joint encompassing)** was not needed: nothing survived C1–C6.

**Finland:**
- the shipped term, gate c = 15, k = 10, with b0 and b1 refitted monthly from 2025-01
- the recipe is the v2.21 recipe with L3 (`exp_weather_free_l1_nf` rows)
- only the SE1 forecast is swapped between arms
- 692 origins, 2025-01 … 2026-11

**Fitting.** Every variant (base, base + source, base + each placebo) is a set of columns from one design matrix. The expanding fits come from accumulated cross-product matrices: the same ridge as fitting each variant from scratch, over about 90 variants per zone and month.

**Base check against the shipped model:**
- **SE1:** MAE 17.19, against 16.92 for the shipped `exp_neighbour_hourly_ablation_noNO4noRes` rows over the same months. The difference is the refreshed data store; the store keeps a rolling four years.
- **Finland:** recipe 26.27 → 24.99 with the term (−4.9 %), against −5.2 % in `step3_fi_se1_asym.md`.

## Zone forecasts

- **Column key:** the table gives the MAE change against the shipped model, in %; positive is better. Pass pattern C1…C6: 1 = pass.
- **Base MAE:** SE1 17.19, SE3 23.18, EE 40.66.

| zone : source | all | t | winter | top-10 % | halves | months + | in-sample | best placebo | RW p | C1…C6 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| SE1 : load | +0.02 | +0.3 | −0.00 | −0.03 | +0.04 / −0.00 | 50 % | +0.03 | +0.08 | 1.00 | ....11 |
| SE1 : reservoir | +2.27 | +1.4 | +7.96 | +1.16 | **+10.62 / −4.37** | 57 % | +0.91 | +0.50 | 0.95 | ..1.11 |
| SE1 : flows | +0.20 | +0.6 | −0.35 | −1.02 | +0.64 / −0.15 | 47 % | +0.13 | +0.75 | 1.00 | .....1 |
| SE1 : tx | +0.02 | +0.1 | −0.21 | −0.30 | +0.16 / −0.09 | 63 % | +0.03 | +0.87 | 1.00 | ....11 |
| SE1 : wind_scale | −0.13 | −0.6 | +0.02 | −0.56 | +0.03 / −0.26 | 47 % | +0.17 | +0.36 | 1.00 | ....1. |
| SE1 : nuclear | +0.62 | +1.8 | +1.33 | −1.78 | +0.78 / +0.49 | 57 % | +0.16 | **+1.43** | 0.77 | .....1 |
| SE1 : hydro | −0.27 | −0.7 | +0.13 | −0.72 | +0.35 / −0.76 | 33 % | +0.31 | +0.29 | 1.00 | ....1. |
| SE1 : oil_shale | +0.01 | +0.0 | +0.92 | −1.06 | +0.59 / −0.46 | 47 % | −0.02 | +0.13 | 1.00 | ...... |
| SE1 : far_prices | −1.53 | −1.6 | −0.34 | +1.13 | +1.36 / −3.83 | 37 % | +1.18 | +0.75 | 1.00 | ....1. |
| SE1 : noise | −0.02 | −0.4 | −0.00 | +0.08 | +0.04 / −0.06 | 43 % | +0.01 | −0.00 | 1.00 | ....1. |
| SE3 : load | +0.11 | +0.6 | −0.26 | −0.40 | +0.01 / +0.18 | 60 % | +0.00 | −0.02 | 1.00 | ..1111 |
| SE3 : reservoir | −0.35 | −0.8 | −0.39 | +1.31 | −1.13 / +0.22 | 50 % | +0.56 | +0.63 | 1.00 | ....1. |
| SE3 : flows | −0.11 | −0.7 | −0.04 | −0.42 | +0.13 / −0.29 | 47 % | +0.05 | −0.01 | 1.00 | ....1. |
| SE3 : tx | +0.18 | +0.7 | −0.14 | +0.09 | +0.14 / +0.20 | 53 % | +0.42 | +0.56 | 1.00 | ....1. |
| SE3 : wind_scale | −0.00 | −0.0 | +0.70 | −0.81 | +0.44 / −0.34 | 57 % | +0.03 | +0.03 | 1.00 | ....1. |
| SE3 : nuclear | −0.01 | −0.1 | +0.73 | −0.77 | −0.02 / −0.01 | 50 % | +0.07 | +0.59 | 1.00 | ....1. |
| SE3 : hydro | −0.43 | −1.4 | +0.06 | +0.42 | −1.37 / +0.27 | 47 % | +0.03 | +0.22 | 1.00 | ....1. |
| SE3 : oil_shale | −0.12 | −0.7 | −0.34 | −0.01 | −0.28 / −0.00 | 47 % | +0.31 | +0.60 | 1.00 | ....1. |
| SE3 : far_prices | −0.97 | −1.2 | −1.44 | +1.07 | −1.46 / −0.62 | 57 % | +1.05 | −0.23 | 1.00 | ...... |
| SE3 : noise | +0.01 | +0.3 | +0.02 | +0.02 | +0.03 / −0.01 | 57 % | +0.02 | +0.02 | 1.00 | ....1. |
| **EE : load** | **+0.33** | **+2.6** | +0.20 | −0.08 | +0.10 / +0.55 | 57 % | +0.35 | +0.23 | **0.25** | 1.1.11 |
| EE : reservoir | −2.54 | −2.7 | −4.49 | −1.05 | −2.16 / −2.90 | 37 % | +0.12 | +0.30 | 1.00 | ...... |
| EE : flows | −0.57 | −1.6 | +1.07 | +0.94 | −1.17 / −0.00 | 50 % | −0.09 | +0.21 | 1.00 | ....1. |
| EE : tx | −0.75 | −2.8 | −0.55 | +0.40 | −0.75 / −0.75 | 30 % | +0.30 | +0.13 | 1.00 | ....1. |
| EE : wind_scale | −0.05 | −0.3 | −0.16 | −0.55 | +0.03 / −0.12 | 57 % | +0.03 | −0.02 | 1.00 | ....1. |
| EE : nuclear | −0.28 | −4.0 | −0.21 | −0.14 | −0.37 / −0.19 | 43 % | +0.02 | +0.34 | 1.00 | ....1. |
| EE : hydro | −0.17 | −0.6 | −0.34 | −0.51 | +0.17 / −0.49 | 60 % | +0.10 | +0.05 | 1.00 | ....1. |
| EE : oil_shale | +0.04 | +0.4 | −0.15 | −0.38 | +0.26 / −0.17 | 53 % | +0.06 | +0.28 | 1.00 | ....11 |
| EE : far_prices | −1.08 | −2.5 | −1.85 | +0.81 | −2.38 / +0.16 | 40 % | +0.43 | +0.24 | 1.00 | ...... |
| EE : noise | +0.01 | +0.4 | −0.01 | −0.01 | +0.03 / −0.01 | 53 % | +0.00 | +0.03 | 1.00 | ....11 |

## Finland through the FI–SE1 term

- **Base:** the recipe with L3 and the term fed the shipped SE1 model, MAE 24.99.
- **Romano–Wolf** p is at least 0.38 for every source.

| source via SE1 | all | t | winter | top-10 % | in-sample | best placebo | RW p | C1…C6 |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| load | −0.00 | −0.2 | +0.05 | +0.01 | −0.01 | +0.02 | 1.00 | ....1. |
| reservoir | −0.46 | −1.1 | +1.14 | +0.01 | −0.39 | +0.12 | 1.00 | ....1. |
| flows | +0.08 | +1.7 | +0.08 | +0.04 | −0.04 | +0.17 | 0.38 | ....1. |
| tx | −0.08 | −1.6 | −0.11 | −0.00 | −0.05 | +0.01 | 1.00 | ....1. |
| wind_scale | −0.03 | −0.8 | +0.05 | −0.01 | +0.02 | +0.07 | 1.00 | ....1. |
| nuclear | +0.04 | +0.7 | +0.13 | −0.00 | +0.06 | +0.11 | 0.89 | ....11 |
| hydro | −0.15 | −1.7 | +0.02 | +0.08 | −0.20 | +0.07 | 1.00 | ....1. |
| oil_shale | −0.14 | −1.7 | −0.22 | +0.03 | −0.07 | +0.04 | 1.00 | ....1. |
| far_prices | −0.33 | −1.3 | +0.19 | +0.14 | −0.19 | +0.15 | 1.00 | ....1. |
| noise | −0.01 | −0.9 | −0.00 | +0.00 | −0.01 | +0.01 | 1.00 | ....1. |

## Reading

1. **The neighbour models already hold what these sources carry.**
   - **What the base contains:**
     - local wind and temperature for four areas
     - the Swedish nuclear UMM schedule
     - the connected zones' price levels
     - the zone's own price shape
   - **What the sources add, at zone level:** changes within ±0.6 %, with no stable sign.
2. **The two eye-catching zone gains are exactly what the criteria are for:**
   - **SE1 reservoir (+2.3 %):**
     - one half of the evaluation span: +10.6 %; the other: −4.4 %
     - t only 1.4
     - It is a seasonal overfit; the shipped model also leaves the reservoir terms out.
   - **SE1 nuclear output (+0.6 %):** one of its own placebos gains +1.4 %, so the extra parameters alone buy that much.
3. **The only near miss is Estonian load, again.**
   - **Zone result:**
     - +0.33 %, t 2.6
     - passes C1, C3, C5 and C6
     - fails Romano–Wolf (p 0.25) and C4 (57 % of months, against 60 %)
   - **Step 5:** it was also the near miss there, as an additive correction (+0.26 %, t 2.1, RW p 0.43).
   - **It doesn't matter for Finland:** EE does not feed the FI–SE1 term.
   - **Worth re-testing** if a future FI–EE term is built; not a reason to add a live ENTSO-E client now.
4. **Finland is insensitive to SE1 inputs of this size.**
   - The term passes SE1 through a smooth gate with a refitted weight of about 0.5–1.1.
   - SE1 differences under 1 % reach Finland as under 0.5 %.
   - None is significant: the best is flows, at +0.08 % and t 1.7.

## Limitations

- **Only the shipped neighbour-model form was used** (ridge, α 10). A source could need a different form (interactions with the price level, for example). The smooth form in Step 5 lost more than the linear one, so this was not pursued.
- **Missing values enter as zero.** Year-on-year terms (reservoir, hydro) start in 2024, so they enter 2023 training as zero, and so does nuclear output before its 60-day history. The base rows are unchanged.
- **Placebos for the evaluation rows use analysis weather.** For `wind_scale` placebos, the shifted origin's analysis weather is used, not issued weather. That only weakens the placebo.

## Reproduce

    python studies/fetch_market_history.py --key-file <.env> --only generation
    python studies/exp_neighbour_sources.py
