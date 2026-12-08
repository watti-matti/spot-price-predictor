# Step 4: a deep-cold term in L2 — **does not pass**

**Result: rejected on the full history. Four hinge forms, all fitted with
a monthly expanding refit over every year the store holds, lose 6–7 % on
all hours and lose in EVERY temperature band — including the deep cold
they were built for. The hinges are not inert: the ridge loads them
heavily and picks the deepest knot available. They are paid for by
halving the linear temperature coefficient and gutting the flat nuclear
term, so they reallocate rather than add.**

Study: `studies/exp_weather_free_l1.py` (the `COLD` arms) ·
segments: `studies/analyse_cold_segments.py` ·
data: `studies/results/exp_weather_free_l1_cold.json`

## Why this was tried

`studies/results/whole_state_attribution.md` found that below −2 °C the
v2.21 recipe under-forecasts by +88 to +93 EUR/MWh, with a HAC(168) hinge
coefficient of +14.11 per degree at t +4.81. The ridge's temperature
feature is the **linear** anomaly `Y_temp`, so no coefficient can produce
that bend. The same study stated the limit on its own evidence: those
cold hours were a single five-day spell, so the finding was grounds for
fitting on the full history, not for shipping.

This is that fit.

## Arms

All build on the v2.21 recipe `WN+gate_cap_s9_dtl_b3_nwc`. Every hinge
coefficient is constrained ≥ 0 — colder cannot lower the price.

| arm | columns | asks |
|---|---|---|
| `cd1` | one hinge on raw temperature at −2 °C | the knot the holdout's residual bent at |
| `cd3` | hinges at +2 / −2 / −6 °C | a piecewise-linear convex cold curve |
| `cdh` | one hinge at +17 °C | **the control**: would any heating-demand term do, or must the threshold be at deep cold? |
| `cda` | hinges on the temperature *anomaly* at 3 and 8 degrees below normal | "cold for the calendar" against "cold in absolute terms" |

- **Method:** issued weather per lead day, monthly expanding refit,
  trained from 2022-12-09 (4.0 years — every hour the store holds; the
  Finnish price series begins there), scored 2024-07 … 2026-12.
- **Scale:** 887 origins, 150,673 hours.
- **Inputs:** held nuclear deficit (`P`), as production feeds it. No bias
  corrector and no L3 in these columns.

## A specification that had to be fixed first

The first run swept the hinge out of the L1 target along with the
nuclear block, so one to three parameters had to **replace** the 53-bin
annual curve rather than correct it. The diagnostics said so at once:

| arm | P_week sd | L1 replication | `Y_temp` | `deficit*gate` |
|---|---|---|---|---|
| recipe | 12.71 | 0.754 | −3.74 | 25.12 |
| `cd1` swept | 7.74 | 0.582 | −1.63 | 44.29 |
| `cdh` swept | 5.93 | **0.066** | −2.43 | 51.35 |

The annual curve collapsed, the linear temperature response was
absorbed and the nuclear term was cannibalised; every arm lost 3–4
EUR/MWh on a smoke window. **The L1 now keeps the annual curve and the
hinge fits only the residual non-linearity**, which restored P_week sd
to 13.18 and the backfit to 4 iterations. `--cold-in-l1` reproduces the
failed form. Everything below uses the corrected one.

## Results

| arm | MAE | vs recipe | p90+ | 0–20 | outage | normal | bias |
|---|--:|--:|--:|--:|--:|--:|--:|
| v2.21 recipe | **27.09** | — | **65.87** | **19.77** | **32.48** | **25.32** | +0.76 |
| `cd1` | 28.76 | **−6.2 %** | 71.76 | 21.58 | 35.17 | 26.67 | +0.05 |
| `cd3` | 28.91 | **−6.7 %** | 72.23 | 21.61 | 35.29 | 26.83 | −0.12 |
| `cdh` | 28.91 | **−6.7 %** | 71.40 | 22.19 | 35.44 | 26.77 | +0.63 |
| `cda` | 29.10 | **−7.4 %** | 73.66 | 21.82 | 35.42 | 27.04 | −0.27 |

Not one bucket improves. The bias does move toward zero, so the term
*is* lifting the level — and the MAE gets worse anyway.

### By temperature, which is the whole question

Change against the recipe; **negative is worse**. t is the DM statistic
on the per-origin loss differential, Bartlett HAC(7), signed so negative
means the recipe wins.

**Holdout 2025-07 … 2026-11** (89,190 h, 529 origins):

| band | hours | recipe | `cd1` | `cd3` | `cdh` | `cda` |
|---|--:|--:|--:|--:|--:|--:|
| > +5 °C | 56,402 | 24.20 | −7.2 % (t −4.0) | −7.4 % (t −4.1) | −9.0 % (t −5.8) | −7.7 % (t −4.4) |
| 0 … +5 °C | 17,445 | 28.94 | −4.4 % | −5.0 % | −4.6 % | −5.4 % |
| −2 … 0 °C | 3,168 | 28.03 | −14.2 % | −15.5 % | −7.4 % | −8.2 % |
| −5 … −2 °C | 2,710 | 32.28 | **−19.9 %** (t −2.9) | **−24.5 %** (t −2.7) | −10.0 % | −14.8 % |
| ≤ −5 °C | 9,465 | 40.91 | −2.5 % | −6.5 % | −3.3 % | −12.8 % |

**Selection 2024-07 … 2025-06** (61,483 h, 365 origins): the same sign
everywhere, ≤ −5 °C at −3.3 % / −3.0 % / −0.5 % / −5.2 %.

**No form wins any band in either window, so no knot survived selection
and the holdout never had to arbitrate.** The worst damage is at −5 to
−2 °C — exactly the band the holdout residual bent at.

### The peaks get worse, not better

| bias (EUR/MWh), holdout | recipe | `cd1` | `cd3` | `cdh` | `cda` |
|---|--:|--:|--:|--:|--:|
| at the ACTUAL top-10 % hours | **−48.94** | −55.75 | −55.72 | −55.85 | −57.18 |
| at the arm's OWN top-10 % hours | +0.88 | +1.73 | +4.07 | −0.38 | +2.87 |

This is Step 2a's signature, and worse: the under-forecast at the hours
that actually spike **deepens** by 7–8 EUR/MWh while the forecast's own
peaks drift up. The term lifts cold days that do not spike and still
misses the ones that do.

## Why it hurts: reallocation, not addition

The hinges fire hard. Last refit:

| arm | fitted hinges | `Y_temp` | `deficit*one` | `deficit*gate` |
|---|---|--:|--:|--:|
| recipe | — | **−3.74** | **+1.90** | 25.12 |
| `cd1` | `cold_−2` = 31.80 (3.18 per °C) | −2.22 | +1.48 | 33.86 |
| `cd3` | `cold_+2` = 0, `cold_−2` = 0, **`cold_−6` = 51.84** (5.18 per °C) | −2.19 | +0.45 | 35.38 |
| `cdh` | `cold_+17` = 1.85 | −3.44 | +0.22 | 29.02 |
| `cda` | `cold_−3` = 7.43, **`cold_−8` = 108.77** | −2.15 | +0.00 | 34.78 |

Given three knots the ridge zeroes the two shallow ones and puts
everything on the deepest. Given an anomaly pair it loads the −8 hinge
fourteen times harder than the −3. **The fit agrees with the holdout
diagnosis — it wants a steep deep-cold response — and taking it still
costs accuracy.**

Across all 30 monthly refits the reallocation is systematic, not noise:

| coefficient | recipe | `cd1` | `cd3` | `cda` |
|---|--:|--:|--:|--:|
| `Y_temp` | −3.67 ± 0.19 | −2.08 ± 0.18 | −2.01 ± 0.18 | −1.87 ± 0.28 |
| `deficit*one` | +4.82 ± 2.86 | +3.71 ± 2.59 | +2.63 (zero in 6/30) | +1.96 (zero in 13/30) |

The hinge buys its coefficient by halving the linear temperature
response and emptying the flat nuclear term. The information was already
in the model; the hinge moves it to a worse place.

## What it means

1. **The deep-cold under-forecast is not a temperature non-linearity.**
   The whole_state_attribution bend was a property of one five-day
   event, which is exactly the limit that study put on itself. Fitting
   the form it suggested, on every year available, rejects it.
2. **This is the second independent rejection of a Finnish demand-side
   explanation for the missing peaks.** Step 2a rejected residual load,
   which also carries temperature non-linearly, and reached the same
   conclusion from the other direction: "a steeper Finnish RL curve lifts
   the forecast on days that turn out not to spike, without catching the
   days that do."
3. **The live candidate is the one both studies point at.** In
   whole_state_attribution Part C the *same-hour* SE3 level explained as
   much of the residual as the cold knot (R² 0.199 against 0.197) while
   its lag-168 version — the feature the ridge already has — explained
   nothing (R² 0.002). The missing level is regional and needs a
   neighbour price *forecast*, which is what the v2.22.0 FI–SE1 term is.
4. **Keep the hinge machinery, not the hinge.** `COLD` and the harness's
   new temperature segments stay in the tree so the next weather term can
   be tested in the weather it is built for. Nothing ships.

## Reproduce

```
python studies/exp_weather_free_l1.py --dump --tag _cold \
  --train-from 2022-12-09 \
  --issued-weather data_store/fi_weather_issued.parquet \
  --fits WN+gate_cap_s9_dtl_b3_nwc,WN+gate_cap_s9_dtl_b3_nwc_cd1,WN+gate_cap_s9_dtl_b3_nwc_cd3,WN+gate_cap_s9_dtl_b3_nwc_cdh,WN+gate_cap_s9_dtl_b3_nwc_cda
python studies/analyse_cold_segments.py
```

Results: `exp_weather_free_l1_cold.json`. The per-hour rows parquet is
not committed.
