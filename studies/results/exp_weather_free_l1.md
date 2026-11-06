# Weather-independent FI seasonal baseline, with optional nuclear modulation

Producer: `studies/exp_weather_free_l1.py`. Results:
`exp_weather_free_l1.json` (main), `exp_weather_free_l1_controls.json`
(controls), `exp_weather_free_l1_hourly_nuclear.json` (first run, hourly
nuclear deficit, earlier fit set). Date 2026-11-06.

## Training window: 5 years is rejected

Results: `exp_weather_free_l1_5y.json`. The same candidate (blend + ARp)
is trained from 2021-11-03 (the full 5-year store) instead of 2023-01-01,
on the identical rows:

| eval | 5-year training | 2023 training | PROD |
|---|--:|--:|--:|
| full window | 26.28 | **22.52** | 24.91 |
| out-of-sample for PROD (from 2026-07-16) | 30.72 | **21.93** | 24.61 |
| eval year 2024 / 2025 / 2026 | 27.26 / 24.96 / 27.27 | **22.36 / 21.89 / 23.37** | |

**Five years is worse in every year, and worse than production.** The
2021–2022 energy crisis is a different regime: FI prices averaged 144 and
154 EUR/MWh (sd 125 and 132), against 41–58 since 2023. A model fitted
across both learns crisis-sized sensitivities. The gated nuclear
coefficient doubles (41.0 vs 22.7), solar per GW nearly triples (−14.4 vs
−4.6 and −1.6), and the annual curve's amplitude grows (P_week sd 16.8 vs
12.4). This matches HA-SPP's earlier training-window study (−30 % with
2022). **Train from 2023-01-01.**

## Runtime implementation, validated out-of-sample

Results: `score_production_model_candidate.json`. The candidate is now
implemented in the integration (`pipeline.py`, `seasonal_decomposition.py`)
and trained by `studies/build_weather_free_model.py`. Trained on
2023-01-01 … 2026-07-15 and run through the **real `Pipeline`**, fed
capacity and the nuclear deficit as the coordinator will, on the window
after its training end:

| from 2026-07-16 (114 origins) | MAE | bias | p90+ | predicted 0–20 | vs PROD | DM t |
|---|--:|--:|--:|--:|--:|--:|
| PROD | 24.61 | −0.67 | 78.78 | 8.83 | — | — |
| **real Pipeline, v2.20 artifacts** | **21.63** | +1.31 | **59.18** | **7.74** | **+12.1 %** | +1.97 |
| study arm (monthly refit) | 21.93 | +0.08 | 61.97 | 7.99 | +10.9 % | +2.38 |

The runtime reproduces the study, slightly better, as expected for a
single fit on more recent data than the monthly refits.

## Headline: against the production model, with L3 AR

Results: `exp_weather_free_l1_ar.json` (candidates with AR) and
`score_production_model.json` (production re-scored on the same rows).
Production's own L3 form (**ARp**: `φ^h · (actual − recorded raw
forecast)` at the origin hour, φ = 0.906) is added to the candidates.

| | MAE | bias | p90+ | predicted 0–20 | vs PROD | DM t |
|---|--:|--:|--:|--:|--:|--:|
| **PROD** (shipped) | 24.91 | +0.44 | 62.97 | 8.99 | — | — |
| day type + ARp (simplest candidate) | 22.89 | −2.36 | 63.66 | 8.95 | +8.1 % | +3.79 |
| day type + level scaling + ARp | 22.59 | −2.30 | **61.22** | 9.38 | +9.3 % | +4.29 |
| **day type + blend + ARp** | **22.52** | −2.75 | 61.81 | 9.21 | **+9.6 %** | **+4.54** |
| *out-of-sample for PROD (from 2026-07-16)* | | | | | | |
| PROD | 24.61 | −0.67 | 78.78 | 8.83 | — | — |
| day type + ARp | 22.74 | +0.26 | 64.53 | **7.83** | +7.6 % | +1.57 |
| **day type + blend + ARp** | **21.93** | +0.08 | 61.97 | 7.99 | **+10.9 %** | **+2.38** |

By lead day (MAE, full window / out-of-sample):

| | D+1 | D+2 | D+4 | D+7 | D+8 |
|---|--:|--:|--:|--:|--:|
| PROD | 20.45 / 18.17 | 24.65 / 24.32 | 25.59 / 26.08 | 26.25 / 26.00 | 31.73 / 32.20 |
| blend + ARp | **18.87 / 17.63** | **22.26 / 21.96** | **23.20 / 22.92** | **23.51 / 22.64** | **28.34 / 26.98** |

- **With AR the candidate beats production at every lead day**, D+1
  included, on both windows. The out-of-sample gain is now significant
  (+10.9 %, t +2.38, 114 origins).
- **AR adds about 3.5 % to the candidate** (23.35 → 22.52), about what it
  is worth to production (4.2 %).
- **Production's AR form works as it is.** The nowcast form (ARn: the
  model's own residual at the origin hour, φ fitted) is slightly worse
  (22.61). So L3 needs no redesign, only to stay on.
- **Scorer cross-check:** RAW + ARp (SPP's structure refit monthly, plus
  production's AR) scores 24.78 out-of-sample against production's 24.61.
  So the study's own reconstruction reproduces production closely, and
  the candidate gains aren't an artefact of the harness.
- **Watch the bias.** Over the full window the AR candidates run −2.3 to
  −2.8 against production's +0.4, and the mean |monthly bias| rises with
  AR (6.63 → 8.44 in the study table). Out-of-sample the bias is near zero
  (+0.08).

## Against the production model, without AR (earlier run)

Producer: `studies/score_production_model.py`. It drives the real
`Pipeline.compute_forecast` with the shipped `v2.17.1/leakfree-holiday`
artifacts, exactly as the coordinator calls it, on the identical 144,644
(origin, hour) rows.

| | MAE | p90+ | predicted 0–20 | vs PROD | DM t |
|---|--:|--:|--:|--:|--:|
| **PROD** (shipped, as the coordinator runs it) | 24.91 | 62.97 | 8.99 | — | — |
| best candidate (blend, 3 anchors) | **23.35** | **61.71** | 9.40 | **+6.3 %** | +2.85 |
| *PROD out-of-sample window only (from 2026-07-16, 114 origins)* | 24.61 | 78.78 | 8.83 | — | — |
| *best candidate, same window* | **22.82** | **66.71** | 9.04 | **+7.2 %** | +1.78 |

**Against production the gain is +6–7 %, not +23 %.** RAW, the base of
the step table below, is much weaker than production (30.52 vs 24.91).
Two reasons:

1. **Production's L3 AR layer is active, and it is worth 4 %.**
   `update_with_actuals` sets `last_eta` from the latest reconciled error,
   and the forecast adds `0.906^h · last_eta`. Without it production scores
   25.96 (−4.2 %, t −4.36). None of the study arms has an AR term.
2. **Production is in-sample for most of the window.** Its artifacts are
   trained to 2026-06/07. On the out-of-sample window RAW and production
   without AR are close (26.09 vs 25.71). So RAW is a fair structural
   stand-in for "production minus AR", but the +23 % ladder is measured
   from a refit baseline, not from what users get.

By lead day, MAE (full window):

| | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 | D+8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| PROD | **20.45** | 24.65 | 25.18 | 25.59 | 25.81 | 25.90 | 26.25 | 31.73 |
| PROD without AR | 23.88 | 25.11 | 25.59 | 26.10 | 26.47 | 26.77 | 27.19 | 33.39 |
| best candidate (no AR) | 21.68 | **22.69** | **23.14** | **23.58** | **23.76** | **23.92** | **24.21** | **29.50** |

Out-of-sample: PROD D+1 18.17 vs candidate 21.60; D+2 … D+8 the candidate
is 1.9–5.1 EUR/MWh better.

- **The candidate wins every lead from D+2 on** (by 8–16 %) and **loses
  D+1**, where production's AR term does its work. The candidates and AR
  are complementary. **Adding L3 to the candidate is the obvious next
  step**, and should add most of the 3.4 EUR/MWh D+1 gain AR gives
  production.
- **The out-of-sample gain (+7.2 %) is not significant** at 114 origins
  (t +1.78). The full window is significant (t +2.85), even though
  production has the in-sample advantage there.
- **Bias:** in the out-of-sample window the candidates run −3.5 against
  production's −0.7. The p90+ tail is much better (66.7 vs 78.8).

Two production findings from the same run:

- **Supplying `Y_fi_lag168` doesn't help** (PROD_lag −0.2 %, t −0.95;
  −1.1 % out-of-sample). The coordinator passing zeros is not costing
  accuracy, contrary to the ~1.5 % the HA-SPP handoff estimated.
- **A fresh install runs the old 14-day / 14-update bias corrector.**
  `Pipeline.__init__` builds it with those kwargs when no state file
  exists; only after a save and reload does `from_dict` apply the
  documented 3-day defaults. Measured impact here is nil (+0.3 %,
  t +0.37), so it's a configuration inconsistency, not an accuracy
  problem.

## Bottom line (against RAW, a monthly refit of SPP's structure)

| step (cumulative) | MAE | vs RAW | increment | DM t of increment |
|---|--:|--:|--:|--:|
| RAW — L1 on raw price (SPP's structure, refit monthly) | 30.52 | — | — | — |
| + P_week circular smoothing, 9 bins | 25.91 | +15.1 % | −4.61 | +4.87 |
| + capacity-aware wind/solar (GW) | 24.96 | +18.2 % | −0.95 | +8.04 |
| **+ weather-independent L1** (fit on price − W) | **24.69** | **+19.1 %** | −0.27 | +3.40 |
| + nuclear modulation, linear (persistence) | 24.50 | +19.7 % | −0.20 | +1.98 |
| **+ nuclear modulation, price-gated** (persistence), *instead of linear* | 24.09 | +21.1 % | −0.60 vs no nuclear | +4.48 |
| + intraday profile per day type, local hour | 23.71 | +22.3 % | −0.39 | +5.73 |
| + intraday swing scaled by the day's price level | 23.44 | +23.2 % | −0.26 | +4.13 |
| *or* level-blended day-type profiles (3 anchors), instead of scaling | 23.35 | +23.5 % | −0.09 vs scaling | +2.32 |

1. **A weather-independent seasonal baseline is better, and the
   improvement is real but small once bin noise is handled.** On its own,
   without smoothing or capacity, it is worth **+8.8 %** (t +5.63, better in
   23 of 29 months). Most of that is the same thing smoothing does: it
   removes noise from 3–4-year week bins. On top of smoothing and capacity
   it adds **+1.1 %** (t +3.40), better in 17 of 29 months.
2. **The large effect is P_week smoothing: +15.1 % on the raw target
   alone.** The unsmoothed 53-bin weekly curve is the weakest part of the
   current model, whether or not weather is removed first. s9 ≈ s13 > s5,
   so the gain is a plateau, not a tuned optimum.
3. **Annual-curve stability comes mainly from smoothing.** Replication
   across disjoint years is 0.526 for RAW. Unsmoothed, the weather-free
   curve does not replicate better (W 0.513). At equal smoothing the two
   are level (RAW_cap_s9 0.780, W_cap_s9 0.777); only W_cap_s13 is higher
   (0.867). The weather-free curve has the smaller amplitude: P_week sd
   12.8 against 14.9 for RAW_s9 and 22.5 for RAW.
4. **Nuclear modulation is worth +2.4 % once it is gated by price level**
   (t +4.48, better in 22 of 29 months). The deficit enters as
   `β · deficit · σ((P_base − 60)/15)`, where `P_base` is the model's own
   forecast before the nuclear term. A flat EUR/MWh per GW is only +0.8 %
   (t +1.98) because it raises cheap hours where the outage doesn't bind.
   Fingrid's real-time output, measured as a sustained deficit, is enough:
   persistence equals the oracle. See "Nuclear interaction" below.

## What "weather-independent" means here

L1 (P_hour + P_day + P_week) is fitted on `price − W`, with W the L2 fit's
`wind + solar + temperature` contribution, backfitted to max|Δseas| < 0.1
(3–7 iterations, all converged). W uses **deseasonalised** weather, so
the *usual* weather of a week stays in L1 and only the anomalies are
removed. For nuclear, L1 is fitted on `price − W − β·deficit`. That makes
it a full-availability baseline, and the forecast adds `β·deficit` back.

## The nuclear measure matters more than the nuclear term

The first run used the hourly deficit (`trailing-180-day max − realised
output`). Persistence was then **−12.5 %** and oracle nuclear did not
help. The cause is **economic curtailment**. Since 2023 the fleet reduces
output in low and negative price hours, so the hourly deficit is partly
caused by the price:

| actual price | short dips (recover within a day) | sustained deficit |
|---|--:|--:|
| < 0 | 0.169 GW | 0.802 GW |
| 0–20 | 0.082 | 0.640 |
| 20–50 | 0.034 | 0.600 |
| > 100 | 0.044 | 0.611 |

The main run measures a **service break** as a sustained deficit, using
the 25 h max of output: centred for training and the oracle, trailing 24 h
at the origin for persistence. With that change, persistence equals the
oracle (+0.3 % vs +0.1 % on RAW; t +0.50 between them at the best
configuration). Realised Fingrid 188 is therefore enough, and UMM adds
nothing *for this functional form*.

Even the sustained deficit does not coincide with higher prices overall
(corr −0.02). Service breaks are scheduled into the spring flood and late
summer. In outage hours the linear term splits by regime:

| outage hours (deficit ≥ 1 GW), best config | n | without nuc | with nuc (P) |
|---|--:|--:|--:|
| actual price < 60 | 24,139 | **19.80** | 21.16 |
| actual price ≥ 60 | 8,338 | 57.74 | **54.77** |

So a deficit raises the price only when it binds. Before the corrector,
removing nuclear from L1 cuts the outage-hour bias from −12.8 to −5.3
(W_cap_s5 → WN+nuc_cap_s5|O). The 3-day bias corrector then absorbs most
of what remains, because service breaks last weeks.

Nuclear input at forecast time: **O** oracle, **P** persistence, **Z**
zero (full availability assumed). Z often has the lowest MAE, but it has
a worse p90+ (68.1 vs 66.5) and a more negative bias. In effect it is a
lower level, not a better outage response.

## Nuclear interaction: when does a service break bind?

Results: `exp_weather_free_l1_nuclear_interaction.json`, sensitivity
`exp_weather_free_l1_gate_m*_w*.json`. All forms run on the best
configuration (weather-free, capacity, s9). The nuclear columns are
`deficit × modulator`, all constrained ≥ 0, so the fit can drop the flat
term. Every modulator is known at the origin.

| form | modulators | MAE (P) | p90+ | outage | coefficients, last month (EUR/MWh per GW) |
|---|---|--:|--:|--:|---|
| none (W_cap_s9) | — | 24.69 | 67.23 | 29.54 | — |
| lin | 1 | 24.50 | 66.49 | 29.79 | flat 8.58 |
| hdd | 1, heating degrees `max(0, 17−T)/10` | 24.50 | 66.49 | 29.79 | flat 8.58, hdd **0.00** |
| calm | 1, low wind `1 − σ((ws−7.5)/1.5)` | 24.54 | 66.13 | 29.40 | flat 0, calm 15.05 |
| tight | 1, hdd, calm | 24.54 | 66.13 | 29.40 | = calm (hdd 0) |
| **gate** | 1, `σ((P_base − 60)/15)` | **24.09** | **64.87** | **27.99** | flat **0**, gate 23.33 |
| tgate | 1, hdd, calm, gate | 24.12 | 64.92 | 28.04 | gate 21.29, calm 2.17 |

- **The price level is the tightness signal that works.** Once it is
  available, the flat term goes to zero. The gate is solved as a fixed
  point (3 iterations), and at forecast time it uses only the model's own
  pre-nuclear forecast.
- **Cold adds nothing** (coefficient 0 in every month). Service breaks
  are scheduled outside winter, so the data has no cold outage to learn
  from. A winter outage is outside what this model has seen.
- **Low wind helps a little** but is dominated by the gate.
- **Persistence = oracle** (t −0.22 between them). **Z** (no nuclear input
  at forecast time) loses its earlier edge, because with a gate there is
  no flat level shift left to exploit.

Outage hours (deficit ≥ 1 GW), MAE with bias in parentheses:

| actual price | n | no nuclear | linear | gated |
|---|--:|--:|--:|--:|
| < 20 | 17,281 | 18.16 (+8.5) | 19.40 (+9.1) | **17.51** (+6.8) |
| 20–60 | 6,858 | **23.93** (+15.8) | 25.60 (+18.9) | 25.95 (+15.7) |
| 60–120 | 4,304 | 27.34 (−16.2) | **25.18** (−12.8) | 27.13 (−11.0) |
| ≥ 120 | 4,034 | 90.16 (−89.2) | 86.34 (−85.2) | **77.29** (−75.1) |

The gate does what the linear term could not. It leaves cheap outage hours
alone and adds 13 EUR/MWh of accuracy where the price spikes. Normal hours
are unchanged (22.97). It is better in 6 of the 7 outage months, e.g.
2025-03: 24.98 → 21.95. It is better at every lead day (D+1 23.06 → 22.42).
The decision band is neutral (predicted 0–20: 9.45 → 9.55).

**Sensitivity to the gate**, chosen from the earlier regime split, so
check for selection:

| gate mid / width | 40 / 15 | 60 / 30 | 60 / 15 | 80 / 15 |
|---|--:|--:|--:|--:|
| MAE (P) | 24.33 | 24.27 | 24.09 | 24.01 |
| vs no nuclear (24.69) | +1.5 % | +1.7 % | +2.4 % | +2.8 % |

Every setting beats both the linear term and no nuclear term. The gain
grows as the gate gets sharper and higher, so the effect is real, not a
tuned point. Fix the gate before shipping (60/15 or 80/15) and don't tune
it further on this window.

## Annual basis: Fourier vs smoothed week bins

Results: `exp_weather_free_l1_fourier.json`. The annual component (P_week)
is replaced by a K-harmonic Fourier series, fitted in the same order
(after P_hour, P_day), on the best configuration (weather-free, capacity,
gated nuclear, persistence). `fKw` is evaluated at the 53 week-bin centres
(still a `P_week[53]`, so deployable). `fKd` is continuous in day of year
(needs runtime code). On synthetic data both recover a known curve; s9
attenuates the curve's amplitude (13.9 vs true 15.2), Fourier does not.

| annual basis | MAE | p90+ | annual sd | replication | vs s9 (DM t) | months better than s9 |
|---|--:|--:|--:|--:|--:|--:|
| **53 bins, circular smooth 9** | **24.09** | **64.87** | 12.18 | 0.768 | — | — |
| Fourier K=2, week bins | 24.28 | 65.02 | 13.51 | **0.872** | −0.19 (−2.11) | 9/29 |
| Fourier K=3, week bins | 24.30 | 65.09 | 14.01 | 0.641 | −0.21 (−2.65) | 14/29 |
| Fourier K=4, week bins | 24.37 | 65.29 | 14.16 | 0.646 | — | — |
| Fourier K=6, week bins | 24.77 | 65.78 | 14.90 | 0.609 | −0.68 (−3.66) | 8/29 |
| Fourier K=3, continuous | 24.24 | 64.93 | 14.26 | 0.653 | −0.16 (−1.95) | 15/29 |
| Fourier K=4, continuous | 24.33 | 65.08 | 14.33 | 0.655 | −0.24 (−2.46) | 10/29 |

**Rejected: every Fourier basis is worse than s9, significantly so.**

- **More harmonics is worse** (K=2 → 6: 24.28 → 24.77). The annual curve
  needs *less* freedom, not a different shape family.
- **The losses sit around New Year.** By ISO week, s9 beats the K=3
  continuous series most in weeks 51–3 (by 1.3–2.2 EUR/MWh). The
  Christmas–New Year structure is sharp and local, which a low-order
  series cannot follow but smoothed bins can. Fourier wins slightly in
  midsummer (weeks 16–30, up to 1.0).
- **Shrinkage is part of why s9 wins.** s9 has the smallest annual
  amplitude (12.2 vs 13.5–14.9). Attenuating the calendar curve and
  leaving the rest to L2 and the bias corrector forecasts better than a
  faithful smooth curve. Replication doesn't predict MAE here: K=2
  replicates best (0.872) and still loses.
- Continuous vs week bins: +0.05 MAE for continuous (t +2.74). Real but
  too small to justify a runtime change.

**Keep `circular_smooth(P_week, 9)`.** It already exists in SPP's
`seasonal_decomposition`, so it is the deployable choice.

## Intraday profile per day type

Results: `exp_weather_free_l1_daytype.json`. SPP's L1 has a single
24-hour `P_hour` (on UTC hour) shared by every day. `P_day` and the L2
workday/holiday flags only move the whole day up or down. So the weekend
forecast had the weekday shape by construction: a morning peak the market
doesn't have, and too little evening peak. The variant replaces `P_hour`
with one profile per day type (workday / Saturday / Sunday + public
holiday, on the local calendar). It is fitted first, then `P_day` and the
s9 `P_week` on the residual.

| intraday profile | MAE | p90+ | vs single P_hour (DM t) | months better |
|---|--:|--:|--:|--:|
| single, UTC hour (SPP today) | 24.09 | 64.87 | — | — |
| single, local hour (DST only) | 24.06 | 64.84 | −0.03 (+2.45) | 21/29 |
| per day type, UTC hour | 23.74 | 63.70 | −0.36 (+5.54) | 23/29 |
| **per day type, local hour** | **23.71** | **63.56** | **−0.39 (+5.73)** | **23/29** |
| (on RAW: per day type, local) | 30.23 vs 30.52 | | −0.30 (+3.29) | 17/29 |

The day type is the gain; local hour adds a little on top (+0.04, t +2.17).
It improves every day type, Sundays and holidays most (19.51 → 18.52), and
also workdays (26.00 → 25.75), since their profile no longer averages in
weekends. The gated nuclear coefficient is unchanged (23.0).

Intraday shape (each day's mean removed; morning = 07–09 minus 02–04
local, evening = 17–19 minus 12–14):

| | morning | evening | shape MAE |
|---|--:|--:|--:|
| **Saturday, all** — actual | +7.7 | +19.0 | |
| single P_hour | +24.0 | +14.7 | 14.23 |
| per day type | **+7.0** | **+18.6** | **13.68** |
| **Sunday/holiday, all** — actual | +5.5 | +17.3 | |
| single P_hour | +27.2 | +11.9 | 13.50 |
| per day type | **+6.4** | **+16.7** | **12.29** |
| **Sunday/holiday, day mean ≥ 40** — actual | +11.9 | +34.0 | |
| single P_hour | +48.7 | +13.3 | 21.29 |
| per day type | +21.9 | +20.3 | 18.30 |
| **Workday, day mean ≥ 40** — actual | +85.4 | +21.1 | |
| single P_hour | +52.5 | +16.9 | 24.75 |
| per day type | +63.2 | +14.7 | 23.99 |

**Where the weekend dual peak came from.** Decomposed on all weekend and
holiday days (local hour, day mean removed; morning = 07–09 minus 02–04):

| weekend morning peak | single P_hour | per day type |
|---|--:|--:|
| actual | +6.5 | +6.5 |
| seasonal layer + L2, before the corrector | **+20.5** | +4.5 |
| added by the per-hour bias corrector | **+5.3** | +2.2 |
| final forecast | +25.8 | **+6.6** |

1. **The shared `P_hour` (about 80 % of it).** One 24-hour profile is
   fitted over all days, and about 70 % of the hours are workdays. So the
   profile is essentially the workday shape, and weekends inherit its
   morning peak. Nothing else in the model can remove it: `P_day`,
   `is_workday` and `is_holiday` only shift the daily level, and the
   lagged inputs are lagged 168 h, so they come from the same weekday.
2. **The bias corrector amplifies it (about 20 %).** It keeps one
   correction per UTC hour, shared by all days. The single-profile model
   under-forecasts the *workday* morning peak (+33 vs actual +49), so the
   corrector learns to push 07–09 up by about 3 EUR/MWh, and it pushes
   weekends up by the same amount.

With per-day-type profiles the workday morning is already right (+45 vs
+49), so the corrector's morning push shrinks to +2.2. The weekend shape
then matches: morning +6.6 vs +6.5, evening +17.6 vs +18.0. The dual-peak
artefact is explained and removed.

**The phantom weekend morning peak is gone on average**, and the evening
peak matches on all weekends. **What remains is amplitude, not shape.** On
expensive days the real profile is much deeper (weekend evening +34–40,
workday morning +85) than an additive profile averaged over cheap and
expensive days can give (+20 and +63). The intraday swing scales with the
price level, so the next form to test is a profile that scales with the
level, e.g. `profile × f(daily level)`.

## Level-scaled intraday swing

Results: `exp_weather_free_l1_level.json`. A second stage on top of the
day-type model:

    price += β · s(t) · (ℓ(t) − ℓ̄) / ℓ̄

where `s` is the day-type profile with each profile's daily mean removed,
`ℓ` is the local-day mean of the model's *own forecast* with `s` removed
(so partial days in the horizon are fine, and it is causal), and `ℓ̄` is
the training mean price. β is fitted on the training residual of the
finished model. On synthetic data it recovers β = 0.98 (true 1.0).

| variant | MAE | p90+ | vs day type (DM t) | months better |
|---|--:|--:|--:|--:|
| day type, no scaling | 23.71 | 63.56 | — | — |
| **+ one β** | **23.44** | **61.25** | **−0.26 (+4.13)** | 18/29 |
| + β per day type | 23.51 | 61.24 | −0.20 (+3.16) | 16/29 |

One β wins over three (per day type worse by 0.07, t −5.09). β is stable
across the monthly refits: 0.59–0.74, last 0.65. So the swing grows by
about 65 % of the relative level change: a day at twice the mean price
gets 1.65× the profile, and a free day gets 0.35×.

Intraday amplitude (max − min of the mean profile, day mean removed):

| day | actual | day type | + level scaling |
|---|--:|--:|--:|
| workday, cheap (mean < 20) | 12.9 | 35.6 | **19.7** |
| workday, expensive (≥ 60) | 112.7 | 78.6 | **94.1** |
| Saturday, expensive | 65.5 | 35.4 | 36.2 |
| Sunday/holiday, expensive | 59.5 | 49.0 | 49.9 |

- **On workdays it works as intended.** Cheap days flatten (morning peak
  +27.9 → +14.6, actual +9.9) and expensive days deepen (+66.6 → +79.3,
  actual +95.6).
- **On weekends it barely moves the amplitude.** An expensive weekend
  doesn't have a bigger version of the average weekend shape; it has a
  different one. The evening peak dominates (Saturday evening actual
  +40.2, model +22.1). That is a shape change with level, which a scaled
  profile cannot express. The per-day-type β agrees: 0.70 workday, 0.34
  Saturday, 0.08 Sunday.

**Trade-offs** (MAE by actual price band): ≥ 120 improves 61.64 → 59.53;
0–20 improves 16.78 → 16.23; but **60–120 is worse, 24.88 → 26.19**, and
negative prices slightly worse (11.32 → 11.59). The decision band
(predicted 0–20) is slightly worse: 9.29 → 9.63, bias −1.28 → −0.98. The
net gain is real, but it isn't uniform. Weigh the 60–120 regression
before shipping.

## Level-blended day-type profiles

Results: `exp_weather_free_l1_blend.json`. Instead of scaling one shape,
the second stage learns a separate day-type profile at each price anchor
and blends them by the day's forecast level ℓ, with piecewise-linear
weights:

    price = p_full − s(t) + Σ_k w_k(ℓ) · prof_k[day type, local hour]

Each anchor profile has its daily mean removed. The fit is a ridge (λ 10)
on the training residual. Level scaling is the special case where every
anchor shares one shape. On synthetic data with a flat cheap shape and an
evening peak on expensive days, it recovers both (cheap amplitude 1–3,
true 0; expensive 33–39, true ~40).

| variant | MAE | p90+ | vs level scaling (DM t) | months better |
|---|--:|--:|--:|--:|
| day type only | 23.71 | 63.56 | — | — |
| level scaling (one β) | 23.44 | 61.25 | — | — |
| blend, 2 anchors (20, 80) | 23.42 | 61.60 | −0.03 (+1.14) | 16/29 |
| **blend, 3 anchors (10, 45, 100)** | **23.35** | 61.71 | **−0.09 (+2.32)** | 17/29 |

MAE by actual price band:

| band | day type | level scaling | blend 3 |
|---|--:|--:|--:|
| < 0 | 11.32 | 11.59 | **11.30** |
| 0–20 | 16.78 | 16.23 | **16.19** |
| 20–60 | 21.10 | 20.87 | **20.49** |
| 60–120 | **24.88** | 26.19 | 26.14 |
| ≥ 120 | 61.64 | **59.53** | 59.99 |
| decision band (predicted 0–20) | **9.29** | 9.63 | 9.40 |

- **The blend is a small, consistent step over level scaling.** It wins
  every band below 60 EUR/MWh, recovers the negative-price band, and
  narrows the decision-band loss (9.63 → 9.40, against 9.29 without any
  level term).
- **It does not fix the 60–120 regression.** Both level-based forms lose
  about 1.3 there compared with day type alone.
- **It does not fix the expensive-weekend evening peak** (Saturday
  evening: blend +20.3, actual +40.2).

**Why the expensive-weekend evening peak is not learnable as a calendar
shape:**

| weekend days with mean ≥ 60 | days | evening vs midday | winter share |
|---|--:|--:|--:|
| first training window (2023-01 … 2024-06) | **42** | +23.3 | 76 % |
| eval period (2024-07 … 2026-10) | 43 | **+37.1** | 60 % |

1. **Too few examples.** The first monthly refit has 42 expensive weekend
   days to learn 24-hour shapes from, so the ridge shrinks them.
2. **The shape is not stationary.** The evening-vs-midday contrast grew
   from +23 to +37. That is consistent with growing solar capacity
   deepening the midday dip, which a calendar profile can't anticipate.
3. **It's mostly day-specific.** Across expensive weekend days the
   evening peak has sd 44.6 around a mean of 39.0. Its correlation with
   the day's level is only 0.27. The forecast level is also short on these
   days (78.9 vs actual 88.5), so the blend leans on the mid anchor.

What remains belongs to the hourly drivers (solar at midday, wind and
demand at the evening ramp), not to a calendar or level profile.

## Full results (main run, sustained nuclear measure)

| variant | MAE | raw MAE | bias | p90+ | 0–20 (act) | outage | normal | \|monthly bias\| | vs RAW | DM t |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| RAW | 30.52 | 30.65 | −0.64 | 75.95 | 24.07 | 34.44 | 29.38 | 8.88 | — | — |
| RAW+nuc\|P | 30.44 | 30.42 | −0.54 | 75.22 | 24.01 | 34.72 | 29.20 | 8.76 | +0.27 % | +1.03 |
| W | 27.82 | 28.24 | −0.80 | 72.50 | 21.55 | 31.98 | 26.62 | 8.20 | +8.83 % | +5.63 |
| WN+nuc\|P | 27.69 | 28.18 | −0.70 | 71.45 | 21.44 | 32.07 | 26.42 | 7.74 | +9.28 % | +5.47 |
| W_cap | 26.94 | 27.01 | −0.91 | 70.24 | 19.96 | 30.65 | 25.86 | 8.10 | +11.73 % | +6.91 |
| W_s5 | 25.89 | 26.43 | −0.89 | 70.13 | 19.43 | 31.65 | 24.22 | 7.28 | +15.17 % | +5.03 |
| W_cap_s5 | 25.05 | 25.28 | −1.07 | 67.80 | 18.10 | 30.24 | 23.54 | 7.23 | +17.93 % | +5.86 |
| WN+nuc_cap_s5\|P | 24.85 | 25.42 | −0.95 | 67.08 | 17.92 | 30.34 | 23.27 | 6.96 | +18.56 % | +6.01 |
| W_cap_s9 | 24.69 | 24.79 | −1.07 | 67.23 | 17.86 | 29.54 | 23.29 | 7.03 | +19.09 % | +6.13 |
| WN+nuc_cap_s9\|P | 24.50 | 24.98 | −0.94 | 66.49 | 17.64 | 29.79 | 22.97 | 6.65 | +19.73 % | +6.31 |

Controls: RAW_s5 26.24 (+14.0 %), RAW_s9 25.91 (+15.1 %), RAW_cap 29.35
(+3.8 %), RAW_cap_s9 24.96 (+18.2 %), W_cap_s13 24.84 (+18.6 %).

By lead day, the gain grows with horizon: RAW 26.67 → 39.75 from D+1 to
D+8, W_cap_s9 23.06 → 31.67. By season, winter gains most (38.05 →
28.64); summer gains least (22.15 → 20.12). In the decision band (0–20
*predicted*), MAE falls 12.25 → 9.45 and bias −5.13 → −1.58. Unlike
HA-SPP's result, this band improves.

## Protocol and caveats

- Daily origins at 06:00 UTC, 170 h horizon, 852 origins, 144,644 scored
  hours, eval 2024-07 … 2026-11-02. Monthly refit on data strictly before
  the scored month, training from 2023-01-01.
- SPP's `seasonal_decomposition`, softplus floor and `PerHourBiasCorrector`
  are used. The corrector is updated causally with each origin's 1–24 h
  forecasts. Neighbours are lagged 168 h. `Y_fi_lag168` is used only where
  already published, and is zero otherwise.
- **RAW is a monthly refit of SPP's structure, not the shipped artifact.**
  The absolute MAE is not comparable with any other protocol; only
  within-run differences count.
- **No L3 AR term in any arm.** **Weather is the store's historical
  forecast**, not the forecast available at each origin. This flatters
  long leads equally in every arm.
- The smoothing width was chosen on the eval window (s5/s9/s13 tried).
  The plateau s9 ≈ s13 keeps the selection effect small.
- Data: the only local store that runs to 2026-11-02, built from the same
  sources as SPP's `data_store` manifest. SPP's own store ends 2026-08-12
  and is not on disk here, so refresh it before a production retrain.
- Capacity-aware variants use capacity at the origin, held over the
  horizon.

## Next measurements

1. ~~State-dependent nuclear modulation~~ — done; the price gate wins
   (section above). Open: the ≥ 120 EUR/MWh outage tail still carries a
   −75 bias, and no winter outage exists to validate cold behaviour.
2. ~~Smoother annual basis~~ — done; Fourier is rejected and s9 stays
   (section above). Not tried: s9 bins with the holiday weeks 51–1 left
   unsmoothed.
3. ~~Level-scaled intraday profile~~ — done; +1.1 % (section above).
   The level-blended profiles were tested too: +0.4 % more, but they fix
   neither the 60–120 band nor the expensive-weekend evening peak, which is
   day-specific (section "Level-blended day-type profiles").
4. **Production-faithful check**: score the shipped artifact on the same
   rows, and an arm with `Y_fi_lag168 = 0` as the coordinator sends it.
