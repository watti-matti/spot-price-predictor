# The whole-fleet weakness is not the blend, and v2.21.0 already fixes most of it

**Result: v2.20.0's 11 % regression in the whole-fleet state is the
weather-free handover, not the level blend or the day-type profiles —
both of which earn their place even there. v2.21.0's neighbour-wind
features recover it (69.43 → 62.26, level with the old baseline). What
is left is a cold non-linearity the ridge's linear temperature term
cannot reach.**

Study: `studies/exp_whole_state_attribution.py` ·
data: `studies/results/exp_whole_state_attribution.json` ·
guard: `tests/test_whole_state_attribution.py`

## The question

`exp_nuclear_state_split.py` showed that on the 2026-11-03 … 12-08
holdout (29 origins, 4,930 identical hours, store snapshot
`153582ded1bf60d0`) the released model loses ground in exactly the state
where the nuclear gate is **provably inert** — suppressing the measured
deficit there changes the MAE by less than 0.01 EUR/MWh:

| state | hours | v2.17.1 | v2.20.0 | |
|---|---|---|---|---|
| short >0.8 GW | 3,570 | 36.93 | **32.15** | +12.9 % |
| whole <0.3 GW | 850 | **62.51** | 69.43 | −11.1 % |

With the gate contributing nothing, the loss had to be in one of the
other three things v2.20.0 changed: the level blend, the day-type
intraday profiles, or the weather-free L1.

## First: the whole-fleet state is the cold snap, not a well-supplied lull

This inverts the natural reading of the split. The whole-fleet origins
are Nov 19–26, and they are the **most expensive** hours in the holdout:

| segment | FI | SE1 | SE3 | wind | temp | nuclear max24 |
|---|---|---|---|---|---|---|
| to Nov 17 (short) | 64.33 | 29.96 | 165.09 | 7.91 m/s | +3.61 °C | 2,648 MW |
| Nov 19–26 (**whole**) | **104.69** | 84.42 | 181.74 | 6.97 m/s | **−0.82 °C** | 3,931 MW |
| Nov 27 – Dec 8 (short) | 58.96 | 38.35 | 168.94 | 7.76 m/s | +1.08 °C | 2,780 MW |

The fleet was whole *and* the price was high, because the driver was a
cold spell with below-average wind. Over the whole state's 850 hours the
actual averaged **124.70 EUR/MWh** against the short state's 66.17.

That also explains the `nuc=const` anomaly the split flagged: a
deliberately wrong 1.55 GW constant deficit scored 22 % better in the
whole state because it supplied a level the model was missing. It was
not evidence about nuclear at all.

## Part A — the ablation clears both suspects

Whole state, 850 h, actual mean 124.70. `no-blend` suppresses
`intraday_blend`; `flat-dt` collapses `P_hour_dt` to one shared profile.

| arm | MAE | bias | p90+ | vs base | vs shipped | &#124;level err&#124; | &#124;shape err&#124; |
|---|---|---|---|---|---|---|---|
| v2.17.1 baseline | **62.51** | −51.37 | 198.88 | +0.00 % | +9.96 % | 59.35 | 24.72 |
| v2.20.0 shipped | 69.43 | −67.30 | 198.75 | −11.06 % | +0.00 % | 68.86 | **20.01** |
| no-blend | 69.85 | −67.32 | 205.76 | −11.74 % | **−0.61 %** | 68.99 | 21.67 |
| flat-dt | 76.25 | −75.20 | 215.95 | −21.97 % | **−9.83 %** | 75.80 | 20.92 |
| no-blend+flat-dt | 76.67 | −75.26 | 227.32 | −22.64 % | −10.43 % | 75.98 | 25.02 |

- **Removing either component makes the whole state worse**, by 0.6 %
  and 9.8 % respectively. Neither is the cause; both pay their way in
  the very regime where the model regresses.
- The error there is **level, not shape**: 68.86 of the 69.43 is the
  daily offset, and only 20.01 is within-day shape — where v2.20.0 is
  *better* than the baseline's 24.72. The new shape machinery works.
- The blend could not have been the answer in any case. Its profiles are
  mean-zero across each day and the shape it replaces is mean-zero too,
  so it moves intraday shape and never a daily level. The table makes
  that visible instead of asserting it.

The blend ablation is exact — the blend is applied after the ridge and
the nuclear term, so suppressing it undoes precisely its contribution.
The day-type ablation is **inference-time only**: the ridge was fitted
against the full L1, so `flat-dt` measures what the day-type shape
contributes as applied, not what a model refitted without it would do.

## Part B — the weather-free handover is the mechanism

Going weather-free is a trade. L1 is fitted on `price − W`, so the
seasonal baseline sheds the historical average weather contribution and
the ridge is supposed to put the forecast's own `W` back. Mean
contribution per hour in the whole state (wind 6.86 m/s, temp −2.07 °C):

| arm | L1 | wind | solar | temp | other | total | actual |
|---|---|---|---|---|---|---|---|
| v2.17.1 | 67.44 | −2.32 | −0.22 | +4.64 | 3.79 | 73.33 | 124.70 |
| v2.20.0 | 54.09 | −8.76 | −0.13 | +7.02 | 4.84 | 57.05 | 124.70 |

**L1 shed 13.36 EUR/MWh; the ridge's weather block gave back −3.97 — it
took more off. Net shortfall 17.33 EUR/MWh**, which is the whole of the
15.93 gap between the two forecasts.

The amplified temperature coefficient (−2.412 → −3.649 per °C) does
pull its weight: +7.02 against +4.64 in a cold period. The amplified
wind response swamps it: −8.76 against −2.32, at a wind speed *below*
the window average. The trade is not balanced in a cold, moderate-wind
regime — which is exactly the whole-fleet state.

## Part C — v2.21.0 closes most of it

Same holdout, same baseline, the worktree's unreleased v2.21.0
(neighbour wind at SE-north, SE-south and EE):

| state | hours | v2.17.1 | v2.20.0 | v2.21.0 | v2.21.0 p90+ | handover shortfall |
|---|---|---|---|---|---|---|
| whole | 850 | 62.51 | 69.43 (−11.1 %) | **62.26 (+0.4 %)** | 177.56 | −17.33 → **−12.34** |
| short | 3,570 | 36.93 | 32.15 (+13.0 %) | **30.43 (+17.6 %)** | 94.80 | −19.67 → −12.47 |
| all | 4,930 | 42.93 | 40.24 (+6.3 %) | **37.15 (+13.5 %)** | −19.58 → −12.88 | |

The neighbour-wind features let the ridge return the level instead of
only subtracting it: the whole state's weather block goes from −3.97 to
+0.28 and the shortfall from 17.33 to 12.34. **The regression is gone —
v2.21.0 is level with the old baseline in the whole state while beating
it by 17.6 % where the fleet is short, and the p90+ error there falls
from 198.75 to 177.56.** The ablation verdict is unchanged under
v2.21.0: removing the blend costs 0.8 %, flattening the day type 10.9 %.

## What is still missing: a non-linear cold response

v2.21.0 still under-forecasts the whole state by 59.90 EUR/MWh. The
residual is not linear in temperature:

| temp bin | hours | under-forecast | actual |
|---|---|---|---|
| (−8, −5] | 255 | **+93.47** | 214.07 |
| (−5, −2] | 306 | **+88.37** | 169.41 |
| (−2, 0] | 739 | +14.02 | 57.25 |
| (0, +2] | 963 | +9.84 | 55.98 |
| (+2, +5] | 2,217 | +18.08 | 81.38 |
| (+5, +8] | 450 | −2.37 | 15.63 |

HAC(168) on that residual — lag 168 because the hourly error of a 170 h
forecast is autocorrelated across the whole week:

| model | R² | |
|---|---|---|
| temp, linear as the ridge has it | 0.158 | |
| **+ cold knot below −2 °C** | **0.197** | knot +14.11 EUR/MWh per °C, t +4.81 |
| SE3 same-hour level | 0.199 | **not causal** — unknown at the gate |
| SE3 lag168 (already a ridge feature) | 0.002 | t +0.72 — carries nothing |
| cold knot + SE3 lag168 | 0.204 | knot survives at t +4.41, SE3 lag t +1.54 |

Two readings, and they matter differently:

- **The cold knot needs only a temperature forecast**, which the
  pipeline already receives. A linear term cannot produce a +90 EUR/MWh
  response below −2 °C no matter what its coefficient is.
- **The regional-scarcity story needs an SE3 *forecast*.** The
  same-hour level explains as much as the cold knot, but it is not
  available at the 12:45 CET gate, and the lag-168 version the ridge
  already has explains nothing (R² 0.002). That is the same conclusion
  the FI–SE1 work reached from the other direction, and it is why the
  v2.22.0 term is built on an SE1 *forecast* rather than on a lag.

### The limit on Part C, stated plainly

The 561 hours below −2 °C are **one cold spell: five consecutive
calendar days**, Nov 24–28, across 11 origins. All five days
under-forecast (+31, +66, +163, +77, +33 EUR/MWh) and they carry 46 % of
the holdout's total under-forecast on 11 % of its hours — but HAC
cannot repair the fact that this is a single weather event.

**This is grounds for fitting a cold term on the full five-year history,
where cold spells are many. It is not grounds for shipping one.** The
knot at −2 °C is read off this window's bend and would have to be chosen
out of sample.

## Reproducing

    python studies/exp_whole_state_attribution.py
    python studies/exp_whole_state_attribution.py \
        --data-dir ../../custom_components/spot_price_predictor/data

The default attributes whatever artifacts the checkout ships (v2.21.0 in
this worktree); `--data-dir` pointed at the main checkout reproduces the
released v2.20.0 figures above. `--baseline <ref>` chooses the
comparison generation (default `8e086e9`, the artifact v2.19.0 shipped).
Each generation is paired with its own seasonal artifact — v2.17.1 has
53 weekly bin means where v2.20+ carry `P_hour_dt` — so mixing them
cannot happen by accident.
