# Weather-independent seasonality — findings

Measured 2026-10 … 2026-11 in the predecessor repository, against the
v2.17.1 model this repository currently ships. **Nothing here is
implemented in this repository yet.** It is written down so the result
survives the move and does not have to be rediscovered.

Every figure below comes from the honest protocol: origin 06:00 UTC
daily (before the 12:45 CET day-ahead gate), 170 h horizon, L1 and L2
refit monthly on data strictly before the scored month, identical scored
rows across arms, softplus floor at −5. Significance is
Diebold–Mariano with the loss differential collapsed to one observation
per origin day and a Bartlett HAC(7) kernel — hourly price errors
autocorrelate 0.920 at lag 1 and consecutive 170 h forecasts overlap by
seven days, so an iid test would call almost anything significant.

---

## 1. The defect: the weekly seasonal profile is largely fitted noise

The FI price annual cycle is estimated as 53 week-of-year bin **means**,
unsmoothed, from 2023-01.

| test | result |
|---|---|
| Fit on {2023, 2025} vs {2024, 2026}, correlate the fitted hourly curves | **corr 0.544** |
| Shift in one week bin from excising a single nuclear outage (2025-02-28 … 05-04, 1540 h, mean deficit 1759 MW) | up to **14.28 EUR/MWh** |
| Out-of-sample minus in-sample residual sd (overfit gap) | **+7.94 EUR/MWh** — the worst of every variant tested |

About half of what the model encodes as weekly seasonality does not
reproduce on different years, and it is then applied to every future
year.

Support is the reason. There are 504–672 hours per week bin but only
**3–4 distinct years** (45 bins have 4, seven have 3).

Note the asymmetry in the shipped artifact: `P_week` **is** circular-
smoothed for the weather inputs (wind 7, solar 7, temp 9, cloud 7) on
2018+ data, and **is not** smoothed for the price inputs on 2023+ data.
The series with the fewest effective observations and the most regime
noise is the only one left raw.

## 2. The cause is weather, and it is quantified

The L2 weather features are deviations from their own climatologies, so
pooled over many years they average to zero inside a week bin. With only
3–4 years they do not. With the wind coefficient at −98.82:

```
weather contribution W = Σ coef × Y_weather    sd 29.93 EUR/MWh
  per (bin, YEAR) mean of W                    sd 17.66
  => contamination of a 4-year bin mean         8.83 EUR/MWh
P_week signal sd                               22.66
  => ~39 % of the apparent weekly amplitude is weather noise
```

Whatever the wind happened to do in week 37 of 2024 is being applied to
every future week 37.

## 3. Capacity-blindness is a prerequisite, not a refinement

`_sigmoid_turbine_rho` is a 0–1 power-curve fraction and
`_solar_effective` is W/m². Neither sees installed capacity —
`wind_capacity_mw` / `solar_capacity_mw` appear nowhere in the inference
closure — while the fleet grew:

```
wind  2023-H1  5551 MW -> 2026-H2  9471 MW   +70.6 %
solar 2023-H1   664 MW -> 2026-H2  1956 MW  +194.6 %
```

The same feature value meant **1.71×** the megawatts by the end of the
window, so one fitted coefficient has to average over that.

Consequence: subtracting a capacity-blind weather contribution from
history is mis-scaled by up to ~71 % at the window edges, leaving a
*trending* residual that the per-year bins re-absorb. That reshapes the
contamination instead of removing it. **The capacity scaling has to come
first.**

## 4. What worked

Two coupled changes:

1. **Capacity-aware physics features** — GW of potential generation:
   power-curve fraction × installed wind capacity, and irradiance
   normalised to standard test conditions × installed PV capacity. The
   coefficients become physically readable: wind **−11.77 EUR/MWh per
   GW** (from −98.82 per dimensionless fraction), solar **−4.81 per GW**
   (from −0.0248 per W/m²).
2. **Weather-independent L1** — the FI seasonal components fitted on
   `price − W`, with W the capacity-aware wind/solar/temperature
   contribution, iterated with L2 until the curve settles. Converges in
   3–5 iterations, final `max|Δseas|` 0.031 EUR/MWh against a 0.1
   tolerance.

Effect on the seasonal artifact itself:

| | before | after |
|---|--:|--:|
| FI `P_week` sd | 22.66 | **18.48** |
| FI `P_week` range | −39.2 … +64.9 | **−35.1 … +36.2** |
| Annual-curve replication | 0.544 | **0.767** |

Forecast effect, with the two contributions separated by a
freshness-only control (same training window, old estimator):

| framing | gain | notes |
|---|--:|---|
| Monthly refits, both arms | **+8.54 %** | DM t +7.08; out-of-sample by construction |
| Frozen artifacts, same training window | **+5.10 %** | isolates the estimator from retraining |
| Frozen vs the previously shipped artifact | +6.10 % | DM t +4.51, but see the caveat below |

**Use 5–8.5 % as the expected range.** The +6.10 % figure carries a
training-window asymmetry: the old artifact trained to 2026-06-26 and
the new one to 2026-11-02, against an eval window starting 2025-01, so
the new model saw more of the eval period in-sample.

Capacity scaling alone is worth +4.68 % (DM t +6.57); the weather-free
L1 adds roughly 3.9 points on top, and the two are near-additive.

### By season

| season | hours | mean price | before | after | gain |
|---|--:|--:|--:|--:|--:|
| winter Dec–Feb | 24,749 | 77.9 | 29.81 | 27.12 | **+9.01 %** |
| autumn Sep–Nov | 25,585 | 46.6 | 25.64 | 23.47 | +8.45 % |
| spring Mar–May | 31,266 | 40.6 | 24.90 | 23.92 | +3.91 % |
| summer Jun–Aug | 31,280 | 33.4 | 20.56 | 19.95 | +2.99 % |

The gain tracks the heating season — where the weather contamination of
the calendar bins is largest.

### By predicted price band

| band EUR/MWh | hours | before | after | gain |
|---|--:|--:|--:|--:|
| < 0 | 15,798 | 11.83 | 10.95 | +7.49 % |
| 0–20 | 18,456 | 9.63 | 10.34 | **−7.38 %** |
| 20–50 | 29,464 | 21.01 | 19.35 | +7.91 % |
| 50–100 | 34,985 | 34.38 | 32.19 | +6.35 % |
| 100–200 | 13,288 | 41.20 | 37.71 | +8.48 % |
| > 200 | 889 | 91.49 | 92.63 | **−1.24 %** |

Better at every lead day, and the gain widens with horizon (D+1 +4.9 %,
D+7 +7.6 %). Better in 20 of 23 months.

## 5. What it does not fix

- **The extreme tail is unchanged.** p90+ MAE 61.89 → 61.96, and the
  > 200 EUR/MWh band is ~1 % worse. The gain is broad-based across the
  bulk of the distribution, not concentrated in spikes.
- **Monthly bias is unchanged** (6.66 → 6.64). This is an accuracy gain,
  not a level-tracking fix.
- **The 0–20 band is ~7 % worse.** The model carries a −1.24 bias
  against +0.75, so it predicts low more readily. Small absolutely
  (9.63 → 10.34 EUR/MWh) but it is the band that decides battery charge
  windows.
- **Raw structural bias widens** to −5.46 EUR/MWh without the per-hour
  corrector, against −1.24 corrected. The 3-day-half-life corrector
  absorbs it, so expect the first fortnight after any deployment to look
  worse than the figures above.

## 6. What was tried and rejected — do not re-walk these

| candidate | result |
|---|---|
| **Trimmed mean across years** for `P_week` (drop min and max of the 4–5 yearly realisations) | **−0.08 %, DM t −0.09.** Statistically well motivated, but the weather removal already takes out the contamination it targets. Note: *not* the same as the bin-median test done earlier, which was a median over all ~840 hours in a bin and so still mixes years. |
| **Zero-weighting nuclear service breaks** in training (the 29.2 % of hours with a ≥1000 MW deficit) | **−2.22 %.** Costs training data and buys nothing. |
| **Monthly (12-bin) annual term** | Replication 0.696 — better than raw weekly, worse than smoothed weekly or Fourier. Twelve hard bins also put a discontinuity at each month boundary where the driver is continuous. |
| **Temperature-decile annual term** | Best out-of-sample residual sd (61.39 vs 67.70) and replication 0.881, but confounded: L2 already carries `Y_temp`, and it would couple L1 to a weather input at runtime. Untested end-to-end. |
| **Circular smoothing of `P_week`** (width 9) | Replication 0.821 and needs *no* schema change — `fit_components` already accepts `smooth=`. The cheapest partial fix if the full change is unwanted. |
| **asinh variance-stabilising transform** on the weather-free baseline | Rejected. See below. |

### The asinh VST, measured twice and rejected

Re-opened specifically because the weather-free change left the tail
untouched, and tested on two eval windows. `p90+` averages the top 10 %
of actual prices and `p95+` the top 5 %; equal-sized sets, so the 90–95
band mean is exactly `2·p90 − p95`:

| | eval 2025-01 | eval 2024-07 |
|---|---|---|
| MAE vs baseline | +3.23 % (t +2.53) | +4.18 % (t +2.79) |
| MSE | t +1.17 | t +1.26 |
| 90–95 band | 41.09 → 46.84 **−14.0 %** | 42.64 → 49.48 **−16.0 %** |
| > 95 band | 92.47 → 88.04 +4.8 % | 97.34 → 94.98 +2.4 % |
| **top 10 % net** | 66.78 → 67.44 **−1.0 %** | 69.99 → 72.23 **−3.2 %** |

It makes the 90–95 band 14–16 % worse to make the top 5 % 2–5 % better.
Those bands hold the same number of hours, so the top decile is **net
worse on both windows**. "Tail narrowing" was the reason to reopen it;
measured properly the tail is redistributed at a loss. The MAE gain is
real but comes from the bulk, which is why MSE stays insignificant.

**One durable result to keep from that work:** the inverse transform
needs the Jensen correction. `E[sinh X] = exp(s²/2)·sinh(mu)` for
`X ~ N(mu, s²)`, with `s²` the transformed-space residual variance on
train only (≈0.41–0.45, factor ≈1.23–1.25). Without it the naive `sinh`
inverse carries a −6 to −8 EUR/MWh bias and actively damages the tail it
is meant to fix. The closed form was Monte-Carlo verified to 0.13 %
before use.

## 7. Methodological traps found while measuring this

These cost real time and two of them inverted a conclusion. Worth
reading before running any comparison in this repository.

- **A leak flatters the better estimator, so it corrupts the RANKING,
  not just the levels.** The seasonal study initially fitted L1 on the
  whole frame instead of the training slice. Under the leak the trimmed
  mean looked worth +6.73 %; leak-free it is −0.08 %. The tell was every
  pre-declared criterion passing at once. Check that every `fit_*` call
  takes a training mask.
- **Comparing a model against itself reports a flat 0 %.** After
  promoting a candidate into `data/`, a comparison script still pointing
  at `data/` for the "before" arm reported +0.00 % in every bucket. Pin
  the previous artifacts to a separate path and hash-check that two
  configurations are not byte-identical.
- **A feature-scale change must be mirrored in the harness.** Capacity
  scaling made `backtest_harness` build blind features against scaled
  coefficients and diverge from `Pipeline.compute_forecast` by 113.9
  EUR/MWh. The parity test caught it. Its sliced-exec namespace also
  needs any new module constant supplied explicitly.
- **`p90+` alone is not a tail metric.** It averaged away a 15 %
  degradation in the 90–95 band. Report the bands separately.
- **A recursive bias corrector must be fed causally.** Feeding it every
  actual in the 170 h horizon at the origin lets the next origin learn
  from a week of future; it flattered MAE by ~3 EUR/MWh. Flush pairs
  only once their hour has elapsed, and enqueue only the freshest 24 h —
  the pairing the coordinator actually reconciles.
- **Report raw L1+L2 beside the corrected series.** The corrector
  removes offsets without explaining dynamics, so a result that appears
  only after correction is an offset, not a model improvement.

## 8. If this is implemented here

The change is confined to how the bins are *estimated* plus the feature
scaling; the artifact schema stays `P_hour[24] + P_day[7] +
P_week[53]`, so `compute_seasonal_part` and the L1 runtime
reconstruction are untouched.

What it does touch: `pipeline.py` (scale the two physics features,
gated on a `capacity_scaled` flag in the spike artifact so an older
artifact runs the previous path unchanged), `const.py` and
`api_client.py` (Fingrid datasets **267** installed PV capacity and
**268** wind capacity used in the forecast), the spike artifact
(`physics_seasonal` refitted on the rescaled series, plus a
`capacity_reference` for fallback), and the trainer (the L1↔L2
backfitting).

Two requirements that are easy to get wrong:

- **A failed capacity fetch must omit the value, never write 0.0.** The
  pipeline falls back to the artifact's train-time `capacity_reference`,
  which reproduces the trained scaling. A zero nulls the wind and solar
  terms and reads as "no renewables installed".
- **Only the FI component changes.** The se1/se3/ee, wind, solar, temp,
  cloud and ghi_cs components stay byte-identical. Neighbour prices keep
  their full weather-dependent seasonality by design: there is no
  weather model for SE/EE, and the cross-border features consume their
  total level.

Any L1 or feature-scale change moves the model fingerprint, which
discards the per-hour bias corrector (~14 days to rewarm) and cold-starts
the DtACI fan chart (1–3 weeks).
