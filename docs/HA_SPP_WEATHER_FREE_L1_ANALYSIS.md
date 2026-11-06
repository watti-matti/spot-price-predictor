# What the HA-SPP weather-independent seasonality study means for SPP

Date: 2026-11-05. Scope: the HA-spot-price-predictor branch
`feat/weather-independent-seasonal` (its "v2.19.0", commit `ef6a974` and
the experiments around it), checked against this repository's model.
Nothing in SPP's forecast is changed by this document.

> **Scope decision (2026-11-05, owner).** Model capabilities are **not**
> moved from HA-SPP to SPP. The only learning carried over is the
> weather-independent seasonal data representation: fitting the FI L1 on
> price with the weather anomaly removed, plus the evidence in section 3.
> SPP implements this in its own way. Sections 5 and 6 list what HA-SPP
> did, as reference only, not as a porting plan.

## 1. Bottom line

1. **The forecast models are the same, not different.** SPP's inference
   code and all four shipped artifacts are byte-identical (line endings
   aside) to HA-SPP `main` (v2.18.1). The spike artifact is
   `v2.17.1/leakfree-holiday`, which is exactly the **baseline** the study
   measured against. The only differences in `custom_components/` are
   comments, URLs and the version string. So the study's "before" numbers
   apply to SPP directly, and its measured gain is a gain over SPP's model
   as it ships today.
2. **The core assumptions hold on SPP's own artifacts** (section 3). The
   seasonal curve really is contaminated by weather, the fleet really did
   grow ~1.7× (wind) and ~3× (solar), and removing the weather term
   really does make the annual curve more reproducible.
3. **One supporting assumption does not hold:** that scaling by
   installed capacity gives a *stable* per-GW coefficient. The per-GW wind
   effect falls as the fleet grows, and the per-GW solar effect is
   unstable. Capacity scaling over-corrects, so linear GW is not the final
   form.
4. **Prerequisites first.** SPP is missing four fixes made on that branch.
   Without them a retrain is unsafe or can't be measured (section 5).
5. **Version clash.** SPP is already published as v2.19.0, and HA-SPP's
   v2.19.0 is a different model. Ship the port as **v2.20.0** and don't
   reuse HA-SPP's release notes as they are.

## 2. Model comparison

| | SPP v2.19.0 (this repo) | HA-SPP `main` v2.18.1 | HA-SPP study "v2.19.0" |
|---|---|---|---|
| Inference code | — | identical | + capacity gate, Fingrid 267/268 |
| L1 FI seasonal | 53 week-bin means on raw price, 2023-01 … 2026-07 | identical | fitted on `price − W`, backfitted (5 iter) |
| FI `P_week` sd / range | 22.66 / −39.2 … +64.9 | identical | 18.48 / −35.1 … +36.2 |
| L2 wind feature | power-curve fraction 0–1, coef −98.82 | identical | GW potential, −11.77 /GW |
| L2 solar feature | W/m², coef −0.0253 | identical | GW potential, −4.81 /GW |
| Neighbour / weather L1s | — | identical | byte-identical (only `fi` changed) |
| Retrain trainer | `v2513_layer4_spike_model` (5-feature defect) | same | `build_fresh_spike_model` + validation |
| Study lag helper | `.shift(168)` (rows, not hours) | same | `lag_utils.lag_by_hours` |
| Data store end | 2026-08-12 | — | 2026-11-02 |

## 3. The study's assumptions, re-checked on SPP

Producer: `studies/verify_wfree_assumptions.py <repo> <data_store>`. It
uses SPP's shipped coefficients, SPP's `seasonal_decomposition`, and
SPP's FI L1 training window (2023-01-01 … 2026-07-15) on the study's
data store.

| # | Assumption / claim | Study | SPP check | Verdict |
|---|---|---|---|---|
| A1 | SPP model = study baseline | — | byte-identical code and artifacts | **holds** |
| A2 | Week bins have only 3–4 years of support | 45×4 y, 7×3 y | **29×4 y, 23×3 y** | **holds, and worse for SPP** — its window is 4 months shorter |
| A3 | Weather term W is large | sd 29.93 | sd 30.26 (wind 25.5, temp 10.6, solar 3.0) | **holds** |
| A3 | Per-(bin, year) mean of W | sd 17.66 | sd 17.64 | **reproduces** |
| A3 | Weather noise in the weekly curve | ~8.83 EUR/MWh ≈ 39 % (analytic) | **7.53 ≈ 33 %**, measured directly as the sd of the pooled bin means of W | **holds**; a little smaller when measured directly |
| A6 | "Weather anomalies average to zero in a bin" — the premise of the old design | implicitly assumed | pooled bin mean of W: sd 7.53, max \|·\| 27.2 | **false** at 3–4 years, which is the defect |
| A4 | Fleet growth | wind +70.6 %, solar +194.6 % | **wind +74 %, solar +226 %** over SPP's window | **holds** |
| A5 | Annual curve replicates better weather-free | 0.544 → 0.767 | **0.241 → 0.452** (split 2023+25 vs 2024+26) | **direction holds**; the level depends on the split, so quote the delta, not the level |
| A5 | P_week amplitude shrinks | 22.66 → 18.48 | 22.66 → 18.87 (single pass, no backfit) | **holds** |
| A7 | Capacity scaling gives a stationary per-GW coefficient | asserted (v2.19.0 notes) | wind/GW by year −15.5, −12.3, −11.4, −11.7; solar/GW −50, −18, −18, −22 | **does not hold.** Wind per GW shrinks ~25 % as the fleet grows; the fraction-based coefficient drifts ~20 % the other way. The study's own `exp_capacity_scaling` shows the same (−12.3 → −8.6 → −9.8). |

One clarification on wording: "weather-independent" really means **free
of weather anomalies**. W is built from deseasonalised weather (its own
P_hour + P_week climatology removed), so the *average* weather of a week,
such as the usual January cold, stays in L1. That is correct for
forecasting, but the L1 is not weather-independent in the strict sense.

## 4. Inconsistencies in the study to resolve before relying on it

1. **Capacity scaling on its own: +4.68 % or −0.14 %?**
   `exp_seasonal_robust_l1` reports `CAPW` at +4.68 % (DM t +6.57).
   `exp_capacity_scaling` reports the same idea (`CAP_BOTH`) at −0.14 %,
   with bias −8.7. That earlier result is why the handoff of 2026-10-16
   lists capacity-scaled proxies as "rejected — do not revisit". The two
   runs differ in eval window (2024-07+ vs 2025-07+), in whether the bias
   corrector is applied, and in training start. Which share of the +8.54 %
   comes from capacity and which from the weather-free L1 is not settled.
   The weather-free part is ≈ +3.9 pp in the one run that has both.
2. **The live path never sees capacity.** `api_client` fetches Fingrid
   267/268, but `coordinator.py` does not pass `wind_capacity_mw` /
   `solar_capacity_mw` to `compute_forecast`. So production always uses
   the frozen `capacity_reference` (9552.57 / 2073.8 MW). The release
   note's "tracks the build-out" is not wired up. This is harmless today
   and becomes a growing bias as the fleet grows (A4: +32 % PV in five
   months of 2026).
3. **Training-window asymmetry.** The headline +6.10 % compares a model
   trained to 2026-06 with one trained to 2026-11 over a window that
   overlaps both. The same-window figure is +5.10 %; the monthly-refit,
   out-of-sample figure is +8.54 %. Quote +5 … +8.5 %.
4. **Measured with `Y_fi_lag168`, served without it.** SPP's coordinator
   sets `Y_fi_lag168` to zero (`coordinator.py:1986`). The backfit
   recomputes the lag each iteration and the harness uses it. The gain is
   therefore measured on an input production never gets. This holds for
   both arms, so the comparison is fair, but the absolute MAE is optimistic.
5. **Known regressions:** the 0–20 EUR/MWh band is 7.4 % worse (the band
   that sets battery charge windows), the bias before correction goes to
   −5.46, and the > 200 tail is unchanged.

## 5. What SPP can take over

**Directly — the code is the same, so these port as they are:**

- The diagnosis and the measurement method: replication across disjoint
  years, the excision test, the contamination of the bin means.
  `exp_seasonal_parameterisation.py` and `exp_seasonal_robust_l1.py` run on
  SPP unchanged.
- The runtime gate design (`capacity_scaled` + `capacity_reference`,
  omit rather than zero on a failed fetch, refuse scaling without a
  reference). Back-compatible by construction.
- The `backtest_harness` gate fix and `test_harness_production_matches_pipeline`.
  The parity test caught a 113.9 EUR/MWh harness/production mismatch.
- The negative results that are independent of capacity: trimmed means
  (−0.08 %), outage zero-weighting (−2.22 %), asinh VST on this baseline
  (net-worse top decile), and retraining alone not helping.

**Prerequisites from that branch (port before any retrain):**

1. `56946c7`: `retrain.py` still refits through the v2.5.13 trainer and
   can silently install a **5-feature** artifact. Any change here needs a
   retrain, so this is a blocker.
2. `bc7d74c` + `studies/lag_utils.py`: SPP's studies use `.shift(168)` on a
   non-contiguous frame. About 4.3 % of rows read the wrong hour, by up to
   18 EUR/MWh per prediction.
3. The `build_dataframe` carry-forward fix (capacity forward-filled,
   short gaps interpolated) and the consolidated per-site weather store.
4. `BASELINE.json` + `verify_baseline.py` + `test_baseline_integrity.py`,
   so the before/after comparison is pinned to a fingerprint.
5. A data store refreshed past 2026-08-12. Without it the 4-year bin count
   stays at 29 of 52.

**Don't take over without redoing:**

- The shipped artifacts themselves. They are fitted on HA-SPP's data
  vintage and have no SPP baseline fingerprint. Refit them on SPP's store.
- The HA-SPP v2.19.0 release notes and accuracy claims (item 4.3 and the
  version clash).

## 6. Suggested model changes for SPP, in order

1. **Port the prerequisites** (section 5) as a no-forecast-change release,
   and record an SPP baseline.
2. **Weather-free L1 + capacity features (WFREE_CAPW)** as v2.20.0, on
   SPP's refreshed store, with three things the study left open:
   - **Wire the capacity through to the forecast**: pass the fetched
     267/268 values from the coordinator into `compute_forecast`, with a
     test that a changed capacity changes the forecast.
   - **Factorial attribution on one protocol**: PROD / CAPW / WFREE_CAPW
     on the same eval window, with and without the bias corrector, to
     settle the +4.68 % vs −0.14 % question.
   - **Accept only with guard bands**: no worse than ±2 % on the 0–20
     band and no bias worsening before correction, or document the
     trade-off explicitly.
3. **Replace linear capacity scaling with a saturating form.** A7 shows
   the per-GW effect falling as GW rises. That is consistent with
   congestion on the export side (FI–SE3) and with the −5 floor. Candidates:
   `log1p(GW)` or GW plus a GW² term with constrained signs. The wind term
   is ~70 % of W's variance, so it matters most here.
4. **Smoother annual basis, re-tested on the weather-free target.**
   Fourier-2 had the best replication (0.91), and `P_week` smoothing was
   rejected only on the *contaminated* target. Re-test it on `price − W`,
   since removing weather noise changes the bias/variance trade-off.
5. **Fix `Y_fi_lag168 = 0` in the coordinator.** The shipped coefficient
   is +0.067, worth about 1.5 % rMAE per the HA-SPP handoff. Do this
   after (2), because it changes what the backfit's lag means in
   production.
6. Then the HA-SPP backlog that is independent of this work: `RL_PROXY`
   residual load (+1.70 %) and a forward neighbour-price forecast.
