# v2.22.0 — the Finnish price and the SE1 price, tied together (shadow mode)

## Summary

Finland and northern Sweden (SE1) clear in the same auction, linked by the Aurora and Fenno-Skan lines. In most hours the two prices are close. When Finland is short, the Finnish price separates upwards.

This release adds an **hourly SE1 price forecast** and a **term that ties the Finnish forecast to it**, except when the Finnish forecast is clearly above SE1. The weight falls to zero smoothly in those hours, with no threshold.

**It ships in shadow mode.** The term is computed every cycle and shown beside the forecast, and its own forecasts are scored against the published prices. **The published forecast does not change.** After at least four weeks of live scores, the option can be switched to `on`; see *Switching on*.

**Study result** (holdout 2025-07 … 2026-11, 507 forecasts, against the production forecast):

- all hours **−5.1 % (DM t 7.6)**
- winter **−4.6 %** (t 3.6)
- every lead day better, by 4–8 %
- top-10 % price hours **+1.8 %**, within the 2 % peak guard; peaks are not exaggerated

## The term

    FI = R + (b0 + b1 · lead/168) · logistic((c − (R − S1)) / k) · (S1 − R)

- **R** is the forecast as before: L1 + L2 + L3, the floor, then the per-hour bias corrector.
- **S1** is the new SE1 forecast.
- **The gate:**
  - When R is far above S1 (R − S1 ≫ c), Finland is short and imports at the limit, so the weight goes to zero and the forecast keeps its own level.
  - When the two are close, or SE1 is above Finland, the link holds and S1 gets its full weight.
- **c = 15 EUR/MWh and k = 10** were chosen on the selection window (2025-01 … 06) with the peak guard: the best all-hours MAE with the top-10 % hours no more than 2 % worse.
- **b0 = 0.498 and b1 = 0.612** were fitted on walk-forward rows from 2024-07. At the longest lead (168 h) the weight can be slightly above 1 (b0 + b1 = 1.11); that is the fitted value, kept as studied.
- **Where it runs:** after the bias corrector and before the fan chart; the floor is applied again afterwards.
- **No capacity data is needed.** In the top hours, Finland was about 83 EUR/MWh above SE1 on average, and the forecasts already showed that gap. Transmission capacities and outages were tested and added nothing ([studies/results/step3_fi_se1_headroom.md](../studies/results/step3_fi_se1_headroom.md)).

## The SE1 price model

- **Form:** a ridge (alpha 10) on 154 standardised features, in `data/se1_model_default.json`. It was trained on 2023-01-15 … 2026-11-26 (data snapshot `80dc9a5c2f7e9f08`).
- **Inputs, all known at the forecast time:**
  - SE1's own prices: the origin day, the 7-day mean, the held hourly shape and last week
  - the connected zones' latest day mean and 7-day change: FI, SE2, SE3
  - the weather as forecast for FI, northern Sweden, southern Sweden and Estonia: wind proxy and temperature, plus Finnish solar by 6-hour block
  - Swedish nuclear unavailability at the target hour, reconstructed from the Nord Pool UMM messages per reactor
  - the calendar: local hour × day type, and the annual cycle
- **Left out:** Norwegian NO4 prices, and the SE1+SE2 reservoir level. The integration has no source for either, and dropping both cost 0.1 points on the holdout ([studies/results/step3_se1_live_features.md](../studies/results/step3_se1_live_features.md)).
- **Caveat on the reservoir:** without it, SE1's own winter error in January–February 2025 rose from 21.0 to 25.5 EUR/MWh. The holdout winters show no such effect.

## Evidence

Every forecast is out of sample and issued at 06 UTC. It uses the weather as forecast for each lead day, and the UMM messages as published at the time. Only hours not yet published at the origin are scored, and the term's coefficients are refitted monthly on past data only.

**Holdout, 2025-07 … 2026-11** (MAE in EUR/MWh; production = recipe + L3 after the bias corrector):

| | production | with the term | change | DM t |
|---|--:|--:|--:|--:|
| all hours | 25.82 | 24.51 | −5.1 % | 7.6 |
| winter (Nov–Feb) | 30.40 | 28.99 | −4.6 % | 3.6 |
| top-10 % price hours (≥ 123.5) | 56.70 | 57.75 | +1.8 % | |

| lead day | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|--:|--:|--:|--:|--:|--:|--:|
| production | 17.11 | 21.20 | 22.39 | 24.31 | 28.04 | 30.40 | 32.86 |
| with the term | 15.80 | 20.14 | 21.20 | 22.99 | 26.58 | 28.82 | 31.51 |
| change | −7.6 % | −5.0 % | −5.3 % | −5.4 % | −5.2 % | −5.2 % | −4.1 % |

- **Winter months:** November −4.6 %, December −5.3 %, January −3.8 %, February −5.0 %.
- **Peaks:** at the forecast's own top-10 % hours, the bias is −1.4 EUR/MWh against −0.5 for production. The overall bias is −1.0 for both.
- **Selection window, 2025-01 … 06:** −4.4 % overall (t 4.0), winter −1.4 %, top-10 % +1.4 %.
- **The other forms tested** all gained more on all hours but made the top hours 5–9 % worse:
  - a symmetric link
  - a fitted shape of the gate
  - softer or later gates (c = 30 or k = 25)

  Details: [studies/results/step3_fi_se1_asym.md](../studies/results/step3_fi_se1_asym.md).
- **Against the plan's targets:**
  - met: overall better, DM t > 2, no lead day worse, no peak exaggeration
  - not met: winter −10 % and top-10 % −15 %. The term ties Finland to SE1 where they are coupled. It does not find the Finnish peaks, which need a better Finnish level in tight hours.

**Parity with the study:**
- The offline builder reproduces the study's walk-forward SE1 forecasts to 8.5e-14 EUR/MWh (4,805 hours of October 2026).
- The Swedish outage reconstruction equals the study's at 279 origins.
- The integration's live input builder equals the study design to 1e-9 at 8 replayed origins, including DST changes, Christmas Eve and Midsummer.

## What changed

1. **New option `se1_term`: off / shadow / on, default shadow.** It is in the integration's options, in English and Finnish.
   - `shadow`: the term is computed and shown, and the published forecast is R, unchanged.
   - `on`: the published point forecast is R with the term, and the fan chart and D(k) curves follow it.
   - `off`: nothing is fetched or computed for the term.
2. **New fields on each row of `sensor.spot_price_predictor_price_forecast`** while the term runs:
   - `se1_eur_mwh`: the SE1 forecast
   - `se1_weight`: the gate weight
   - `fi_with_se1_eur_mwh` and `fi_without_se1_eur_mwh`: the Finnish forecast with and without the term

   A published hour shows these fields only as they were issued before publication. A value recomputed after the price was known is never shown.
3. **New attribute `se1_term`** on the same sensor:
   - `mode`, `applied` (whether the term ran this cycle) and `reason` (why not, when it didn't)
   - `score`: the live score. Once a day, the first forecast at or after 06 UTC (the study's origin) is kept for every unpublished hour, with and without the term. When the prices are published, both are scored against them for all hours, the top hours (≥ 123.5 EUR/MWh) and each lead day.
   - The state is in `.storage/spot_price_predictor_se1_shadow.json`.
   - The same values are in the coordinator diagnostics (`pipeline_se1_mode`, `pipeline_se1_applied`, `pipeline_se1_reason`, `pipeline_se1_score`).
4. **New data fetches** while the term is not off; all are keyless:
   - SE2 prices, in the same elprisetjustnu.se fetch as SE1 and SE3
   - 9 days of Finnish price history (Sähkötin)
   - Swedish nuclear messages (SE3) from Nord Pool UMM, one request per cycle. The parser serves any area, and the Finnish outage schedule uses the same parser as before.
5. **Swedish nuclear outages:** `se1_term.se_out_gw` reconstructs the unavailable capacity per reactor.
   - Unit-level messages take the maximum, generator-level messages are summed, and each reactor is capped at its capacity.
   - An unknown unit name is logged as a warning.
6. **Retraining:** the `retrain_models` service has a new layer `se1`.
   - It refits the SE1 ridge from `data_store/` and **keeps the installed gate**, because refitting the gate needs the walk-forward study rows.
   - To refit the gate, run `python studies/build_se1_model.py` after the study scripts.
7. **Dashboard example:** [docs/yaml_examples/se1_term_card.yaml](yaml_examples/se1_term_card.yaml) has the live score table and a chart of FI with and without the term, SE1 and the published price. The chart needs apexcharts-card.

## Switching on

Switch `se1_term` to `on` only when the live score in the `se1_term` attribute agrees with the study:

- `all.change_pct` is negative, over at least four weeks of scored hours
- `top.change_pct` is no more than +2 %

The term is not on by default, because the study's figures haven't yet been confirmed on a live Home Assistant.

## Upgrade notes

- **Shadow mode changes nothing you see.** The model fingerprint is unchanged, so the bias corrector, DtACI and the fan chart keep their state.
- **Switching to `on`** changes the fingerprint, so those calibrators cold-start once, as at a model release. Switching back to `shadow` or `off` cold-starts them again.
- **If an SE1 input is missing** (a price gap, no Swedish nuclear messages, missing weather), the term is off for that cycle. The forecast is then R, and `se1_term.reason` says why.
- **Two more requests per cycle** (Finnish price history and the SE3 UMM messages), and SE2 joins the existing Swedish price fetch. No new key.
- **With `enable_neighbor_prices` off,** the term fetches the SE1, SE2 and SE3 prices itself; the L2 model still gets no neighbour prices.
- **The forecast model itself is unchanged** (same L1–L4 files as v2.21.0).

## Not in this release

- **The SE3 and Estonian price models stay study-only.** Estonia takes Finland's price, and SE3 reaches Finland only through SE1.
- **Transmission capacity and UMM transmission messages are not wired.** They may matter for rare long outages of Aurora, Fenno-Skan or Estlink, which would be evaluated separately.

## Tests

- 788 passed, 5 skipped.
- New:
  - `tests/test_se1_term.py`
  - `tests/test_se1_fetch.py`
  - `tests/test_se1_live_parity.py`
  - `tests/test_se1_shadow.py`
  - `tests/test_se1_coordinator_wiring.py`
