# Spot Price Predictor for Home Assistant

[![HACS Integration](https://img.shields.io/badge/HACS-Custom-41BDF5.svg)](https://github.com/hacs/integration)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.22.4-blue.svg)](https://github.com/watti-matti/spot-price-predictor/releases/latest)

**Forecast Finnish electricity prices for the next 170 hours**, in both spot (EUR/MWh) and consumer (EUR/kWh) terms, with calibrated probabilistic bands and 7-day duration curves for cost-aware load scheduling.

[Suomenkieliset ohjeet (Finnish)](TEKNINEN_TOTEUTUS.md)

## Key Features

- **170-hour point forecast** in spot EUR/MWh and consumer EUR/kWh (transfer tariff, energy tax, seller margin, and VAT applied per hour).
- **Probabilistic fan chart** — per-hour P5 / P25 / P50 / P75 / P95 bands sampled from a Normal-body + Generalized Pareto tail mixture (heavy-tail spike model).
- **Nordpool-compatible spot-price-forecast sensor** — `sensor.spot_price_forecast_fi` exposes the L1+L2+L3+L4 forecast as a drop-in for the [Nordpool integration](https://github.com/custom-components/nordpool) schema (`state` in EUR/kWh, `raw_today` / `raw_tomorrow` / `raw_extended` lists of `{start, end, value}`). EMHASS, ApexCharts, and any Nordpool-aware automation consume it without code changes; the new `raw_extended` field extends the forecast horizon from today+tomorrow to the full 170 hours.
- **D(k) cheap/peak duration curves** — 7 days × 4 arrays per day, each 24-entry and 0-indexed: `dk_cheap_eur_mwh[i]` / `dk_peak_eur_mwh[i]` (spot) and `dk_cheap_eur_kwh[i]` / `dk_peak_eur_kwh[i]` (consumer). Each `[i]` is the mean of the (i+1) cheapest / priciest hours of the day. Equivalent to CVaR at α=(i+1)/24 in both tails.
- **Optional PV-aware effective price** — when a `pv_capacity_kwp > 0` (or an external PV-forecast entity) is configured, each forecast hour gains `effective_eur_kwh` (marginal cost of running one extra kWh given PV self-consumption) and parallel `dk_cheap_pv_eur_kwh[24]` / `dk_peak_pv_eur_kwh[24]` curves. **Self-consumed PV is valued as free** (no spot, transmission, or tax): `effective_eur_kwh` floors at `0` when surplus PV can serve the extra load, and only goes negative during negative export prices.
- **PV-aware risk metric** — daily `pv_aware_cvar95_eur_kwh` reports the expected effective cost in the worst 5 % of joint price+PV scenarios for each forecast day. The headline number a risk-averse scheduler reads to decide which day this week is safest for a discretionary load. Computed via a shared `pv_cost_kernel` library that the downstream thermal optimiser can call with its own per-load schedule for an "achieved" CVaR comparison.
- **Optional online calibration (DtACI)** — adaptive conformal prediction intervals on the **FI** consumer-price D(k) curves, with per-(direction, k) bias correction. Targets 90 % marginal coverage; warms up over ≈ 5–7 days of reconciled daily updates. Neighbour prices feed the FI model as features; there are no separate cross-border DtACI bundles.
- **External EMA-profile integration point** — `consumption_profile_entity` reads an external HA-consumption-profiler module's published profile sensor; when unconfigured the integration falls back to a synthetic Finnish-typical baseload calibrated to `annual_consumption_kwh`. Profile provenance (`synthetic_cold_start` / `ema_warm` / `ema_blended`) propagates to the PV-aware CVaR attributes so dashboards can flag low-confidence numbers.
- **Refit on demand** (full checkout only; HACS installations get refreshed models with releases) — the `spot_price_predictor.retrain_models` Home Assistant service refits the L1 seasonal, L2/L3/L4 spike, and (optionally) solar sub-model artifacts and reloads the pipeline without a Home Assistant restart.
- **All data sources are free.** The integration ships pre-trained artifacts and works out of the box after picking your distribution operator.

## Recent changes (v2.12 → v2.22)

- **v2.24.0** — **SPP makes its own dashboard, in Finnish or English.** Choose the language in setup or under Configure; it does not depend on Home Assistant's language. An existing installation gets no dashboard until you choose one. No price model change and no calibration reset. See [docs/RELEASE_NOTES_v2.24.0.md](docs/RELEASE_NOTES_v2.24.0.md).
- **v2.23.2** — **SPP sets its sensors' ids itself.** Home Assistant puts the area's name into the id of a sensor that an update adds, and the dashboards then did not find it. Ids you already have do not change; the release notes say how to correct them. No price model change and no calibration reset. See [docs/RELEASE_NOTES_v2.23.2.md](docs/RELEASE_NOTES_v2.23.2.md).
- **v2.23.1** — **the DtACI view hides charts that have no data yet.** A progress table shows what is still being collected and when it can appear at the earliest. No price model change and no calibration reset. See [docs/RELEASE_NOTES_v2.23.1.md](docs/RELEASE_NOTES_v2.23.1.md).
- **v2.23.0** — **the SE1 term is on by default.** It lowered the average error by 5.1 % in the study and by 2.2 % in about two weeks of live scoring. An installation that has saved the setting keeps its value; one that never did moves to `on` and starts a new calibration history. No price model change. See [docs/RELEASE_NOTES_v2.23.0.md](docs/RELEASE_NOTES_v2.23.0.md).
- **v2.22.15** — **changing the SE1 setting keeps the calibration.** `on` and `shadow`/`off` have a calibration history each, and switching back restores the earlier one. No price model change and no calibration reset. See [docs/RELEASE_NOTES_v2.22.15.md](docs/RELEASE_NOTES_v2.22.15.md).
- **v2.22.14** — **a restart loses no learned history.** A model file that cannot be read at startup no longer resets DtACI, and hourly forecasts waiting for their price are kept over a restart. No price model change and no calibration reset. See [docs/RELEASE_NOTES_v2.22.14.md](docs/RELEASE_NOTES_v2.22.14.md).
- **v2.22.13** — **PV-aware prices use the published price.** With PV set up, the PV-aware price curves were built from the forecast even for hours already published; they now use the published price there, as the curves without PV do. No price model change and no calibration reset. See [docs/RELEASE_NOTES_v2.22.13.md](docs/RELEASE_NOTES_v2.22.13.md).
- **v2.22.12** — **works on any installation, and shows your own PV power.** The dashboard no longer needs a Nordpool sensor or PV selling, Nordpool prices in any unit are converted, and with PV set up the solar chart shows your own forecast power in W instead of the Finnish average irradiance. No price model change and no calibration reset. See [docs/RELEASE_NOTES_v2.22.12.md](docs/RELEASE_NOTES_v2.22.12.md).
- **v2.22.4** — **the fan chart's refit monitor watches measured coverage.** The hourly drift monitor behind `refit_recommended` was fed the 0.9 band's adaptive level, the same mix-up v2.22.3 fixed on the DtACI card. It now watches the share of the last 720 hours the band actually held, and counts hours rather than daily batches. No model change. See [docs/RELEASE_NOTES_v2.22.4.md](docs/RELEASE_NOTES_v2.22.4.md).
- **v2.22.3** — **DtACI shows the coverage it actually achieved.** The diagnostics card's "Realized" coverage was really the level the calibrator was aiming for (1 − its current miscoverage rate), so during warm-up it read exactly 90 %. Coverage is now measured: the share of the last (up to) 30 days, once bands are live, on which the actual price statistic fell inside the band. It shows "–" until 7 such days exist. The old figure stays available as the *adaptive level*, labelled as a working parameter. The per-k bars no longer clip values below 70 %. No model change and no calibration reset. See [docs/RELEASE_NOTES_v2.22.3.md](docs/RELEASE_NOTES_v2.22.3.md).
- **v2.22.2** — **the SE1 term gets the whole day's weather.** It was given the weather only from the current hour onward, so it switched itself off from noon to midnight (Helsinki time) and, in the morning, compared against the rest of the day's average instead of the whole day's, as it was trained. It now runs at every hour on the input it was trained on. The SE1 live score restarts from zero, so the four weeks before switching to `on` count from this upgrade. The forecast itself is unchanged. See [docs/RELEASE_NOTES_v2.22.2.md](docs/RELEASE_NOTES_v2.22.2.md).
- **v2.22.1** — **the Fingrid API key is labelled recommended.** The setup and settings screens called it optional, which undersold it: without a key the nuclear term never activates and Fingrid's day-ahead consumption, wind and solar forecasts are not fetched. The key stays optional. No model change. See [docs/RELEASE_NOTES_v2.22.1.md](docs/RELEASE_NOTES_v2.22.1.md).
- **v2.22.0** — **the Finnish forecast tied to an SE1 price forecast, in shadow mode.**
  - **What's new:** an hourly price forecast for northern Sweden (SE1), and a term that pulls the Finnish forecast towards it except when the Finnish forecast is clearly above SE1 (Finland short, importing at the limit). The weight falls to zero smoothly, with no threshold.
  - **Shadow mode by default:** the term is computed and shown beside the forecast (`se1_eur_mwh`, `se1_weight`, `fi_with_se1_eur_mwh`, `fi_without_se1_eur_mwh`), and scored live against the published prices (the `se1_term` attribute). **The published forecast does not change.** The new option `se1_term` (off / shadow / on) switches it on.
  - **Study result** (holdout 2025-07 … 2026-11, against the production forecast): all hours −5.1 % (t 7.6), winter −4.6 %, every lead day 4–8 % better, top-10 % price hours +1.8 % (within the 2 % peak guard).
  - **Switch to `on`** only when the live score agrees: all hours better over at least four weeks, and the top hours no more than 2 % worse.
  - See [docs/RELEASE_NOTES_v2.22.0.md](docs/RELEASE_NOTES_v2.22.0.md).

- **v2.21.0** — **wind in Sweden and Estonia now enters the forecast, about 5 % more accurate.**
  - **What's new:** when Finland's own wind is weak, Finland imports, and the price then follows its neighbours. The model now reads the wind forecast at 15 wind sites in northern Sweden (SE1–SE2), southern Sweden (SE3–SE4) and Estonia. More neighbour wind on a calm Finnish day lowers the forecast; on a windy Finnish day it has no effect. One extra keyless Open-Meteo request per cycle; no new key.
  - **Accuracy** (a model trained to 2025-11-01, scored on the next 13 months through the real `Pipeline` with the weather as issued):
    - MAE 28.23 → 26.76 EUR/MWh against the same model without neighbour wind (−5.2 %, t 4.5)
    - top-10 % price hours −5.1 %
    - every lead day better, most at 2–3 days ahead (−8.5 %)
    - winter only −2.8 % (not significant)
  - **Other changes:** the shipped model is retrained to 2026-11-26. The retrain service and the data store now include the neighbour weather. If the neighbour fetch fails, the model assumes normal neighbour wind. The bias corrector and fan chart cold-start once.
  - See [docs/RELEASE_NOTES_v2.21.0.md](docs/RELEASE_NOTES_v2.21.0.md).

- **v2.20.3** — **the forecast is no longer replaced by the published price.** v2.20.2 showed published hours as the published price in the forecast fields, which hid the model's errors exactly where they become visible. The forecast fields now always hold the forecast **as issued before publication** (`forecast_origin: "issued"`), and the published price comes in separate `published_*` fields, so the genuine forecast and the real price can be compared side by side.
- **v2.20.2** — **no more blending between the model and published prices.** Hours whose day-ahead price is published now show that price (`price_source: "published"`); the model forecast starts after the last published hour. The AR momentum term is anchored on that hour instead of being smeared back over it, and DtACI and the lead-time verifier now learn only from forecasts made *before* a day's prices were known. Previously they scored forecasts already pulled toward the answer, so the day-ahead intervals were too narrow. Expect wider, honest DtACI bands for 1–3 weeks after upgrading.
- **v2.20.1** — `Spot Electricity Price` and `Spot Electricity Selling Price` now update as soon as the Nordpool sensor changes. They were written only on the 6-hourly coordinator refresh, so tomorrow's prices (published ~14:00–14:30) and the hourly or 15-minute price changes showed up hours late. No model change.
- **v2.20.0** — **new forecast model, about 6 % more accurate out-of-sample** (corrected: the 12 % first reported was scored with short-range weather at every lead; see *Empirical accuracy* below). The seasonal baseline no longer carries weather or nuclear outages, weekends and holidays get their own intraday profile (the workday morning peak no longer appears on Saturdays), the daily shape deepens on expensive days, wind and solar scale with installed capacity, and nuclear service breaks raise the forecast when the market is tight. Against v2.19.0 on the months after the new model's training data: MAE 30.73 → 28.85 EUR/MWh with the weather as issued (not statistically significant), better up to 5 days ahead and slightly worse at 6–7 days, the top-decile price hours 87.9 → 79.5. The bias corrector and fan chart cold-start once (new model fingerprint). A Fingrid API key is recommended: without it, the capacity terms use the model's train-time values and the nuclear term stays off. See [docs/RELEASE_NOTES_v2.20.0.md](docs/RELEASE_NOTES_v2.20.0.md).

- **v2.19.0** — new home: the project continues at [watti-matti/spot-price-predictor](https://github.com/watti-matti/spot-price-predictor); `HA-spot-price-predictor` is no longer maintained. The forecast is unchanged and the integration domain stays `spot_price_predictor`, so settings and entity IDs carry over. **Moving from the old repository:** in HACS, remove `HA-spot-price-predictor`, add `https://github.com/watti-matti/spot-price-predictor` as a custom repository (type *Integration*), download, and restart Home Assistant.
- **v2.18.1** — `consumption_entity` smoothing had never worked: it queried the recorder synchronously on the event loop, once per forecast hour, and a bare `except` swallowed HA's blocking-call `RuntimeError` (145–170 logged tracebacks every update) while baseload silently fell back to `annual_consumption_kwh`. The value is now resolved once per update on the recorder executor, failures are logged and retried at most hourly, and the 23-hour cache is keyed on the real clock instead of forecast-hour timestamps. **If `consumption_entity` is set, baseload now follows that sensor.**
- **v2.18.0** — the hourly bias corrector was mistuned: a 14-day half-life behind a 14-update warm-up gate disabled correction for one half-life and then applied it at 50 % strength. Retuned to a 3-day half-life with a CMA→EMA warm-up; monthly bias −54 %. Also three train/inference mismatches (UTC-vs-local workday flag, 15-minute neighbour prices keeping the `:45` quarter, a Kolari weather site 62 km from the one the model was trained on).
- **v2.17.3** — fixed a `NameError` that had silently killed the whole prediction pipeline on every install since v2.17.0; DtACI D(k) bundles now cold-start on model change.
- **v2.17.0/.1** — **removed the day-ahead auction leak.** `Y_se1`/`Y_se3`/`Y_ee` were same-hour prices of zones that clear in the *same* auction as FI, so they could never be observed before the target. Now lagged 168 h. Honest leak-free accuracy improved 35.5 → 27.1 MAE (−24 %); the wind coefficient recovered from −44.6 to −98.7 and the solar sign corrected itself. Added a public-holiday flag.
- **v2.16.0** — enforced the zero-marginal-cost sign invariant: the shipped model had priced irradiance with a *positive* coefficient, so a sunnier forecast raised the predicted price. Trainer constraint + runtime clamp + behavioural tests.
- **v2.15.0** — fresh full-window retrain, physics-deseasonalization train/inference consistency fix, per-hour bias correction, and the actuals-reconciliation loop the coordinator had never called (bias correction had been dormant since v2.5.15).
- **v2.12–v2.14** — intraday PV nowcast correction, learned per-lead-time price uncertainty, CVaR cliff fix at the day-ahead boundary.

<details><summary>Older changes (v2.11.3 → v2.11.8)</summary>


- **v2.11.8** — DtACI de-scoped to FI only; the redundant SE1/SE3/EE per-D(i) bundles were removed (neighbour prices still feed the FI model as features).
- **v2.11.6** — fixed a spurious 12/13 discontinuity in the DtACI per-k bias/coverage (stale 12-level calibration state is now reset on upgrade).
- **v2.11.5** — fixed a weather/PV time-alignment bug that shifted solar/PV (and the price model's weather inputs) later by the update's UTC hour. PV now lines up with local time.
- **v2.11.4** — self-consumed PV is now valued as **free**; `effective_eur_kwh` floors at `0` when surplus PV can serve the load (was previously charged the export opportunity cost).
- **v2.11.3** — fixed `effective_eur_kwh` / `net_household_cost_eur` / `sell_eur_kwh` going stale after the L1–L4 pipeline overwrote spot/consumer; PV-aware D(k) now also covers *today*.

</details>

## How It Works

The point forecast is produced by a four-layer pipeline implemented in [`custom_components/spot_price_predictor/pipeline.py`](custom_components/spot_price_predictor/pipeline.py) (class `Pipeline`). At each forecast hour h the pipeline computes:

```
spot_eur_mwh(h) =  L1 seasonal_fi(h)          # day-type hour profile + day + smoothed week, weather-free
                 + L2 ridge(h)                 # capacity-aware wind/solar, temperature, lagged neighbours
                 + nuclear(h)                  # deficit_GW × price-level gate (service breaks)
                 + intraday blend(h)           # the day's shape, set by its own price level
                 + L3 φ^h · η(t₀−1)            # AR(1) momentum on the last residual
                 → softplus_floor(−5)          # clamps deep negatives
                 - hourly_bias_ema(h)          # per-hour bias corrector
                 + g(h) · (S1(h) − R(h))       # FI–SE1 term (v2.22.0; on by default since v2.23.0)
```

**The FI–SE1 term (v2.22.0).** R is the forecast up to the bias corrector, and S1 an hourly SE1 price forecast
(`data/se1_model_default.json`, a ridge on SE1's own prices, the FI / SE2 / SE3 prices, the weather as forecast in
Finland, Sweden and Estonia, Swedish nuclear outages from the UMM messages, and the calendar). The weight
`g = (b0 + b1·lead/168) · logistic((15 − (R − S1)) / 10)` goes to zero when the Finnish forecast is far above
SE1, so a Finnish shortage keeps its own level. In `on` mode (the default since v2.23.0) the
result is the point forecast; in `shadow` mode the term is only reported and scored. Details:
[docs/RELEASE_NOTES_v2.22.0.md](docs/RELEASE_NOTES_v2.22.0.md).

**L1 is weather-independent (v2.20.0).** The seasonal baseline is fitted on the price *minus* the weather and
nuclear terms, iterated with L2, so the calendar curve no longer absorbs whatever the wind happened to do in a
given week of 2024. It has one 24-hour profile per day type (workday, Saturday, Sunday or public holiday, on the
local clock) and a 9-week-smoothed annual curve.

The same point forecast is then passed through the **L4 GPD POT spike model**, which samples 500 paths from a Normal body + Generalized Pareto right/left tails to produce the per-hour `P5_eur_mwh` … `P95_eur_mwh` fan-chart bands.

### L2 Ridge — the features (v2.21.0)

Defined as `RIDGE_FEATURES` in [`pipeline.py`](custom_components/spot_price_predictor/pipeline.py). The shipped `data/spike_model_default.json` lists the same order in its `ridge_features` field; the pipeline is feature-list-driven and always reads from the artifact.

| # | Feature | Definition |
|---|---|---|
| 1 | `intercept` | constant 1 |
| 2 | `is_workday` | `weekday < 5` on the **local** (Europe/Helsinki) calendar, excluding public holidays |
| 3 | `Y_wind_gw` | GW of potential wind generation: `σ((wind − 7.5) / 1.5) × ρ(T) / 1.225 × installed wind GW`, deseasonalized |
| 4 | `Y_solar_gw` | GW of potential PV: temperature-derated GHI / 1000 W/m² × installed PV GW, deseasonalized |
| 5 | `Y_temp` | deseasonalized temperature |
| 6 | `Y_se1_lag168` | deseasonalized SE1 spot **168 h earlier** — Sweden zone 1 |
| 7 | `Y_se3_lag168` | deseasonalized SE3 spot 168 h earlier — Sweden zone 3, the FennoSkan cable terminus |
| 8 | `Y_ee_lag168` | deseasonalized EE spot 168 h earlier — Estonia, the Estlink terminus |
| 9 | `is_holiday` | public-holiday flag on the local date |
| 10–12 | `Y_nw_se_north`, `Y_nw_se_south`, `Y_nw_ee` | neighbour wind proxy per area: the same turbine curve as FI wind, at the area's wind sites, deseasonalized (v2.21.0; fitted to 0 so far) |
| 13–15 | `Y_nw_<area>_calm` | the same × FI calm, `1 − σ((FI wind − 7.5) / 1.5)`: neighbour wind lowers the FI price when Finland is calm (v2.21.0) |

Outside the ridge, the artifact carries two more terms: the **nuclear** service-break term,
`deficit_GW × 24.8 × σ((P_base − 60) / 15)`, where the deficit is the fleet's trailing-24 h maximum output below
its recent capability, so price-driven curtailment does not count; and the **intraday blend**, one shape per day
type at 10 / 45 / 100 EUR/MWh, interpolated by the day's forecast level.

Two invariants the runtime enforces:

- **Cross-border prices are lagged 168 h, never same-hour.** FI, SE1, SE3 and EE clear in the *same* day-ahead auction, so a same-hour neighbour price is never observable before the target it predicts. Guarded by `test_artifact_declares_no_same_hour_neighbour_features`.
- **Wind and PV coefficients, Finnish and neighbour, are constrained ≤ 0.** Zero-marginal-cost generation can only lower the price. The trainer fits under the constraint; `Pipeline._enforce_physics_signs` clamps any positive coefficient at load.

Coefficients live in `data/spike_model_default.json` under `ridge_coef` (the intercept is **first**, and the artifact's `ridge_features` omits it); the nuclear and blend terms are in its `nuclear` and `intraday_blend` blocks, installed capacity at train end in `capacity_reference`, and the neighbour wind sites in `neighbour_wind`. The integration fetches exactly those sites, so training and inference use the same ones.

### Inputs the pipeline consumes

| Input | Provided by |
|---|---|
| `wind` (m/s at 120 m), `solar` (GHI W/m²), `temp` (°C) | Open-Meteo, 7 capacity-weighted Finnish sites |
| Installed wind / PV capacity | Fingrid #268 / #267 (falls back to the model's train-time capacity) |
| Nuclear trailing-24 h maximum output | Fingrid #188 (no key → nuclear term off) |
| Neighbour wind / temperature (SE north, SE south, EE) | Open-Meteo, 15 sites from the artifact's `neighbour_wind` block, one request (v2.21.0; a failed fetch means normal neighbour wind) |
| Neighbour spot prices (SE1, SE3, EE) | elprisetjustnu.se + Elering, via `fetch_neighbor_prices()` |
| FI–SE1 term (v2.22.0, unless `se1_term` is off): SE1 / SE2 / SE3 prices, 9 days of FI prices, SE3 nuclear messages | elprisetjustnu.se, Sähkötin, Nord Pool UMM (`fetch_nuclear_outages_by_area`) |
| Hourly seasonal components for FI / SE1 / SE3 / EE / temperature | `data/seasonal_components_default.json` |
| Ridge β, AR(1) φ, GPD tail params, Normal-body μ/σ | `data/spike_model_default.json` |

### Inputs fetched but not currently consumed by the spot model

The integration also fetches Fingrid datasets #165 / #246 / #247 and Nord Pool UMM nuclear-outage schedules. These streams feed the legacy duration model and some auxiliary diagnostics. Nuclear enters the spot forecast since v2.20.0, but only as a *sustained* deficit gated by the price level: an hourly deficit from realised output is partly caused by the price (the fleet curtails in cheap hours), and a flat EUR/MWh per GW raised the cheap hours, which is why earlier nuclear features failed. Feeding the UMM schedule into this term was tested in v2.21 and is **not** used: it fixes the stale deficit when units return (+6 to +11 % in those hours), but the term over-reacts when an outage starts, and the top-10 % price hours get worse ([studies/results/step1_umm_nuclear.md](studies/results/step1_umm_nuclear.md)).

## Sensors Created

All sensors share the device "Spot Price Predictor" and the domain prefix `spot_price_predictor`.

### Always created

| Sensor entity ID (suffix) | State | Unit |
|---|---|---|
| `sensor.spot_price_predictor_price_forecast` | Current hour consumer price | EUR/kWh |
| `sensor.spot_price_forecast_fi` | Current hour spot forecast (Nordpool-compatible schema) | EUR/kWh |
| `sensor.spot_price_predictor_duration_forecast` | Today's `dk_cheap_eur_kwh[3]` (mean of cheapest 4 hours) | EUR/kWh |
| `sensor.spot_price_predictor_effective_wind_speed` | Current hour effective wind speed | m/s |
| `sensor.spot_price_predictor_spot_electricity_price` | Published consumer price now | EUR/kWh |
| `sensor.spot_price_predictor_spot_electricity_selling_price` | Published selling price now; unknown until `enable_pv_selling` is on | EUR/kWh |
| `sensor.spot_price_predictor_pv_power_forecast` | This household's forecast PV power this hour; unavailable without PV (v2.22.12) | W |
| `sensor.spot_price_predictor_dtaci_scored_days` | Days DtACI has scored since its last restart; the dashboard hides its charts until they have data. Unavailable while DtACI is off (v2.23.1) | d |

### Price Forecast — attributes

| Attribute | Type | Description |
|---|---|---|
| `forecast` | array[170] | One entry per hour. Keys: `timestamp`, `spot_eur_mwh`, `consumer_eur_kwh`, `wind`, `solar`, `temp`, `P5_eur_mwh`, `P25_eur_mwh`, `P50_eur_mwh`, `P75_eur_mwh`, `P95_eur_mwh`. PV-aware extra keys when enabled: `pv_production_kwh`, `pv_power_w` (hourly mean, W; `null` where no PV forecast covers the hour), `baseload_kwh`, `effective_eur_kwh`, `net_household_cost_eur`, `is_export_hour`, `sell_eur_kwh`. These are forecasts. An hour with a published price also carries `published_spot_eur_mwh`, `published_consumer_eur_kwh`, `published_sell_eur_kwh` and, with PV, `published_effective_eur_kwh`. While the FI–SE1 term runs (v2.22.0): `se1_eur_mwh`, `se1_weight`, `fi_with_se1_eur_mwh`, `fi_without_se1_eur_mwh`; a published hour shows them only as issued. |
| `se1_term` | dict | v2.22.0 FI–SE1 term: `mode` (off / shadow / on), `applied` (ran this cycle), `reason` (why not), `score` (the daily 06 UTC forecast with and without the term against the published price: `all`, `top` (≥ 123.5 EUR/MWh) and `lead_day_1` … `lead_day_7`, each with `hours`, `mae_without`, `mae_with`, `change_pct`, `bias_without`, `bias_with`). Shown in the SE1 shadow view of [docs/yaml_examples/spp_dashboard.yaml](docs/yaml_examples/spp_dashboard.yaml). |
| `current_spot_eur_mwh` | float | Spot price for the current hour. |
| `forecast_hours` | int | Length of the `forecast` array. |
| `operator` | string | Configured distribution operator. |
| `week_min_eur_kwh` / `week_avg_eur_kwh` / `week_max_eur_kwh` | float | Statistics over the consumer prices in the forecast window. |
| `last_update`, `data_sources_active`, `stale`, `data_age_minutes` | — | Standard status block. |
| `pv_capacity_kwp`, `pv_source`, `baseload_kwh_per_hour`, `current_effective_eur_kwh`, `week_min/avg/max_effective_eur_kwh` | — | Present only when PV is enabled. |

### Spot Price Forecast (Nordpool-compatible) — attributes

`sensor.spot_price_forecast_fi` exposes the L1+L2+L3+L4 spot-price forecast in the Nordpool integration's schema, so any consumer wired to a Nordpool sensor can read this one as a drop-in. State is the current-hour spot forecast in EUR/kWh (converted from the pipeline's EUR/MWh output).

| Attribute | Type | Description |
|---|---|---|
| `raw_today` | array of `{start, end, value}` | One entry per hour for today's local-date forecast. Same shape as Nordpool's `raw_today`. |
| `raw_tomorrow` | array of `{start, end, value}` | Tomorrow's local-date forecast. Same shape as Nordpool's `raw_tomorrow`. |
| `raw_extended` | array of `{start, end, value}` | **The integration's unique value-add**: up to 170 hourly entries covering the full forecast horizon (today + next 6 days). Consumers wired to Nordpool's 48-hour schema gain 5 extra forecast days for free. |
| `today_min` / `today_avg` / `today_max` | float | Statistics over `raw_today` values in EUR/kWh. |
| `tomorrow_min` / `tomorrow_avg` / `tomorrow_max` | float | Same, for tomorrow. |
| `forecast_horizon_h` | int | Length of `raw_extended` (≤ 170). |
| `currency`, `unit` | string | `"EUR"`, `"kWh"`. |
| `source` | string | `"spot_price_predictor L1+L2+L3+L4"`. |
| `confidence_band` | dict `{p5: [...], p95: [...]}` | L4 fan-chart bands per hour, in EUR/kWh. Risk-aware consumers can use these directly. |
| `last_updated` | ISO timestamp | Coordinator cycle that produced this forecast. |

**Empirical accuracy, v2.21 (neighbour wind).** Two models trained the same way to 2025-11-01, one with and
one without neighbour wind, scored through the real `Pipeline` on 2025-11-01 … 2026-11-25 (393 forecasts, out of
sample for both) with the weather as issued. v2.19.0 is shown for reference; it was trained to 2026-06/07, so the
comparison favours it. Results: `studies/results/score_neighbour_wind.json`, [studies/results/step1_neighbour_wind.md](studies/results/step1_neighbour_wind.md).

| | v2.19.0 | v2.20 recipe | v2.21 recipe |
|---|--:|--:|--:|
| MAE, all hours | 29.12 | 28.23 | **26.76** (−5.2 % vs v2.20, t 4.5) |
| winter (Nov–Feb) | | 33.57 | 32.62 (−2.8 %, t 1.7) |
| top-10 % price hours | | 61.20 | 58.08 (−5.1 %) |

MAE by lead day, v2.20 → v2.21 recipe: 19.5 → 18.5 / 24.2 → 22.1 / 26.0 → 23.8 / 27.6 → 25.7 / 31.0 → 29.6 /
32.8 → 31.7 / 35.2 → 34.5. The shipped v2.21.0 model is retrained on the same data to 2026-11-26, so it has no
out-of-sample window yet.

**Empirical accuracy, v2.20 — scored with weather as it was actually issued.** The real `Pipeline`, called as
the coordinator calls it, with each forecast hour given the weather forecast issued `ceil(lead / 24)` days before
it (Open-Meteo previous runs, [`studies/score_production_model.py`](studies/score_production_model.py)
`--issued-weather`). Real Fingrid data. Results: `studies/results/score_production_model_issued_weather.json`.

| window | v2.19.0 | v2.20.x | gain | DM t |
|---|--:|--:|--:|--:|
| 2024-07 … 2026-11 (874 forecasts; v2.19 largely in-sample) | 29.06 | **27.13** | +6.6 % | +3.79 |
| 2026-07-16 … 2026-11-25 (136 forecasts; out-of-sample for both) | 30.73 | **28.85** | +6.1 % | +1.47 |

MAE by lead day (hours 1–24, 25–48, … 145–168 ahead), out-of-sample window: v2.19 22.4 / 28.0 / 30.5 / 31.9 /
33.0 / 33.1 / 34.7; v2.20 20.1 / 24.1 / 26.7 / 29.1 / 31.3 / 32.9 / 35.9. Top-decile price hours: 87.9 → 79.5.

> **Correction.** The v2.20.0 release notes reported +12.1 % out-of-sample (21.63 vs 24.61) and "better at every
> lead day". Those figures used the stored weather, which is a *short-range* forecast for every hour, so D+7 was
> scored with D+1-quality wind. Scored with the weather that was really available at forecast time, the
> out-of-sample gain is **+6.1 % and not statistically significant** (t +1.47), and v2.20 is **not** better at
> D+6–D+7 out-of-sample. Wind forecast error at the Finnish sites grows from 0.4 m/s at D+1 to 1.9 m/s at D+7.

The history below is for v2.18/v2.19 and used the short-range weather; it is optimistic for D+2 onwards.

**Empirical accuracy, v2.18–v2.19.** Replaying the deployed pipeline against the data store over 2023-01 → 2026-07 (30 989 hours, mean realised price **50.5 EUR/MWh**), producer [`studies/bias_corrector_warmup_study.py`](studies/bias_corrector_warmup_study.py):

| state | MAE | bias | R² |
|---|--:|--:|--:|
| fresh install, no calibrator history | 25.8 EUR/MWh | +2.1 | 0.47 |
| calibrators warm (v2.18.0) | **24.1 EUR/MWh** | −0.5 | 0.51 |

On a strictly leak-free evaluation — only hours the day-ahead auction has not yet published, every feature genuinely available ([`studies/honest_horizon_study.py`](studies/honest_horizon_study.py)) — the figure is **27.1 EUR/MWh**. Treat that as the honest out-of-sample number; the table above overlaps the artifacts' training window and is therefore optimistic.

> **Earlier releases of this README claimed a warm-state MAE of ~10 EUR/MWh and R² ~0.91.** That number came from a single in-sample train/test fit with full residual history available, and from a back-test whose cross-border features leaked the target (fixed in v2.17.0). It overstated accuracy by roughly 2.4×. Warming the calibrators is worth ~1.7 EUR/MWh of MAE and removes the standing bias — not 12 EUR/MWh.

What the forecast is good for follows from those numbers: MAE ~24 on a mean price of ~50 is a **ranking** tool, not a price oracle. The intra-day spread is routinely 50+ EUR/MWh, so the cheap-hour/expensive-hour ordering that drives EV-charging and deferrable-load decisions is reliable well before the absolute level is.

A sample-week illustration of forecast vs realised is in [studies/results/figures/spot_price_forecast_sample_week.png](studies/results/figures/spot_price_forecast_sample_week.png).

### Duration Forecast — attributes

| Attribute | Shape | Unit | Description |
|---|---|---|---|
| `daily_forecast` | array[≤7] | — | One entry per day. See "day entry" table below. |
| `forecast_days` | int | — | Length of `daily_forecast`. |
| `today_cheap_1h_eur_kwh` / `today_cheap_4h_eur_kwh` / `today_cheap_8h_eur_kwh` / `today_cheap_12h_eur_kwh` | float | EUR/kWh | Convenience scalars — `dk_cheap_eur_kwh[0/3/7/11]` for day 0. |
| `today_peak_1h_eur_kwh` / `today_peak_4h_eur_kwh` / `today_peak_8h_eur_kwh` / `today_peak_12h_eur_kwh` | float | EUR/kWh | Convenience scalars — `dk_peak_eur_kwh[0/3/7/11]` for day 0. |
| `today_cheap_pv_*h_eur_kwh` / `today_peak_pv_*h_eur_kwh` | float | EUR/kWh | PV-aware versions of the above. Present only when PV is enabled. |
| `today_cheap_4h_lower_eur_kwh` / `today_cheap_4h_upper_eur_kwh` / `today_peak_1h_lower_eur_kwh` / `today_peak_1h_upper_eur_kwh` | float | EUR/kWh | DtACI calibrated band endpoints. Present only when DtACI is enabled and warmed up. |
| `dtaci_diagnostics`, `dtaci_warmup_status`, `dtaci_target_coverage`, `dtaci_fi_mean_width_eur_kwh`, `dtaci_fi_warm_instances`, `dtaci_fi_total_instances`, `dtaci_min_n_updates` | — | DtACI calibrator diagnostics. Present only when DtACI is enabled. |
| `dtaci_fi_mean_coverage` | float or null | share | **Realised** coverage (v2.22.3): the share of recent days (up to 30, counted only once bands are live) on which the actual D(k) fell inside the band, averaged over the statistics with at least 7 such days. `null` before that. |
| `dtaci_fi_coverage_instances`, `dtaci_fi_coverage_days` | int | — | How many of the 48 statistics have a realised coverage, and the fewest days any statistic has recorded. |
| `dtaci_fi_mean_adaptive_level` | float | share | 1 − the calibrator's current miscoverage rate: the level it is aiming for. A working parameter, **not** a measured coverage (this is what `dtaci_fi_mean_coverage` reported before v2.22.3). |
| `pv_capacity_kwp`, `pv_source` | — | Mirrored from the price-forecast sensor for dashboard convenience when PV is enabled. |

#### `daily_forecast[i]` — keys

| Key | Shape | Unit | Description |
|---|---|---|---|
| `date` | string | — | ISO date (YYYY-MM-DD) |
| `weekday` | string | — | `Mon` … `Sun` |
| `source` | string | — | `forecast` for future days, `actual` for past days reconciled from Sahkotin |
| `dk_cheap_eur_mwh` | float[24] | EUR/MWh | `[i]` = mean spot price of the (i+1) cheapest hours of the day, i = 0..23 (monotone non-decreasing) |
| `dk_peak_eur_mwh` | float[24] | EUR/MWh | `[i]` = mean spot price of the (i+1) priciest hours of the day, i = 0..23 (monotone non-increasing) |
| `dk_cheap_eur_kwh` | float[24] | EUR/kWh | Same cheapest-end curve in consumer price (per-hour day/night tariff applied) |
| `dk_peak_eur_kwh` | float[24] | EUR/kWh | Same priciest-end curve in consumer price |
| `dk_cheap_pv_eur_kwh`, `dk_peak_pv_eur_kwh` | float[24] | EUR/kWh | PV-aware variants (single-baseload "flexible kWh" approximation). Use the published price where there is one, like the grid curves. Present only when PV is enabled. Dashboards-only — per-load optimisers should compose their own α using per-hour `forecast[h]["consumer_eur_kwh"]` and `forecast[h]["sell_eur_kwh"]`. |
| `pv_aware_cvar95_eur_kwh` | float | EUR/kWh | Tail-mean of effective cost in the worst 5 % of joint price+PV scenarios for this day. The headline risk number. Present only when PV is enabled. |
| `pv_aware_self_consumed_kwh` | float | kWh | Expected PV used on-site this day across scenarios. Present only when PV is enabled. |
| `pv_aware_exported_kwh` | float | kWh | Expected PV exported to grid this day. Surplus available for diversion to deferrable loads. Present only when PV is enabled. |
| `pv_aware_data_provenance` | string | — | `"synthetic_cold_start"` / `"ema_blended"` / `"ema_warm"` / `"coordinator_baseload"`. Confidence flag for the consumption profile underlying the CVaR computation. |
| `dk_cheap_lower_eur_kwh`, `dk_cheap_upper_eur_kwh`, `dk_peak_lower_eur_kwh`, `dk_peak_upper_eur_kwh` | float[24] | EUR/kWh | DtACI band endpoints. Present only when DtACI is enabled and warmed up. |

**Identity** — the full-day mean is direction-invariant: `dk_cheap_eur_mwh[23] == dk_peak_eur_mwh[23] == daily_average_spot` (and the same for the `_eur_kwh` arrays in consumer space).

### Effective Wind Speed — attributes

`sensor.spot_price_predictor_effective_wind_speed` surfaces the model's internal capacity‑weighted wind so downstream consumers (dashboards, optimisers) don't re‑fetch Open‑Meteo. **This is `wind_speed_120m` at turbine hub height, weighted across the Finnish wind regions and used as a price‑model feature — not local surface wind.** State is the current‑hour value (m/s, `device_class: wind_speed`).

| Attribute | Type | Description |
|---|---|---|
| `forecast` | list | `[{timestamp, wind}, …]` effective wind (m/s) over the forecast horizon. |
| `forecast_hours` | int | Number of forecast entries. |
| `height_m` | int | `120` — hub height of the wind input. |
| `aggregation` | string | `"capacity-weighted over FI wind regions"`. |
| `source` | string | `"open-meteo wind_speed_120m"`. |

### Spot Electricity Price / Selling Price

The published price now and as a `timeline` (and, if `enable_pv_selling` is on, the selling price = spot − configured commission). Prices come from the configured Nordpool entity, converted from its unit; without one, or if it carries no price list, from the hourly prices the integration fetches itself (since v2.22.12). `source_entity` says which. These sensors apply the same overhead as the forecast (`spot + seller_margin + transfer + energy_tax) × VAT`) so dashboards can compare forecast vs actual in identical units.

## Supported Operators (Finland)

Defined in [`const.py:169-195`](custom_components/spot_price_predictor/const.py:169):

| Operator | Day rate (07–22) | Night rate (22–07) |
|---|:---:|:---:|
| Elenia | 3.61 c/kWh | 2.20 c/kWh |
| Caruna Espoo | 2.21 c/kWh | 2.21 c/kWh |
| Caruna North | 4.07 c/kWh | 2.49 c/kWh |
| Helen | 3.54 c/kWh | 3.54 c/kWh |
| Custom | user-defined | user-defined |

VAT defaults to 25.5 % (1.255 multiplier); energy tax defaults to 0.02325 EUR/kWh (class I, 2026); seller margin defaults to 0 and is meant to be set from your contract.

## Data Sources

All sources are free; the Fingrid API key is also free (email registration at [data.fingrid.fi](https://data.fingrid.fi)).

| Source | API client method | Role in current system |
|---|---|---|
| [Open-Meteo](https://open-meteo.com) | `fetch_weather()`, `fetch_neighbour_wind()`, `fetch_home_irradiance()` | Wind (120 m), solar (GHI), temperature — **driving inputs of the L2 Ridge** — and, since v2.21.0, wind and temperature at 15 Swedish and Estonian wind sites in one request. |
| [Open-Meteo Historical](https://historical-forecast-api.open-meteo.com) | — | Used by the retraining scripts (not by inference). |
| [Sahkotin](https://sahkotin.fi) | `fetch_spot_prices()`, `fetch_spot_prices_historical()` | FI Nord Pool spot (current + last 2 days). Feeds the actual-D(k) prepend for past days; feeds the legacy duration model. |
| [elprisetjustnu.se](https://www.elprisetjustnu.se) | `fetch_neighbor_prices()` | SE1, SE3 day-ahead spot — duration model input only, not in the spot-pipeline features. |
| [Elering](https://dashboard.elering.ee) | `fetch_neighbor_prices()` | EE day-ahead spot — same as SE1/SE3. |
| [Fingrid #188](https://data.fingrid.fi) | `fetch_fingrid_data()` | Real-time nuclear production. Fed into the duration model as `nuclear_deficit`; not in the spot-pipeline features. |
| [Fingrid #165 / #246 / #247](https://data.fingrid.fi) | `fetch_fingrid_forecasts()` | Day-ahead consumption / wind / solar forecasts. Auxiliary streams; not in the spot-pipeline features. |
| [Nord Pool UMM](https://ummapi.nordpoolgroup.com) | `fetch_nuclear_outage_schedule()` | FI nuclear outage schedule (since v2.21.0 requested as nuclear messages of the last 400 days). Legacy duration model only; tested for the spot model and not used (see above). |

## Configuration

The HA config flow is a four-step wizard (region → operator and tariffs → optional APIs → PV system).

Key options:

| Option (key) | Default | Notes |
|---|---|---|
| `language` | asked in setup | Language of SPP's own dashboard, `/spp-home`: `fi`, `en` or `none` (no dashboard). Does not depend on Home Assistant's language. |
| `region` | `finland` | Only Finland is currently supported. |
| `operator` | `elenia` | One of `elenia`, `caruna_espoo`, `caruna_north`, `helen`, `custom`. |
| `custom_day_rate`, `custom_night_rate` | from operator | Override per-tariff if `operator = custom`. |
| `custom_vat` | 1.255 | VAT multiplier. |
| `custom_energy_tax` | 0.02325 EUR/kWh | Class I (2026). |
| `seller_margin` | 0.0 EUR/kWh | Set from your electricity contract. |
| `nordpool_entity` | "" | Optional HACS Nordpool sensor: 15-minute published prices, updated as soon as they are out. |
| `nordpool_includes_vat` | false | Set if that sensor's prices already include VAT. |
| `enable_pv_selling` | false | Fills the selling-price sensor. |
| `pv_sell_commission` | 0.002 EUR/kWh | Used by the selling-price sensor and by the PV-aware effective price. |
| `fingrid_api_key` | "" | Free key from data.fingrid.fi. Enables Fingrid data fetches for the duration model and the solar sub-model retraining. |
| `enable_neighbor_prices` | true | Toggles SE1/SE3/EE fetches. |
| `enable_dtaci_dk` | false | Enables the per-(direction, k) DtACI calibration on the D(k) curves. |
| `se1_term` | `on` | v2.22.0 FI–SE1 term: `off`, `shadow` (computed, shown and scored, not applied) or `on` (applied to the point forecast). `on` and `shadow`/`off` have a calibration history each: the first switch to `on` starts a new one, and switching back restores the old one. |
| `pv_capacity_kwp` | 0.0 | 0 disables PV-aware outputs. |
| `pv_tilt_deg` / `pv_azimuth_deg` / `pv_system_efficiency` | 45 / 180 / 0.85 | Internal PV estimator parameters. Irradiance is fetched for Home Assistant's location, rounded to 0.1°. |
| `pv_external_entity` | "" | Optional HA sensor to override the internal PV estimate. Supported attribute conventions: `forecast` (list[dict]), `wh_hours` (dict), `watts` (dict), `irradiance` (list). |
| `pv_export_grid_fee` | 0 EUR/kWh | Extra fee on exported energy. |
| `annual_consumption_kwh` | 12 000 | Typical total annual household demand from the bill. Drives the baseload via a Finnish monthly seasonal profile. |
| `consumption_entity` | "" | Optional HA consumption sensor for adaptive baseload (14-day rolling smoothing + 5 % hysteresis). |
| `consumption_profile_entity` | "" | Optional — entity ID of a sensor published by an external EMA module (e.g. `HA-consumption-profiler`, separate repo) carrying the household's learned consumption profile. Used by the PV-aware CVaR computation. When empty, the integration falls back to a synthetic Finnish-typical profile calibrated to `annual_consumption_kwh` and flags the resulting CVaR as `data_provenance: synthetic_cold_start`. |

## Installation

See [INSTALLATION.md](INSTALLATION.md) for the step-by-step setup with screenshots. Short version:

1. Add this repo as a HACS custom repository (type: Integration), download, and restart Home Assistant.
2. **Settings → Devices & Services → Add Integration → Spot Price Predictor**.
3. Follow the four-step wizard.

## Retraining the bundled models

Use the `spot_price_predictor.retrain_models` Home Assistant service to refit the artifacts in place from cached data — no PC-side training or coefficient upload required.

```yaml
service: spot_price_predictor.retrain_models
data:
  layers: ["seasonal", "spike", "solar", "se1"]   # omit to refit all four
  # fingrid_api_key: "..."                  # only needed for the solar layer
```

| Artifact | Produced by | Layers it carries |
|---|---|---|
| `data/seasonal_components_default.json` | `studies/build_weather_free_model.py` | L1 — weather-free FI components (day-type hour profile, day, week) plus neighbour and temperature components |
| `data/spike_model_default.json` | `studies/build_weather_free_model.py` | L2 Ridge `ridge_coef`, L3 `ar1_phi`, L4 tails, `capacity_reference`, `nuclear`, `intraday_blend`, `neighbour_wind` |

`seasonal` and `spike` are one model since v2.20.0: requesting either refits both, from `data_store/`, on
2023-01 onward (the 2021–2022 crisis years were measured to make it worse), and the result is validated before
it is installed. Since v2.21.0 it includes neighbour wind when `data_store/market_neighbour_weather.parquet` exists
(`python src/data_store.py update` fetches it, no key needed); without that file the model is trained without
neighbour wind, as v2.20.

| Artifact | Produced by | Layers it carries |
|---|---|---|
| `data/se1_model_default.json` | `studies/build_se1_model.py` | v2.22.0 SE1 price ridge and the FI–SE1 gate (c, k, b0, b1). The `se1` layer refits the ridge from `data_store/` and keeps the installed gate; refitting the gate needs the walk-forward study rows (run the builder after the study scripts). |
| `data/solar_submodel_default.json` | `studies/v253_solar_submodel.py` | Clear-sky × cloudiness solar production sub-model (used by PV-aware path) |

On completion the service fires the `spot_price_predictor_models_retrained` Home Assistant event so automations can react.

Other services available on the integration: `spot_price_predictor.force_refresh` (re-runs a coordinator cycle), `spot_price_predictor.model_info` (persistent notification with current artifact metadata), `spot_price_predictor.upload_coefficients` and `spot_price_predictor.reset_coefficients` (manage the legacy v2.2 user-coefficient file).

## Localization

The system is driven by `config/regions/finland.yaml`. To support a new region, create a new YAML file (`sweden.yaml`, etc.) covering price API endpoints, weather stations, holidays, consumer pricing, and neighbour price sources, then refit via the retrain service with regional cached data.

## Technical Documentation

- [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md) — Architecture, the four-layer pipeline, PV-aware pricing, DtACI calibration, retraining (English).
- [TEKNINEN_TOTEUTUS.md](TEKNINEN_TOTEUTUS.md) — Sama suomeksi.
- [INSTALLATION.md](INSTALLATION.md) — Step-by-step setup with screenshots.
- [docs/dk_cheap_peak_migration.md](docs/dk_cheap_peak_migration.md) — Canonical duration-sensor schema reference.
- [docs/dtaci_layer.md](docs/dtaci_layer.md) — DtACI online calibration: algorithm details, state persistence, troubleshooting.
- `studies/results/` — Supporting analyses and release notes.

## License

[MIT](LICENSE)
