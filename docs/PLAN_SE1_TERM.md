# Plan: the FI–SE1 term in the integration (v2.22.0)

**What ships:**

    FI = R + (b0 + b1·lead/168) · logistic((c − (R − S1)) / k) · (S1 − R)

- **R** is today's final point forecast: L1 + L2 + L3, the floor, then the per-hour bias corrector.
- **S1** is a new hourly SE1 price forecast (the `+near+shape` model).
- **c = 15 EUR/MWh, k = 10.** b0 and b1 are fitted offline and shipped in the artifact.

**Study evidence** (`studies/results/step3_fi_se1_asym.md`), holdout 2025-07 … 2026-11 against production:
- all hours −5.2 % (DM t 8.3), winter −4.7 %
- all lead days 4–8 % better
- top-10 % hours +1.8 %, within the peak guard

## What the SE1 model needs live

| input | in the study | live today | gap |
|---|---|---|---|
| SE1 price history (origin day, 7-day mean, held hourly shape, last week) | data store | elprisetjustnu, 8 days back | none |
| connected zones' latest day mean and 7-day change: FI, SE2, SE3, NO4 | data store | FI, SE3 yes; SE2 not fetched; **NO4 not available** (elprisetjustnu is Sweden only) | add SE2 (same API); **NO4 dropped** (step 0) |
| weather as issued, by lead: wind proxy and temperature for FI, SE north, SE south, EE | `*_weather_issued` | FI from the weather fetch; SE north, SE south and EE from `fetch_neighbour_wind` (v2.21, same sites and weights) | check the areas and weighting match the data store exactly |
| FI solar (ghi) as issued, × 6-hour blocks | `fi_weather_issued` | FI weather fetch | none |
| Swedish nuclear out at the target hour, UMM SE3 as known | `market_umm_nuclear` | `fetch_nuclear_outage_schedule` fetches nuclear messages for every area | port `se_out_gw` (the reactor, generator and unit maps) into the integration |
| SE1+SE2 reservoir, at least 7 days old | ENTSO-E A72 | **not available**: needs an ENTSO-E key, and the integration has only a Fingrid key | **dropped** (step 0) |
| calendar (local hour × day type, annual) | yes | yes | none |

## Steps

### 0. Settle the live feature set in the study (before any integration code): DONE

**Result** (`studies/results/step3_se1_live_features.md`): both NO4 and the reservoir are dropped.
- Without them, the gated FI term on the holdout is −5.1 % (t 7.6) with winter −4.6 % and top-10 % +1.8 %, against −5.2 % with both.
- The gate stays at c = 15, k = 10.
- **Caveat:** without the reservoir, the selection-window winter (January–February 2025) is weaker for SE1 itself. The holdout winters show no such effect.

**Live feature set:**
- SE1, FI, SE2 and SE3 prices
- the FI, SE north, SE south and EE weather as issued
- FI solar
- Swedish nuclear unavailability (UMM)
- calendar

**The original step:**

- **Refit the SE1 model without NO4 and without the reservoir,** one at a time and together.
- **Re-score the gated term on both windows.**
- **Decision rule:**
  - an input is dropped if dropping it costs less than 0.5 % on all hours and doesn't move the top-10 % hours by more than 1 %
  - otherwise the live source is added (NO4 from Nord Pool's public price API; the reservoir only if a keyless source exists)
- **Also check:** the gate parameters (c, k) chosen on the reduced model, still on the selection window only.

### 1. An offline builder and artifact: DONE

- **Design module:** `custom_components/spot_price_predictor/se1_term.py` is a pure numpy module holding the design, ridge fit, prediction, gate, apply and validate functions. The builder and the integration share it.
- **Builder:** `studies/build_se1_model.py` builds the design inputs from the data store.
  - Check: with `--check-month 2026-10` it reproduces the study's walk-forward SE1 forecasts to 8.5e-14 EUR/MWh over 4,805 hours.
- **Artifact:** `data/se1_model_default.json` has 154 features, trained on 2023-01-15 … 2026-11.
  - Gate: c = 15, k = 10, b0 = 0.498 and b1 = 0.612, fitted on 135,160 walk-forward rows from 2024-07.
- **Retraining:** `retrain.py` gains layer `se1`.
  - It refits the ridge and **keeps the installed gate**, because the gate needs the walk-forward study rows.
  - To refit the gate, run the builder after the study scripts.
- **Tests:** `tests/test_se1_term.py` covers the design shape, the published-lag rule, the shipped artifact, the gate shape and smoothness, the fallback, the gate design against the gate weight, and the validator.

**The original step:**

- **Builder:** `studies/build_se1_model.py` trains the SE1 ridge (the chosen feature set, the same code path as the study's `+near+shape` design) and fits b0 and b1 of the gate on the recipe + L3 rows.
- **Artifact:** `data/se1_model_default.json`, holding:
  - the feature spec and ridge coefficients
  - the NEAR zone list and the gate (c, k, b0, b1)
  - the train window and a data-store snapshot hash
- **Retraining:** `retrain.py` gains an SE1 layer, refitted together with the spike model, because the gate depends on R.

### 2. Data fetches in `api_client.py`: DONE

- **Prices:** `fetch_neighbor_prices(sweden_zones=...)` fetches SE2 on request. The default stays SE1 and SE3, so existing behaviour is unchanged.
  - FI history comes from the existing `fetch_spot_prices_historical(days=9)` (Sahkotin). The SE1 design needs about 8 days of FI and SE prices.
- **Outage notices:** `fetch_nuclear_outages_by_area(("FI", "SE3"))` makes ONE UMM request and parses it with the pure `parse_umm_nuclear`.
  - `fetch_nuclear_outage_schedule()` is now a wrapper returning the FI entries, as before.
- **Swedish nuclear:** `se1_term.se_out_gw(entries, hours)` is a port of the study's reactor reconstruction.
  - Parity: it is identical to `diag_se_nuclear_outages.se_out_gw` at 279 origins, 2023 … 2026 (max difference 0 GW).
  - Live check (2026-11-28): the live API gives 57 SE3 entries with no unmapped units. The reconstructed outage over the next 170 h equals the data store's (2.19 GW, then 1.07 GW from 2026-12-02).
- **Tests:** `tests/test_se1_fetch.py` and the outage tests in `tests/test_se1_term.py`.

**The original step:**

- **Prices:** add SE2 to `fetch_neighbor_prices`.
  - The 8-day history is enough for the 7-day features.
  - The fetch runs whenever the SE1 term is enabled, independent of the old `enable_neighbor_prices` option.
- **Swedish nuclear:** compute SE3 nuclear unavailability from the existing outage schedule, using the ported `se_out_gw`. The schedule is as published at fetch time, so it is honest at issue time by construction.

### 3. Pipeline (`pipeline.py`) and coordinator: DONE

- **Pipeline:**
  - `Pipeline(..., se1_mode=)` loads and validates `se1_model_default.json`. A missing or invalid file means mode "off".
  - `se1_forecast(inputs)` gives the SE1 forecast.
  - `compute_forecast(..., se1_eur_mwh=, lead_h=)` applies the term after the bias corrector and before the fan chart, and re-applies the floor.
  - It always reports `se1_eur_mwh`, `se1_weight`, `fi_with_se1_eur_mwh` and `fi_without_se1_eur_mwh`. Only "on" replaces the point forecast.
  - The model fingerprint includes the term only in "on" mode, so shadow mode doesn't restart the calibrators.
- **Coordinator:**
  - `CONF_SE1_TERM` defaults to "shadow"; the UI comes in step 4.
  - One price fetch serves both uses: SE2 is added and filtered out of the old neighbour path.
  - It adds the 9-day FI history and the SE3 outage entries.
  - `_se1_forecast` builds the inputs with `se1_term.weather_series` and `live_inputs`.
  - Any missing input switches the term off for the cycle. The reason appears in the `pipeline_se1_*` diagnostics.
- **Parity:** `tests/test_se1_live_parity.py` replays 8 origins (DST changes, Christmas Eve, Midsummer included) from the data store through `live_inputs`, given only the prices published at each origin. The design equals the study builder's to 1e-9.
- **Live smoke run (2026-11-28):** the real keyless APIs give a complete input set: 216 h of SE1/SE2/SE3, 239 h of FI, 192 h of weather and 57 SE3 entries. The SE1 forecast and the gate weights are plausible, and the shadow forecast is unchanged.
- **Gate above 1 at long leads:** the fitted gate weight exceeds 1 at long leads (b0 + b1 = 1.11 at lead 168 h). That is the fitted value, kept as studied.

**The original step:**

- **New module `se1_term.py`:** `se1_forecast(...)` builds the design from the aligned inputs, and `apply(R, S1, lead)` applies the gate.
- **Order:** it runs **after** the bias corrector and before L4. The floor is re-applied.
- **Learning stays as studied:** the bias corrector and DtACI keep learning from their current inputs, so the term is evaluated exactly as in the study.
- **Fallback:** if any SE1 input is missing or stale, the term is off (g = 0) and the forecast equals today's. A warning is logged and a sensor attribute shows why.
- **Model hash:** the artifact's hash joins the model hash, so the fan-chart and D(k) DtACI bundles restart when the term changes the residuals. As at every release, this costs a short warm-up.

### 4. Transparency (`sensor.py`): DONE

- **Forecast rows:** each row of the price-forecast sensor carries `se1_eur_mwh`, `se1_weight`, `fi_with_se1_eur_mwh` and `fi_without_se1_eur_mwh` while the term runs.
  - The issued-forecast ledger keeps them (`known_prices.SE1_FIELDS`).
  - A published hour shows them only as they were issued, never recomputed after publication.
- **Live score:** a new module `se1_shadow.py` takes, once a day, the first forecast at or after 06 UTC (the study's origin) for every unpublished hour, with and without the term.
  - When prices are published, it sums the absolute errors by lead day and for hours at or above 123.5 EUR/MWh (the study's top-10 % level).
  - The state is in `.storage/spot_price_predictor_se1_shadow.json`.
- **Where it shows:** the price forecast sensor attribute `se1_term` gives the mode, whether the term ran this cycle, the reason if not, and the live score. The same values appear in `pipeline_diagnostics`.
- **Options:** `se1_term` is off / shadow / on (default shadow until v2.23.0, then on), in English and Finnish. Saving reloads the entry.
- The existing per-lead price verifier (the CVaR input) is unchanged; the shadow score is separate.
- **Tests:** `tests/test_se1_shadow.py`.

**The original step:**

- **Forecast rows:** each row gains `se1_forecast`, `se1_weight` (g) and `fi_without_se1` (R). The issued forecast is shown beside the actual price, as now. Nothing is blended after the fact.
- **Config option:** `se1_term` is off / shadow / on, and the default is **shadow** for the first release.
  - In shadow mode the published forecast is R, and the attributes carry what the term would have issued.
  - `price_forecast_verifier` scores both against the actual prices.

### 5. Tests: DONE

New SE1 test files and what they cover:

| test file | covers |
|---|---|
| `test_se1_term.py` | design, artifact, gate, fallback, Swedish outages (study parity on the data store), weather conversion |
| `test_se1_fetch.py` | SE2 prices; FI and SE3 from one UMM request |
| `test_se1_live_parity.py` | live inputs equal the study's at 8 replayed origins |
| `test_se1_shadow.py` | live score; issued SE1 fields |
| `test_se1_coordinator_wiring.py` | `known_prices.shown_forecast` (a published hour shows SE1 values only as issued), plus source guards for the coordinator wiring, which needs HA to import |
| `test_pipeline.py` | shadow / on / off, fingerprint only when on, missing artifact |

- **Dashboard example:** `docs/yaml_examples/se1_term_card.yaml` shows the shadow-score table and a chart of FI with and without the term, SE1 and the published price. It passes the dashboard lint. (Removed on 2026-12-10; the same score is now the SE1 shadow view of `docs/yaml_examples/spp_dashboard.yaml`.)
- **Full suite:** 788 passed, 5 skipped.

**The original step:**

- **Parity:** like `test_harness_production_parity.py`. For replayed origins from the data store, the integration's S1 and gated FI must match the study rows within 0.01 EUR/MWh.
- **Unit tests:** gate shape (g → 0 as R − S1 grows, full weight near zero), fallback when inputs are missing, NO4 / SE2 alignment by timestamp, and the SE3 outage reconstruction against `diag_se_nuclear_outages.se_out_gw`.
- **Undefined names and dashboard example tests:** update for the new attributes.

### 6. Release: notes and docs DONE; shadow period pending

- **Release notes:** `docs/RELEASE_NOTES_v2.22.0.md`, with the holdout table for the shipped model (no NO4, no reservoir): all hours −5.1 % (t 7.6), winter −4.6 %, every lead day 4–8 % better, top-10 % +1.8 %.
- **Docs:** the term is described in the README (pipeline, inputs, attributes, option, retrain layer), `TECHNICAL_GUIDE.md` and `TEKNINEN_TOTEUTUS.md`.
- **Version:** `manifest.json` is 2.22.0.
- **Pending:** the shadow period on the live Home Assistant, then the switch decision.

**The original step:**

- **v2.22.0:** release notes with the study table, and the README / TECHNICAL_GUIDE section on the term.
- **Shadow period:** at least four weeks in shadow mode on the live Home Assistant, compared by the verifier.
- **Switch to on** only if the live result agrees with the study: overall better, and the top-10 % hours no worse than +2 %.

## Not in this release

- The SE3 and EE models stay study-only. Estonia takes Finland's price, and SE3 reaches Finland only through SE1.
- The transmission UMM and capacity data are not wired. They may matter for rare long outages of Aurora, Fenno-Skan or Estlink; that would be evaluated separately, by sections known at the origin.
- The plan's winter (−10 %) and top-10 % (−15 %) targets are not reached by this term. They need the Finnish recipe's level in tight hours.
