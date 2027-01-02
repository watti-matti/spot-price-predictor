# Installation

Text-only by design — Home Assistant's UI changes faster than screenshots can be maintained, and a stale picture is worse than none.

**Requirements:** Home Assistant with [HACS](https://hacs.xyz). No API keys are required (a free Fingrid key is recommended), and no other integration is needed. Finland only.

---

## 1. Add the repository to HACS

**HACS → ⋮ (top right) → Custom repositories**

- Repository: `https://github.com/watti-matti/spot-price-predictor`
- Type: **Integration**

Add it, then search HACS for **Spot Price Predictor** and download it. Restart Home Assistant.

## 2. Add the integration

**Settings → Devices & Services → Add Integration → Spot Price Predictor**

The setup wizard has **four steps**. Only the first two need any thought; the last two can be accepted as-is.

### Step 1 — Language and region

Choose the language of SPP's dashboard: **Suomi**, **English**, or **no dashboard**. It does not depend on Home Assistant's own language. `finland` is the only region currently shipped, and it is the default.

### Step 2 — Operator and pricing

Pick your distribution network operator so transfer tariffs are right. Built-in rates (EUR/kWh, excl. VAT):

| Operator | Day | Night |
|---|--:|--:|
| `elenia` | 0.0361 | 0.0220 |
| `caruna_espoo` | 0.0221 | 0.0221 |
| `caruna_north` | 0.0407 | 0.0249 |
| `helen` | 0.0354 | 0.0354 |
| `custom` | you set them | you set them |

Day rate applies 07:00–22:00 local, night rate 22:00–07:00. Choose `custom` if your operator is not listed or your contract differs — you then also set VAT (default `1.255`) and energy tax (default `0.02325` EUR/kWh).

Other fields in this step:

| Field | Default | What it does |
|---|---|---|
| `seller_margin` | `0.0` | Your electricity retailer's margin, EUR/kWh. Add it or your consumer prices read low. |
| `nordpool_entity` | empty | Entity ID of a sensor from the HACS [Nordpool](https://github.com/custom-components/nordpool) integration. Optional: without it, or with Home Assistant's own Nord Pool integration (whose sensors carry no price list), the published prices come from the integration's own hourly source. Set it to get 15-minute prices and tomorrow's prices as soon as they are out. Cents and EUR/MWh are converted. |
| `nordpool_includes_vat` | off | Turn on if that Nordpool sensor is set to include VAT; otherwise VAT is added twice. |
| `enable_pv_selling` | off | Fills the selling-price sensor. |
| `pv_sell_commission` | `0.002` | Your retailer's commission on exported energy, EUR/kWh. |

> **Check `seller_margin` against a real bill.** It is the single most common reason consumer prices look wrong, and the default of 0 is right for almost nobody.

### Step 3 — Optional APIs

All three can be left alone; the Fingrid key is worth adding.

| Field | Default | What it does |
|---|---|---|
| `fingrid_api_key` | empty | Free key from [data.fingrid.fi](https://data.fingrid.fi). **Recommended.** Supplies nuclear availability and installed wind and solar capacity. Without it the forecast works, but its nuclear term stays off. |
| `enable_neighbor_prices` | on | Swedish and Estonian prices as model inputs. Free, no key. Leave on. |
| `enable_dtaci_dk` | off | Adaptive confidence bands on the duration curves. Warms up over ~5 days. |

### Step 4 — PV and consumption

Leave `pv_capacity_kwp` at `0` if you have no solar — everything PV-related is then simply absent, and you are done.

With PV:

| Field | Default | Notes |
|---|---|---|
| `pv_capacity_kwp` | `0` | Your array size. `0` disables all PV outputs. |
| *(location)* | Home Assistant's | The built-in estimate uses the weather at your Home Assistant location, sent to Open-Meteo rounded to 0.1° (about 10 km). |
| `pv_tilt_deg` | `45` | Panel tilt. |
| `pv_azimuth_deg` | `180` | 0 = N, 90 = E, 180 = S, 270 = W. |
| `pv_system_efficiency` | `0.85` | Lumped DC/AC, soiling and wiring losses. |
| `pv_external_entity` | empty | Use an existing PV-forecast sensor instead of the internal estimate. Days it does not cover use the estimate if `pv_capacity_kwp` is set. |
| `pv_measured_power_entity` | empty | A live PV power sensor. Enables the intraday nowcast correction. |
| `pv_export_grid_fee` | `0` | Grid fee on exported energy, on top of the seller commission. |

Consumption, used for the PV-aware cost figures:

| Field | Default | Notes |
|---|---|---|
| `annual_consumption_kwh` | `12000` | **Total** yearly consumption from your bill — including heat pump, EV and water heater. |
| `consumption_entity` | empty | Any consumption sensor (cumulative kWh, utility meter, or instantaneous power). Auto-detected and smoothed. |
| `consumption_profile_entity` | empty | An external hourly profile sensor, if you run one. |

Submit. The integration creates a device named **Spot Price Predictor**.

## 3. Verify

**Settings → Devices & Services → Spot Price Predictor**

| Sensor | Created |
|---|---|
| Price Forecast | always |
| Duration Forecast | always |
| Spot Price Forecast FI | always — Nordpool-compatible, drop-in for EMHASS and ApexCharts |
| Effective Wind Speed | always — diagnostic |
| Spot Electricity Price | always — published price |
| Spot Electricity Selling Price | always — empty until `enable_pv_selling` is on |
| PV Power Forecast | always — unavailable without PV |

Open **Price Forecast** and check its attributes: `forecast` should hold ~170 hourly rows, each with `spot_eur_mwh` and `consumer_eur_kwh`. If it does, you are running.

The first forecast appears within a few minutes. Bias correction needs a few days of realised prices before it starts adjusting — see the note below.

## 4. Dashboard

SPP adds its dashboard, **Spot Price Predictor** (`/spp-home`), to the sidebar in the language you chose in setup. The charts need `apexcharts-card` from HACS (Frontend). It has four views:

- **Forecast**: published and forecast price with wind, plus temperature and your PV power in W, or the Finnish solar irradiance if you have no PV.
- **Cost by duration**: D(k) with and without PV.
- **DtACI**: calibration of the D(k) bands.
- **SE1 term**: the FI–SE1 term's live score, showing whether it helps.

**To change the language**, or to add or remove the dashboard: **Settings → Devices & Services → Spot Price Predictor → Configure → 🌐 Dashboard language / Kojelaudan kieli**. Home Assistant's own language does not matter. Reload a page that is open.

**If you updated from a version before v2.24.0**, SPP adds no dashboard until you choose a language there. You can then delete a dashboard you pasted earlier.

**To edit the dashboard**, paste [`spp_dashboard.yaml`](docs/yaml_examples/spp_dashboard.yaml) into a dashboard of your own (⋮ → Raw configuration editor). `/spp-home` itself cannot be edited, but it is updated with SPP.

**Suomeksi:** SPP lisää kojelaudan sivupalkkiin itse. Valitse kieli kohdassa **Asetukset → Laitteet ja palvelut → Spot Price Predictor → Määritä → 🌐 Kojelaudan kieli / Dashboard language** ja lataa avoinna oleva sivu uudelleen. Jos haluat muokata kojelautaa, liitä [`spp_dashboard_fi.yaml`](docs/yaml_examples/spp_dashboard_fi.yaml) omaan kojelautaasi.

---

## Changing settings later

**Settings → Devices & Services → Spot Price Predictor → Configure.** Every field above can be changed without reinstalling.

## What to expect from accuracy

MAE is about **24 EUR/MWh against a mean price near 50** — this is a *ranking* tool, not a price oracle. The cheap-hour/expensive-hour ordering that drives EV charging and deferrable loads is reliable well before the absolute level is. See [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md) for the measured numbers.

After installing, or after any model update, the bias corrector starts cold and needs a few days of realised prices before it corrects. Forecasts are usable immediately but slightly less accurate during that window.

## Updating

HACS notifies you of new releases. Download and restart Home Assistant. Your settings and accumulated calibration history are preserved.

## Troubleshooting

**No sensors after adding the integration** — restart Home Assistant. HACS downloads files but the integration only loads on restart.

**Consumer prices look wrong** — check `seller_margin` first, then the operator selection. Together they account for most of the difference between spot and what you actually pay.

**Forecast stuck or missing** — check **Settings → System → Logs** for `spot_price_predictor`. The integration logs a warning rather than failing hard when an upstream API is unavailable.

**Refit prompt** — if the `pipeline_diagnostics` attribute shows `refit_recommended: true`, the calibrator has seen sustained drift. Update to the newest release, which carries refreshed models. The `spot_price_predictor.retrain_models` service works only in a full checkout of the project, not in a HACS installation.
