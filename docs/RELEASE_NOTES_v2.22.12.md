# Spot Price Predictor v2.22.12 — works on any installation, and shows your own PV power

A review for use outside the author's Home Assistant found several things that worked only with a particular setup. This release fixes them, and the dashboard now shows your own PV power.

## Your PV power on the dashboard

- **With PV set up, the solar chart shows your own forecast PV power in W**, from the PV forecast sensor given in the settings or from the built-in estimate. Without PV it still shows the Finnish average irradiance in W/m².
- **New sensor `PV Power Forecast`** (W, this hour) and new field `pv_power_w` in the forecast rows. Both are forecasts, not measured production.
- **The built-in PV estimate uses the weather at your Home Assistant location** and your panels' tilt and direction. Before, it used the Finnish average. The location is sent to Open-Meteo rounded to 0.1° (about 10 km).
- **Days your PV forecast sensor does not cover are no longer counted as zero production.** They use the built-in estimate if a peak power is set; otherwise the chart line ends there.

## Works without a particular setup

- **The published price sensors always exist.** Before, the main dashboard chart failed unless both a Nordpool sensor and PV selling were set up.
- **No Nordpool sensor is needed.** Without one, or with a sensor that carries no price list, the prices the integration fetches itself are shown. These are hourly and update every 6 hours.
- **Nordpool sensors in cents or EUR/MWh are converted.** A new setting covers sensors that already include VAT. A sensor in another currency is not used.
- **Prices of exactly 0 are no longer dropped** from the published prices.
- **The day or night tariff follows Finnish time** even if the computer's clock is set to another time zone.
- **`retrain_models` says plainly that it needs the full project.** The HACS package has no training code or price history.
- **Notifications from the services** use Home Assistant's current interface.
- **pandas is no longer needed**, and numpy is declared as a requirement.
- **All settings have labels** in English and Finnish, and the device page shows the real version.
- **`ha_dashboard.yaml` no longer needs the Mushroom cards.**

## Upgrade notes

- **No price model change and no calibration reset.**
- **PV-aware prices can change** (`effective_eur_kwh`, `dk_*_pv_*`), because PV production is now estimated for your location and for all seven days.
- **Paste `docs/yaml_examples/spp_dashboard.yaml` again** to get the PV chart. It needs this release.
- **If your Nordpool sensor includes VAT**, turn on the new setting under Configure.
- **New entities:** installations without Nordpool or PV selling get the two published price sensors, and every installation gets `PV Power Forecast`, which is unavailable without PV.

## Tests

- `tests/test_portable_install.py`: price units, zero prices, VAT, the fallback prices, the entities of a default installation against the dashboards, PV coverage and location, declared packages and setting labels.
