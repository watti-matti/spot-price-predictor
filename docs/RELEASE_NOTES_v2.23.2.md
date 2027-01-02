# Spot Price Predictor v2.23.2 — SPP sets its sensors' ids itself

When an update adds a sensor and the SPP device is in an area, Home Assistant puts the area's name into the sensor's id, for example `sensor.home_spot_price_predictor_pv_power_forecast`. The dashboards look for `sensor.spot_price_predictor_pv_power_forecast`. They then showed the solar irradiance chart to a home that has PV set up, and could keep the DtACI charts hidden.

## Fixed

- **SPP now sets the ids of all its sensors**, so a new installation or a newly added sensor gets the id that the dashboards and the README use.
- **Both example dashboards (English and Finnish) explain how to correct an id** that already has the area's name in it.

## Upgrade notes

- **Ids you already have do not change**, so that your own dashboards and automations keep working. If an id has your area's name in it:
  1. Go to Settings → Devices & services → Entities and search for `spot_price_predictor`.
  2. Open the sensor, go to its settings and remove the area's name from the entity ID. Check these two first:
     - `sensor.spot_price_predictor_pv_power_forecast` selects the PV power or the irradiance chart.
     - `sensor.spot_price_predictor_dtaci_scored_days` shows and hides the DtACI charts.
- You do not need to paste the dashboard again; only its comments changed.
- **No price model change and no calibration reset.**

## Tests

- `tests/test_entity_ids.py`: every sensor sets its own id, and both dashboards use only ids that SPP sets.
- The rule was read from the source of Home Assistant 2026.12.4. It has not been tried in a live Home Assistant.
