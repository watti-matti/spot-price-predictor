# v2.20.1 — Nordpool-derived sensors follow the Nordpool entity

## Fixed

`sensor.spot_price_predictor_spot_electricity_price` (and
`..._spot_electricity_selling_price`, when PV selling is enabled) did not
update when the Nordpool sensor did. Tomorrow's prices, published around
14:00–14:30 local, showed up only at the integration's next 6-hourly
refresh. The same delay applied to every hourly or 15-minute price change.

The cause: both sensors compute their value and `timeline` from the
configured Nordpool entity, but they were written only when the
coordinator refreshed. Nothing listened to the Nordpool entity itself.

Both sensors now update:

- whenever the Nordpool entity's state or attributes change, and
- at the top of every hour, so the 07:00 / 22:00 day/night
  transfer-tariff switch shows even when the spot price does not change
  that hour.

The listeners are removed when the integration unloads. Nothing is
registered when no Nordpool entity is configured. (#3)

## Not changed

- The forecast model is the v2.20.0 model, so model fingerprints and
  calibrator state carry over.
- No configuration, entity or service changes.
