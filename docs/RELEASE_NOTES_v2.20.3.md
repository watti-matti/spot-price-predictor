# v2.20.3 — the genuine forecast is kept beside the published price

## Fixed: v2.20.2 hid the model's errors

v2.20.2 removed the blend between the forecast and the published prices
by **replacing** the forecast fields of every published hour with the
published price. That was the wrong fix. In any chart of the forecast
series, the forecast then looked perfect exactly where its errors become
visible. With a model bias, a high actual price shown next to a much
lower forecast could also read as a downward price trend, when it is
really model error.

## Now

- **The forecast fields of every row always hold a forecast**:
  `spot_eur_mwh`, `consumer_eur_kwh`, P5–P95, and the effective and sell
  prices.
  - For an hour whose price is published, the fields hold the forecast
    **as issued before publication**: the last forecast made while that
    hour's price was unknown. These rows are marked
    `forecast_origin: "issued"` and carry `forecast_issued_at`.
  - The issued forecasts are kept in a persisted ledger
    (`.storage/spot_price_predictor_issued_forecast.json`, 72 hours of
    past hours), so they survive restarts.
  - Right after installing there is no issued value yet. Those rows show
    the forecast computed after publication and say so:
    `forecast_origin: "recomputed"`.
- **The published price is in separate fields**:
  `published_spot_eur_mwh`, `published_consumer_eur_kwh` and
  `published_sell_eur_kwh`, with `price_source: "published"`.
- **Day-level D(k) curves and the CVaR use published prices where they
  exist**, because they drive decisions. Their day entries are flagged
  `prices_published`.
- **Unchanged from v2.20.2:**
  - The AR momentum term is anchored on the last known hour.
  - DtACI and the lead-time verifier learn only from forecasts made
    before a day's prices were known.

(#5)

## Upgrade notes

- Dashboards that chart `consumer_eur_kwh` from the price-forecast sensor
  will again show the genuine forecast for published hours, next to the
  actual price from the Spot Electricity Price sensor. To chart the
  published price from the forecast sensor itself, use
  `published_consumer_eur_kwh`.
- Hours published before you upgrade have no issued forecast yet, so
  they show `forecast_origin: "recomputed"`. From the next publication
  onward, published hours carry the issued forecast.
- No model change. Calibrator state carries over from v2.20.2.
- No configuration, entity or service changes.
