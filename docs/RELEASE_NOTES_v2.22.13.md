# Spot Price Predictor v2.22.13 — PV-aware prices use the published price

The PV-aware price curves were built from the forecast even for hours whose price was already published. The curves without PV have used published prices since v2.20.3, so the two could disagree for the same hour, even at night when there is no sun. A day's cheapest hours could then show a price that was too low or too high.

## Fixed

- **PV-aware D(k) (`dk_*_pv_*`) uses the published price for every hour that has one**, and the forecast for the rest.

## New

- **`published_effective_eur_kwh` in the forecast rows**: the PV-aware price worked out from the published price. It is there only for hours with a published price, and only with PV set up. `effective_eur_kwh` still holds the forecast, so the two can be compared.

## Upgrade notes

- **Only installations with PV are affected.**
- **No price model change and no calibration reset.**
- **SPP's own dashboard needs no change.**
- **In your own charts of the hourly PV-aware price**, use `r.published_effective_eur_kwh ?? r.effective_eur_kwh` to show the published price where there is one.

## Tests

- `tests/test_pv_dk_published_prices.py` runs the coordinator with published prices for all, some and none of a day's hours.
