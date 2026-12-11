# Spot Price Predictor v2.22.7 — DtACI's bias correction reaches the forecast

With DtACI on, the integration learns how far each daily cost figure D(k) tends to miss: for example, that the priciest hour keeps coming in 2 c/kWh above forecast. Two faults kept that correction from having any effect:

- **The corrected figures were never published.** DtACI computed them, then dropped them. Only the band edges were written, so every chart and every planner still read the uncorrected forecast. The bands were drawn around the corrected figure, so once the bias was larger than the band's half-width, the band no longer contained the forecast shown with it. The per-k bias chart showed non-zero values the whole time, which made the correction look active.
- **The correction started weak.** Each statistic's bias estimate started from zero. When it switched on after 7 days it applied only about 21 % of the bias it had measured, and about 50 % after three weeks.

## Fix

- **Corrected figures are published** on each forecast day whose prices are not out yet, next to the uncorrected ones:
  - `dk_cheap_corrected_eur_kwh` and `dk_peak_corrected_eur_kwh`, the corrected D(k) curves. The bands are centred on these.
  - `dk_cheap_pv_corrected_eur_kwh` and `dk_peak_pv_corrected_eur_kwh`, with PV.
  - `pv_aware_mean_corrected_eur_kwh`, `pv_aware_p5_corrected_eur_kwh`, `pv_aware_p95_corrected_eur_kwh` and `pv_aware_cvar95_corrected_eur_kwh`, with PV. These take the correction of the whole-day average, so the p5–p95 range keeps its width.
- **The uncorrected keys keep their meaning.** DtACI learns from the uncorrected forecast, so `dk_cheap_eur_kwh` and the other existing keys are unchanged. Overwriting them would make each day's correction stack on the last.
- **The full correction applies from the first day it switches on.** Each bias estimate is now a plain running average until it has enough days, then hands over to the usual 21-day exponential average. A constant bias is applied in full at the 7-day gate.
- **Learned history is kept.** On the first start after upgrading, each saved bias estimate is scaled up to the value it would have reached without the zero start. Nothing is reset.

With PV, the curve and day corrections are a first-order transfer: the bias is learned on the curve without PV and added as a price-level shift.

`TECHNICAL_GUIDE.md` lists every new key.

## Example dashboards

- **`docs/yaml_examples/spp_dashboard.yaml` and `ha_dashboard.yaml`:** the daily cost charts and the D(k) card plot the corrected figures where they are published, and the uncorrected ones otherwise (days whose prices are out, or DtACI off).
- **`docs/yaml_examples/spp_dashboard.yaml`, Forecast view:** the two 7-day average figures in the header showed N/A. They read the sensor's history, and Home Assistant does not record that sensor's attributes. They now read its current state.

## Upgrade notes

- **No model change and no calibration reset.**
- **Installs in their first month of DtACI see a one-off step up** in the corrected figures on the first start: the saved bias estimate is scaled to its full value. After about 31 days of updates the change is negligible.
- **Without DtACI (`enable_dtaci_dk` off) nothing changes.** No corrected keys are published.
- **Paste the dashboards again** to get the chart changes.

## Tests

- `tests/test_dtaci_ui_wiring.py`:
  - the published shift equals each statistic's learned bias;
  - the uncorrected keys stay untouched, and the bands are centred on the corrected figure;
  - the PV curves and the four PV day figures get the correction, and a cold bundle publishes the uncorrected figures unchanged.
- `tests/test_dk_dtaci.py`:
  - a constant bias is applied in full at the 7-day gate;
  - saved state from v2.22.6 is scaled on load and round-trips;
  - turning the faster start off explicitly survives a round-trip.
- `tests/test_spp_dashboard.py` checks that every cost series reads the corrected figure first, and that every key the dashboard reads is one the integration publishes.
