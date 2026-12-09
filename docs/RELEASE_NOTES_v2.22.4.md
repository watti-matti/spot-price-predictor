# Spot Price Predictor v2.22.4 — the fan chart's refit monitor watches measured coverage

The mix-up fixed for the DtACI card in v2.22.3 also fed the hourly fan chart's refit monitor (`refit_recommended`, `consecutive_drift_hours`). It watched the 0.9 band's adaptive level rather than how often the band held the price.
- **What it watches now:** the measured share of the last 720 warm hours inside the 0.9 band. Nothing is counted until 168 hours exist.
- **It counts hours.** It used to step once per reconciled batch, and a batch is a whole day-ahead day, so its "14 days" were 336 days.
- **The rule is unchanged** (more than 5 pp from target for 336 consecutive hours). A simulation kept it: 1 false alarm in 16 run-years, while the old signal never fired even when the bands were clearly too wide. See `studies/results/fan_drift_monitor_sim.md`.
- **Fan diagnostics:**
  - New: `realised_coverage` and `realised_n` per band.
  - The adaptive level is now `adaptive_level`; it was `effective_coverage`.
  - These diagnostics are internal: no sensor or card reads them.
- **Saved state:**
  - Fan state saved earlier loads, and keeps its recent outcomes in the 720-hour window.
  - A monitor streak or flag saved earlier was built from the adaptive level, so it restarts; its trigger history is kept.

## Upgrade notes

- **No model change and no calibration reset.** The published forecast and its bands are unchanged; only the refit recommendation (`refit_recommended`) reacts differently.
- **The monitor needs 168 warm hours** before it counts anything, so it stays quiet for at least a week after upgrading.

## Tests

- `tests/test_pipeline.py` (drift monitor): a well-calibrated stream does not fire; a band left too wide after volatility falls fires while its adaptive level reads exactly 90 %; unmeasured hours are skipped; drift is counted per hour; pre-v2.22.4 fan and monitor state loads.
- Simulation: `studies/fan_drift_monitor_sim.py`, written up in `studies/results/fan_drift_monitor_sim.md`.
