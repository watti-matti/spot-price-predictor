# Spot Price Predictor v2.22.3 — DtACI shows the coverage it actually achieved

**What changed.** The DtACI diagnostics now report *measured* coverage. Before this release, the card's "Realized" figure was not measured.

## The problem

The DtACI diagnostics card showed a **Realized** coverage beside the 90 % target. That number was `1 − effective_alpha`: the level the calibrator is currently *aiming for*, not how often the band actually held the price.
- **During warm-up it read exactly 90 %,** because every statistic starts at the target. That looked like a perfect result rather than "nothing measured yet".
- **The per-k coverage bars had their y-axis floored at 70 %,** so any statistic whose level drifted lower disappeared from the chart instead of showing its value.

## The fix

- **Realised coverage is measured.**
  - **What is counted:** each DtACI instance now records, for every day it is updated after warm-up, whether the actual D(k) fell inside the band the instance held just before that update. That is the band it would publish for the stored forecast of that day.
  - **Window:** the last 30 such days are kept.
  - **When it is reported:** `coverage` (per statistic) and `dtaci_fi_mean_coverage` (the mean over the statistics that have one) are `null` until a statistic has 7 days with live bands. A coverage figure from fewer days would be noise.
- **The old figure keeps its own name.** It is still available as `adaptive_level` per statistic and `dtaci_fi_mean_adaptive_level` on the sensor. The card labels it a working parameter.
- **New attributes:**
  - `dtaci_fi_coverage_instances`: how many of the 48 statistics have a measured coverage
  - `dtaci_fi_coverage_days`: the fewest days any statistic has recorded
- **The card** (`docs/yaml_examples/dtaci_diagnostics_card.yaml`):
  - It says **Realised**, showing "– (not measured yet)" until coverage exists, and shows the adaptive level separately.
  - Its per-k bars run 0–100 % and show realised coverage.
  - Every figure shows "–" instead of a template error when an attribute is missing.

## The hourly drift monitor

The same mix-up fed the hourly fan chart's refit monitor (`refit_recommended`, `consecutive_drift_hours`). It watched the 0.9 band's adaptive level rather than how often the band held the price.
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

- **No model change and no calibration reset.** The saved DtACI state gains a `hits` list. State saved by earlier versions loads unchanged and starts the list empty.
- **The realised figures appear gradually:** 7 days after each statistic's bands go live, so roughly 12 days after a cold start. A fresh cold start reaches bands after 5 daily updates.
- **Re-paste the diagnostics card** from `docs/yaml_examples/dtaci_diagnostics_card.yaml`. The old card still renders, but its "Realized" now shows the measured value, or nothing while that value is null.
- **`dtaci_fi_mean_coverage` changed meaning** (and can now be `null`). Any template of your own that reads it now receives measured coverage. Use `dtaci_fi_mean_adaptive_level` for the old value.

## Tests

- `tests/test_pipeline.py` (drift monitor): a well-calibrated stream does not fire; a band left too wide after volatility falls fires while its adaptive level reads exactly 90 %; unmeasured hours are skipped; drift is counted per hour; pre-v2.22.3 fan and monitor state loads.

- `tests/test_dtaci_realised_coverage.py`:
  - **What is recorded:** outcomes only after warm-up, nothing reported before 7, the figure equals the share inside the band held before each update, and the 30-day window rolls.
  - **State:** it round-trips, and pre-v2.22.3 state loads.
  - **Cold start:** the bundle reports no coverage.
  - **The card:** rendered with Jinja, it shows "not measured yet" during cold start and the measured percentage once warm, and it never says "Realized".
