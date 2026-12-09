# Hourly fan drift monitor on measured coverage: 720-hour window, 5 pp / 336 h rule kept

**Result.** For the v2.22.3 drift monitor, which now watches the *measured* share of hours inside the 0.9 fan band, a **720-hour outcome window** works with the existing **5 pp drift / 336 consecutive hours** rule.
- **False alarms:** 1 in 16 simulated run-years of a well-calibrated stream.
- **Windows of 168 or 336 hours** raised 8 and 4 false alarms in the same 16 run-years.
- **A 1440-hour window** was quiet but missed 2 of the 3 real miscalibrations.
- **A hysteresis band** (clear at 2.5 pp) changed no alarm count at 720 hours, so the reset rule stays as it was.

Script: `studies/fan_drift_monitor_sim.py`. Numbers: `fan_drift_monitor_sim.json`.

## Setup

- **Synthetic data, not the live store.** Hourly errors are AR(1) with φ = 0.92, the measured lag-1 autocorrelation of hourly errors, with Student-t(4) innovations and a ±40 % intraday scale cycle.
- **Calibrator:** the errors run through the real `DtACI` (0.9 target, 720-score window, default γ ladder) for 2 years per run. Every warm hit or miss is recorded.
- **Window:** the share is taken over W hours and reported once 168 outcomes exist, as `HourlyFanChartCalibrator.realised_min_n` does.
- **Scenarios:**
  - **calm:** 8 runs, stationary.
  - **shift:** 3 runs, error scale ×3 for days 300–330.
  - **creep:** 3 runs, error scale rising 1× → 3× over the second year.

## Results

Alarms per run. Each run is 2 years.

| signal | sd (calm) | calm (8 runs) | shift (3) | creep (3) |
|---|---|---|---|---|
| adaptive level 1 − α_eff (pre-v2.22.3) | 4.8 pp | 0 ×8 | 0 0 0 | 0 0 0 |
| measured, W = 168 h | 3.9 pp | 2 0 1 1 0 1 2 1 | 1 1 3 | 2 2 1 |
| measured, W = 336 h | 2.7 pp | 1 0 1 0 0 0 2 0 | 2 1 3 | 0 0 2 |
| **measured, W = 720 h** | **1.6 pp** | **0 0 1 0 0 0 0 0** | **1 1 1** | **0 0 0** |
| measured, W = 1440 h | 0.9 pp | 0 ×8 | 0 0 1 | 0 0 0 |

Over the calm runs the measured coverage averages 91.1 %.

## Reading

- **The adaptive level never fired, even on a real miscalibration.** It swings by ±4.8 pp around the target, and that swing resets the 336-hour streak again and again. It is the calibrator's working parameter, not a coverage figure.
- **The shift alarms come after the shift, not during it.** At W = 720 every shift run fired 19–24 days after the error scale *fell back*, with the share at 97.6–98.6 %.
  - The score window was still full of the large errors, so the bands were too wide.
  - DtACI absorbed the rise itself.
  - Over-coverage counts as drift for this monitor, by design.
- **The creep was absorbed by DtACI.** No window flagged it consistently, so the alarms at 168 and 336 hours are best read as noise.
- **Why short windows over-alarm.** Hourly outcomes are strongly autocorrelated, so a 168-hour share is far noisier than 168 independent trials would be. A 720-hour share moves at most 0.14 pp per hour, so it does not flap around the threshold. That is also why hysteresis adds nothing.

## Choice and caveats

- **Settings:**
  - `realised_window = 720` and `realised_min_n = 168` for the hourly fan instances. That is 30 days, matching the score window and the D(k) bundles.
  - The monitor rule is unchanged.
- **The monitor now steps once per reconciled hour.** Before v2.22.3 it stepped once per `update_with_actuals` call. The coordinator makes that call once per day-ahead batch, so "336 hours" used to mean 336 days.
- **Caveat:** these are simulated errors. Tune the false-alarm rate again once the live installation has accumulated a few months of measured outcomes.
