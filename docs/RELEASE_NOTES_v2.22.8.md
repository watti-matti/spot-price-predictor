# Spot Price Predictor v2.22.8 — DtACI says when its next update is due

DtACI updates once a day. The forecast for day D is recorded before D's prices are published, at about 13:45 the day before. Day D is then scored at its first update after midnight.

Until now the card could not show where that cycle stood. A counter stuck at 0 looked like a fault even when the next update was simply not due yet, for example right after an install that came after the day's publication.

- **New diagnostics** in `dtaci_diagnostics`:
  - `pending_dates`: days whose forecast is recorded and waiting to be scored;
  - `next_update_date`: the first of those;
  - `last_scored_date` and `scored_days`.
- **New sensor attributes** on the duration-forecast sensor:
  - `dtaci_pending_dates`
  - `dtaci_next_update_date`
  - `dtaci_last_scored_date`
- **DtACI view** (`docs/yaml_examples/spp_dashboard.yaml`): a "Daily update" line under the key figures. It shows:
  - the updates so far;
  - the last scored day;
  - when the next update is due, or, if no forecast is recorded yet, when tomorrow's will be.

  The cold-start note now points to the grey band-level line instead of saying the charts stay empty.

## Upgrade notes

- **No model change and no calibration reset.**
- **Paste the dashboard again** to get the status line. Before this release the line reads "status needs v2.22.8".

## Tests

- `tests/test_dtaci_pending_restart.py`: the status is empty on a fresh start, lists a recorded day as pending across a restart, and moves it to last-scored once its day is fed.
- `tests/test_dtaci_realised_coverage.py`: the header renders both the waiting case and the idle case.
