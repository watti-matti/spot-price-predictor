# Spot Price Predictor v2.22.5 — DtACI no longer loses a day to a restart

DtACI learns once a day. On the day before day D, before D's prices are published at about 13:45 Finnish time, it records its D(k) forecast for D. Once D is known it pairs that forecast with the actual D(k), and updates the bias and the bands.

The recorded forecasts were kept only in memory. A Home Assistant restart between publication and the first update on day D lost D's forecast. After publication it cannot honestly be recorded again (the v2.20.2 issue-time rule), so day D was never scored. Every restart in the afternoon or evening — installing a release, a core update, a reboot — cost a day. Each statistic needs about 12 scored days before coverage appears, so the DtACI card could stay at "not measured yet", with the bias barely moving.

- **Saved to disk:** the pending forecasts and the days already scored are now saved to `dtaci_pending.json`, beside the bundle in `.storage/spot_price_predictor_dtaci/`, on every update.
- **Loaded at startup:** a day is scored once whatever the restarts, and never twice.
- **A model change discards them** together with the bundle: forecasts from the previous model would teach the reset bundle that model's errors.
- **A missing or damaged file starts empty.** The cost is a skipped day, as before, never a wrong update.
- **Both lists are trimmed to 14 days.**

## Upgrade notes

- **No model change and no calibration reset.** The forecast, its bands and the saved DtACI bundle are unchanged.
- **Days already lost cannot be recovered.** Scoring resumes from the first update after installing. The first day it can score is the one whose forecast is recorded before that day's publication.

## Tests

- `tests/test_dtaci_pending_restart.py` runs the coordinator's own DtACI methods across a simulated restart:
  - a restart after publication still scores the day, once, and a second restart does not score it again;
  - a model change drops the pending forecasts;
  - the clean-up of removed zones leaves the new file alone;
  - old scored-day keys are trimmed;
  - a damaged file starts empty.
- The restart test fails on v2.22.4 and passes now.
