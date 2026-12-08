# v2.22.2 — the SE1 term gets the whole day's weather

## Fixed: the SE1 term ran only until noon, on the wrong weather average

The FI–SE1 term (v2.22.0) compares the weather at each forecast hour with
today's average weather, and it was trained with that average taken over
the whole Helsinki day. The integration gave it the weather only from the
current hour onward. As a result:

- **From noon to midnight, Helsinki time, the term switched itself off.**
  `se1_term.reason` read "weather w_fi: origin day too short". In `on`
  mode the forecast was nudged in the morning and not in the afternoon
  and evening.
- **Before noon it ran on a different input than it was trained on:** the
  average of the rest of the day, without the night hours.
- **The live score was measured that way.** Its daily 06 UTC forecast
  averaged only 08:00–24:00 Helsinki time.

## Now

- **The term sees the whole Helsinki day.** The weather requests for
  Finland and for the Swedish and Estonian wind sites include one past
  day, and the term gets the whole day from local midnight, as in
  training.
- **Nothing else changes.** Every other part of the integration gets
  exactly the weather it got before, so the forecast itself is the same.
- **The term runs at every hour of the day.**
- **A short day switches the term off instead of changing its input.**
  With fewer than 20 hours of today's weather, the term is off for that
  cycle and `se1_term.reason` says how many hours there were.

## The live score restarts

The SE1 live score (`se1_term.score`) starts again from zero after the
upgrade, because its totals so far were measured with the wrong input. The
four weeks that the v2.22.0 notes ask for before switching to `on` count
from this upgrade.

## Upgrade notes

- No model change. The bias corrector and DtACI calibration carry over
  from v2.22.1, unless you change the `se1_term` setting.
- If you switched `se1_term` to `on` to try it, the term now runs all day.
  Its live evidence so far can't be used, so consider `shadow` until the
  restarted score covers four weeks. Changing the setting resets the
  calibration once.
- The existing Open-Meteo weather requests now include one past day. No
  new requests and no key.
