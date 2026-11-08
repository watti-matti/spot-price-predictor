# v2.20.2 — published prices shown as published, honest calibration

## Fixed

**The forecast no longer blends into the published prices.** Once
tomorrow's day-ahead prices are published (~14:00 local), the forecast for
those hours drifted toward the real prices, and the calibrators learned
from those post-publication forecasts:

- **The AR momentum term was mis-anchored.** It carries the latest known
  forecast error forward. After tomorrow's prices were published, that
  error came from tomorrow 23:00, but its decay was counted from the first
  forecast hour. So tomorrow's real error was added to every hour before
  it, the already-known hours included (91 % at +1 h, 33 % at +12 h).
- **DtACI scored forecasts made after the answer was known.** It
  overwrote each day's stored forecast on every update until the day
  began, so the forecast it scored was produced after that day's prices
  were published, already pulled toward them. Its day-ahead intervals
  were therefore too narrow. The lead-time price verifier, which feeds the
  CVaR, had the same problem for today and tomorrow.
- **The bias corrector learned from the forecast including the AR term,**
  so part of AR's effect leaked into its per-hour corrections.

## Now

- **Published hours show the published price**, marked
  `price_source: "published"` on each forecast row, with the P5–P95 band
  collapsed onto it. Day entries carry `prices_published`. The model
  forecast starts after the last published hour, with no blend.
- **The AR term starts after the last known hour**, decays from there, and
  carries only the short-term error (the per-hour bias is removed first).
- **DtACI and the verifier keep each day's forecast as it stood before
  that day's prices were published**, and never overwrite it afterwards. A
  published day carries no price uncertainty in the CVaR.
- **The bias corrector learns from the model alone**, without the AR term.

(#4)

## Upgrade notes

- **DtACI and the lead-time verifier reset once**, because their old state
  was learned from the contaminated forecasts. Expect **wider day-ahead
  bands for 1–3 weeks** while they re-learn. That is the honest width, not
  a regression.
- The forecast model is unchanged (still v2.20.0), so the per-hour bias
  corrector keeps its state.
- No configuration, entity or service changes. New row and day
  attributes: `price_source`, `prices_published`.
