# Spot Price Predictor (SPP) — working instructions

## This is the active repository

**All new development happens here.** `HA-spot-price-predictor` (HA-SPP)
is **frozen**: it was rejected on privacy grounds, and v2.18.2
(2027-01-01) is its last release. It is still public, and is to be made
private (not archived) around 2027-01-15, on the owner's yes.

- **Never push to HA-SPP, and never open a PR there.**
- **Never plan against HA-SPP's view of the model.** It stops at
  v2.19.0; SPP has gone through v2.22.0 and reached several conclusions
  that reverse HA-SPP's. Planning from HA-SPP has wasted whole sessions.
- Nothing remains to migrate from HA-SPP. Its weather-free L1 and
  capacity-scaling work is superseded by SPP v2.20.0+.
- If a task names HA-SPP, or a session opens in that checkout, say so
  and move the work here before doing anything else.

**Start from `docs/HANDOFF_2026-12-08.md`** (or the newest
`docs/HANDOFF_*.md`). It holds the current model state, the performance
baselines any new term must beat, what has been falsified and why, and
the measurement traps. Per-study detail lives in
`studies/results/*.md` — read those rather than re-deriving.

## Which artifacts you are scoring

`--data-dir` defaults to **the checkout's own** artifacts, and the
generations differ:

| checkout | ships |
|---|---|
| local main checkout | the version in its own `manifest.json`; it does not follow `origin/main` by itself, so pull after each release |
| this worktree | v2.24.0: v2.21.0 neighbour wind + v2.22.0 SE1 term (on by default since v2.23.0), fed the whole origin day's weather since v2.22.2; v2.22.3–v2.22.4 changed only calibration reporting (measured DtACI and fan coverage), v2.22.5 keeps DtACI's pending D(k) forecasts across restarts, v2.22.6 the last 24 h of forecast rows, v2.22.7 publishes DtACI's bias-corrected D(k) (`*_corrected_*` keys) with the D(k) bias correctors on the CMA → EMA warm-up, v2.22.8 reports DtACI's pending, next and last-scored days, v2.22.9 counts a Finnish date as published only when all its hours are, v2.22.10 takes the DtACI warm-up status from its own count of scored days and adds `dtaci_coverage_expected_date`, v2.22.11 adds `coverage_days_inside` per D(k) statistic, v2.22.12 estimates PV from the irradiance at Home Assistant's location (so PV-aware prices differ from earlier releases), adds `pv_power_w` and makes the published-price sensors work without Nordpool, v2.22.13 builds the PV-aware D(k) from published prices where known, v2.22.14 keeps the calibration over a restart with unreadable model files and saves the pending hourly forecasts, v2.22.15 keeps one calibration history per SE1 setting, v2.23.1 adds the DtACI Scored Days sensor and hides dashboard charts without data, v2.23.2 makes SPP set its sensors' ids itself, and v2.24.0 adds SPP's own dashboard `/spp-home` with a language setting, none of them the model artifacts (all released) |

Several study numbers differ *only* because of this. **Always state
which generation a figure came from**, and pair every artifact with its
own seasonal artifact — v2.17.1 has 53 weekly bin means where v2.20+
carry `P_hour_dt`, and mixing them is meaningless.

Changing the model form **wipes the calibrators**: the bias corrector
needs ~14 days to re-warm, DtACI 1–3 weeks. Account for that before
proposing a refit.

## Measurement protocol — non-negotiable

- **Honest origin.** Forecast origin 06:00 UTC, before the 12:45 CET
  day-ahead gate; 170 h horizon; monthly L1/L2 refit on data strictly
  before the scored month; score identical rows across arms.
- **Never fit on evaluation rows.** `fit_*` calls take `[tr]`. A leak
  flatters the *better* estimator, so it corrupts the **ranking**, not
  just the level.
- **Bias corrector.** Flush (forecast, actual) pairs only once their
  hour has elapsed, and enqueue only the freshest 24 h. Feeding it all
  170 h at the origin leaks a week of future and flatters MAE by ~3.
- **DM tests.** Collapse the loss differential to one observation per
  origin day, Bartlett HAC(7). Hourly errors autocorrelate 0.920 at lag
  1 and consecutive origins overlap by a week. Hourly-panel regressions
  use Newey–West HAC(168). **Never report a t on fewer than 8 origins** —
  a 170 h horizon means one origin supplies ~170 of a state's hours.
- **Lag by time, not position.** `.shift(168)` moves rows. Reindex onto
  a contiguous hourly grid first.
- **Key regime splits on the ORIGIN**, not on each model's own output:
  an artifact lacking a block tags every hour 0 and selects different
  rows.
- **Never compare a promoted artifact with itself.** Pin
  `output/*_prev.json` and keep a hash guard that refuses byte-identical
  configurations.
- **Short windows mislead.** Smoke runs catch bugs, not effects.

## Privacy and secrets

- **SPP and ENP (`energy-needs-planner`) are public** since 2027-01-01.
  Every push, branch, PR, build log and release can be read by anyone at
  once. Never change a repository's visibility without a fresh yes from
  the owner. SPP's history passed a privacy audit on 2026-12-09 (see the
  handoff, section 7, item 1).
- Repo-wide privacy guard: **no site identifiers** (hash-checked), no
  non-public e-mail addresses, no Windows `Users` paths, no embedded
  PDFs or image metadata. Private research data goes under the
  gitignored `studies/_private/`.
- **API keys are supplied by the user on the command line** (Fingrid,
  ENTSO-E). Never commit or echo a key value. Read `.env` with
  `utf-8-sig`.
- `scripts/retrain_model.bat` is **tracked and kept locally modified**
  with the user's key — **never commit it**. Never commit
  `output/ha_deploy/`.

## Environment

- Windows. **PowerShell 5.1 has no `&&`** — use `;`.
  `Out-File -Encoding utf8` writes a BOM that breaks readers using
  `encoding="utf-8"`; use `[IO.File]::WriteAllText`.
- Suite: `python -m pytest -q` (801 passed / 5 skipped as of
  2026-12-08). Study-backed tests **skip** when their JSON is absent,
  because the studies need a populated store and take minutes.
- The data store holds **4.0 years**, not five: Finnish prices begin
  2022-12-09. Per-hour `*_rows.parquet` dumps are deliberately not
  committed.

## House style for studies

A study that produces a finding gets three things: the script under
`studies/`, a write-up under `studies/results/` stating the result in
the first line (**including when the result is "does not pass"** — the
rejections are as valuable as the wins), and, where the finding is an
invariant a refit could silently invert, a guard test under `tests/`.
Record negative results with the same rigour as positive ones.
