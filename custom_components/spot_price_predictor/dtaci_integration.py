"""Coordinator-side glue for the DtACI per-D(i) calibration bundle.

Encapsulates load/save of the `DkDtACIBundle` state and produces
calibrated per-(direction, k) bands for the duration-forecast sensor.

State files live under `<data_dir>/dtaci_dk_<zone>.json` per zone.
Atomic writes (temp file + os.replace) prevent corruption on
power-cut. Schema is forward-compatible: missing instances within a
bundle cold-start when load fails.

Activation is opt-in via a coordinator-level config flag
`enable_dtaci_dk` (default `False` until production-side validation
against thermal-cost outcomes confirms net benefit).

The `DTACI_ANALYSIS_V2.md` walk-forward backtest (FI, SE1, SE3, EE,
700–914 days each) shows DtACI closes the coverage gap by 1.3–3.7 pp
on the three under-covering zones and reduces point-forecast MAE by
4–13% on every zone. That evidence supports turning the flag on; the
gate stays in place to de-risk the production rollout.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Collection
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .bias_corrector import OnlineBiasCorrector
from .calibration_store import restore as _restore_kept
from .calibration_store import switch as _switch_kept
from .dk_dtaci import DkDtACIBundle
from .dtaci import DtACI

_LOGGER = logging.getLogger(__name__)

BUNDLE_STATE_GLOB = "dtaci_dk_*.json"
"""Per-zone bundle state files inside the DtACI state directory."""

PENDING_STATE_FILE = "dtaci_pending.json"
"""The D(k) forecasts awaiting their actual day, and the days already fed
to the bundles. Kept on disk (v2.22.5) because a forecast can only be
recorded honestly BEFORE its day's prices are published: one lost to a
restart between publication and the day itself can never be re-recorded,
so that day's update was silently skipped. Deliberately not named
`dtaci_dk_*.json`, which the coordinator's stale-zone clean-up deletes."""

FINGERPRINT_FILE = "model_fingerprint.json"
"""Sidecar recording which model taught the bundles in this directory.

Same name and role as `pipeline.FINGERPRINT_FILE`, in a different
directory — the two subsystems keep their own copy because they are
cold-started independently."""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically — temp file + os.replace.

    Prevents corruption if the process is killed mid-write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".dtaci.", suffix=".json",
                                dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_or_create_bundle(
    state_path: Path, target_coverage: float = 0.9,
) -> DkDtACIBundle:
    """Load `DkDtACIBundle` state from `state_path`, or create a fresh one."""
    if state_path.exists():
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                return DkDtACIBundle.from_dict(json.load(f))
        except Exception as exc:
            _LOGGER.warning(
                "DkDtACIBundle state %s unreadable or incompatible (%s); "
                "cold-starting a fresh bundle",
                state_path, exc,
            )
    return DkDtACIBundle(target_coverage=target_coverage)


def discard_bundles_if_model_changed(
    state_dir: Path,
    model_fingerprint: str | None,
    now: datetime | None = None,
    related: Collection[str] | None = frozenset(),
) -> str | None:
    """Take bundle state out of use that was learned against a DIFFERENT model.

    Each of the 48 instances carries an `OnlineBiasCorrector` EMA of the
    signed D(k) residual — *this* model's error. After a retrain those
    offsets describe a model that no longer exists, and with a 21-day
    half-life at one observation per day they take about six weeks to wash
    out to a quarter of their size. `Pipeline` already applies this rule to
    the hourly calibrators (`pipeline._discard_state_if_model_changed`);
    the bundles need it for the same reason.

    Call BEFORE `load_or_create_bundle`, so the discarded files are gone
    by the time the bundles load.

    Args:
        state_dir: directory holding `dtaci_dk_<zone>.json`.
        model_fingerprint: `Pipeline.model_fingerprint`. `None` means the
            model is unknown (pipeline init failed) — never discard on a
            guess; warm state is worth more than a speculative reset.
        now: injectable clock for tests.
        related: the fingerprints the same model has with other settings
            (`Pipeline.calibration_keys`). Their state is kept and restored
            when the setting is changed back; any other state is deleted.
            `None`: not known at this start, so nothing is deleted.

    Returns the ISO-8601 timestamp of the most recent cold start (this
    one, or an earlier one read back from the sidecar), or `None` if the
    bundles have never been invalidated. The duration-forecast sensor
    exposes it as `dtaci_cold_started_at` so the diagnostics card can
    explain why coverage went back to warming up.
    """
    if not model_fingerprint:
        return None

    path = state_dir / FINGERPRINT_FILE
    previous: str | None = None
    last_cold_start: str | None = None
    if path.exists():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            previous = record.get("model_fingerprint")
            last_cold_start = record.get("cold_started_at")
        except Exception as exc:
            _LOGGER.warning(
                "DtACI: fingerprint sidecar %s unreadable (%s); treating the "
                "model as changed", path, exc,
            )
    elif not (state_dir.exists() and any(state_dir.glob(BUNDLE_STATE_GLOB))):
        # Genuinely fresh install — nothing to discard, and no cold start
        # to report. Record the fingerprint so the next model change is
        # detected.
        _write_fingerprint(path, model_fingerprint, None)
        return None

    if previous == model_fingerprint:
        _restore_kept(state_dir, model_fingerprint)
        return last_cold_start

    # Pending forecasts go with the bundles: they were issued by the old
    # model, and would teach the new bundles the old model's error.
    kept = _switch_kept(
        state_dir, (BUNDLE_STATE_GLOB, PENDING_STATE_FILE),
        {"model_fingerprint": previous, "cold_started_at": last_cold_start},
        model_fingerprint, related)
    if kept:
        stamp = kept.get("cold_started_at")
        _write_fingerprint(path, model_fingerprint, stamp)
        _restore_kept(state_dir, model_fingerprint)
        _LOGGER.info("DtACI: SE1 setting changed; its earlier history is back "
                     "in use")
        return stamp
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    _write_fingerprint(path, model_fingerprint, stamp)
    _LOGGER.info(
        "DtACI: model changed (%s -> %s); cold-starting the D(k) bundles. "
        "Bands and bias correction resume as each instance re-warms "
        "(~1-3 weeks of daily reconciliations).",
        previous or "none", model_fingerprint,
    )
    return stamp


def _write_fingerprint(path: Path, model_fingerprint: str,
                        cold_started_at: str | None) -> None:
    """Persist the fingerprint sidecar. Best-effort — a failure means the
    next start re-runs the check, never that state is wrongly discarded."""
    try:
        _atomic_write_json(path, {
            "model_fingerprint": model_fingerprint,
            "cold_started_at": cold_started_at,
        })
    except Exception as exc:
        _LOGGER.warning("DtACI: could not record fingerprint %s: %s",
                         path, exc)


def save_pending(
    state_path: Path,
    forecast_history: dict[str, dict[str, dict[str, list[float]]]],
    reconciled: set[tuple[str, str]],
) -> None:
    """Persist the pending D(k) forecasts and the reconciled (zone, date)
    keys atomically. See `PENDING_STATE_FILE` for why."""
    _atomic_write_json(state_path, {
        "version": 1,
        "forecasts": forecast_history,
        "reconciled": sorted([zone, date] for zone, date in reconciled),
    })


def load_pending(
    state_path: Path,
) -> tuple[dict[str, dict[str, dict[str, list[float]]]], set[tuple[str, str]]]:
    """Read what `save_pending` wrote. A missing or unreadable file gives
    empty state: the cost is the same skipped days as before v2.22.5,
    never a wrong update."""
    if not state_path.exists():
        return {}, set()
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        forecasts: dict[str, dict[str, dict[str, list[float]]]] = {}
        for date_str, zones in (raw.get("forecasts") or {}).items():
            for zone, entry in (zones or {}).items():
                cheap = [float(v) for v in entry["cheap"]]
                peak = [float(v) for v in entry["peak"]]
                if len(cheap) >= 24 and len(peak) >= 24:
                    forecasts.setdefault(str(date_str), {})[str(zone)] = {
                        "cheap": cheap[:24], "peak": peak[:24]}
        reconciled = {(str(z), str(d)) for z, d in raw.get("reconciled") or []}
        return forecasts, reconciled
    except Exception as exc:
        _LOGGER.warning(
            "DtACI: pending state %s unreadable (%s); starting without it",
            state_path, exc,
        )
        return {}, set()


def save_bundle(state_path: Path, bundle: DkDtACIBundle) -> None:
    """Persist a `DkDtACIBundle` to disk atomically."""
    _atomic_write_json(state_path, bundle.to_dict())


# Published attribute names, spelled out in full so they can be grepped
# (tests/test_spp_dashboard.py checks every key a dashboard reads appears
# quoted in the integration's source).
_DK_KEYS: dict[str, dict[str, str]] = {
    "cheap": {
        "corrected": "dk_cheap_corrected_eur_kwh",
        "lower": "dk_cheap_lower_eur_kwh",
        "upper": "dk_cheap_upper_eur_kwh",
        "pv": "dk_cheap_pv_eur_kwh",
        "pv_corrected": "dk_cheap_pv_corrected_eur_kwh",
    },
    "peak": {
        "corrected": "dk_peak_corrected_eur_kwh",
        "lower": "dk_peak_lower_eur_kwh",
        "upper": "dk_peak_upper_eur_kwh",
        "pv": "dk_peak_pv_eur_kwh",
        "pv_corrected": "dk_peak_pv_corrected_eur_kwh",
    },
}
_PV_AWARE_DAY_KEYS: tuple[tuple[str, str], ...] = (
    ("pv_aware_mean_eur_kwh", "pv_aware_mean_corrected_eur_kwh"),
    ("pv_aware_p5_eur_kwh", "pv_aware_p5_corrected_eur_kwh"),
    ("pv_aware_p95_eur_kwh", "pv_aware_p95_corrected_eur_kwh"),
    ("pv_aware_cvar95_eur_kwh", "pv_aware_cvar95_corrected_eur_kwh"),
)


def attach_dk_intervals(
    bundle: DkDtACIBundle,
    daily_forecast: list[dict[str, Any]],
) -> None:
    """Mutate `daily_forecast` in place to add per-(direction, k) bands
    and the bias-corrected D(k) they are centred on.

    For each day entry that carries the 24-level `dk_cheap_eur_kwh` and
    `dk_peak_eur_kwh` arrays, the bundle scores all 24 indices per
    direction and writes back:

        dk_cheap_corrected_eur_kwh[24]   bias-corrected point
        dk_peak_corrected_eur_kwh[24]
        dk_cheap_lower_eur_kwh[24]       band around the corrected point
        dk_cheap_upper_eur_kwh[24]
        dk_peak_lower_eur_kwh[24]
        dk_peak_upper_eur_kwh[24]

    When the entry also carries the PV-aware `dk_*_pv_eur_kwh` arrays,
    the same per-k correction (corrected minus raw) is added to them as
    `dk_*_pv_corrected_eur_kwh`. The bias is learned on the grid D(k),
    so on PV-aware D(k) this is a first-order transfer, not a separately
    learned correction. Likewise `pv_aware_{mean,p5,p95,cvar95}_eur_kwh`,
    when present, get `pv_aware_{mean,p5,p95,cvar95}_corrected_eur_kwh`:
    the value plus the correction of the whole-day mean D(24).

    The raw `dk_*_eur_kwh` arrays are left untouched on purpose: they are
    what `_dtaci_record_forecasts` stores and what the bias EMA learns
    from. Overwriting them with corrected values would make each day's
    correction stack on the last.

    Up to v2.22.6 only the four band arrays were written and the
    corrected point was dropped, so the learned bias never reached any
    consumer, and the bands sat off-centre from the published point.

    During the bundle's warmup the bands collapse to the point and the
    bias corrector returns the raw forecast — by design (no spurious
    correction before enough observations).

    Note: the bundle's internal scoring is in whatever unit the caller
    feeds it on `update()`. By convention we keep the unit consistent
    with the forecast arrays here (EUR/kWh), so the bands are also in
    EUR/kWh.
    """
    for day in daily_forecast:
        cheap = day.get("dk_cheap_eur_kwh") or []
        peak = day.get("dk_peak_eur_kwh") or []
        if len(cheap) < 24 or len(peak) < 24:
            continue
        bands = bundle.predict_intervals(list(cheap[:24]), list(peak[:24]))
        raw = {"cheap": cheap, "peak": peak}
        for direction, keys in _DK_KEYS.items():
            b = bands[direction]
            day[keys["corrected"]] = [round(v, 4) for v in b["point"]]
            day[keys["lower"]] = [round(v, 4) for v in b["lower"]]
            day[keys["upper"]] = [round(v, 4) for v in b["upper"]]
            pv = day.get(keys["pv"]) or []
            if len(pv) >= 24:
                day[keys["pv_corrected"]] = [
                    round(float(pv[i]) + (b["point"][i] - float(raw[direction][i])), 4)
                    for i in range(24)
                ]
        # The PV-aware mean, quantiles and CVaR95 are per-kWh costs of the
        # whole day, so they take the correction learned on the whole-day
        # mean: the k=24 statistic (index 23). A price level shift moves
        # every statistic of the day's cost distribution alike, to first
        # order, so the fan keeps its width.
        day_shift = bands["cheap"]["point"][23] - float(cheap[23])
        for key, corrected_key in _PV_AWARE_DAY_KEYS:
            val = day.get(key)
            if val is not None:
                day[corrected_key] = round(float(val) + day_shift, 4)


def update_from_actuals(
    bundle: DkDtACIBundle,
    forecast_history: dict[str, dict[str, list[float]]],
    actual_dk_history: dict[str, dict[str, list[float]]],
) -> int:
    """Feed reconciled (forecast, actual) D(k) pairs to the bundle.

    Args:
        forecast_history: {date_str: {"cheap": [24], "peak": [24]}}
            forecast issued for that day, captured at the time the
            forecast cycle ran.
        actual_dk_history: {date_str: {"cheap": [24], "peak": [24]}}
            computed once that day's 24 hourly actuals reconcile.

    Returns the number of (date, direction, k) updates performed.
    """
    n = 0
    for date_str, actual in actual_dk_history.items():
        if date_str not in forecast_history:
            continue
        f = forecast_history[date_str]
        try:
            bundle.update(
                forecast_dk_cheap=f["cheap"],
                forecast_dk_peak=f["peak"],
                actual_dk_cheap=actual["cheap"],
                actual_dk_peak=actual["peak"],
            )
            n += 1
        except (KeyError, ValueError) as exc:
            _LOGGER.warning(
                "DkDtACIBundle update failed for %s: %s", date_str, exc,
            )
    return n


def diagnostics_summary(bundle: DkDtACIBundle) -> dict[str, Any]:
    """Compact dict for the duration-forecast sensor's diagnostic block.

    Mirrors the parameter set the reference UI card expects:
      * mean_coverage, mean_width, n_warm_instances
      * per-(direction, k) breakdown of coverage / bias_ema /
        alpha_agg / dominant_gamma / weight_entropy_bits / half_width
    """
    return bundle.diagnostics()


def warmup_summary(diag: dict[str, Any]) -> dict[str, Any]:
    """Where the warm-up stands, from the coordinator's `dtaci_diagnostics`.

    Returns `min_n_updates`, a one-line `status`, and
    `coverage_expected_date`: the earliest day a realised coverage can
    appear if no day is missed, or None once it exists or while no day is
    recorded or scored to count from.

    v2.22.10: "warm" is the bundle's own count (n_updates >= min_warmup).
    It used to be guessed from a non-zero half_width, which is non-zero
    after the first scored day, so the status said "48/48 warm" while no
    band was published.
    """
    zones = [z for z in (diag.get("zones") or {}).values() if z.get("per_k")]
    updates = [int(inst.get("n_updates") or 0)
               for z in zones for block in z["per_k"].values()
               for inst in block.values()]
    if not updates:
        return {"min_n_updates": 0, "status": "no data",
                "coverage_expected_date": None}
    n = min(updates)
    warm = sum(int(z.get("n_warm_instances") or 0) for z in zones)
    count = f"{warm}/{len(updates)} warm"
    to_band = max(0, max(z["min_warmup"] for z in zones) - n)
    to_bias = max(0, max(z["bias_warmup_steps"] for z in zones) - n)
    if to_band:
        status = (f"cold start ({count}; scored days still needed: "
                  f"{to_band} for the first band, {to_bias} for bias correction)")
    elif to_bias:
        status = (f"warming up ({count}; scored days still needed: "
                  f"{to_bias} for bias correction)")
    else:
        status = f"ready ({count})"

    expected = None
    missing = max(z["coverage_min_days"] - int(z.get("min_coverage_days") or 0)
                  for z in zones)
    if missing > 0:
        # The next day to be scored is the first of the days still needed.
        last = diag.get("last_scored_date")
        nxt = diag.get("next_update_date")
        try:
            if nxt:
                first = date.fromisoformat(nxt)
            elif last:
                first = date.fromisoformat(last) + timedelta(days=1)
            else:
                first = None
            if first is not None:
                expected = (first + timedelta(days=to_band + missing - 1)).isoformat()
        except (TypeError, ValueError):
            expected = None
    return {"min_n_updates": n, "status": status,
            "coverage_expected_date": expected}


# Legacy hourly-DtACI path (Phase B v1) -- kept for one transition
# release in case downstream consumers wire up the v1 hourly intervals.
# New code should use the per-D(i) bundle above.

def load_or_create(state_path: Path,
                   target_coverage: float = 0.9,
                   halflife_days: float = 20.0) -> DtACI:
    """Legacy: hourly DtACI (single instance). Prefer `load_or_create_bundle`."""
    if state_path.exists():
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                return DtACI.from_dict(json.load(f))
        except Exception as exc:
            _LOGGER.warning(
                "DtACI state %s unreadable (%s); starting fresh",
                state_path, exc,
            )
    bc = OnlineBiasCorrector(halflife_days=halflife_days,
                             warmup_steps=168, cadence_per_day=24)
    return DtACI(target_coverage=target_coverage,
                 window=720, min_warmup=24, bias_corrector=bc)


def save(state_path: Path, instance: DtACI) -> None:
    """Legacy hourly DtACI persistence."""
    _atomic_write_json(state_path, instance.to_dict())
