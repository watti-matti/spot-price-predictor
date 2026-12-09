"""v2.5.15 — Hourly-level DtACI + bias-corrector wrappers.

The existing `dtaci.DtACI` and `bias_corrector.OnlineBiasCorrector` are
generic enough to wrap an hourly point forecast and its fan-chart
quantile bands directly. This module provides three small helpers that
compose them into per-hour pipeline use:

  * :class:`HourlyBiasCorrector` — wraps a single :class:`OnlineBiasCorrector`
    tuned for hourly cadence (cadence=24/day, halflife=14 days, warmup
    7 days). Apply after L1+L2+L3 mean prediction and BEFORE the
    softplus floor. Closes the systematic-bias loop that v2.5.14
    documented as currently open.

  * :class:`HourlyFanChartCalibrator` — maintains a small set of DtACI
    instances, one per (left, right) symmetric coverage band the user
    wants to publish. For example, target_coverages=(0.5, 0.9) yields
    P25–P75 and P5–P95 bands whose ACTUAL realised coverage tracks the
    nominal target over time. Replaces / complements the model-based
    GPD POT fan chart shipped in v2.5.14 — when both are present,
    DtACI's realised-coverage guarantee wins out as a calibration
    cross-check.

  * :class:`RefitMonitor` — accumulates realised coverage error across
    bands. When the deviation from target exceeds a threshold for
    N consecutive observations, emits a refit-recommended event. Does
    NOT auto-trigger anything in production — the operator validates
    and runs the offline refit script.

All three are pure-numpy / pure-Python, serialisable via to_dict /
from_dict, no external state outside the integration's `.storage/`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import dtaci as _dtaci_mod
from . import bias_corrector as _bias_mod


# ── 1. Hourly bias corrector ───────────────────────────────────────


@dataclass
class HourlyBiasCorrector:
    """Thin wrapper over `OnlineBiasCorrector` with hourly defaults.

    Wraps the L1+L2+L3 mean prediction so that systematic offset (e.g.
    "predictions consistently 2 EUR/MWh too high in spring") is
    eliminated over time. EMA halflife 14 days (≈ 336 hours), 7-day
    warmup. Winsorisation at 5× absolute-residual EMA so single price
    spikes don't poison the bias estimate.
    """
    halflife_days: float = 14.0
    warmup_hours: int = 7 * 24
    winsor_limit: float | None = 5.0
    _inner: _bias_mod.OnlineBiasCorrector | None = None

    def __post_init__(self) -> None:
        if self._inner is None:
            self._inner = _bias_mod.OnlineBiasCorrector(
                halflife_days=self.halflife_days,
                warmup_steps=self.warmup_hours,
                winsor_limit=self.winsor_limit,
                cadence_per_day=24,
            )

    def correct(self, forecast: float) -> float:
        return float(self._inner.correct(float(forecast)))

    def update(self, forecast: float, actual: float) -> None:
        self._inner.update(float(forecast), float(actual))

    @property
    def warm(self) -> bool:
        return bool(self._inner.warm)

    @property
    def bias_estimate(self) -> float:
        return float(self._inner.bias_estimate)

    def to_dict(self) -> dict:
        return {
            "kind": "HourlyBiasCorrector",
            "halflife_days": self.halflife_days,
            "warmup_hours": self.warmup_hours,
            "winsor_limit": self.winsor_limit,
            "inner": self._inner.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HourlyBiasCorrector":
        obj = cls(
            halflife_days=float(d.get("halflife_days", 14.0)),
            warmup_hours=int(d.get("warmup_hours", 168)),
            winsor_limit=d.get("winsor_limit", 5.0),
        )
        obj._inner = _bias_mod.OnlineBiasCorrector.from_dict(d["inner"])
        return obj


# ── 1b. Per-hour-of-day bias corrector ─────────────────────────────


@dataclass
class PerHourBiasCorrector:
    """24 independent `OnlineBiasCorrector` instances, one per UTC
    hour-of-day.

    Rationale (studies/results/phase2_bias_decomposition.md): after a
    single global bias EMA, the residual bias of the v2.12 pipeline still
    carries a strong hour-of-day shape (morning +4…+7, night −3…−4,
    afternoon −2…−4 EUR/MWh) that a global scalar cannot express because
    it averages to ~0. Binning the EMA by hour-of-day removed it
    (harness walk-forward: 19.40 → 18.72 MAE vs the global corrector,
    midday bias +4.6 → +0.4).

    Each bin sees ~1 observation/day, so the inner correctors run at
    ``cadence_per_day=1``. Same 5× winsorisation so single spikes don't
    poison a bin.

    Tuning (v2.18.0, measured — see docs/BACKLOG.md "bias corrector"):
    the previous 14-day half-life behind a 14-update warm-up gate was
    close to the worst available setting. It disabled the corrector for
    exactly one half-life and then switched it on at 50 % of the true
    bias, because a zero-initialised EMA reaches only `1-(1-λ)^n`.
    Walk-forward over 2024-01…2026-07 (per-hour bins, cadence 1/day):

        half-life   MAE   |monthly bias|   2026-07 bias
        none      25.78            9.54         +13.17
        2 days    25.05            3.62          +5.76
        3 days    24.88            4.12          +6.81
        14 days   25.07            7.70         +15.39   <- previous
        28 days   25.16            9.13         +18.64

    and over the three weeks following a state wipe (the post-install
    case), mean bias −5.14 EUR/MWh previously vs +0.09 now.

    Three changes: half-life 14 → 3 days; the warm-up gate drops to a
    2-observation guard (so one residual cannot set a bin's correction);
    and `adaptive_init` replaces the zero start with the CMA → EMA
    hand-over `α_n = max(1/n, λ)`, which is unbiased at every n.

    Migration: `from_dict` accepts a legacy `HourlyBiasCorrector` state
    dict and seeds every bin with the legacy global bias estimate (and
    its warm status), so behaviour at switchover matches the old
    corrector and then specialises per hour. It also deliberately
    ignores any persisted `halflife_days` / `warmup_updates`, so an
    upgrade adopts the retuned values instead of resurrecting the old
    ones from disk.
    """
    halflife_days: float = 3.0
    warmup_updates: int = 2
    winsor_limit: float | None = 5.0
    _inner: dict | None = None

    def __post_init__(self) -> None:
        if self._inner is None:
            self._inner = {h: self._new_bin() for h in range(24)}

    def _new_bin(self) -> _bias_mod.OnlineBiasCorrector:
        return _bias_mod.OnlineBiasCorrector(
            halflife_days=self.halflife_days,
            warmup_steps=self.warmup_updates,
            winsor_limit=self.winsor_limit,
            cadence_per_day=1,
            adaptive_init=True,
        )

    def correct(self, forecast: float, hour: int) -> float:
        return float(self._inner[int(hour) % 24].correct(float(forecast)))

    def update(self, forecast: float, actual: float, hour: int) -> None:
        self._inner[int(hour) % 24].update(float(forecast), float(actual))

    @property
    def warm(self) -> bool:
        """True once ANY hour bin is actively correcting."""
        return any(b.warm for b in self._inner.values())

    @property
    def bias_estimate(self) -> float:
        """Mean bias estimate across warm bins (diagnostic scalar)."""
        warm = [b.bias_estimate for b in self._inner.values() if b.warm]
        return float(np.mean(warm)) if warm else 0.0

    @property
    def bias_by_hour(self) -> dict[int, float]:
        """Per-hour applied correction (0.0 for bins still warming)."""
        return {h: (float(b.bias_estimate) if b.warm else 0.0)
                for h, b in self._inner.items()}

    def to_dict(self) -> dict:
        return {
            "kind": "PerHourBiasCorrector",
            "halflife_days": self.halflife_days,
            "warmup_updates": self.warmup_updates,
            "winsor_limit": self.winsor_limit,
            "inner": {str(h): b.to_dict() for h, b in self._inner.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PerHourBiasCorrector":
        if d.get("kind") == "HourlyBiasCorrector":
            # Legacy single-EMA state — seed all bins with the global
            # estimate so switchover is behaviour-preserving.
            legacy = _bias_mod.OnlineBiasCorrector.from_dict(d["inner"])
            obj = cls()
            for b in obj._inner.values():
                b.bias_estimate = float(legacy.bias_estimate)
                b.abs_bias_estimate = float(legacy.abs_bias_estimate)
                b.n_updates = obj.warmup_updates if legacy.warm else 0
            return obj
        # Configuration comes from the CURRENT code, not from disk: a
        # persisted 14-day half-life must not survive the v2.18.0
        # retune. Only the learned state (bias, abs-bias, n_updates) is
        # restored, so a warm corrector stays warm across the upgrade.
        obj = cls(winsor_limit=d.get("winsor_limit", 5.0), _inner={})
        obj._inner = {}
        for h, ser in (d.get("inner") or {}).items():
            b = obj._new_bin()
            b.load_state(ser)
            obj._inner[int(h)] = b
        for h in range(24):   # guard against partial state
            obj._inner.setdefault(h, obj._new_bin())
        return obj


# ── 2. Per-hour fan-chart calibrator ──────────────────────────────


@dataclass
class HourlyFanChartCalibrator:
    """Maintain one DtACI instance per (symmetric) coverage band.

    Target coverages ``(0.5, 0.9)`` produce, after sufficient warmup:
      band_0.5 = (P25, P75)         (50 % central interval)
      band_0.9 = (P5,  P95)         (90 % central interval)

    The realised coverage of each band tracks its nominal target via
    DtACI's discounted-loss expert reweighting. When the underlying
    forecast distribution shifts, band widths automatically adapt.

    Composes with v2.5.14's GPD POT fan chart — the GPD bands are the
    PRIOR (model-based, calibrated on training tail); DtACI bands are
    the POSTERIOR calibration based on realised coverage.

    Realised coverage (v2.22.3). Each instance records, once warm,
    whether the actual fell inside the band it held before the update.
    These instances see one outcome per HOUR, so the D(k) default of 30
    outcomes would be 30 hours. ``realised_window`` keeps 720 (30 days,
    the same span as the score window and the D(k) bundles), and
    ``realised_min_n`` reports nothing before 168 outcomes (one week).
    Hourly outcomes are strongly autocorrelated, so a shorter window is
    much noisier than its length suggests: in a simulation of a
    well-calibrated stream (studies/results/fan_drift_monitor_sim.md)
    the 0.9 share had a standard deviation of 3.9 pp over 168 h, 2.7 pp
    over 336 h and 1.6 pp over 720 h.

    Both settings come from the code, not from saved state: ``from_dict``
    re-applies them, so state saved with the 30-outcome default (or with
    no outcome list, before v2.22.3) loads and keeps its recent outcomes.
    """
    target_coverages: tuple[float, ...] = (0.5, 0.9)
    window: int = 720           # ~30 days of hourly conformity scores
    min_warmup: int = 24
    eta: float = 5.0
    rho: float = 0.99
    realised_window: int = 720  # 30 days of hourly hit/miss outcomes
    realised_min_n: int = 168   # report realised coverage after 1 week
    instances: dict[float, _dtaci_mod.DtACI] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.instances:
            for tc in self.target_coverages:
                self.instances[tc] = _dtaci_mod.DtACI(
                    target_coverage=tc,
                    window=self.window,
                    min_warmup=self.min_warmup,
                    eta=self.eta,
                    rho=self.rho,
                    realised_window=self.realised_window,
                )
        else:
            for inst in self.instances.values():
                self._apply_realised_window(inst)

    def _apply_realised_window(self, inst: _dtaci_mod.DtACI) -> None:
        """Give `inst` this calibrator's outcome window, keeping the most
        recent outcomes it already holds."""
        if inst.realised_window != self.realised_window:
            inst.realised_window = int(self.realised_window)
            inst.hits = deque(inst.hits, maxlen=inst.realised_window)

    def predict_bands(self, forecast: float) -> dict[float, tuple[float, float]]:
        """For each target coverage, return (lower, upper) band edges."""
        out: dict[float, tuple[float, float]] = {}
        for tc, inst in self.instances.items():
            lo, _, hi = inst.predict_interval(float(forecast))
            out[tc] = (float(lo), float(hi))
        return out

    def update(self, forecast: float, actual: float) -> None:
        for inst in self.instances.values():
            inst.update(float(forecast), float(actual))

    def realised_coverage(self, target_coverage: float) -> float | None:
        """Measured share of recent warm hours whose actual fell inside
        the `target_coverage` band; None before `realised_min_n` hours."""
        inst = self.instances[target_coverage]
        return inst.realised_coverage(self.realised_min_n)

    def diagnostics(self) -> dict[float, dict[str, float | int | None]]:
        """Per band. `realised_coverage` is measured (None until
        `realised_min_n` warm hours exist; `realised_n` counts them).
        `adaptive_level` is 1 - effective_alpha, the level the calibrator
        is currently aiming for: a working parameter, not a coverage.
        Before v2.22.3 it was reported as `effective_coverage`."""
        return {
            tc: {
                "realised_coverage":  self.realised_coverage(tc),
                "realised_n":         len(inst.hits),
                "adaptive_level":     float(inst.effective_coverage),
                "effective_alpha":    float(inst.effective_alpha),
                "current_half_width": float(inst.current_half_width),
                "dominant_gamma":     float(inst.dominant_gamma),
                "weight_entropy_bits": float(inst.weight_entropy_bits),
            }
            for tc, inst in self.instances.items()
        }

    def to_dict(self) -> dict:
        return {
            "kind": "HourlyFanChartCalibrator",
            "target_coverages": list(self.target_coverages),
            "window":     self.window,
            "min_warmup": self.min_warmup,
            "eta":        self.eta,
            "rho":        self.rho,
            "realised_window": self.realised_window,
            "realised_min_n":  self.realised_min_n,
            "instances":  {str(tc): inst.to_dict()
                           for tc, inst in self.instances.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HourlyFanChartCalibrator":
        obj = cls(
            target_coverages=tuple(d.get("target_coverages", (0.5, 0.9))),
            window=int(d.get("window", 720)),
            min_warmup=int(d.get("min_warmup", 24)),
            eta=float(d.get("eta", 5.0)),
            rho=float(d.get("rho", 0.99)),
            instances={},
        )
        # realised_window / realised_min_n deliberately come from the code,
        # not from `d` (see the class docstring).
        for k, ser in d.get("instances", {}).items():
            inst = _dtaci_mod.DtACI.from_dict(ser)
            obj._apply_realised_window(inst)
            obj.instances[float(k)] = inst
        return obj


# ── 3. Refit-recommendation monitor ───────────────────────────────


# The quantity RefitMonitor counts. State saved without it (before
# v2.22.3) counted the adaptive level 1 - effective_alpha instead.
REFIT_SIGNAL = "realised_coverage"


@dataclass
class RefitMonitor:
    """Watch the realised coverage of a DtACI / calibrator. When the
    deviation from target exceeds ``drift_pp`` for ``persistence``
    consecutive observations, set a ``refit_recommended`` flag.

    Does NOT trigger any retraining itself. The integration polls the
    flag at the end of each coordinator cycle; the operator decides
    whether to run the offline refit script.

    Default: drift > 5 pp from target for 14 consecutive days at hourly
    cadence (336 hours), one observation per reconciled hour.

    v2.22.3: the observation is the MEASURED share of the last 720 warm
    hours inside the 0.9 band (`HourlyFanChartCalibrator`), not the
    adaptive level 1 - effective_alpha it used to receive. The threshold
    and the reset rule were kept after checking them on the measured
    share (studies/results/fan_drift_monitor_sim.md): a 720-hour share
    moves at most 0.14 pp per hour, so it does not flap around the
    threshold, and an extra hysteresis band changed no alarm count. On a
    simulated well-calibrated stream the monitor fired once in 16
    run-years. After a 30-day tripling of the error scale it fired in 3
    of 3 runs, each time about 20 days after the scale fell back, when the
    bands were too wide (share ~98 %); DtACI absorbed the rise itself.
    ``None`` (too few outcomes yet) is skipped and leaves the
    counter where it was.
    """
    target_coverage: float = 0.9
    drift_pp: float = 0.05
    persistence_steps: int = 14 * 24
    _consecutive: int = 0
    _refit_recommended: bool = False
    _trigger_history: list = field(default_factory=list)

    def observe(self, realised_coverage: float | None,
                timestamp_iso: str | None = None) -> None:
        if realised_coverage is None:
            return
        deviation = abs(float(realised_coverage) - self.target_coverage)
        if deviation > self.drift_pp:
            self._consecutive += 1
            if self._consecutive >= self.persistence_steps:
                if not self._refit_recommended:
                    self._refit_recommended = True
                    self._trigger_history.append({
                        "timestamp": timestamp_iso,
                        "realised_coverage": float(realised_coverage),
                        "deviation_pp": float(deviation),
                    })
        else:
            self._consecutive = 0
            self._refit_recommended = False

    @property
    def refit_recommended(self) -> bool:
        return bool(self._refit_recommended)

    @property
    def consecutive_drift_hours(self) -> int:
        return int(self._consecutive)

    @property
    def trigger_history(self) -> list:
        return list(self._trigger_history)

    def reset(self) -> None:
        self._consecutive = 0
        self._refit_recommended = False

    def to_dict(self) -> dict:
        return {
            "kind": "RefitMonitor",
            "signal": REFIT_SIGNAL,
            "target_coverage": self.target_coverage,
            "drift_pp":        self.drift_pp,
            "persistence_steps": self.persistence_steps,
            "_consecutive":   self._consecutive,
            "_refit_recommended": self._refit_recommended,
            "_trigger_history": list(self._trigger_history),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RefitMonitor":
        obj = cls(
            target_coverage=float(d.get("target_coverage", 0.9)),
            drift_pp=float(d.get("drift_pp", 0.05)),
            persistence_steps=int(d.get("persistence_steps", 336)),
        )
        obj._trigger_history = list(d.get("_trigger_history", []))
        if d.get("signal") == REFIT_SIGNAL:
            obj._consecutive = int(d.get("_consecutive", 0))
            obj._refit_recommended = bool(d.get("_refit_recommended", False))
        # else: pre-v2.22.3 state counted the adaptive level; its streak
        # and flag say nothing about measured coverage, so they restart.
        # The trigger history is kept as a record.
        return obj
