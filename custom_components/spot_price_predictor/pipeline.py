"""Production wiring of the L1+L2+L3+L4 prediction pipeline.

This module encapsulates the four-layer architecture plus the softplus
floor and the hourly DtACI calibrators (bias corrector, fan-chart,
refit monitor) into a single class that the coordinator calls per
update cycle.

Pipeline (per hour h of the 168-hour forecast horizon):

  L1 seasonal_fi(h) = P_hour[h.hour] + P_day[h.weekday] + P_week[h.week]
                       — from data/seasonal_components_default.json

  L2 Ridge contribution
       = β · [Y_fi_lag168, is_workday(h),
              Y_sigmoid_wind_rho(h), Y_solar_effective(h), Y_temp(h)]
       — coefficients from data/spike_model_default.json

  L3 AR(1) contribution at horizon h
       = φ^h · ε(t0-1)   where ε(t0-1) is the most-recent observed
                          deseasonalized FI price residual

  L1+L2+L3 mean      = seasonal_fi(h) + ridge(h) + ar_corr(h)
  + softplus floor   = floored at −5 EUR/MWh
  + hourly bias EMA  = − bias_estimate
  → final point forecast (the `spot_eur_mwh` value on each forecast row)

  L4 GPD POT fan-chart
       sample 500 paths from Normal-body + GPD-tail mixture
       compute P5 / P25 / P50 / P75 / P95 per hour
       → fan-chart attributes per forecast row

  D(k) for each day in the forecast horizon
       cumulative sort of the 24 hourly predictions
       cheap[i] = mean of (i+1) cheapest hours for i in 0..23
       peak [i] = mean of (i+1) priciest hours for i in 0..23

Persistent calibrator state lives under `<config>/.storage/`
(see the storage directory configured by the coordinator):
  hourly_bias.json        EMA bias of L1+L2+L3+floor mean predictions
  hourly_fan_chart.json   DtACI bundle per coverage target
  refit_monitor.json      drift trigger state
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from . import seasonal_decomposition as _sd
from . import solar_clear_sky as _scs
from . import price_floor as _pf
from . import hourly_calibration as _hc
from . import se1_term as _se1
from . import calibration_store as _cs

_LOGGER = logging.getLogger(__name__)

# Calibrator state files, and the sidecar recording which model taught
# them. State is only valid for the model it was learned against — see
# Pipeline._discard_state_if_model_changed.
_CALIBRATOR_STATE_FILES: tuple[str, ...] = (
    "hourly_bias.json",
    "hourly_fan_chart.json",
    "refit_monitor.json",
    "pending_forecasts.json",
)
FINGERPRINT_FILE = "model_fingerprint.json"
# Hourly forecasts waiting for their published price. Kept on disk so that
# a restart, which every update needs, does not lose the hours in between.
# Forecasts of another model are discarded with the calibrators.
PENDING_FILE = "pending_forecasts.json"


def _write_json(path: Path, payload: Any) -> None:
    """Write through a temporary file, so that a shutdown during the write
    leaves the old state and not half of the new one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)

# v2.22.0 FI-SE1 term modes: "off" (not computed), "shadow" (computed and
# reported beside the forecast, the published forecast is unchanged), "on"
# (the forecast is FI = R + g (S1 - R)).
SE1_MODES = ("off", "shadow", "on")
SE1_ARTIFACT = "se1_model_default.json"

# Default Ridge feature ordering. The shipped artifact's
# `ridge_features` field is authoritative at runtime — the pipeline
# reads it and builds the design matrix in that exact order. This
# constant is only the fallback when the artifact lacks the field.
RIDGE_FEATURES = (
    "intercept",          # constant 1
    "Y_fi_lag168",
    "is_workday",
    "Y_sigmoid_wind_rho",
    "Y_solar_effective",
    "Y_temp",
    # v2.17.0 — cross-border features, LAGGED 168 h. Through v2.16 these
    # were same-hour prices, which cannot be known when the forecast is
    # made: SE1/SE3/EE clear in the SAME day-ahead auction as FI, so
    # observing them implies the FI price is published too. See
    # NEIGHBOUR_LAG_HOURS below.
    "Y_se1_lag168",
    "Y_se3_lag168",
    "Y_ee_lag168",
    # v2.17.1 — demand. The pipeline previously had NO demand signal at
    # all: wind/solar are supply, and temperature is only a heating proxy
    # that goes silent in summer (corr(temp, net load) = -0.70 winter but
    # +0.12 summer). The holiday flag is the part that pays: public
    # holidays have weekend-like demand, and `is_workday` alone priced
    # Midsummer and Christmas as ordinary working days.
    #
    # `Y_netload_lag168` was shipped in v2.17.0 and REMOVED in v2.17.1:
    # on the correct training window it was worth -0.04 % MAE, and its
    # fitted coefficient was negative (-1.25) — not a demand relationship
    # but a collinearity artifact, since last week's demand is already
    # embedded in last week's price (corr = +0.587). The pipeline still
    # accepts `netload_lag168` so a future artifact can use it, but no
    # shipped model does. The demand signal that genuinely carries
    # information is SAME-HOUR net load (coefficient +18.9, corr +0.587),
    # which Fingrid publishes day-ahead only — see docs/BACKLOG.md.
    "is_holiday",
)

# ── Cross-border look-back (v2.17.0) ───────────────────────────────
#
# FI, SE1, SE3 and EE clear simultaneously in the day-ahead auction, so a
# same-hour neighbour price is never observable before the target it is
# meant to predict (corr(FI(t), SE3(t)) = +0.82 contemporaneous vs +0.66
# at 24 h lag). Using it made the model a follower of a market that
# publishes at the same instant as the answer: it suppressed the physical
# wind coefficient by more than half (-44.6 vs -93.0) and left the
# coefficients mis-specified for the hours production must actually
# forecast, where the feature is necessarily absent.
#
# The features are therefore built from prices `NEIGHBOUR_LAG_HOURS` in
# the past, which are genuinely known at forecast time for the whole
# horizon. Leak-free evaluation (studies/honest_horizon_study.py):
# MAE 35.46 -> 27.30 (-23 %), winter 46.57 -> 31.54 (-32 %), bias
# -7.29 -> -4.15. It also removes the +2 d/+3 d discontinuity, which was
# a symptom of the same defect.
NEIGHBOUR_LAG_HOURS: int = 168

# Calendar the demand-side flags are built on. Must match the trainer
# (studies/build_fresh_spike_model.py uses tz_convert("Europe/Helsinki"))
# and the coordinator's `_local_date_str` holiday lookup.
LOCAL_TZ: str = "Europe/Helsinki"

# Names of neighbour-price zones consumed by Pipeline.compute_forecast
# when the caller supplies the optional `neighbour_prices_lag168` arg.
_NEIGHBOUR_ZONES: tuple[str, ...] = ("se1", "se3", "ee")

# ── Economic sign invariant (v2.16.0) ──────────────────────────────
#
# Wind and PV are zero-marginal-cost generation. More of either shifts
# the merit order to the right, so their price effect can only be
# negative or nil — NEVER positive. Any fit that assigns a positive
# coefficient to these features is describing a confound (in Finland:
# clear winter skies are cold and expensive; sunny days here are sunny
# in Sweden too, so the neighbour-price channel already carries the PV
# signal), not a causal price response.
#
# A positive coefficient here is not a tuning question — it makes the
# model raise its forecast when irradiance rises, which is indefensible
# and gets structurally worse as PV capacity grows. The trainer fits
# these features under a <= 0 constraint, and the runtime clamps them
# defensively so that no artifact, however produced, can reintroduce
# the inversion in production.
NON_POSITIVE_FEATURES: tuple[str, ...] = (
    "Y_solar_effective",
    "Y_sigmoid_wind_rho",
    # v2.20.0 capacity-aware forms (GW of potential generation)
    "Y_wind_gw",
    "Y_solar_gw",
    # v2.21.0 neighbour wind (SE north / SE south / EE), alone and x FI calm
    "Y_nw_se_north", "Y_nw_se_south", "Y_nw_ee",
    "Y_nw_se_north_calm", "Y_nw_se_south_calm", "Y_nw_ee_calm",
)

# -- v2.20.0 model blocks (all optional, gated on the artifact) ------
#
# * `capacity_reference`: installed wind / solar MW at train end. The GW
#   features scale the weather proxies by installed capacity; a missing or
#   non-positive live value falls back to this, never to 0.
# * `nuclear`: service-break modulation, gated by the price level:
#       + deficit_gw * (coef.one + coef.gate * sigmoid((P_base - mid) / width))
#   P_base is the forecast before this term. A deficit binds only when the
#   market is tight; a flat EUR/MWh per GW raised the cheap hours too. The
#   deficit is a SUSTAINED one (the 24 h max of output below the fleet's
#   recent capability), so price-driven curtailment does not count.
# * `intraday_blend`: the intraday shape per day type, blended across price
#   anchors by the day's own forecast level, replacing the L1 day-type
#   shape, so expensive days get the deeper profile they have.
# Producer and evidence: studies/build_weather_free_model.py and
# studies/results/exp_weather_free_l1.md.
NUCLEAR_REFERENCE_FILE = "nuclear_reference.json"
NUCLEAR_REFERENCE_DAYS = 180
NUCLEAR_REFERENCE_MIN_DAYS = 30
STC_IRRADIANCE_W_M2 = 1000.0


# ── Physics features (vectorised) ──────────────────────────────────


def _air_density(temp_c: np.ndarray, pressure_pa: float = 101_325.0,
                 R_specific: float = 287.05) -> np.ndarray:
    T_K = np.asarray(temp_c, dtype=float) + 273.15
    return pressure_pa / (R_specific * T_K)


def _sigmoid_turbine_rho(wind: np.ndarray, temp_c: np.ndarray,
                          v_mid: float = 7.5, k_steep: float = 1.5,
                          rho_ref: float = 1.225) -> np.ndarray:
    wind = np.asarray(wind, dtype=float)
    sigmoid = 1.0 / (1.0 + np.exp(-(wind - v_mid) / k_steep))
    rho = _air_density(temp_c)
    return sigmoid * (rho / rho_ref)


def _solar_effective(ghi: np.ndarray, temp_c: np.ndarray,
                      coeff_per_C: float = 0.004,
                      noct_coeff: float = 0.03) -> np.ndarray:
    ghi = np.asarray(ghi, dtype=float)
    cell_temp = np.asarray(temp_c, dtype=float) + noct_coeff * ghi
    derating = 1.0 - coeff_per_C * np.maximum(0.0, cell_temp - 25.0)
    return ghi * derating


# ── Pipeline ───────────────────────────────────────────────────────


class Pipeline:
    """Runs the four-layer prediction + floor + calibrators on every
    coordinator update cycle.

    Loads frozen artifacts at __init__:
      data/seasonal_components_default.json
      data/spike_model_default.json

    Maintains three persistent calibrator state files under
    `<config>/.storage/spot_price_predictor_pipeline/`. State is loaded on
    construction if present, otherwise initialised cold and saved
    after the first update.
    """

    def __init__(self, data_dir: Path, storage_dir: Path,
                 se1_mode: str = "shadow") -> None:
        self._data_dir    = Path(data_dir)
        self._storage_dir = Path(storage_dir)
        self._storage_dir.mkdir(parents=True, exist_ok=True)

        self._seasonal_artifact = self._load_json(
            self._data_dir / "seasonal_components_default.json")
        self._spike_artifact = self._load_json(
            self._data_dir / "spike_model_default.json")

        # Seasonal components for the derived physics features
        # (solar_effective / sigmoid_wind_rho) so the runtime deseasonalises
        # them the SAME way the trainer did. Previously the pipeline used a
        # local mean while the trainer fit seasonal components — a
        # train/inference mismatch. Absent (older artifacts) -> local mean.
        self._physics_seasonal = self._spike_artifact.get("physics_seasonal") or {}

        # Ridge β vector. The artifact carries the feature names it was
        # trained on; the pipeline builds the design matrix in that
        # order. Falls back to RIDGE_FEATURES if the artifact omits the
        # field (legacy artifacts).
        self._ridge_coef = np.asarray(
            self._spike_artifact.get("ridge_coef", [0.0] * len(RIDGE_FEATURES)),
            dtype=float,
        )
        feats = self._spike_artifact.get("ridge_features")
        if isinstance(feats, list) and len(feats) == len(self._ridge_coef) - 1:
            # Artifact stores features WITHOUT the intercept; prepend.
            self._features: tuple[str, ...] = ("intercept", *feats)
        elif isinstance(feats, list) and len(feats) == len(self._ridge_coef):
            self._features = tuple(feats)
        else:
            self._features = RIDGE_FEATURES[: len(self._ridge_coef)]
        # Economic sign invariant — clamp any positive zero-marginal-cost
        # coefficient to zero before it can reach a forecast.
        self._enforce_physics_signs()
        # AR(1) coefficient on the deseasonalized FI residual
        self._ar1_phi = float(self._spike_artifact.get("ar1_phi", 0.0))
        # L4 GPD POT parameters for fan-chart sampling
        self._gpd_right    = self._spike_artifact.get("gpd_right")
        self._gpd_left     = self._spike_artifact.get("gpd_left")
        # Body Normal: μ, σ from η training stats
        stats = self._spike_artifact.get("stats", {})
        self._eta_mu    = float(stats.get("eta_train_mean", 0.0))
        self._eta_sigma = float(stats.get("eta_train_sigma", 25.0))

        # v2.20.0 optional blocks. Absent on older artifacts, which then
        # run exactly the previous code path.
        ref = self._spike_artifact.get("capacity_reference") or {}
        self._capacity_ref = {"wind_mw": float(ref.get("wind_mw") or 0.0),
                              "solar_mw": float(ref.get("solar_mw") or 0.0)}
        if ({"Y_wind_gw", "Y_solar_gw"} & set(self._features)
                and min(self._capacity_ref.values()) <= 0.0):
            _LOGGER.error("pipeline: artifact uses capacity-aware features but "
                          "carries no usable capacity_reference (%s)",
                          self._capacity_ref)
        self._nuclear = self._spike_artifact.get("nuclear") or None
        self._blend = self._spike_artifact.get("intraday_blend") or None
        # v2.21.0: neighbour wind. The block names the wind sites per area,
        # so the live fetch uses exactly the sites the model was trained on.
        self._neighbour_wind = self._spike_artifact.get("neighbour_wind") or None

        # v2.22.0: the FI-SE1 term. A missing or invalid artifact disables
        # it; the forecast is then exactly the v2.21 forecast.
        self._se1_mode = se1_mode if se1_mode in SE1_MODES else "shadow"
        self._se1: dict | None = None
        if self._se1_mode != "off":
            try:
                art = self._load_json(self._data_dir / SE1_ARTIFACT)
                _se1.validate(art)
                self._se1 = art
            except Exception as e:                       # noqa: BLE001
                _LOGGER.warning("pipeline: SE1 term disabled (%s)", e)

        # Persisted calibrator state is only meaningful for the model it
        # was learned against; drop it when the model has changed.
        self._model_fingerprint = self._compute_model_fingerprint()
        self.calibrators_cold_started = self._discard_state_if_model_changed()

        # Calibrators with persistent state
        self._bias = self._load_calibrator(
            self._storage_dir / "hourly_bias.json",
            _hc.PerHourBiasCorrector,
            default_kwargs=dict(halflife_days=14.0, warmup_updates=14),
        )
        self._fan = self._load_calibrator(
            self._storage_dir / "hourly_fan_chart.json",
            _hc.HourlyFanChartCalibrator,
            default_kwargs=dict(target_coverages=(0.5, 0.9),
                                 window=720, min_warmup=24),
        )
        self._refit = self._load_calibrator(
            self._storage_dir / "refit_monitor.json",
            _hc.RefitMonitor,
            default_kwargs=dict(target_coverage=0.9, drift_pp=0.05,
                                 persistence_steps=14 * 24),
        )
        # UTC hour key -> model-only forecast (EUR/MWh); filled and emptied
        # by the coordinator, saved with the calibrators it feeds.
        self.pending_forecasts: dict[str, float] = self._load_pending()
        # Cache of the most-recent observed η so AR(1) has a starting
        # point for forecasting. Updated when we see new actuals.
        self._last_eta: float | None = None
        # v2.20.2: the hour the AR anchor error belongs to (UTC
        # datetime64[s]). The AR decay is counted from this hour, and
        # hours at or before it get no AR term: their prices are known.
        self._last_eta_ts: np.datetime64 | None = None

    @property
    def neighbour_wind_areas(self) -> dict[str, list[dict]] | None:
        """Wind sites per neighbour area ({area: [{lat, lon, wind_weight}]})
        for artifacts with a neighbour-wind block, else None."""
        nw = self._neighbour_wind
        return dict(nw.get("areas") or {}) if nw else None

    @property
    def se1_mode(self) -> str:
        """"off", "shadow" or "on"; "off" also when the artifact is unusable."""
        return self._se1_mode if self._se1 is not None else "off"

    def se1_forecast(self, inputs: Mapping[str, Any]) -> np.ndarray:
        """SE1 price forecast (EUR/MWh) from `se1_term.live_inputs` output."""
        if self._se1 is None:
            raise RuntimeError("SE1 term not available")
        return _se1.predict(self._se1["model"], _se1.design(inputs), inputs["a"])

    @property
    def model_fingerprint(self) -> str | None:
        """Digest identifying the model these calibrators are calibrated
        against, or None when the model files could not be read. Other subsystems that learn this model's error (the DtACI
        D(k) bundle) key their own state on it — see
        `dtaci_integration.discard_bundles_if_model_changed`."""
        return self._model_fingerprint

    def _enforce_physics_signs(self) -> None:
        """Clamp zero-marginal-cost coefficients to <= 0 (see
        `NON_POSITIVE_FEATURES`).

        This is a defensive runtime guard, not the primary fix — the
        trainer already fits these features under a sign constraint. It
        exists so that a hand-edited, third-party, or historical artifact
        can never make the forecast rise when wind or irradiance rises.
        Clamping to exactly 0.0 removes the feature's influence rather
        than inventing a magnitude we have not fitted.
        """
        for name in NON_POSITIVE_FEATURES:
            if name not in self._features:
                continue
            i = self._features.index(name)
            if i < len(self._ridge_coef) and self._ridge_coef[i] > 0.0:
                _LOGGER.error(
                    "pipeline: artifact violates the zero-marginal-cost sign "
                    "invariant — %s coefficient %+.6f > 0 would make the "
                    "forecast RISE with more generation. Clamping to 0. "
                    "Retrain with the sign constraint (see "
                    "studies/build_fresh_spike_model.py).",
                    name, float(self._ridge_coef[i]),
                )
                self._ridge_coef[i] = 0.0

    # ── Artifact / state I/O ───────────────────────────────────────

    @staticmethod
    def _load_json(path: Path) -> dict:
        if not path.exists():
            _LOGGER.warning("pipeline:artifact missing: %s", path)
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            _LOGGER.warning("pipeline:failed to read %s: %s", path, e)
            return {}

    @staticmethod
    def _load_calibrator(path: Path, cls, default_kwargs: dict):
        if path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                return cls.from_dict(d)
            except Exception as e:
                _LOGGER.warning("pipeline:failed to restore %s; resetting (%s)",
                                 path, e)
        return cls(**default_kwargs)

    def _load_pending(self) -> dict[str, float]:
        path = self._storage_dir / PENDING_FILE
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return {str(k): float(v) for k, v in raw.items()}
        except Exception as e:
            _LOGGER.warning("pipeline:pending forecasts unreadable (%s); "
                            "starting without them", e)
            return {}

    def save_state(self) -> None:
        if self._model_fingerprint is None:
            # Forecasts made without the model must not overwrite what was
            # learned with it.
            return
        try:
            _write_json(self._storage_dir / "hourly_bias.json", self._bias.to_dict())
            _write_json(self._storage_dir / "hourly_fan_chart.json", self._fan.to_dict())
            _write_json(self._storage_dir / "refit_monitor.json", self._refit.to_dict())
            _write_json(self._storage_dir / PENDING_FILE, self.pending_forecasts)
            _write_json(self._storage_dir / FINGERPRINT_FILE,
                        {"model_fingerprint": self._model_fingerprint})
        except Exception as e:
            _LOGGER.warning("pipeline:state save failed: %s", e)

    # ── Model-change invalidation ─────────────────────────────────

    @property
    def calibration_keys(self) -> frozenset[str] | None:
        """Every fingerprint this model can have, one per effect of the SE1
        setting. Their calibration is kept while another is in use. None
        when a model file cannot be read, so the keys are not known."""
        art = self._se1
        if art is None and self._se1_mode == "off":
            try:
                art = self._load_json(self._data_dir / SE1_ARTIFACT)
                _se1.validate(art)
            except Exception:                            # noqa: BLE001
                art = None
        if art is None or self._model_fingerprint is None:
            return None
        return frozenset({self._compute_model_fingerprint({}),
                          self._compute_model_fingerprint(art)})

    def _compute_model_fingerprint(self, se1: dict | None = None) -> str | None:
        """Stable digest of everything the calibrators are calibrated
        AGAINST: the L2 feature set and coefficients, the AR(1) term, and
        the L1 seasonal components. Never the integration's version: a
        release that ships the same model keeps what was learned.

        `se1`: the SE1 artifact to assume in use, {} for none. Default: as
        the setting has it.

        None when a model file is missing or unreadable. That says nothing
        about the model having changed, so nothing is discarded."""
        if se1 is None:
            se1 = self._se1 if self.se1_mode == "on" else {}
        if not self._spike_artifact or not self._seasonal_artifact:
            return None
        payload = json.dumps({
            "features": list(self._features),
            "coef": [round(float(c), 10) for c in self._ridge_coef],
            "ar1_phi": round(float(self._spike_artifact.get("ar1_phi", 0.0)), 10),
            "seasonal": self._seasonal_artifact.get("components"),
            # v2.20.0 blocks. Only present for artifacts that carry them,
            # so the fingerprint of an older artifact does not change.
            **({k: self._spike_artifact.get(k) for k in
                ("nuclear", "intraday_blend", "capacity_reference")}
               if any(k in self._spike_artifact for k in
                      ("nuclear", "intraday_blend", "capacity_reference"))
               else {}),
            # v2.22.0: the SE1 term changes the published forecast only
            # when it is on; shadow mode leaves the fingerprint unchanged.
            **({"se1": {"model": se1["model"], "gate": se1["gate"]}} if se1 else {}),
        }, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _discard_state_if_model_changed(self) -> bool:
        """Take persisted calibrator state out of use when it was learned
        against a DIFFERENT model, and report whether the calibrators start
        from nothing. State of the same model with another SE1 setting is
        kept, and restored when the setting is changed back.

        The bias corrector and the DtACI fan chart learn *this* model's
        error. After a retrain those corrections describe a model that no
        longer exists: measured across a model change, carrying the old
        state over cost ~0.45 % MAE and about +1.5 EUR/MWh of excess bias
        until the 14-day EMA washed it out, because the previous model's
        learned offsets (+3.4 … +14.4 EUR/MWh) over-corrected the new one.

        Cold-starting instead means no correction is applied until each
        hour bin re-warms (14 daily observations), which is the honest
        default: an uncalibrated forecast beats one calibrated against the
        wrong model.

        The fingerprint is recorded HERE, as soon as the decision is made,
        not in `save_state`. v2.17.2 wrote it last of four files at save
        time, so any cycle that failed — or never reached — `save_state`
        left calibrator state on disk with no fingerprint beside it. The
        next start then read that as "taught by an unknown older model"
        and wiped it again, and the wipe repeated on every restart,
        holding the calibrators permanently cold instead of resetting them
        once.
        """
        if self._model_fingerprint is None:
            _LOGGER.warning("pipeline:model files unreadable; the calibrators "
                            "are kept and not updated until they can be read")
            return False
        path = self._storage_dir / FINGERPRINT_FILE
        previous = None
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8")).get(
                    "model_fingerprint")
            except Exception:
                previous = None
        elif not any((self._storage_dir / f).exists()
                     for f in _CALIBRATOR_STATE_FILES):
            # Genuinely fresh install — nothing to discard, but record the
            # fingerprint now so the calibrators this run starts building
            # are claimed by the model that will teach them.
            self._write_fingerprint()
            return False

        if previous == self._model_fingerprint:
            _cs.restore(self._storage_dir, previous)
            return False

        kept = _cs.switch(self._storage_dir, _CALIBRATOR_STATE_FILES,
                          {"model_fingerprint": previous},
                          self._model_fingerprint, self.calibration_keys)
        self._write_fingerprint()
        if kept:
            _cs.restore(self._storage_dir, self._model_fingerprint)
            _LOGGER.info("pipeline:SE1 setting changed; its earlier "
                         "calibration is back in use")
            return False
        _LOGGER.info(
            "pipeline:model changed (%s -> %s); cold-starting calibrators. "
            "Bias correction resumes once each hour bin re-warms (~14 days).",
            previous or "none", self._model_fingerprint,
        )
        return True

    def _write_fingerprint(self) -> None:
        """Record which model owns the calibrators in this directory.

        Best-effort: a failure means the next start re-runs the check (and
        may cold-start again), never that stale state is trusted."""
        try:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            _write_json(self._storage_dir / FINGERPRINT_FILE,
                        {"model_fingerprint": self._model_fingerprint})
        except Exception as e:
            _LOGGER.warning("pipeline:could not record fingerprint: %s", e)

    # ── L1 seasonal lookup ────────────────────────────────────────

    def _seasonal_fi(self, timestamps: np.ndarray,
                     is_holiday: np.ndarray | None = None) -> np.ndarray:
        comp = (self._seasonal_artifact.get("components") or {}).get("fi")
        if not comp:
            return np.zeros(len(timestamps), dtype=float)
        if "P_hour_dt" in comp:
            wd, hour, _ = self._local_calendar(timestamps)
            hol = self._holiday_array(is_holiday, len(timestamps))
            return _sd.compute_seasonal_part(
                timestamps, comp, day_type=_sd.day_type_index(wd, hol),
                local_hour=hour)
        return _sd.compute_seasonal_part(timestamps, comp)

    @staticmethod
    def _holiday_array(is_holiday, n: int) -> np.ndarray:
        hol = (np.zeros(n, dtype=float) if is_holiday is None
               else np.clip(np.asarray(is_holiday, dtype=float), 0.0, 1.0))
        return hol if hol.shape == (n,) else np.zeros(n, dtype=float)

    def _capacity(self, live, key: str, n: int) -> np.ndarray:
        """Installed capacity in MW per hour. A missing or non-positive live
        value falls back to the train-time reference, never to zero."""
        ref = self._capacity_ref[key]
        if live is None:
            return np.full(n, ref)
        v = np.broadcast_to(np.asarray(live, dtype=float), (n,)).astype(float)
        return np.where(np.isfinite(v) & (v > 0.0), v, ref)

    # -- v2.20.0: nuclear service-break deficit ----------------------

    def nuclear_deficit_gw(self, max24_mw: float | None,
                           now: datetime | None = None) -> float | None:
        """Sustained nuclear deficit in GW from the fleet's trailing-24 h
        maximum hourly output.

        The reference capability is the largest per-day value seen over the
        last NUCLEAR_REFERENCE_DAYS, persisted in the storage dir. Until
        NUCLEAR_REFERENCE_MIN_DAYS of history exist, the artifact's
        train-time `reference_mw` is used. Returns None when no usable live
        value exists, so the caller passes no deficit (full availability).
        """
        if (max24_mw is None or not np.isfinite(max24_mw)
                or max24_mw <= 0.0 or self._nuclear is None):
            return None
        now = now or datetime.now(timezone.utc)
        path = self._storage_dir / NUCLEAR_REFERENCE_FILE
        hist: dict[str, float] = {}
        try:
            if path.exists():
                hist = {k: float(v) for k, v in
                        json.loads(path.read_text(encoding="utf-8")).items()}
        except Exception:
            hist = {}
        day = now.date().isoformat()
        hist[day] = max(hist.get(day, 0.0), float(max24_mw))
        cutoff = now.date().toordinal() - NUCLEAR_REFERENCE_DAYS
        hist = {k: v for k, v in hist.items()
                if datetime.fromisoformat(k).toordinal() > cutoff}
        try:
            path.write_text(json.dumps(hist), encoding="utf-8")
        except Exception as e:
            _LOGGER.debug("pipeline: nuclear reference not saved (%s)", e)
        art_ref = float(self._nuclear.get("reference_mw") or 0.0)
        ref = (max(hist.values()) if len(hist) >= NUCLEAR_REFERENCE_MIN_DAYS
               else art_ref)
        if ref <= 0.0:
            return None
        return max(0.0, ref - float(max24_mw)) / 1000.0

    def _deseasonalize_input(self, name: str,
                              values: np.ndarray,
                              timestamps: np.ndarray) -> np.ndarray:
        """Y_X = X − seasonal_X using shipped per-input components."""
        comp = (self._seasonal_artifact.get("components") or {}).get(name)
        if not comp:
            # No seasonal for this input → use raw centered
            v = np.asarray(values, dtype=float)
            return v - float(np.nanmean(v))
        seasonal = _sd.compute_seasonal_part(timestamps, comp)
        return np.asarray(values, dtype=float) - seasonal

    def _deseasonalize_physics(self, name: str,
                                values: np.ndarray,
                                timestamps: np.ndarray) -> np.ndarray:
        """Deseasonalise a derived physics feature (solar_effective /
        sigmoid_wind_rho) using the components the spike trainer stored, so
        train and inference match exactly. Falls back to local-mean centering
        when the artifact predates this (legacy behaviour)."""
        comp = self._physics_seasonal.get(name)
        v = np.asarray(values, dtype=float)
        if not comp:
            return v - float(np.mean(v))
        return v - _sd.compute_seasonal_part(timestamps, comp)

    # ── L2 Ridge features + prediction ─────────────────────────────

    def _build_features(
        self, timestamps: np.ndarray,
        wind: np.ndarray, solar: np.ndarray, temp: np.ndarray,
        Y_fi_lag168: np.ndarray,
        neighbour_prices_lag168: Mapping[str, np.ndarray] | None = None,
        netload_lag168: np.ndarray | None = None,
        is_holiday: np.ndarray | None = None,
        wind_capacity_mw: np.ndarray | float | None = None,
        solar_capacity_mw: np.ndarray | float | None = None,
        neighbour_wind: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    ) -> np.ndarray:
        """Build the L2 Ridge design matrix in the order declared by
        the artifact's `ridge_features` field (see `__init__`).

        `neighbour_prices_lag168` must hold, for each forecast hour t, the
        neighbour zone price at **t − NEIGHBOUR_LAG_HOURS** — a value that
        is genuinely known when the forecast is made. Passing same-hour
        prices here would reintroduce the v2.16 leak (see
        NEIGHBOUR_LAG_HOURS); the parameter is named for the contract so
        that cannot happen silently. Missing zones contribute zero.

        `netload_lag168` likewise holds net load (consumption − wind −
        solar, MW) at t − NEIGHBOUR_LAG_HOURS. `is_holiday` is a 0/1 flag
        per forecast hour. Both are optional; absent, they contribute zero.
        """
        n = len(timestamps)
        # Workday excludes public holidays when the caller supplies them —
        # a weekday holiday has weekend-like demand, and treating it as a
        # normal working day is a systematic error on ~900 hours/window.
        wd = self._is_workday(timestamps).astype(float)
        hol = (np.zeros(n, dtype=float) if is_holiday is None
               else np.clip(np.asarray(is_holiday, dtype=float), 0.0, 1.0))
        if hol.shape != (n,):
            hol = np.zeros(n, dtype=float)
        is_workday = wd * (1.0 - hol)
        # Lagged timestamps — the neighbour/net-load features are
        # deseasonalised against the seasonal profile of the hour they
        # were actually observed in, not the forecast hour.
        lag_ts = (timestamps.astype("datetime64[s]")
                  - np.timedelta64(NEIGHBOUR_LAG_HOURS * 3600, "s"))
        # Physics-derived features (intermediate; deseasonalised below).
        wind_rho = _sigmoid_turbine_rho(wind, temp)
        solar_eff = _solar_effective(solar, temp)
        # Deseasonalise with the trainer's stored components (consistent);
        # legacy artifacts without them fall back to local-mean centering.
        Y_wind_rho  = self._deseasonalize_physics("sigmoid_wind_rho", wind_rho, timestamps)
        Y_solar_eff = self._deseasonalize_physics("solar_effective", solar_eff, timestamps)
        Y_temp      = self._deseasonalize_input("temp", temp, timestamps)
        # v2.20.0 capacity-aware forms: GW of potential generation
        Y_wind_gw = Y_solar_gw = None
        if {"Y_wind_gw", "Y_solar_gw"} & set(self._features):
            wcap = self._capacity(wind_capacity_mw, "wind_mw", n) / 1000.0
            scap = self._capacity(solar_capacity_mw, "solar_mw", n) / 1000.0
            Y_wind_gw = self._deseasonalize_physics(
                "wind_gw", wind_rho * wcap, timestamps)
            Y_solar_gw = self._deseasonalize_physics(
                "solar_gw", solar_eff / STC_IRRADIANCE_W_M2 * scap, timestamps)

        # Cross-border zones — deseasonalised raw prices using the
        # shipped L1 components; zeros if not supplied. NaN entries
        # (alignment gaps) are filled post-deseasonalisation so the
        # Ridge term contributes zero for that hour.
        Y_zone: dict[str, np.ndarray] = {}
        np_arr = neighbour_prices_lag168 or {}
        for zone in _NEIGHBOUR_ZONES:
            raw = np_arr.get(zone) if isinstance(np_arr, Mapping) else None
            if raw is None:
                Y_zone[zone] = np.zeros(n, dtype=float)
                continue
            raw_arr = np.asarray(raw, dtype=float)
            if raw_arr.shape != (n,):
                Y_zone[zone] = np.zeros(n, dtype=float)
                continue
            # If the entire zone is missing (all NaN), short-circuit.
            if not np.any(np.isfinite(raw_arr)):
                Y_zone[zone] = np.zeros(n, dtype=float)
                continue
            # Fill alignment gaps with the zone's local mean so the
            # subsequent deseasonalisation step doesn't propagate NaN.
            finite = raw_arr[np.isfinite(raw_arr)]
            filled = np.where(np.isfinite(raw_arr), raw_arr,
                              float(np.mean(finite)))
            y = self._deseasonalize_input(zone, filled, lag_ts)
            # Final guard against any residual NaN.
            y = np.where(np.isfinite(y), y, 0.0)
            Y_zone[zone] = y

        # Net load at t-168 h, deseasonalised against its own stored
        # components and expressed in GW so the coefficient is readable.
        Y_netload = np.zeros(n, dtype=float)
        if netload_lag168 is not None:
            nl = np.asarray(netload_lag168, dtype=float)
            if nl.shape == (n,) and np.any(np.isfinite(nl)):
                finite = nl[np.isfinite(nl)]
                nl = np.where(np.isfinite(nl), nl, float(np.mean(finite)))
                yv = self._deseasonalize_physics("netload", nl, lag_ts) / 1000.0
                Y_netload = np.where(np.isfinite(yv), yv, 0.0)

        # Map feature name → column array.
        named: dict[str, np.ndarray] = {
            "intercept":          np.ones(n, dtype=float),
            "Y_fi_lag168":        Y_fi_lag168,
            "is_workday":         is_workday,
            "Y_sigmoid_wind_rho": Y_wind_rho,
            "Y_solar_effective":  Y_solar_eff,
            "Y_temp":             Y_temp,
            "Y_se1_lag168":       Y_zone["se1"],
            "Y_se3_lag168":       Y_zone["se3"],
            "Y_ee_lag168":        Y_zone["ee"],
            "Y_netload_lag168":   Y_netload,
            "is_holiday":         hol,
        }
        if Y_wind_gw is not None:
            named["Y_wind_gw"] = Y_wind_gw
            named["Y_solar_gw"] = Y_solar_gw
        if self._neighbour_wind is not None:
            named.update(self._neighbour_wind_features(
                timestamps, wind, neighbour_wind or {}))

        cols = []
        for f in self._features:
            if f in named:
                cols.append(named[f])
            else:
                # Unknown feature in artifact — zero-pad so the ridge
                # coefficient applied to it contributes nothing rather
                # than crashing the inference cycle.
                _LOGGER.warning("pipeline:unknown feature in artifact: %s", f)
                cols.append(np.zeros(n, dtype=float))
        return np.column_stack(cols)

    def _neighbour_wind_features(
        self, timestamps: np.ndarray, fi_wind: np.ndarray,
        neighbour_wind: Mapping[str, Mapping[str, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        """`Y_nw_<area>` (deseasonalised turbine proxy) and
        `Y_nw_<area>_calm` (the same x FI calm). An area without a usable
        forecast contributes zero, i.e. the seasonal-normal neighbour wind;
        a single missing hour likewise."""
        n = len(timestamps)
        calm_cfg = self._neighbour_wind.get("calm") or {}
        mid = float(calm_cfg.get("mid", 7.5))
        width = float(calm_cfg.get("width", 1.5))
        calm = 1.0 - 1.0 / (1.0 + np.exp(-(np.asarray(fi_wind, float) - mid) / width))
        out: dict[str, np.ndarray] = {}
        for area in (self._neighbour_wind.get("areas") or {}):
            y = np.zeros(n, dtype=float)
            src = neighbour_wind.get(area) if isinstance(neighbour_wind, Mapping) else None
            comp = self._physics_seasonal.get(f"nw_{area}")
            if src is not None and comp:
                w = np.asarray(src.get("wind", []), dtype=float)
                t = np.asarray(src.get("temp", []), dtype=float)
                if w.shape == (n,) and t.shape == (n,):
                    rho = _sigmoid_turbine_rho(w, t)
                    yv = rho - _sd.compute_seasonal_part(timestamps, comp)
                    y = np.where(np.isfinite(yv), yv, 0.0)
            out[f"Y_nw_{area}"] = y
            out[f"Y_nw_{area}_calm"] = y * calm
        return out

    @staticmethod
    def _local_calendar(timestamps: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(weekday, hour, date ordinal) on the LOCAL calendar."""
        secs = timestamps.astype("datetime64[s]").astype("int64")
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(LOCAL_TZ)
            loc = [datetime.fromtimestamp(int(t), tz=timezone.utc).astimezone(tz)
                   for t in secs]
            return (np.array([d.weekday() for d in loc], dtype=np.int64),
                    np.array([d.hour for d in loc], dtype=np.int64),
                    np.array([d.toordinal() for d in loc], dtype=np.int64))
        except Exception:   # pragma: no cover - zoneinfo/tzdata missing
            local = secs + 2 * 3600
            days = local // 86400
            return (days + 3) % 7, (local // 3600) % 24, days

    @staticmethod
    def _is_workday(timestamps: np.ndarray) -> np.ndarray:
        """Weekday flag on the **local** calendar.

        The trainer builds `is_workday` from `tz_convert("Europe/Helsinki")`
        (studies/build_fresh_spike_model.py), so the runtime must use the
        same calendar or the +3.29 EUR/MWh coefficient is applied with the
        wrong sign on the hours where the UTC and local dates disagree —
        21:00–23:00 UTC, i.e. 2.93 % of all hours, concentrated at the
        Fri/Sat and Sun/Mon boundaries where the workday effect is largest.

        `is_holiday` is already built from the local date by the
        coordinator, so a UTC weekday here also made one feature vector
        mix two calendars.
        """
        secs = timestamps.astype("datetime64[s]").astype("int64")
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(LOCAL_TZ)
            wd = np.array([
                datetime.fromtimestamp(int(s), tz=timezone.utc)
                .astimezone(tz).weekday()
                for s in secs
            ], dtype=np.int64)
        except Exception:   # pragma: no cover - zoneinfo/tzdata missing
            # Finland is UTC+2/+3; +2 is the conservative constant offset.
            days = (secs + 2 * 3600) // 86400
            wd = (days + 3) % 7          # 1970-01-01 was a Thursday (3)
        return wd < 5

    # ── L3 AR(1) per-horizon decay ─────────────────────────────────

    def _ar_contribution(self, n_steps: int,
                         timestamps: np.ndarray | None = None) -> np.ndarray:
        """φ^h · ε(t0-1) for h=1..n_steps. If we have no observed η
        yet, returns zeros (cold-start)."""
        if self._last_eta is None or self._ar1_phi == 0:
            return np.zeros(n_steps, dtype=float)
        if self._last_eta_ts is not None and timestamps is not None:
            # Anchored (v2.20.2): h counts hours from the anchor hour, the
            # last hour whose price is known. Earlier versions counted from
            # the first forecast hour, while the anchor could be an error
            # from tomorrow 23:00 once tomorrow's prices were published, so
            # tomorrow's realised error was blended into every hour before
            # it, the known window included.
            secs = (np.asarray(timestamps).astype("datetime64[s]")
                    - self._last_eta_ts).astype("int64")
            h = secs / 3600.0
            return np.where(h > 0, self._ar1_phi ** np.maximum(h, 0.0), 0.0
                            ) * float(self._last_eta)
        h = np.arange(1, n_steps + 1, dtype=float)
        return (self._ar1_phi ** h) * float(self._last_eta)

    # ── L4 GPD POT fan-chart sampling ──────────────────────────────

    def _sample_fan_chart(self, mean_pred: np.ndarray,
                          n_samples: int = 500, seed: int = 0
                          ) -> dict[str, np.ndarray]:
        """Per-hour fan-chart bands by sampling η from Normal-body +
        GPD-tail mixture and adding to mean_pred."""
        rng = np.random.default_rng(seed)
        right = self._gpd_right or {}
        left  = self._gpd_left  or {}
        threshold = float(right.get("threshold", self._eta_sigma * 1.5))
        xi_r = float(right.get("shape", 0.0))
        sg_r = float(right.get("scale", self._eta_sigma))
        p_r  = float(right.get("p_exceed", 0.05))
        xi_l = float(left.get("shape", 0.0))
        sg_l = float(left.get("scale", self._eta_sigma))
        p_l  = float(left.get("p_exceed", 0.05))
        mu, sigma = self._eta_mu, self._eta_sigma
        n_hours = len(mean_pred)
        samples = np.empty((n_samples, n_hours), dtype=float)
        for s in range(n_samples):
            u = rng.uniform(size=n_hours)
            shock = np.empty(n_hours, dtype=float)
            body_mask = (u >= p_l) & (u < 1 - p_r)
            n_body = int(body_mask.sum())
            if n_body > 0:
                body = rng.normal(mu, sigma, size=n_body)
                body = np.clip(body, -threshold, threshold)
                shock[body_mask] = body
            right_mask = u >= 1 - p_r
            n_right = int(right_mask.sum())
            if n_right > 0:
                if abs(xi_r) < 1e-9:
                    exc = rng.exponential(scale=sg_r, size=n_right)
                else:
                    exc = sg_r / xi_r * (rng.uniform(size=n_right) ** (-xi_r) - 1.0)
                shock[right_mask] = threshold + np.maximum(0.0, exc)
            left_mask = u < p_l
            n_left = int(left_mask.sum())
            if n_left > 0:
                if abs(xi_l) < 1e-9:
                    exc = rng.exponential(scale=sg_l, size=n_left)
                else:
                    exc = sg_l / xi_l * (rng.uniform(size=n_left) ** (-xi_l) - 1.0)
                shock[left_mask] = -threshold - np.maximum(0.0, exc)
            samples[s, :] = mean_pred + shock
        return {
            "P5":  np.percentile(samples, 5,  axis=0),
            "P25": np.percentile(samples, 25, axis=0),
            "P50": np.percentile(samples, 50, axis=0),
            "P75": np.percentile(samples, 75, axis=0),
            "P95": np.percentile(samples, 95, axis=0),
        }

    # ── Public API ────────────────────────────────────────────────

    def compute_forecast(
        self, timestamps: np.ndarray,
        wind: np.ndarray, solar: np.ndarray, temp: np.ndarray,
        recent_fi_residuals: dict[str, float] | None = None,
        neighbour_prices_lag168: Mapping[str, np.ndarray] | None = None,
        netload_lag168: np.ndarray | None = None,
        is_holiday: np.ndarray | None = None,
        enable_fan_chart: bool = True,
        wind_capacity_mw: np.ndarray | float | None = None,
        solar_capacity_mw: np.ndarray | float | None = None,
        nuclear_deficit_gw: np.ndarray | float | None = None,
        neighbour_wind: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        se1_eur_mwh: np.ndarray | None = None,
        lead_h: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute the hourly forecast.

        Args:
            timestamps: 1-D numpy datetime64 array for the forecast horizon.
            wind / solar / temp: matching arrays (Open-Meteo forecast values).
            recent_fi_residuals: optional dict {"lag168": np.ndarray(n)}
                providing Y_fi at t-168 for each forecast hour, AND
                {"last_eta": float} providing the most-recent observed
                post-AR residual (for L3 AR(1) propagation).
            neighbour_prices_lag168: optional dict mapping zone name
                (``"se1"``, ``"se3"``, ``"ee"``) to raw EUR/MWh prices at
                **t − NEIGHBOUR_LAG_HOURS** for each forecast hour t —
                i.e. prices already published when the forecast is made.
                Do NOT pass same-hour prices: those clear in the same
                auction as the FI target and are unknowable at forecast
                time (this was the v2.16 leak). Missing zones contribute
                zero.
            netload_lag168: optional array of net load (consumption −
                wind − solar, MW) at t − NEIGHBOUR_LAG_HOURS.
            is_holiday: optional 0/1 array marking public holidays for
                each forecast hour; also suppresses ``is_workday``.
            enable_fan_chart: if True, also compute P5/P25/P50/P75/P95.
            wind_capacity_mw / solar_capacity_mw: installed capacity (MW),
                used only by capacity-aware artifacts. Missing values fall
                back to the artifact's `capacity_reference`.
            nuclear_deficit_gw: sustained nuclear deficit (GW), e.g. from
                `nuclear_deficit_gw()`. Used only by artifacts with a
                `nuclear` block; None means full availability.
            neighbour_wind: {area: {"wind": m/s, "temp": deg C}} forecast
                arrays at the artifact's neighbour sites (see
                `neighbour_wind_areas`). Used only by artifacts with a
                `neighbour_wind` block; a missing area means seasonal-normal
                wind there.
            se1_eur_mwh / lead_h: v2.22.0 SE1 price forecast and hours from
                the origin for each forecast hour (`se1_forecast`). With the
                term in "on" mode the point forecast becomes
                R + g (S1 - R); in "shadow" mode it is only reported.

        Returns:
            Dict with keys:
                mean_eur_mwh:  shape (n,) point forecast in EUR/MWh
                bias_eur_mwh:  scalar — the bias estimate applied
                P5..P95_eur_mwh: shape (n,) fan-chart bands (if enabled)
        """
        n = len(timestamps)
        if n == 0:
            return {"mean_eur_mwh": np.array([]),
                    "bias_eur_mwh": 0.0}

        # L1
        seasonal = self._seasonal_fi(timestamps, is_holiday)

        # Y_fi_lag168 = caller provides (typically from observed
        # FI residuals 7 days ago). If not, fall back to zeros.
        lag168 = np.zeros(n, dtype=float)
        if recent_fi_residuals and "lag168" in recent_fi_residuals:
            lag168_arr = np.asarray(recent_fi_residuals["lag168"], dtype=float)
            if lag168_arr.shape == (n,):
                lag168 = lag168_arr
        if recent_fi_residuals and "last_eta" in recent_fi_residuals:
            self._last_eta = float(recent_fi_residuals["last_eta"])
            self._last_eta_ts = None      # caller-supplied anchor has no hour

        # L2 Ridge
        X = self._build_features(
            timestamps, wind, solar, temp, lag168,
            neighbour_prices_lag168=neighbour_prices_lag168,
            netload_lag168=netload_lag168,
            is_holiday=is_holiday,
            wind_capacity_mw=wind_capacity_mw,
            solar_capacity_mw=solar_capacity_mw,
            neighbour_wind=neighbour_wind)
        ridge = X @ self._ridge_coef

        # L3 AR(1) propagation
        ar_corr = self._ar_contribution(n, timestamps)

        floor = _pf.DEFAULT_FLOOR_EUR_MWH
        if self._nuclear is None and self._blend is None:
            # Pre-v2.20 artifacts: exactly the previous arithmetic.
            model = _pf.apply_floor(seasonal + ridge, floor=floor)
            mean = _pf.apply_floor(seasonal + ridge + ar_corr, floor=floor)
        else:
            mean = seasonal + ridge
            if self._nuclear is not None and nuclear_deficit_gw is not None:
                mean = mean + self._nuclear_term(mean, nuclear_deficit_gw, n)
            mean = _pf.apply_floor(mean, floor=floor)
            if self._blend is not None:
                mean = _pf.apply_floor(
                    mean + self._blend_adjustment(mean, timestamps, is_holiday),
                    floor=floor)
            model = mean
            mean = _pf.apply_floor(mean + ar_corr, floor=floor)

        # Per-hour-of-day bias correction (slow-moving EMAs, one per UTC
        # hour — see PerHourBiasCorrector). Bins still warming pass the
        # forecast through unchanged.
        bias = self._bias.bias_estimate if self._bias.warm else 0.0
        hours = (timestamps.astype("datetime64[s]").astype("int64")
                 // 3600) % 24
        mean_corrected = np.array([
            self._bias.correct(float(v), int(h))
            for v, h in zip(mean, hours)
        ])

        out: dict[str, Any] = {
            "mean_eur_mwh": mean_corrected,
            # Pre-correction mean — the coordinator records THIS for later
            # (forecast, actual) reconciliation so the bias EMAs learn on
            # the raw pipeline output, not on their own corrections.
            "mean_uncorrected_eur_mwh": mean,
            # The model alone: no L3 AR term, no bias correction. The
            # coordinator records THIS for the bias corrector, so it learns
            # the model's per-hour bias rather than AR artefacts (v2.20.2).
            "mean_model_eur_mwh": model,
            "ar_eur_mwh": ar_corr,
            "bias_eur_mwh": float(bias),
        }

        # v2.22.0 FI-SE1 term, after the bias corrector and before L4
        # (studies/results/step3_fi_se1_asym.md). The calibrators keep
        # learning from the model-only forecast, as in the study.
        if (self._se1 is not None and se1_eur_mwh is not None and lead_h is not None
                and np.shape(se1_eur_mwh) == (n,) and np.shape(lead_h) == (n,)):
            fi_se1, g = _se1.apply_term(mean_corrected, se1_eur_mwh, lead_h, self._se1["gate"])
            fi_se1 = _pf.apply_floor(fi_se1, floor=floor)
            out["se1_eur_mwh"] = np.asarray(se1_eur_mwh, dtype=float)
            out["se1_weight"] = g
            out["fi_with_se1_eur_mwh"] = fi_se1
            out["fi_without_se1_eur_mwh"] = mean_corrected
            out["se1_mode"] = self._se1_mode
            if self._se1_mode == "on":
                mean_corrected = fi_se1
                out["mean_eur_mwh"] = mean_corrected

        if enable_fan_chart:
            fan = self._sample_fan_chart(mean_corrected)
            for k, v in fan.items():
                out[f"{k}_eur_mwh"] = v

        return out

    def _nuclear_term(self, base: np.ndarray, deficit, n: int) -> np.ndarray:
        nb = self._nuclear
        d = np.broadcast_to(np.asarray(deficit, dtype=float), (n,))
        d = np.where(np.isfinite(d), np.maximum(d, 0.0), 0.0)
        p = _pf.apply_floor(base, floor=_pf.DEFAULT_FLOOR_EUR_MWH)
        g = 1.0 / (1.0 + np.exp(-(p - float(nb["gate_mid"])) / float(nb["gate_width"])))
        coef = nb.get("coef") or {}
        return d * (float(coef.get("one", 0.0)) + float(coef.get("gate", 0.0)) * g)

    def _blend_adjustment(self, mean: np.ndarray, timestamps: np.ndarray,
                          is_holiday) -> np.ndarray:
        """Swap the L1 day-type shape for the level-blended one.

        The day's level is the mean of (forecast - L1 shape) over the
        forecast hours of that local day, so partial days at the edges of
        the horizon are handled."""
        comp = (self._seasonal_artifact.get("components") or {}).get("fi") or {}
        if "P_hour_dt" not in comp:
            return np.zeros(len(mean))
        wd, hour, day = self._local_calendar(timestamps)
        dt = _sd.day_type_index(wd, self._holiday_array(is_holiday, len(mean)))
        l1 = np.asarray(comp["P_hour_dt"], dtype=float)
        l1 = l1 - l1.mean(axis=1, keepdims=True)
        s = l1[dt, hour]
        _, codes = np.unique(day, return_inverse=True)
        lvl = (np.bincount(codes, weights=mean - s) / np.bincount(codes))[codes]
        a = np.asarray(self._blend["anchors"], dtype=float)
        prof = np.asarray(self._blend["profiles"], dtype=float)     # K x 3 x 24
        x = np.clip(lvl, a[0], a[-1])
        j = np.clip(np.searchsorted(a, x, side="right") - 1, 0, len(a) - 2)
        t = (x - a[j]) / (a[j + 1] - a[j])
        shape = (1 - t) * prof[j, dt, hour] + t * prof[j + 1, dt, hour]
        return shape - s

    def compute_duration_curves(
        self, hourly_prediction: np.ndarray, timestamps: np.ndarray,
    ) -> list[dict[str, Any]]:
        """Aggregate hourly forecast into per-day D(k) for k=1..24.

        Returns:
            list of dicts (one per day) with keys:
                date: ISO date string
                dk_cheap_eur_mwh: list[24] mean of i+1 cheapest hours
                dk_peak_eur_mwh:  list[24] mean of i+1 priciest hours
                hours_in_day:    int (24 for full days, less for edges)
        """
        # numpy only: pandas is not a declared requirement, and a Home
        # Assistant install without it would lose the whole forecast.
        pred = np.asarray(hourly_prediction, dtype=float)
        days = np.asarray(timestamps, dtype="datetime64[s]").astype("datetime64[D]")
        out = []
        for date in np.unique(days):
            vals = np.sort(pred[days == date])
            if len(vals) < 1:
                continue
            n = len(vals)
            counts = np.arange(1, n + 1, dtype=float)
            cum_low  = np.cumsum(vals) / counts
            cum_high = np.cumsum(vals[::-1]) / counts
            # Pad to 24 if a partial day
            cheap = list(cum_low)  + [float("nan")] * (24 - n)
            peak  = list(cum_high) + [float("nan")] * (24 - n)
            out.append({
                "date": str(date),
                "hours_in_day": n,
                "dk_cheap_eur_mwh": cheap[:24],
                "dk_peak_eur_mwh":  peak[:24],
            })
        return out

    def update_with_actuals(
        self, predicted: np.ndarray, actual: np.ndarray,
        timestamps: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Feed the calibrators (bias + fan-chart) with realised (pred,
        actual) pairs. Update last_eta for next AR forecast. Returns a
        diagnostics dict including the refit_recommended flag.

        `predicted` should be the PRE-correction pipeline mean
        (``mean_uncorrected_eur_mwh``) so the bias EMAs learn the raw
        model error rather than chasing their own corrections.
        `timestamps` (datetime64, UTC) route each pair to its
        hour-of-day bias bin; when omitted, the bias corrector is
        skipped (the fan-chart calibrator still updates).
        """
        predicted = np.asarray(predicted, dtype=float)
        actual    = np.asarray(actual,    dtype=float)
        n = min(len(predicted), len(actual))
        hours = None
        if timestamps is not None:
            ts = np.asarray(timestamps)
            if ts.shape[0] >= n:
                hours = (ts.astype("datetime64[s]").astype("int64")
                         // 3600) % 24
        # Drift is watched on the MEASURED coverage of the 0.9 band, one
        # observation per reconciled hour (v2.22.4). Before, the monitor
        # saw the adaptive level 1 - effective_alpha once per batch, and
        # a batch is a whole day-ahead day, so its "336 hours" were days.
        drift_tc = next((tc for tc in self._fan.instances
                         if abs(tc - 0.9) < 1e-9), None)
        now_iso = datetime.now(timezone.utc).isoformat()
        for i in range(n):
            if hours is not None:
                self._bias.update(float(predicted[i]), float(actual[i]),
                                  int(hours[i]))
            self._fan.update(float(predicted[i]),  float(actual[i]))
            if drift_tc is not None:
                self._refit.observe(
                    realised_coverage=self._fan.realised_coverage(drift_tc),
                    timestamp_iso=(str(np.asarray(timestamps)[i]
                                       .astype("datetime64[s]")) + "Z"
                                   if hours is not None else now_iso),
                )
        # The AR anchor: the error at the LATEST hour of the batch, after
        # the per-hour bias correction, so AR carries only the transient
        # part. With timestamps, the anchor also records its hour, and the
        # AR decay is counted from it (see _ar_contribution). `predicted`
        # should be the model-only forecast (`mean_model_eur_mwh`).
        if n > 0:
            if hours is not None:
                tsec = np.asarray(timestamps)[:n].astype("datetime64[s]")
                j = int(np.argmax(tsec))
                corrected = self._bias.correct(float(predicted[j]), int(hours[j]))
                self._last_eta = float(actual[j] - corrected)
                self._last_eta_ts = tsec[j]
            else:
                self._last_eta = float(actual[n - 1] - predicted[n - 1])

        diag = self._fan.diagnostics()
        return {
            "bias_warm":            self._bias.warm,
            "bias_estimate":        self._bias.bias_estimate,
            "refit_recommended":    self._refit.refit_recommended,
            "consecutive_drift_hours": self._refit.consecutive_drift_hours,
            "fan_diagnostics":      diag,
        }
