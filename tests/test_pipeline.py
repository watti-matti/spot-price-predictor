"""Tests for custom_components/spot_price_predictor/pipeline.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent

# Bypass package __init__ (which imports homeassistant) by injecting
# a fake parent package + loading dependencies manually, matching the
# pattern used by test_hourly_calibration.py.
sys.path.insert(0, str(REPO / "custom_components" / "spot_price_predictor"))
import dtaci as _dtaci_mod              # noqa: F401, E402
import bias_corrector as _bias_mod      # noqa: F401, E402
import seasonal_decomposition as _sd    # noqa: F401, E402
import solar_clear_sky as _scs          # noqa: F401, E402
import price_floor as _pf               # noqa: F401, E402

pkg = types.ModuleType("spot_price_predictor")
pkg.__path__ = [str(REPO / "custom_components" / "spot_price_predictor")]
sys.modules["spot_price_predictor"] = pkg
for mod_name, mod in [
    ("dtaci", _dtaci_mod),
    ("bias_corrector", _bias_mod),
    ("seasonal_decomposition", _sd),
    ("solar_clear_sky", _scs),
    ("price_floor", _pf),
]:
    sys.modules[f"spot_price_predictor.{mod_name}"] = mod

# Load hourly_calibration
_hc_spec = importlib.util.spec_from_file_location(
    "spot_price_predictor.hourly_calibration",
    REPO / "custom_components" / "spot_price_predictor" / "hourly_calibration.py",
)
_hc_mod = importlib.util.module_from_spec(_hc_spec)
sys.modules["spot_price_predictor.hourly_calibration"] = _hc_mod
_hc_spec.loader.exec_module(_hc_mod)

# Load pipeline
_pipeline_spec = importlib.util.spec_from_file_location(
    "spot_price_predictor.pipeline",
    REPO / "custom_components" / "spot_price_predictor" / "pipeline.py",
)
pipeline_mod = importlib.util.module_from_spec(_pipeline_spec)
sys.modules["spot_price_predictor.pipeline"] = pipeline_mod
_pipeline_spec.loader.exec_module(pipeline_mod)


# ── Fixtures ───────────────────────────────────────────────────────


def _make_pipeline(tmp_path: Path) -> "pipeline_mod.Pipeline":
    """Construct a Pipeline using the SHIPPED production artifacts plus
    a temp directory for calibrator state."""
    data_dir = (REPO / "custom_components" / "spot_price_predictor"
                / "data")
    storage = tmp_path / "pipeline_state"
    return pipeline_mod.Pipeline(data_dir=data_dir, storage_dir=storage)


def _hourly_timestamps(n: int = 48) -> np.ndarray:
    start = datetime(2026, 5, 1, tzinfo=timezone.utc)
    return np.array(
        [(start + timedelta(hours=h)).replace(tzinfo=None)
         for h in range(n)],
        dtype="datetime64[ns]",
    )


# ── Construction ───────────────────────────────────────────────────


def test_pipeline_loads_shipped_artifacts(tmp_path: Path) -> None:
    """Construction must succeed against the production artifacts and
    populate Ridge coef / AR(1) phi / L4 GPD params."""
    p = _make_pipeline(tmp_path)
    # v2.20.0: intercept + 8 features. Capacity-aware wind/solar (GW),
    # the 3 LAGGED neighbour zones, and the demand flags. Y_fi_lag168 is
    # gone: the coordinator never supplies it. v2.21.0 adds neighbour
    # wind per area, alone and x FI calm.
    assert p._ridge_coef.shape == (len(p._features),)
    assert tuple(p._features) == (
        "intercept", "is_workday", "Y_wind_gw", "Y_solar_gw", "Y_temp",
        "Y_se1_lag168", "Y_se3_lag168", "Y_ee_lag168", "is_holiday",
        "Y_nw_se_north", "Y_nw_se_south", "Y_nw_ee",
        "Y_nw_se_north_calm", "Y_nw_se_south_calm", "Y_nw_ee_calm",
    )
    assert p._nuclear is not None and p._blend is not None
    assert p.neighbour_wind_areas is not None
    assert -1.0 < p._ar1_phi < 1.0
    assert isinstance(p._gpd_right, dict)
    assert p._eta_sigma > 0


def test_pipeline_initialises_calibrators_cold(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    # No state files present → calibrators are cold
    assert not p._bias.warm
    assert p._fan.target_coverages == (0.5, 0.9)
    assert not p._refit.refit_recommended


# ── compute_forecast ──────────────────────────────────────────────


def test_compute_forecast_returns_expected_shape(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(48)
    n = len(ts)
    wind  = np.full(n, 6.0)
    solar = np.zeros(n)
    temp  = np.full(n, 5.0)
    out = p.compute_forecast(ts, wind, solar, temp,
                              enable_fan_chart=True)
    assert out["mean_eur_mwh"].shape == (n,)
    for k in ("P5", "P25", "P50", "P75", "P95"):
        assert out[f"{k}_eur_mwh"].shape == (n,)


def test_compute_forecast_accepts_neighbour_prices(tmp_path: Path) -> None:
    """v2.10.0 — supplying SE1/SE3/EE neighbour prices shifts the mean
    relative to the no-neighbour fallback, in line with the V_xb
    cross-border coefficients (which are positive)."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(48)
    n = len(ts)
    wind  = np.full(n, 6.0)
    solar = np.zeros(n)
    temp  = np.full(n, 5.0)
    out_no = p.compute_forecast(ts, wind, solar, temp,
                                 enable_fan_chart=False)
    # Synthetic neighbour prices: high relative to the shipped seasonal
    # climatology → positive Y_se deviations → predicted FI mean shifts
    # upward.
    neigh = {
        "se1": np.full(n, 120.0),
        "se3": np.full(n, 120.0),
        "ee":  np.full(n, 120.0),
    }
    out_high = p.compute_forecast(
        ts, wind, solar, temp,
        neighbour_prices_lag168=neigh,
        enable_fan_chart=False,
    )
    # The mean response should change. Check at least one hour moves
    # meaningfully (≥ 2 EUR/MWh) so a future regression that breaks the
    # neighbour-price plumbing is caught.
    diff = out_high["mean_eur_mwh"] - out_no["mean_eur_mwh"]
    assert float(np.max(np.abs(diff))) >= 2.0


def test_compute_forecast_handles_partial_neighbour_data(tmp_path: Path) -> None:
    """Missing zones / NaN entries must not propagate NaN to the mean."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(24)
    n = len(ts)
    wind  = np.full(n, 6.0)
    solar = np.zeros(n)
    temp  = np.full(n, 5.0)
    partial = {
        "se3": np.array([50.0] * 12 + [np.nan] * 12),   # 12-hour gap
        # se1 and ee deliberately missing
    }
    out = p.compute_forecast(
        ts, wind, solar, temp,
        neighbour_prices_lag168=partial,
        enable_fan_chart=False,
    )
    assert np.isfinite(out["mean_eur_mwh"]).all()


def test_compute_forecast_respects_floor(tmp_path: Path) -> None:
    """All mean predictions must be >= softplus(0) = log(2) above the
    floor (i.e. > floor - epsilon)."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(24)
    n = len(ts)
    wind = np.full(n, 20.0)        # very high wind → strongly negative residual
    solar = np.zeros(n)
    temp = np.full(n, 5.0)
    out = p.compute_forecast(ts, wind, solar, temp,
                              enable_fan_chart=False)
    assert (out["mean_eur_mwh"] >= _pf.DEFAULT_FLOOR_EUR_MWH - 1e-3).all()


def test_compute_forecast_fan_bands_are_ordered(tmp_path: Path) -> None:
    """P5 ≤ P25 ≤ P50 ≤ P75 ≤ P95 for every forecast hour."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(24)
    n = len(ts)
    wind  = np.full(n, 6.0)
    solar = np.zeros(n)
    temp  = np.full(n, 5.0)
    out = p.compute_forecast(ts, wind, solar, temp,
                              enable_fan_chart=True)
    assert (out["P5_eur_mwh"]  <= out["P25_eur_mwh"]).all()
    assert (out["P25_eur_mwh"] <= out["P50_eur_mwh"]).all()
    assert (out["P50_eur_mwh"] <= out["P75_eur_mwh"]).all()
    assert (out["P75_eur_mwh"] <= out["P95_eur_mwh"]).all()


def test_compute_forecast_disable_fan_chart_omits_bands(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(24)
    n = len(ts)
    out = p.compute_forecast(ts, np.full(n, 6.0), np.zeros(n),
                              np.full(n, 5.0), enable_fan_chart=False)
    assert "mean_eur_mwh" in out
    for k in ("P5", "P25", "P50", "P75", "P95"):
        assert f"{k}_eur_mwh" not in out


# ── D(k) duration curves ──────────────────────────────────────────


def test_duration_curves_24_entries_per_direction(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(72)        # 3 full days
    # Synthetic hourly prediction: a clear diurnal cycle
    h = np.arange(len(ts)) % 24
    pred = 50.0 + 30.0 * np.cos(2 * np.pi * (h - 5) / 24)
    dk = p.compute_duration_curves(pred, ts)
    assert len(dk) == 3
    for day in dk:
        assert len(day["dk_cheap_eur_mwh"]) == 24
        assert len(day["dk_peak_eur_mwh"]) == 24


def test_duration_curves_monotone_per_direction(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(24)
    pred = np.random.RandomState(0).normal(50, 20, size=24)
    dk = p.compute_duration_curves(pred, ts)
    day = dk[0]
    cheap = np.array(day["dk_cheap_eur_mwh"])
    peak  = np.array(day["dk_peak_eur_mwh"])
    assert (np.diff(cheap) >= -1e-9).all()      # non-decreasing
    assert (np.diff(peak)  <= +1e-9).all()      # non-increasing
    assert cheap[-1] == pytest.approx(peak[-1], abs=1e-9)  # daily mean


# ── update_with_actuals + state persistence ───────────────────────


def test_update_with_actuals_warms_calibrators(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    rng = np.random.RandomState(0)
    # 480 hourly updates = 20 daily observations per hour-of-day bin,
    # above the per-bin warmup (14 daily observations).
    ts = _hourly_timestamps(480)
    for i in range(480):
        pred = 50.0
        actual = 51.0 + rng.normal(0, 5)
        p.update_with_actuals(np.array([pred]), np.array([actual]),
                              timestamps=ts[i:i + 1])
    assert p._bias.warm
    # Bias should be ≈ +1 (we systematically forecast 1 too low)
    assert p._bias.bias_estimate == pytest.approx(1.0, abs=1.5)


def test_update_with_actuals_without_timestamps_skips_bias(
        tmp_path: Path) -> None:
    """No timestamps -> hour bins unknown -> the bias corrector must not
    update (the fan-chart calibrator still does)."""
    p = _make_pipeline(tmp_path)
    for _ in range(480):
        p.update_with_actuals(np.array([50.0]), np.array([55.0]))
    assert not p._bias.warm
    assert p._bias.bias_estimate == 0.0


def test_per_hour_bias_specialises_by_hour(tmp_path: Path) -> None:
    """Opposite systematic errors at different hours must produce
    opposite per-hour corrections — the property a global EMA lacks
    (see studies/results/phase2_bias_decomposition.md)."""
    p = _make_pipeline(tmp_path)
    # 60 days: the 14-day-halflife EMA converges to ~95 % of the true
    # per-hour offset (1 - 0.5^(60/14)).
    ts = _hourly_timestamps(24 * 60)
    hours = (ts.astype("datetime64[s]").astype("int64") // 3600) % 24
    pred = np.full(len(ts), 50.0)
    actual = np.where(hours == 8, 60.0,
                      np.where(hours == 3, 40.0, 50.0)).astype(float)
    for i in range(len(ts)):
        p.update_with_actuals(pred[i:i + 1], actual[i:i + 1],
                              timestamps=ts[i:i + 1])
    by_hour = p._bias.bias_by_hour
    assert by_hour[8] == pytest.approx(+10.0, abs=2.0)
    assert by_hour[3] == pytest.approx(-10.0, abs=2.0)
    assert by_hour[12] == pytest.approx(0.0, abs=1.0)


def test_per_hour_bias_migrates_legacy_state() -> None:
    """`PerHourBiasCorrector.from_dict` must accept a legacy single-EMA
    `HourlyBiasCorrector` state and seed all 24 bins from it.

    Tested at the class level: the Pipeline no longer routes legacy state
    through this path, because state carrying no model fingerprint was
    learned by an unknown (older) model and is discarded instead — see
    test_pre_existing_state_without_fingerprint_is_discarded. The
    migration is kept for callers that know the model is unchanged.
    """
    legacy = _hc_mod.HourlyBiasCorrector()
    for _ in range(200):    # warm the legacy corrector at +2 bias
        legacy.update(50.0, 52.0)
    migrated = _hc_mod.PerHourBiasCorrector.from_dict(legacy.to_dict())
    assert migrated.warm
    assert migrated.bias_estimate == pytest.approx(legacy.bias_estimate,
                                                    abs=1e-9)
    for h in (0, 8, 23):
        assert migrated.bias_by_hour[h] == pytest.approx(
            legacy.bias_estimate, abs=1e-9)


def test_state_roundtrips_through_storage_dir(tmp_path: Path) -> None:
    """Save state, instantiate a fresh pipeline pointing at the same
    storage dir, and verify it restores the calibrator state."""
    p1 = _make_pipeline(tmp_path)
    rng = np.random.RandomState(0)
    ts = _hourly_timestamps(480)
    for i in range(480):
        p1.update_with_actuals(np.array([50.0]),
                                np.array([52.0 + rng.normal(0, 3)]),
                                timestamps=ts[i:i + 1])
    p1.save_state()
    # New instance — should restore from the persisted JSON files
    p2 = _make_pipeline(tmp_path)
    assert p2._bias.warm
    assert p2._bias.bias_estimate == pytest.approx(
        p1._bias.bias_estimate, abs=1e-9)


def test_update_with_actuals_returns_refit_flag(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    out = p.update_with_actuals(np.array([50.0]), np.array([55.0]))
    assert "refit_recommended" in out
    assert out["refit_recommended"] is False
    assert "bias_warm" in out
    assert "bias_estimate" in out
    assert "fan_diagnostics" in out


# ── End-to-end smoke test ─────────────────────────────────────────


def test_pipeline_end_to_end_smoke(tmp_path: Path) -> None:
    """Run compute_forecast → compute_duration_curves → update_with_actuals
    in the order the coordinator would, with realistic-shape inputs."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(168)        # 7-day forecast horizon
    n = len(ts)
    rng = np.random.RandomState(0)
    wind  = 6.0 + rng.normal(0, 1.5, size=n).clip(0, None)
    solar = np.maximum(0, 200.0 * np.sin(np.pi * (np.arange(n) % 24) / 24)
                       + rng.normal(0, 30, size=n))
    temp  = 5.0 + 5.0 * np.cos(2 * np.pi * np.arange(n) / (24 * 30)) \
            + rng.normal(0, 2, size=n)

    out = p.compute_forecast(ts, wind, solar, temp,
                              enable_fan_chart=True)
    pred = out["mean_eur_mwh"]
    assert pred.shape == (n,)
    assert np.isfinite(pred).all()

    dk = p.compute_duration_curves(pred, ts)
    assert len(dk) == 7  # 7 days
    for day in dk:
        assert len(day["dk_cheap_eur_mwh"]) == 24

    # Pretend the first 24 hours' actuals came in
    actuals = pred[:24] + rng.normal(0, 5, size=24)
    diag = p.update_with_actuals(pred[:24], actuals)
    assert "refit_recommended" in diag


# ── Economic sign invariant: zero-marginal-cost generation ────────
#
# Wind and PV have ~zero marginal cost, so more of either can only push
# the price down or leave it unchanged — never up. These tests are a
# permanent guard: they must fail if a retrain, refactor, or hand-edited
# artifact ever reintroduces the inversion that shipped through v2.15.0
# (Y_solar_effective had a POSITIVE coefficient, so a sunnier forecast
# raised the predicted price).


def test_shipped_artifact_obeys_zero_marginal_cost_signs() -> None:
    """The SHIPPED artifact must not price wind/PV with a positive sign."""
    art = json.loads(
        (REPO / "custom_components" / "spot_price_predictor" / "data"
         / "spike_model_default.json").read_text()
    )
    feats = ["intercept"] + list(art["ridge_features"])
    # one wind and one solar form must be present (capacity-blind or GW)
    assert {"Y_sigmoid_wind_rho", "Y_wind_gw"} & set(feats), "no wind feature"
    assert {"Y_solar_effective", "Y_solar_gw"} & set(feats), "no solar feature"
    for name in pipeline_mod.NON_POSITIVE_FEATURES:
        if name not in feats:
            continue
        c = float(art["ridge_coef"][feats.index(name)])
        assert c <= 0.0, (
            f"{name} coefficient {c:+.6f} > 0 — the shipped model would raise "
            f"its price forecast when zero-marginal-cost generation rises. "
            f"Refit with the sign constraint in "
            f"studies/build_fresh_spike_model.py."
        )


def test_runtime_clamps_a_positive_physics_coefficient(tmp_path: Path) -> None:
    """Even a violating artifact must be neutralised at load time."""
    data_dir = REPO / "custom_components" / "spot_price_predictor" / "data"
    art = json.loads((data_dir / "spike_model_default.json").read_text())
    feats = ["intercept"] + list(art["ridge_features"])
    solar = "Y_solar_gw" if "Y_solar_gw" in feats else "Y_solar_effective"
    art["ridge_coef"][feats.index(solar)] = +0.5   # inverted
    bad = tmp_path / "data"
    bad.mkdir()
    for f in data_dir.glob("*.json"):
        (bad / f.name).write_text(f.read_text(), encoding="utf-8")
    (bad / "spike_model_default.json").write_text(json.dumps(art),
                                                  encoding="utf-8")
    p = pipeline_mod.Pipeline(data_dir=bad, storage_dir=tmp_path / "state")
    assert p._ridge_coef[p._features.index(solar)] == 0.0


def test_forecast_never_rises_with_more_irradiance(tmp_path: Path) -> None:
    """Behavioural invariant: raising irradiance must never raise the
    forecast at any hour. This is the guard that survives refactors —
    it constrains the model's response, not just a stored number."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(48)
    n = len(ts)
    wind = np.full(n, 6.0)
    temp = np.full(n, 18.0)
    base = p.compute_forecast(ts, wind, np.full(n, 100.0), temp,
                              enable_fan_chart=False)["mean_eur_mwh"]
    for extra in (50.0, 200.0, 500.0):
        sunnier = p.compute_forecast(ts, wind, np.full(n, 100.0 + extra), temp,
                                     enable_fan_chart=False)["mean_eur_mwh"]
        assert np.all(sunnier <= base + 1e-9), (
            f"+{extra:.0f} W/m2 irradiance RAISED the forecast at "
            f"{int(np.sum(sunnier > base + 1e-9))} hour(s); PV is "
            f"zero-marginal-cost and can never increase price."
        )


def test_forecast_never_rises_with_more_wind(tmp_path: Path) -> None:
    """Same invariant for wind (also zero marginal cost)."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(48)
    n = len(ts)
    solar = np.zeros(n)
    temp = np.full(n, 5.0)
    base = p.compute_forecast(ts, np.full(n, 5.0), solar, temp,
                              enable_fan_chart=False)["mean_eur_mwh"]
    for w in (7.0, 10.0, 15.0):
        windier = p.compute_forecast(ts, np.full(n, w), solar, temp,
                                     enable_fan_chart=False)["mean_eur_mwh"]
        assert np.all(windier <= base + 1e-9), (
            f"wind {w:.0f} m/s RAISED the forecast vs 5 m/s; wind is "
            f"zero-marginal-cost and can never increase price."
        )


# ── Leak invariant: no same-hour market data (v2.17.0) ────────────
#
# FI, SE1, SE3 and EE clear in the SAME day-ahead auction, so a same-hour
# neighbour price is never observable before the FI price it is meant to
# predict. Through v2.16 the pipeline consumed same-hour prices, which
# suppressed the physical wind coefficient (-44.6 vs -93.0), inverted the
# solar sign, and left the model mis-specified for every hour production
# must actually forecast. These tests are a permanent guard.


def test_artifact_declares_no_same_hour_neighbour_features() -> None:
    """The shipped artifact must not name an un-lagged neighbour zone."""
    art = json.loads(
        (REPO / "custom_components" / "spot_price_predictor" / "data"
         / "spike_model_default.json").read_text()
    )
    for f in art["ridge_features"]:
        for zone in ("se1", "se3", "ee"):
            if f in (f"Y_{zone}", zone):
                raise AssertionError(
                    f"shipped artifact uses same-hour neighbour feature {f!r}; "
                    f"SE/EE clear in the same auction as FI, so this value is "
                    f"unknowable at forecast time. Use Y_{zone}_lag168."
                )


def test_neighbour_features_read_the_lagged_hour(tmp_path: Path) -> None:
    """A neighbour price supplied for the forecast hours must influence
    the forecast via the LAGGED slot, not the same-hour slot.

    Feeding a spike whose position corresponds to t-168h must move the
    forecast at t; the same spike aligned to t must not.

    Checked on the v2.17.1 artifacts: from v2.20.0 the day's forecast
    level sets the blended intraday shape, so one input legitimately moves
    the other hours of its day a little (checked separately below).
    """
    p = pipeline_mod.Pipeline(REPO / "tests" / "fixtures" / "v2_17_1",
                              tmp_path / "state")
    n = 24 + pipeline_mod.NEIGHBOUR_LAG_HOURS
    ts = _hourly_timestamps(n)
    wind = np.full(n, 6.0); solar = np.zeros(n); temp = np.full(n, 5.0)
    base_kw = dict(wind=wind, solar=solar, temp=temp, enable_fan_chart=False)
    flat = {z: np.full(n, 40.0) for z in ("se1", "se3", "ee")}
    base = p.compute_forecast(ts, neighbour_prices_lag168=flat, **base_kw)
    # Caller contract: element i holds the price at ts[i] - 168 h. So to
    # perturb the value the model reads for forecast hour i, perturb i.
    bumped = {z: v.copy() for z, v in flat.items()}
    for z in bumped:
        bumped[z][5] = 400.0
    out = p.compute_forecast(ts, neighbour_prices_lag168=bumped, **base_kw)
    d = out["mean_eur_mwh"] - base["mean_eur_mwh"]
    assert abs(d[5]) > 1e-6, "lagged neighbour input had no effect on its hour"
    others = np.delete(np.abs(d), 5)
    assert others.max() < 1e-6, "a single lagged input leaked into other hours"


def test_holiday_flag_suppresses_workday_and_moves_forecast(tmp_path: Path) -> None:
    """A weekday marked as a public holiday must not be priced as a
    normal working day (weekday holidays have weekend-like demand)."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(48)
    n = len(ts)
    kw = dict(wind=np.full(n, 6.0), solar=np.zeros(n), temp=np.full(n, 5.0),
              enable_fan_chart=False)
    normal = p.compute_forecast(ts, is_holiday=np.zeros(n), **kw)["mean_eur_mwh"]
    holiday = p.compute_forecast(ts, is_holiday=np.ones(n), **kw)["mean_eur_mwh"]
    assert not np.allclose(normal, holiday), (
        "is_holiday had no effect — weekday holidays would be priced as "
        "ordinary working days"
    )


def test_shipped_model_does_not_use_lagged_netload() -> None:
    """`Y_netload_lag168` was shipped in v2.17.0 and removed in v2.17.1.

    On the correct (2023-) training window it was worth -0.04 % MAE and
    its fitted coefficient was negative (-1.25) — a collinearity artifact
    against the lagged price (corr +0.587), not a demand relationship.
    Demand enters via the holiday features instead. Re-adding it needs
    fresh evidence, not a silent retrain.
    """
    art = json.loads(
        (REPO / "custom_components" / "spot_price_predictor" / "data"
         / "spike_model_default.json").read_text()
    )
    assert "Y_netload_lag168" not in art["ridge_features"], (
        "shipped model re-introduced Y_netload_lag168; it measured as "
        "noise with an uninterpretable sign. See docs/BACKLOG.md."
    )


def test_netload_plumbing_still_accepted(tmp_path: Path) -> None:
    """The pipeline must keep accepting `netload_lag168` without error so
    a future artifact (e.g. the day-ahead hybrid) can use it, even though
    no shipped model declares it today."""
    p = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(24)
    n = len(ts)
    out = p.compute_forecast(
        ts, wind=np.full(n, 6.0), solar=np.zeros(n), temp=np.full(n, 5.0),
        netload_lag168=np.full(n, 9000.0), enable_fan_chart=False)
    assert np.isfinite(out["mean_eur_mwh"]).all()


# ── Calibrator state must not outlive the model that taught it ────
#
# The bias corrector and DtACI fan chart learn THIS model's error. After a
# retrain those corrections describe a model that no longer exists.
# Measured across the v2.16 -> v2.17.1 change, carrying the old state over
# cost ~0.45 % MAE and about +1.5 EUR/MWh of excess bias until the 14-day
# EMA washed it out.


def _warm_bias_state(tmp_path: Path, offset: float = 9.0) -> Path:
    """Create a storage dir holding a warmed corrector + a fingerprint
    claiming it belongs to a different model."""
    storage = tmp_path / "pipeline_state"
    storage.mkdir(parents=True, exist_ok=True)
    bc = _hc_mod.PerHourBiasCorrector()
    for _ in range(60):
        for h in range(24):
            bc.update(50.0, 50.0 + offset, h)
    (storage / "hourly_bias.json").write_text(json.dumps(bc.to_dict()),
                                              encoding="utf-8")
    return storage


def test_calibrator_state_is_discarded_when_the_model_changes(
        tmp_path: Path) -> None:
    storage = _warm_bias_state(tmp_path)
    (storage / pipeline_mod.FINGERPRINT_FILE).write_text(
        json.dumps({"model_fingerprint": "a-different-model"}),
        encoding="utf-8")
    p = _make_pipeline(tmp_path)
    assert p.calibrators_cold_started is True
    assert not p._bias.warm, "stale corrections survived a model change"
    assert p._bias.bias_estimate == 0.0
    assert not (storage / "hourly_bias.json").exists()


def test_calibrator_state_survives_when_the_model_is_unchanged(
        tmp_path: Path) -> None:
    """A restart must NOT throw away hard-won calibration."""
    p1 = _make_pipeline(tmp_path)
    ts = _hourly_timestamps(24 * 30)
    for i in range(len(ts)):
        p1.update_with_actuals(np.array([50.0]), np.array([57.0]),
                               timestamps=ts[i:i + 1])
    p1.save_state()
    assert p1._bias.warm
    p2 = _make_pipeline(tmp_path)
    assert p2.calibrators_cold_started is False
    assert p2._bias.warm, "restart discarded state despite an unchanged model"
    assert p2._bias.bias_estimate == pytest.approx(p1._bias.bias_estimate,
                                                   abs=1e-9)


def test_pre_existing_state_without_fingerprint_is_discarded(
        tmp_path: Path) -> None:
    """Upgrading from a build that never wrote a fingerprint: the state
    was learned by an older model, so it must not be trusted."""
    storage = _warm_bias_state(tmp_path)
    assert not (storage / pipeline_mod.FINGERPRINT_FILE).exists()
    p = _make_pipeline(tmp_path)
    assert p.calibrators_cold_started is True
    assert not p._bias.warm


def test_fresh_install_is_not_reported_as_a_cold_start(tmp_path: Path) -> None:
    """No prior state at all is a normal first run, not an invalidation."""
    p = _make_pipeline(tmp_path)
    assert p.calibrators_cold_started is False


def test_model_fingerprint_is_exposed_and_tracks_the_coefficients(
        tmp_path: Path) -> None:
    """The DtACI D(k) bundles key their own state on this value, so it has
    to be public and it has to move when the model does."""
    p = _make_pipeline(tmp_path)
    assert p.model_fingerprint == p._model_fingerprint
    assert p.model_fingerprint

    before = p.model_fingerprint
    p._ridge_coef[1] += 0.5
    assert p._compute_model_fingerprint() != before


def test_fingerprint_is_recorded_at_init_not_only_at_save(
        tmp_path: Path) -> None:
    """v2.17.2 wrote the fingerprint last of four files in `save_state`.
    A cycle that failed — or never reached — the save left state with no
    fingerprint beside it, so the NEXT start wiped it again, and every
    start after that. The calibrators never got to warm up at all."""
    p = _make_pipeline(tmp_path)          # fresh install, no save_state call
    assert (p._storage_dir / pipeline_mod.FINGERPRINT_FILE).exists()


def test_a_cold_start_is_not_repeated_on_every_restart(
        tmp_path: Path) -> None:
    """The reset must happen once per model change, not once per restart."""
    storage = _warm_bias_state(tmp_path)
    (storage / pipeline_mod.FINGERPRINT_FILE).write_text(
        json.dumps({"model_fingerprint": "a-different-model"}),
        encoding="utf-8")

    p1 = _make_pipeline(tmp_path)
    assert p1.calibrators_cold_started is True

    # Deliberately never call save_state — this is the cycle that failed,
    # or was cut short by a restart, before reaching the persist step.
    p2 = _make_pipeline(tmp_path)

    assert p2.calibrators_cold_started is False, (
        "the model has not changed again; a second wipe on the next start "
        "holds the calibrators permanently cold"
    )


# ── Local-calendar workday flag (v2.18.0) ─────────────────────────


def test_is_workday_uses_the_local_calendar() -> None:
    """The trainer builds `is_workday` from Europe/Helsinki
    (build_fresh_spike_model.py) and the coordinator builds `is_holiday`
    from the local date, so the runtime must agree. Through v2.17.3 this
    was a UTC weekday, which disagreed on 2.93 % of hours — 21:00–23:00
    UTC — at exactly the Fri/Sat and Sun/Mon boundaries.
    """
    ts = np.array([
        "2026-06-07T21:00",   # Sunday 21:00 UTC  = Monday 00:00 EEST
        "2026-06-05T21:00",   # Friday 21:00 UTC  = Saturday 00:00 EEST
        "2026-06-08T09:00",   # Monday, unambiguous
        "2026-06-06T09:00",   # Saturday, unambiguous
    ], dtype="datetime64[ns]")
    got = pipeline_mod.Pipeline._is_workday(ts)
    assert list(got) == [True, False, True, False], (
        "Sunday 21:00 UTC is Monday locally (workday) and Friday 21:00 UTC "
        "is Saturday locally (not) — a UTC weekday gets both backwards"
    )


def test_workday_flag_moves_the_forecast_at_the_local_boundary(
    tmp_path: Path,
) -> None:
    """Behavioural guard: the hour that flips must actually change the
    forecast, by roughly the is_workday coefficient. Checked on v2.17.1,
    where the workday level is an L2 coefficient; from v2.20.0 it lives
    in the per-day-type L1 profile (tests/test_v2_20_model.py)."""
    legacy = REPO / "tests" / "fixtures" / "v2_17_1"
    p = pipeline_mod.Pipeline(legacy, tmp_path / "state")
    art = json.loads((legacy / "spike_model_default.json").read_text())
    coef = float(art["ridge_coef"][
        (["intercept"] + list(art["ridge_features"])).index("is_workday")])
    base = dict(wind=np.full(2, 6.0), solar=np.zeros(2), temp=np.full(2, 5.0),
                enable_fan_chart=False)
    sun_local = np.array(["2026-06-07T18:00", "2026-06-07T19:00"],
                         dtype="datetime64[ns]")   # Sunday locally
    mon_local = np.array(["2026-06-07T21:00", "2026-06-07T22:00"],
                         dtype="datetime64[ns]")   # Monday locally
    a = p.compute_forecast(sun_local, **base)["mean_eur_mwh"]
    b = p.compute_forecast(mon_local, **base)["mean_eur_mwh"]
    assert not np.allclose(a, b)
    assert coef > 0.0


# ── v2.22.0 FI-SE1 term ───────────────────────────────────────────


def _se1_case(tmp_path: Path, mode: str):
    data_dir = REPO / "custom_components" / "spot_price_predictor" / "data"
    p = pipeline_mod.Pipeline(data_dir=data_dir, storage_dir=tmp_path / mode, se1_mode=mode)
    ts = _hourly_timestamps(48)
    n = len(ts)
    args = (ts, np.full(n, 6.0), np.zeros(n), np.full(n, 5.0))
    base = p.compute_forecast(*args, enable_fan_chart=False)
    s1 = base["mean_eur_mwh"] + np.linspace(-40, 40, n)        # SE1 below and above FI
    lead = np.arange(1, n + 1, dtype=float)
    out = p.compute_forecast(*args, enable_fan_chart=True, se1_eur_mwh=s1, lead_h=lead)
    return p, base, out, s1


def test_se1_shadow_leaves_the_forecast_unchanged(tmp_path: Path) -> None:
    p, base, out, s1 = _se1_case(tmp_path, "shadow")
    assert p.se1_mode == "shadow"
    assert np.allclose(out["mean_eur_mwh"], base["mean_eur_mwh"])
    assert np.allclose(out["fi_without_se1_eur_mwh"], base["mean_eur_mwh"])
    assert not np.allclose(out["fi_with_se1_eur_mwh"], base["mean_eur_mwh"])
    assert out["se1_mode"] == "shadow"


def test_se1_on_applies_the_gated_term(tmp_path: Path) -> None:
    p, base, out, s1 = _se1_case(tmp_path, "on")
    R = base["mean_eur_mwh"]
    assert np.allclose(out["mean_eur_mwh"], out["fi_with_se1_eur_mwh"])
    moved = out["mean_eur_mwh"] - R
    assert np.all(np.sign(moved[s1 > R + 1]) > 0)              # pulled up towards SE1 above
    assert np.all(out["se1_weight"] >= 0)
    far = (R - s1) > 35                                        # FI well above SE1: almost no pull
    assert np.all(np.abs(moved[far]) < 0.1 * np.abs((s1 - R)[far]))


def test_se1_off_and_missing_inputs(tmp_path: Path) -> None:
    p, base, out, s1 = _se1_case(tmp_path, "off")
    assert p.se1_mode == "off" and "se1_eur_mwh" not in out
    q = _make_pipeline(tmp_path / "x")                         # default shadow
    ts = _hourly_timestamps(24)
    o = q.compute_forecast(ts, np.full(24, 6.0), np.zeros(24), np.full(24, 5.0))
    assert "se1_eur_mwh" not in o                              # no SE1 forecast given: nothing


def test_se1_fingerprint_changes_only_when_on(tmp_path: Path) -> None:
    data_dir = REPO / "custom_components" / "spot_price_predictor" / "data"
    fp = {m: pipeline_mod.Pipeline(data_dir=data_dir, storage_dir=tmp_path / m,
                                   se1_mode=m).model_fingerprint for m in ("off", "shadow", "on")}
    assert fp["off"] == fp["shadow"] != fp["on"]


def test_se1_missing_artifact_disables_the_term(tmp_path: Path) -> None:
    import shutil
    data_dir = tmp_path / "data"
    shutil.copytree(REPO / "custom_components" / "spot_price_predictor" / "data", data_dir)
    (data_dir / "se1_model_default.json").unlink()
    p = pipeline_mod.Pipeline(data_dir=data_dir, storage_dir=tmp_path / "s", se1_mode="on")
    assert p.se1_mode == "off"


# ── v2.22.4: the fan drift monitor watches MEASURED coverage ───────
#
# Before v2.22.4 RefitMonitor received `effective_coverage`, i.e.
# 1 - effective_alpha of the 0.9 fan instance: the level the calibrator
# was aiming for, not how often the band held the price. It was also fed
# once per update_with_actuals call, and the coordinator calls that once
# per day-ahead batch, so its "336 hours" were 336 days. These tests pin
# the measured signal, the per-hour cadence and the state migration.


def _feed_days(p, days: int, scale_by_day, seed: int = 0,
               start_day: int = 0) -> None:
    """Feed `days` day-ahead batches of 24 hours, as the coordinator does.
    Errors are iid N(0, scale_by_day(day))."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1)
    for d in range(start_day, start_day + days):
        ts = np.array([np.datetime64(start + timedelta(days=d, hours=h), "s")
                       for h in range(24)])
        pred = np.full(24, 50.0)
        act = pred + rng.normal(0.0, scale_by_day(d), size=24)
        p.update_with_actuals(pred, act, timestamps=ts)


def test_fan_instances_keep_30_days_of_hourly_outcomes(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    for inst in p._fan.instances.values():
        assert inst.realised_window == 720
    assert p._fan.realised_min_n == 168


def test_drift_monitor_quiet_on_well_calibrated_stream(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    _feed_days(p, 120, lambda d: 5.0)
    assert not p._refit.refit_recommended
    assert p._refit.trigger_history == []
    cov = p._fan.realised_coverage(0.9)
    assert cov is not None and abs(cov - 0.9) < 0.05
    diag = p._fan.diagnostics()[0.9]
    assert diag["realised_coverage"] == pytest.approx(cov)
    assert diag["realised_n"] == 720


def test_drift_monitor_fires_on_miscalibrated_band(tmp_path: Path) -> None:
    """A 0.9 band that cannot adapt (step sizes 0) and whose errors then
    shrink tenfold covers ~100 % of hours. The adaptive level stays at
    exactly 0.90, so the pre-v2.22.4 monitor never fired here; the
    measured share does, after 14 days of drift counted in HOURS."""
    p = _make_pipeline(tmp_path)
    p._fan.instances[0.9] = _dtaci_mod.DtACI(
        target_coverage=0.9, gammas=(0.0,), window=720, min_warmup=24,
        realised_window=720)
    _feed_days(p, 30, lambda d: 10.0)
    assert not p._refit.refit_recommended
    _feed_days(p, 20, lambda d: 1.0, seed=1, start_day=30)
    assert p._fan.diagnostics()[0.9]["adaptive_level"] == pytest.approx(0.9)
    # the 720-hour share passes 95 % after ~15 days of narrow errors
    assert p._fan.realised_coverage(0.9) > 0.95
    # counted per HOUR: a per-batch count would be at most 5 here
    assert p._refit.consecutive_drift_hours > 24
    assert not p._refit.refit_recommended
    _feed_days(p, 15, lambda d: 1.0, seed=2, start_day=50)
    assert p._refit.refit_recommended
    hist = p._refit.trigger_history
    assert len(hist) == 1 and hist[0]["realised_coverage"] > 0.95
    assert hist[0]["timestamp"].startswith("2026-")


def test_drift_monitor_skips_unmeasured_hours() -> None:
    mon = _hc_mod.RefitMonitor(persistence_steps=5)
    for _ in range(4):
        mon.observe(0.70)
    for _ in range(100):
        mon.observe(None)          # not enough outcomes yet: no evidence
    assert mon.consecutive_drift_hours == 4
    assert not mon.refit_recommended
    mon.observe(0.70)
    assert mon.refit_recommended


def test_fan_diagnostics_name_the_adaptive_level(tmp_path: Path) -> None:
    p = _make_pipeline(tmp_path)
    out = p.update_with_actuals(np.array([50.0]), np.array([55.0]))
    d = out["fan_diagnostics"][0.9]
    assert d["realised_coverage"] is None          # nothing measured yet
    assert d["realised_n"] == 0
    # the level moves on the first update although nothing is measured:
    # exactly why it must not be read as coverage
    assert 0.0 < d["adaptive_level"] < 1.0
    assert "effective_coverage" not in d


def test_pre_v2_22_3_calibration_state_loads(tmp_path: Path) -> None:
    """State written before v2.22.4: fan instances without `hits` (or with
    the 30-outcome default), and a monitor whose streak counted the
    adaptive level. Both load; the outcome window becomes 720 with the
    recent outcomes kept; the old streak and flag restart."""
    p = _make_pipeline(tmp_path)
    _feed_days(p, 10, lambda d: 5.0)
    p.save_state()
    storage = tmp_path / "pipeline_state"
    fan = json.loads((storage / "hourly_fan_chart.json").read_text("utf-8"))
    old_hits = {}
    for k, inst in fan["instances"].items():
        old_hits[float(k)] = inst["hits"][-30:]
        if k.startswith("0.5"):          # pre-v2.22.4: no outcome fields
            del inst["hits"], inst["realised_window"]
        else:                            # v2.22.3 D(k) default of 30
            inst["hits"] = inst["hits"][-30:]
            inst["realised_window"] = 30
    for key in ("realised_window", "realised_min_n"):
        fan.pop(key)
    (storage / "hourly_fan_chart.json").write_text(json.dumps(fan), "utf-8")
    (storage / "refit_monitor.json").write_text(json.dumps({
        "kind": "RefitMonitor", "target_coverage": 0.9, "drift_pp": 0.05,
        "persistence_steps": 336, "_consecutive": 400,
        "_refit_recommended": True,
        "_trigger_history": [{"timestamp": "2026-01-01T00:00:00+00:00",
                              "realised_coverage": 0.8,
                              "deviation_pp": 0.1}],
    }), "utf-8")

    p2 = _make_pipeline(tmp_path)
    assert not p2.calibrators_cold_started
    i50, i90 = p2._fan.instances[0.5], p2._fan.instances[0.9]
    assert i50.realised_window == i90.realised_window == 720
    assert list(i50.hits) == []
    assert list(i90.hits) == old_hits[0.9]
    assert i90.n_updates == p._fan.instances[0.9].n_updates
    assert not p2._refit.refit_recommended
    assert p2._refit.consecutive_drift_hours == 0
    assert len(p2._refit.trigger_history) == 1
    # and it keeps working, recording outcomes in the larger window
    _feed_days(p2, 2, lambda d: 5.0, start_day=10)
    assert len(i90.hits) == 30 + 48
    p2.save_state()
    mon = json.loads((storage / "refit_monitor.json").read_text("utf-8"))
    assert mon["signal"] == "realised_coverage"


# ── An update must not reset what was learned ──────────────────────


def test_this_release_ships_the_model_the_calibrators_know() -> None:
    """The DtACI history resets when this key changes, and re-warming takes
    weeks. It must change only with the price model. If you ship a new
    model, update the key here and say in the release notes that the
    calibration restarts. If you did not, this change would reset every
    user's history for nothing."""
    import tempfile

    from .test_dtaci_ui_wiring import _PKG
    kp = (_PKG / "known_prices.py").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as d:
        model = _make_pipeline(Path(d)).model_fingerprint
    assert model == "e63190b5ddcfaead"          # since v2.21.0
    assert 'CALIBRATION_PROTOCOL = "issue-time-v1"' in kp    # since v2.20.2


@pytest.mark.parametrize("name", ["spike_model_default.json",
                                  "seasonal_components_default.json"])
@pytest.mark.parametrize("content", [None, "{ half a fi"])
def test_an_unreadable_model_file_resets_nothing(tmp_path: Path, name, content) -> None:
    p = _make_pipeline(tmp_path)
    for h in range(24 * 20):
        p._bias.update(50.0, 57.0, h % 24)
    p.pending_forecasts["2026-01-01T00:00"] = 50.0
    p.save_state()
    storage = tmp_path / "pipeline_state"
    before = {f.name: f.read_text(encoding="utf-8") for f in storage.iterdir()}

    broken = tmp_path / "data"
    broken.mkdir()
    for f in (REPO / "custom_components/spot_price_predictor/data").glob("*.json"):
        (broken / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    (broken / name).unlink()
    if content:
        (broken / name).write_text(content, encoding="utf-8")
    b = pipeline_mod.Pipeline(data_dir=broken, storage_dir=storage)
    assert b.model_fingerprint is None and not b.calibrators_cold_started
    b._bias.update(50.0, 500.0, 1)
    b.save_state()
    assert {f.name: f.read_text(encoding="utf-8") for f in storage.iterdir()} == before
    assert _make_pipeline(tmp_path)._bias.warm


def test_hours_waiting_for_their_price_survive_a_restart(tmp_path: Path) -> None:
    """They were only in memory: after a restart between publication and
    delivery, those hours never reached the calibrators."""
    p = _make_pipeline(tmp_path)
    p.pending_forecasts["2026-01-01T00:00"] = 51.5
    p.save_state()
    assert _make_pipeline(tmp_path).pending_forecasts == {"2026-01-01T00:00": 51.5}
    # ... but another model's forecasts do not.
    (tmp_path / "pipeline_state" / pipeline_mod.FINGERPRINT_FILE).write_text(
        json.dumps({"model_fingerprint": "a-different-model"}), encoding="utf-8")
    assert _make_pipeline(tmp_path).pending_forecasts == {}


def test_a_shutdown_during_a_save_keeps_the_old_state(tmp_path: Path, monkeypatch) -> None:
    p = _make_pipeline(tmp_path)
    p.save_state()
    path = tmp_path / "pipeline_state" / "hourly_bias.json"
    before = path.read_text(encoding="utf-8")

    def cut(self, text, **kw):
        with open(self, "w", encoding="utf-8") as f:
            f.write(text[:10])
        raise OSError("shut down")
    monkeypatch.setattr(Path, "write_text", cut)
    p.save_state()
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == before


# ── One calibration history per SE1 setting ────────────────────────

_DATA = REPO / "custom_components" / "spot_price_predictor" / "data"


def _se1(tmp_path: Path, mode: str, data: Path = _DATA):
    return pipeline_mod.Pipeline(data, tmp_path / "state", se1_mode=mode)


def _learn(p, offset: float) -> None:
    for h in range(24 * 20):
        p._bias.update(50.0, 50.0 + offset, h % 24)
    p.pending_forecasts["2026-01-01T00:00"] = offset
    p.save_state()


def test_switching_the_se1_term_back_restores_its_calibration(tmp_path: Path) -> None:
    p = _se1(tmp_path, "shadow")
    _learn(p, 7.0)
    learned = p._bias.bias_estimate

    on = _se1(tmp_path, "on")
    assert on.calibrators_cold_started and not on._bias.warm and not on.pending_forecasts
    _learn(on, -4.0)

    back = _se1(tmp_path, "off")                  # the same forecast as shadow
    assert not back.calibrators_cold_started
    assert back._bias.bias_estimate == pytest.approx(learned)
    assert back.pending_forecasts == {"2026-01-01T00:00": 7.0}

    again = _se1(tmp_path, "on")
    assert not again.calibrators_cold_started
    assert again._bias.bias_estimate == pytest.approx(on._bias.bias_estimate)


def test_a_new_model_deletes_the_history_of_every_setting(tmp_path: Path) -> None:
    import shutil
    _learn(_se1(tmp_path, "shadow"), 7.0)
    _learn(_se1(tmp_path, "on"), -4.0)
    new = tmp_path / "data"
    shutil.copytree(_DATA, new)
    f = new / "spike_model_default.json"
    art = json.loads(f.read_text(encoding="utf-8"))
    art["ar1_phi"] = 0.123
    f.write_text(json.dumps(art), encoding="utf-8")
    for mode in ("on", "shadow", "on"):
        p = _se1(tmp_path, mode, new)
        assert not p._bias.warm and not p.pending_forecasts
    for mode in ("shadow", "on"):                 # nor does the old model find any
        assert not _se1(tmp_path, mode)._bias.warm


def test_an_unreadable_se1_file_keeps_both_histories(tmp_path: Path) -> None:
    """The term is then off, so the forecast and its history are shadow's."""
    import shutil
    _learn(_se1(tmp_path, "shadow"), 7.0)
    _learn(_se1(tmp_path, "on"), -4.0)
    broken = tmp_path / "data"
    shutil.copytree(_DATA, broken)
    (broken / "se1_model_default.json").write_text("{ half", encoding="utf-8")
    p = _se1(tmp_path, "on", broken)
    assert p.calibration_keys is None and p.pending_forecasts == {"2026-01-01T00:00": 7.0}
    assert _se1(tmp_path, "on").pending_forecasts == {"2026-01-01T00:00": -4.0}


@pytest.mark.parametrize("stop_at", range(1, 12))
def test_an_interrupted_switch_never_mixes_two_histories(
        tmp_path: Path, monkeypatch, stop_at: int) -> None:
    """Power fails at any one of the moves; the next start completes it."""
    _learn(_se1(tmp_path, "shadow"), 7.0)
    _learn(_se1(tmp_path, "on"), -4.0)

    class PowerCut(BaseException):
        pass
    real, n = pipeline_mod.os.replace, 0

    def replace(a, b):
        nonlocal n
        n += 1
        if n == stop_at:
            raise PowerCut
        real(a, b)
    monkeypatch.setattr(pipeline_mod.os, "replace", replace)
    try:
        _se1(tmp_path, "shadow")
    except PowerCut:
        pass
    monkeypatch.undo()
    first, second = ("shadow", "on") if stop_at % 2 else ("on", "shadow")
    for mode in (first, second):
        p = _se1(tmp_path, mode)
        want = 7.0 if mode == "shadow" else -4.0
        assert p._bias.warm and p.pending_forecasts == {"2026-01-01T00:00": want}
        assert np.sign(p._bias.bias_estimate) == np.sign(_sign_of(want))


def _sign_of(offset: float) -> float:
    c = _hc_mod.PerHourBiasCorrector()
    for h in range(24 * 20):
        c.update(50.0, 50.0 + offset, h % 24)
    return c.bias_estimate
