"""v2.20.0 model blocks: day-type intraday profiles, capacity-aware wind and
solar, the price-gated nuclear service-break term, the level-blended
intraday shape, and the nuclear reference state. The legacy (v2.17.1)
artifacts must keep their exact previous behaviour.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from .test_pipeline import pipeline_mod, _sd   # loads pipeline without HA

REPO = Path(__file__).resolve().parent.parent
LEGACY = REPO / "tests" / "fixtures" / "v2_17_1"
SHIPPED = REPO / "custom_components" / "spot_price_predictor" / "data"
FEATS = ["is_workday", "Y_wind_gw", "Y_solar_gw", "Y_temp",
         "Y_se1_lag168", "Y_se3_lag168", "Y_ee_lag168", "is_holiday"]


def _ts(start: datetime, n: int) -> np.ndarray:
    return np.array([(start + timedelta(hours=h)).replace(tzinfo=None)
                     for h in range(n)], dtype="datetime64[ns]")


def _write_v220(dirpath: Path, level: float = 50.0, prof=None, blend=None,
                nuclear_gate: float = 20.0) -> Path:
    """Minimal v2.20 artifacts: flat level, chosen intraday rows."""
    dirpath.mkdir(parents=True, exist_ok=True)
    seas = json.loads((LEGACY / "seasonal_components_default.json").read_text())
    spike = json.loads((LEGACY / "spike_model_default.json").read_text())
    if prof is None:
        prof = np.zeros((3, 24))
    prof = np.asarray(prof, float)
    seas["components"]["fi"] = {"P_hour_dt": prof.tolist(), "hourly": "dtl",
                                "P_day": [0.0] * 7, "P_week": [level] * 53}
    zero = {"P_hour": [0.0] * 24, "P_week": [0.0] * 53}
    spike.update({
        "version": "test/v2.20",
        "ridge_features": FEATS,
        "ridge_coef": [0.0, 0.0, -10.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "ar1_phi": 0.0,
        "physics_seasonal": {"wind_gw": zero, "solar_gw": zero},
        "capacity_reference": {"wind_mw": 10000.0, "solar_mw": 2000.0},
        "nuclear": {"form": "gate", "coef": {"one": 0.0, "gate": nuclear_gate},
                    "gate_mid": 60.0, "gate_width": 15.0, "reference_mw": 4200.0},
        "intraday_blend": {"anchors": [10.0, 45.0, 100.0],
                           "profiles": (np.stack([prof - prof.mean(1, keepdims=True)] * 3)
                                        if blend is None else np.asarray(blend)).tolist()},
    })
    (dirpath / "seasonal_components_default.json").write_text(json.dumps(seas))
    (dirpath / "spike_model_default.json").write_text(json.dumps(spike))
    return dirpath


def _forecast(p, ts, wind=0.0, solar=0.0, temp=None, **kw):
    n = len(ts)
    if temp is None:
        temp = p._seasonal_artifact["components"]["temp"]
        temp = _sd.compute_seasonal_part(ts, temp)       # zero temperature anomaly
    return p.compute_forecast(timestamps=ts, wind=np.full(n, wind),
                              solar=np.full(n, solar), temp=np.asarray(temp, float),
                              enable_fan_chart=False, **kw)["mean_uncorrected_eur_mwh"]


# ── seasonal_decomposition ─────────────────────────────────────────

def test_day_type_index_maps_weekdays_saturday_sunday_and_holidays():
    wd = np.array([0, 4, 5, 6, 2])
    hol = np.array([0, 0, 0, 0, 1])
    assert _sd.day_type_index(wd, hol).tolist() == [0, 0, 1, 2, 2]


def test_p_hour_dt_requires_the_calendar_inputs():
    comp = {"P_hour_dt": np.zeros((3, 24)).tolist()}
    ts = _ts(datetime(2026, 5, 1, tzinfo=timezone.utc), 3)
    with pytest.raises(ValueError):
        _sd.compute_seasonal_part(ts, comp)


# ── the weekend shape ──────────────────────────────────────────────

def test_saturday_gets_its_own_intraday_profile(tmp_path):
    prof = np.zeros((3, 24))
    prof[0, 8] = 30.0          # workday morning peak, local 08
    prof[1, 19] = 30.0         # Saturday evening peak, local 19
    p = pipeline_mod.Pipeline(_write_v220(tmp_path / "d", prof=prof), tmp_path / "s")
    sat = _ts(datetime(2026, 5, 15, 21, tzinfo=timezone.utc), 24)  # local Sat 2026-05-16
    y = _forecast(p, sat)
    loc_hour = (np.arange(24) + 0) % 24       # 21 UTC = 00 local (EEST, UTC+3)
    by_hour = dict(zip(loc_hour, y))
    assert by_hour[19] - by_hour[8] > 25.0, "Saturday must peak in the evening"
    wed = _ts(datetime(2026, 5, 12, 21, tzinfo=timezone.utc), 24)  # local Wed 2026-05-13
    yw = dict(zip(loc_hour, _forecast(p, wed)))
    assert yw[8] - yw[19] > 25.0, "a workday keeps its morning peak"


# ── capacity-aware wind and solar ──────────────────────────────────

def test_missing_or_zero_capacity_falls_back_to_the_reference(tmp_path):
    p = pipeline_mod.Pipeline(_write_v220(tmp_path / "d"), tmp_path / "s")
    ts = _ts(datetime(2026, 5, 1, tzinfo=timezone.utc), 24)
    ref = _forecast(p, ts, wind=15.0, wind_capacity_mw=10000.0)
    for bad in (None, 0.0, float("nan"), -5.0):
        np.testing.assert_allclose(_forecast(p, ts, wind=15.0, wind_capacity_mw=bad), ref)


def test_more_installed_wind_lowers_the_forecast(tmp_path):
    p = pipeline_mod.Pipeline(_write_v220(tmp_path / "d"), tmp_path / "s")
    ts = _ts(datetime(2026, 5, 1, tzinfo=timezone.utc), 24)
    small = _forecast(p, ts, wind=15.0, wind_capacity_mw=5000.0)
    big = _forecast(p, ts, wind=15.0, wind_capacity_mw=15000.0)
    assert (big < small).all()


# ── price-gated nuclear term ───────────────────────────────────────

@pytest.mark.parametrize("level", [120.0, 50.0])
def test_a_deficit_binds_more_when_the_market_is_tight(tmp_path, level):
    p = pipeline_mod.Pipeline(_write_v220(tmp_path / "d", level=level), tmp_path / "s")
    ts = _ts(datetime(2026, 5, 1, tzinfo=timezone.utc), 12)
    base = _forecast(p, ts)
    with_def = _forecast(p, ts, nuclear_deficit_gw=1.0)
    expected = 20.0 / (1.0 + np.exp(-(base - 60.0) / 15.0))   # 1 GW x gate coef
    np.testing.assert_allclose(with_def - base, expected, atol=0.05)
    assert (expected > 19.0).all() if level > 100 else (expected < 7.0).all()
    np.testing.assert_allclose(_forecast(p, ts, nuclear_deficit_gw=None), base)


def test_nuclear_reference_uses_the_artifact_until_history_exists(tmp_path):
    p = pipeline_mod.Pipeline(_write_v220(tmp_path / "d"), tmp_path / "s")
    day0 = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    assert p.nuclear_deficit_gw(4000.0, now=day0) == pytest.approx(0.2)   # 4200 - 4000
    for k in range(1, 31):
        p.nuclear_deficit_gw(4300.0, now=day0 + timedelta(days=k))
    assert p.nuclear_deficit_gw(4000.0, now=day0 + timedelta(days=31)) == pytest.approx(0.3)
    assert p.nuclear_deficit_gw(None) is None
    assert p.nuclear_deficit_gw(float("nan")) is None


def test_nuclear_reference_forgets_after_180_days(tmp_path):
    p = pipeline_mod.Pipeline(_write_v220(tmp_path / "d"), tmp_path / "s")
    day0 = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    p.nuclear_deficit_gw(4400.0, now=day0)
    for k in range(1, 200):
        p.nuclear_deficit_gw(4100.0, now=day0 + timedelta(days=k))
    assert p.nuclear_deficit_gw(4100.0, now=day0 + timedelta(days=200)) == pytest.approx(0.0)


# ── level-blended intraday shape ───────────────────────────────────

def test_blend_equal_to_the_l1_shape_changes_nothing(tmp_path):
    prof = np.zeros((3, 24)); prof[0, 8] = 30.0
    p = pipeline_mod.Pipeline(_write_v220(tmp_path / "d", prof=prof), tmp_path / "s")
    ts = _ts(datetime(2026, 5, 12, 21, tzinfo=timezone.utc), 48)
    mean = _forecast(p, ts)
    adj = p._blend_adjustment(mean, ts, None)
    np.testing.assert_allclose(adj, 0.0, atol=1e-9)


def test_expensive_days_take_the_expensive_anchor_shape(tmp_path):
    flat = np.zeros((3, 24))
    blend = np.zeros((3, 3, 24))
    blend[2, :, 19] = 40.0
    blend[2] -= blend[2].mean(axis=1, keepdims=True)
    ts = _ts(datetime(2026, 5, 12, 21, tzinfo=timezone.utc), 24)
    hi = pipeline_mod.Pipeline(_write_v220(tmp_path / "hi", level=150.0, prof=flat, blend=blend),
                               tmp_path / "s1")
    lo = pipeline_mod.Pipeline(_write_v220(tmp_path / "lo", level=5.0, prof=flat, blend=blend),
                               tmp_path / "s2")
    yh, yl = _forecast(hi, ts), _forecast(lo, ts)
    assert yh.max() - yh.min() > 35.0, "an expensive day gets the evening peak"
    assert yl.max() - yl.min() < 1.0, "a cheap day stays flat"


# ── legacy artifacts are untouched ─────────────────────────────────

def test_legacy_artifacts_ignore_the_new_inputs(tmp_path):
    p = pipeline_mod.Pipeline(LEGACY, tmp_path / "s")
    assert p._nuclear is None and p._blend is None
    ts = _ts(datetime(2026, 5, 1, tzinfo=timezone.utc), 48)
    a = _forecast(p, ts, wind=8.0, solar=300.0)
    b = _forecast(p, ts, wind=8.0, solar=300.0, wind_capacity_mw=1.0,
                  solar_capacity_mw=1.0, nuclear_deficit_gw=3.0)
    np.testing.assert_array_equal(a, b)
    assert p.nuclear_deficit_gw(3000.0) is None


def test_the_fingerprint_changes_with_the_model(tmp_path):
    a = pipeline_mod.Pipeline(LEGACY, tmp_path / "a").model_fingerprint
    b = pipeline_mod.Pipeline(_write_v220(tmp_path / "d"), tmp_path / "b").model_fingerprint
    c = pipeline_mod.Pipeline(_write_v220(tmp_path / "e", nuclear_gate=5.0),
                              tmp_path / "c").model_fingerprint
    assert len({a, b, c}) == 3


# ── shipped artifact and the retrain gate ──────────────────────────

def _retrain():
    spec = importlib.util.spec_from_file_location(
        "retrain_v220", REPO / "custom_components" / "spot_price_predictor" / "retrain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _shipped():
    return (json.loads((SHIPPED / "seasonal_components_default.json").read_text()),
            json.loads((SHIPPED / "spike_model_default.json").read_text()))


def test_shipped_model_is_the_v2_20_model_and_passes_the_install_gate():
    seasonal, spike = _shipped()
    assert spike["version"].startswith(("v2.20.0", "v2.21.0"))
    _retrain()._validate_model(seasonal, spike)
    assert spike["train_window"][0].startswith("2023-01-01")


@pytest.mark.parametrize("breakage", ["no_blend", "positive_wind", "no_capacity", "no_dt"])
def test_install_gate_rejects_a_broken_model(breakage):
    seasonal, spike = copy.deepcopy(_shipped())
    if breakage == "no_blend":
        spike.pop("intraday_blend")
    elif breakage == "positive_wind":
        spike["ridge_coef"][spike["ridge_features"].index("Y_wind_gw") + 1] = 1.0
    elif breakage == "no_capacity":
        spike["capacity_reference"] = {}
    else:
        seasonal["components"]["fi"].pop("P_hour_dt")
    with pytest.raises(ValueError):
        _retrain()._validate_model(seasonal, spike)


def test_shipped_model_runs_end_to_end(tmp_path):
    p = pipeline_mod.Pipeline(SHIPPED, tmp_path / "s")
    ts = _ts(datetime(2026, 11, 6, tzinfo=timezone.utc), 170)
    y = _forecast(p, ts, wind=6.0, solar=50.0, wind_capacity_mw=9500.0,
                  solar_capacity_mw=2100.0, nuclear_deficit_gw=1.5,
                  is_holiday=np.zeros(170))
    assert np.isfinite(y).all() and (y > -5.5).all() and (y < 1000).all()


# ── api client helper ──────────────────────────────────────────────

def test_max_hourly_mean_needs_a_day_and_ignores_older_data():
    pytest.importorskip("aiohttp")
    spec = importlib.util.spec_from_file_location(
        "spot_price_predictor.api_client",
        REPO / "custom_components" / "spot_price_predictor" / "api_client.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:                    # pragma: no cover - env without deps
        pytest.skip(f"api_client not importable here: {e}")
    now = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    rows = [{"startTime": (now - timedelta(minutes=3 * k)).isoformat(),
             "value": 4000.0 if k > 100 else 2500.0} for k in range(480)]
    rows.append({"startTime": (now - timedelta(hours=30)).isoformat(), "value": 9999.0})
    assert mod.SpotPriceApiClient._max_hourly_mean(rows, now) == pytest.approx(4000.0)
    assert mod.SpotPriceApiClient._max_hourly_mean(rows[:40], now) is None


def test_a_neighbour_input_moves_mostly_its_own_hour(tmp_path):
    """From v2.20.0 the day's level sets the blended shape, so one lagged
    input may nudge the rest of its day, but its own hour moves most."""
    p = pipeline_mod.Pipeline(SHIPPED, tmp_path / "s")
    n = 48
    ts = _ts(datetime(2026, 5, 1, tzinfo=timezone.utc), n)
    flat = {z: np.full(n, 40.0) for z in ("se1", "se3", "ee")}
    bumped = {z: v.copy() for z, v in flat.items()}
    for z in bumped:
        bumped[z][5] = 400.0
    d = _forecast(p, ts, neighbour_prices_lag168=bumped) - _forecast(
        p, ts, neighbour_prices_lag168=flat)
    assert abs(d[5]) > 5 * np.delete(np.abs(d), 5).max()
