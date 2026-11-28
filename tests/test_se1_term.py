"""Tests for custom_components/spot_price_predictor/se1_term.py (v2.22.0)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "custom_components" / "spot_price_predictor"))
import se1_term as T  # noqa: E402

ART = REPO / "custom_components" / "spot_price_predictor" / "data" / "se1_model_default.json"
GATE = {"c": 15.0, "k": 10.0, "b0": 0.5, "b1": 0.6}


def _inputs(H: int = 170, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    lead = np.arange(1, H + 1)
    lhour = (lead + 8) % 24
    return {"a": 40.0, "lvl": 45.0, "lead": lead, "lhour": lhour,
            "dtype": np.where((lead // 24) % 7 == 5, 1, 0), "doy": 330 + lead // 24,
            "held_dev": rng.normal(0, 5, H), "lag": rng.normal(0, 10, H), "pub": lead < 30,
            "wx": {k: rng.uniform(0.1, 0.9, H) if k.startswith("w") else rng.normal(-3, 4, H) for k in T.WX},
            "wx0": {k: 0.4 if k.startswith("w") else -2.0 for k in T.WX},
            "u_h": np.full(H, 1.4), "u0": 1.1,
            "ctx": [(5.0, -2.0), (1.0, 0.5), (12.0, 3.0)],
            "ghi": np.clip(rng.normal(0.05, 0.05, H), 0, None)}


def test_design_matches_feature_names():
    X = T.design(_inputs())
    assert X.shape == (170, len(T.feature_names()))
    assert np.isfinite(X).all()


def test_lag_only_where_published():
    inp = _inputs()
    X = T.design(inp)
    j = T.feature_names().index("lag168")
    assert np.all(X[~inp["pub"], j] == 0.0)
    assert np.allclose(X[inp["pub"], j], inp["lag"][inp["pub"]])


def test_shipped_artifact_validates_and_predicts():
    art = json.loads(ART.read_text(encoding="utf-8"))
    T.validate(art)
    s1 = T.predict(art["model"], T.design(_inputs()), 40.0)
    assert s1.shape == (170,) and np.isfinite(s1).all()
    assert -100 < s1.mean() < 300


def test_gate_fades_when_fi_well_above_se1():
    lead = np.full(4, 24)
    R = np.array([50.0, 50.0, 100.0, 200.0])
    S1 = np.array([50.0, 60.0, 50.0, 50.0])
    g = T.gate_weight(R, S1, lead, GATE)
    assert g[1] > g[0] > g[2] > g[3] >= 0
    assert g[3] < 1e-5                       # 150 EUR/MWh above SE1: no pull
    full = GATE["b0"] + GATE["b1"] * 24 / 168
    assert g[1] < full and g[1] > 0.9 * full  # SE1 above FI: near full weight


def test_gate_is_smooth():
    x = np.linspace(-50, 80, 400)
    g = T.gate_weight(x, np.zeros_like(x), np.full_like(x, 48), GATE)
    assert np.all(np.diff(g) <= 1e-12)       # monotone in R - S1
    assert np.max(np.abs(np.diff(g))) < 0.02  # no jumps


def test_apply_term_keeps_r_without_se1():
    R = np.array([30.0, 80.0, 120.0])
    S1 = np.array([np.nan, 70.0, np.nan])
    fi, g = T.apply_term(R, S1, np.array([10, 20, 30]), GATE)
    assert fi[0] == 30.0 and fi[2] == 120.0 and g[0] == 0.0
    assert 70.0 < fi[1] < 80.0


def test_gate_design_matches_gate_weight():
    rng = np.random.default_rng(1)
    R, S1 = rng.normal(60, 30, 50), rng.normal(50, 20, 50)
    lead = rng.integers(1, 170, 50)
    Xg = T.gate_design(R, S1, lead, GATE["c"], GATE["k"])
    via_design = R + Xg @ np.array([GATE["b0"], GATE["b1"]])
    via_apply, _ = T.apply_term(R, S1, lead, GATE)
    assert np.allclose(via_design, via_apply)


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(spec_version=99),
    lambda a: a["feature_names"].pop(),
    lambda a: a["model"]["coef"].pop(),
    lambda a: a["gate"].pop("b1"),
    lambda a: a["gate"].update(k=0.0),
    lambda a: a["model"]["mu"].__setitem__(0, float("nan")),
])
def test_validate_rejects_broken_artifacts(mutate):
    art = json.loads(ART.read_text(encoding="utf-8"))
    bad = copy.deepcopy(art)
    mutate(bad)
    with pytest.raises(ValueError):
        T.validate(bad)


# ── Swedish nuclear outages (step 2) ──────────────────────────────────

from datetime import datetime, timedelta, timezone  # noqa: E402

T0 = datetime(2026, 1, 10, tzinfo=timezone.utc)
HOURS = [T0 + timedelta(hours=i) for i in range(48)]


def _iso(h):
    return (T0 + timedelta(hours=h)).isoformat()


def test_se_out_unit_messages_take_max_generators_sum_and_cap():
    out = [
        # Ringhals 3 as a unit, under two spellings: the larger counts
        {"plant": "Ringhals Block3", "periods": [{"start": _iso(0), "end": _iso(10), "unavailable_mw": 500}]},
        {"plant": "Ringhals block 3", "periods": [{"start": _iso(5), "end": _iso(10), "unavailable_mw": 900}]},
        # Ringhals 4 by generator: summed, capped at the reactor's 1134 MW
        {"plant": "G41", "periods": [{"start": _iso(0), "end": _iso(20), "unavailable_mw": 600}]},
        {"plant": "G42", "periods": [{"start": _iso(0), "end": _iso(20), "unavailable_mw": 600}]},
        {"plant": "Unknown plant", "periods": [{"start": _iso(0), "end": _iso(48), "unavailable_mw": 999}]},
    ]
    g = T.se_out_gw(out, HOURS)
    assert g[0] == pytest.approx(0.5 + 1.134)
    assert g[6] == pytest.approx(0.9 + 1.134)
    assert g[15] == pytest.approx(1.134)
    assert g[30] == 0.0
    assert T.unmapped_se_units(out) == {"Unknown plant"}


def test_se_out_matches_study_on_the_data_store():
    pd = pytest.importorskip("pandas")
    store = REPO / "data_store" / "market_umm_nuclear.parquet"
    if not store.exists():
        pytest.skip("no data store")
    sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "studies"))
    um = pytest.importorskip("src.umm_history")
    dg = pytest.importorskip("diag_se_nuclear_outages")
    umm = pd.read_parquet(store)
    umm = umm[umm.area == "SE3"]
    for o in pd.date_range("2024-01-05 06:00", "2026-11-20 06:00", freq="37D", tz="UTC"):
        hrs = pd.date_range(o, periods=171, freq="h")
        k = um.as_known_at(umm, o)
        entries = [{"plant": unit, "periods": [{"start": s.isoformat(), "end": e.isoformat(),
                                                 "unavailable_mw": mw}
                                                for s, e, mw in zip(g.start, g.stop, g.unavailable_mw)]}
                   for (_, unit), g in k.groupby(["message_id", "unit"])]
        assert np.allclose(T.se_out_gw(entries, list(hrs.to_pydatetime())), dg.se_out_gw(k, hrs))


def test_weather_series_from_live_fetches():
    rows = [{"timestamp": "2026-01-10T00:00+00:00", "wind_weighted": 9.0, "temp_weighted": -5.0,
             "solar_weighted": 120.0},
            {"timestamp": "2026-01-10T01:00", "wind_weighted": 3.0, "temp_weighted": -6.0,
             "solar_weighted": 0.0}]
    nw = {"time": ["2026-01-10T00:00", "2026-01-10T01:00"],
          "se_north": {"wind": [10.0, float("nan")], "temp": [-10.0, -11.0]},
          "se_south": {"wind": [5.0, 6.0], "temp": [0.0, 1.0]},
          "ee": {"wind": [7.0, 8.0], "temp": [-2.0, -3.0]}}
    wx = T.weather_series(rows, nw)
    t0 = datetime(2026, 1, 10, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=1)
    assert wx["w_fi"][t0] == pytest.approx(float(T.turbine(9.0, -5.0)))
    assert wx["t_fi"][t1] == -6.0 and wx["ghi"][t0] == pytest.approx(0.12)
    assert t1 not in wx["w_se_north"] and wx["t_se_south"][t1] == 1.0   # NaN wind dropped
    assert wx["w_ee"][t1] == pytest.approx(float(T.turbine(8.0, -3.0)))
