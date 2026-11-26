"""v2.21.0 neighbour wind (SE north / SE south / EE) in L2.

* artifacts without a `neighbour_wind` block behave exactly as before
* more neighbour wind while Finland is calm lowers the forecast; while
  Finland is windy the calm interaction is off
* a missing area or hour contributes zero (seasonal-normal wind)
* the live fetch makes ONE request for every site and averages by weight
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import copy

from .test_v2_20_model import FEATS, _forecast, _retrain, _shipped, _ts, _write_v220
from .test_openmeteo_time_alignment import _FakeSession, api_client_mod  # noqa: F401
from .test_pipeline import pipeline_mod

AREAS = ("se_north", "se_south", "ee")
NW = [f"Y_nw_{a}" for a in AREAS] + [f"Y_nw_{a}_calm" for a in AREAS]
T0 = datetime(2026, 1, 12, tzinfo=timezone.utc)


def _with_nw(tmp: Path) -> Path:
    d = _write_v220(tmp)
    spike = json.loads((d / "spike_model_default.json").read_text())
    zero = {"P_hour": [0.0] * 24, "P_week": [0.0] * 53}
    spike["ridge_features"] = FEATS + NW
    spike["ridge_coef"] = spike["ridge_coef"] + [0.0, 0.0, 0.0, -30.0, -30.0, -20.0]
    spike["physics_seasonal"].update({f"nw_{a}": zero for a in AREAS})
    spike["neighbour_wind"] = {
        "areas": {a: [{"lat": 60.0, "lon": 15.0, "wind_weight": 1.0}] for a in AREAS},
        "calm": {"mid": 7.5, "width": 1.5}}
    (d / "spike_model_default.json").write_text(json.dumps(spike))
    return d


def _nw(n, wind, temp=0.0):
    return {a: {"wind": np.full(n, float(wind)), "temp": np.full(n, float(temp))}
            for a in AREAS}


def test_legacy_artifact_ignores_neighbour_wind(tmp_path):
    p = pipeline_mod.Pipeline(data_dir=_write_v220(tmp_path / "m"), storage_dir=tmp_path / "s")
    ts = _ts(T0, 48)
    assert p.neighbour_wind_areas is None
    a = _forecast(p, ts, wind=3.0)
    b = _forecast(p, ts, wind=3.0, neighbour_wind=_nw(48, 15.0))
    np.testing.assert_array_equal(a, b)


def test_neighbour_wind_lowers_price_when_finland_is_calm(tmp_path):
    p = pipeline_mod.Pipeline(data_dir=_with_nw(tmp_path / "m"), storage_dir=tmp_path / "s")
    ts = _ts(T0, 48)
    assert set(p.neighbour_wind_areas) == set(AREAS)
    calm_lo = _forecast(p, ts, wind=2.0, neighbour_wind=_nw(48, 2.0))
    calm_hi = _forecast(p, ts, wind=2.0, neighbour_wind=_nw(48, 14.0))
    assert (calm_hi < calm_lo - 5.0).all()
    windy_lo = _forecast(p, ts, wind=14.0, neighbour_wind=_nw(48, 2.0))
    windy_hi = _forecast(p, ts, wind=14.0, neighbour_wind=_nw(48, 14.0))
    # FI windy: calm ~ 0, so the effect is a small fraction of the calm case
    assert np.abs(windy_hi - windy_lo).max() < 0.05 * np.abs(calm_hi - calm_lo).min()


def test_missing_neighbour_wind_is_seasonal_normal(tmp_path):
    p = pipeline_mod.Pipeline(data_dir=_with_nw(tmp_path / "m"), storage_dir=tmp_path / "s")
    ts = _ts(T0, 24)
    none = _forecast(p, ts, wind=2.0, neighbour_wind=None)
    nan = _forecast(p, ts, wind=2.0, neighbour_wind=_nw(24, np.nan))
    part = _forecast(p, ts, wind=2.0, neighbour_wind={"ee": _nw(24, np.nan)["ee"]})
    np.testing.assert_allclose(none, nan)
    np.testing.assert_allclose(none, part)


def test_fetch_is_one_request_with_weighted_means(api_client_mod):  # noqa: F811
    areas = {"se_north": [{"lat": 65.0, "lon": 20.0, "wind_weight": 0.75},
                          {"lat": 64.0, "lon": 18.0, "wind_weight": 0.25}],
             "ee": [{"lat": 59.3, "lon": 24.0, "wind_weight": 1.0}]}
    times = ["2026-01-12T00:00", "2026-01-12T01:00"]

    def site(w, t):
        return {"hourly": {"time": times, "wind_speed_120m": w, "temperature_2m": t}}

    payload = [site([4.0, None], [0.0, 0.0]), site([8.0, 8.0], [4.0, 4.0]),
               site([10.0, 12.0], [-2.0, -3.0])]
    session = _FakeSession(payload)
    out = asyncio.run(api_client_mod.SpotPriceApiClient(session).fetch_neighbour_wind(areas))
    assert len(session.calls) == 1
    assert session.calls[0]["latitude"].count(",") == 2
    assert session.calls[0]["timezone"] == "UTC"
    assert out["time"] == [t + "+00:00" for t in times]
    assert out["se_north"]["wind"] == pytest.approx([5.0, 8.0])   # None drops out
    assert out["se_north"]["temp"] == pytest.approx([1.0, 1.0])
    assert out["ee"]["wind"] == pytest.approx([10.0, 12.0])


def test_fetch_rejects_a_short_response(api_client_mod):  # noqa: F811
    areas = {"ee": [{"lat": 59.3, "lon": 24.0, "wind_weight": 1.0},
                    {"lat": 58.9, "lon": 23.6, "wind_weight": 1.0}]}
    session = _FakeSession([{"hourly": {"time": []}}])
    with pytest.raises(api_client_mod.ApiClientError):
        asyncio.run(api_client_mod.SpotPriceApiClient(session).fetch_neighbour_wind(areas))


def test_shipped_model_carries_neighbour_wind_and_passes_the_gate():
    seasonal, spike = _shipped()
    assert spike["version"].startswith("v2.21.0")
    assert set(spike["neighbour_wind"]["areas"]) == set(AREAS)
    assert sum(len(v) for v in spike["neighbour_wind"]["areas"].values()) == 15
    assert all(f in spike["ridge_features"] for f in NW)
    _retrain()._validate_model(seasonal, spike)


@pytest.mark.parametrize("breakage", ["positive", "no_phys", "no_block", "no_sites"])
def test_install_gate_rejects_broken_neighbour_wind(breakage):
    seasonal, spike = copy.deepcopy(_shipped())
    if breakage == "positive":
        spike["ridge_coef"][spike["ridge_features"].index("Y_nw_ee_calm") + 1] = 1.0
    elif breakage == "no_phys":
        spike["physics_seasonal"].pop("nw_se_south")
    elif breakage == "no_block":
        spike.pop("neighbour_wind")
    else:
        spike["neighbour_wind"]["areas"]["ee"] = []
    with pytest.raises(ValueError):
        _retrain()._validate_model(seasonal, spike)


def test_shipped_model_without_neighbour_wind_input_still_forecasts(tmp_path):
    from .test_v2_20_model import SHIPPED
    p = pipeline_mod.Pipeline(SHIPPED, tmp_path / "s")
    ts = _ts(T0, 170)
    a = _forecast(p, ts, wind=3.0)
    b = _forecast(p, ts, wind=3.0, neighbour_wind=_nw(170, 12.0))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert (b <= a + 1e-9).all() and (b < a - 1.0).any()   # more neighbour wind, calm FI: lower
