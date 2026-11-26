"""Issued weather (Open-Meteo previous runs) for honest lead-dependent scoring.

Each lead N column must be the capacity-weighted forecast issued N days
before the hour, and the cache must never re-download days it holds.
Network calls are mocked.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
ds = pytest.importorskip("src.data_sources")

CFG = {"weather_source": {
    "variables": {"wind": "wind_speed_120m", "solar": "global_tilted_irradiance_instant",
                  "temperature": "temperature_2m"},
    "solar_tilt_deg": 45,
    "locations": [
        {"name": "A", "lat": 64.0, "lon": 24.0, "wind_weight": 0.75, "solar_weight": 0.5, "temp_weight": 0.5},
        {"name": "B", "lat": 61.0, "lon": 22.0, "wind_weight": 0.25, "solar_weight": 0.5, "temp_weight": 0.5},
    ]}}


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._p


def _fake_get(calls):
    def get(url, params=None, timeout=None):
        calls.append(params)
        start, end = pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"])
        times = pd.date_range(start, end + pd.Timedelta(hours=23), freq="h")
        site = 10.0 if params["latitude"] == 64.0 else 2.0
        hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
        for col in params["hourly"].split(","):
            lead = int(col.rsplit("previous_day", 1)[1])
            hourly[col] = [site + lead] * len(times)        # value = site + lead
        return _Resp({"hourly": hourly})
    return get


def test_leads_are_weighted_like_the_analysis_weather(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ds.requests, "get", _fake_get(calls))
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    df = ds.fetch_weather_issued(CFG, "2024-06-01", "2024-06-02", cache_dir=tmp_path)
    # wind: 0.75 * (10 + N) + 0.25 * (2 + N) = 8 + N; temp: 0.5 / 0.5 = 6 + N
    for n in (1, 4, 7):
        assert df[f"wind_speed_weighted_l{n}"].iloc[0] == pytest.approx(8 + n)
        assert df[f"temperature_weighted_l{n}"].iloc[0] == pytest.approx(6 + n)
    assert len(df) == 48


def test_coverage_start_is_respected(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ds.requests, "get", _fake_get(calls))
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    df = ds.fetch_weather_issued(CFG, "2023-01-01", "2024-03-08", cache_dir=tmp_path)
    assert df.index.min() >= pd.Timestamp(ds.PREVIOUS_RUNS_START, tz="UTC")


def test_cached_days_are_not_downloaded_again(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ds.requests, "get", _fake_get(calls))
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    ds.fetch_weather_issued(CFG, "2024-06-01", "2024-06-10", cache_dir=tmp_path)
    first = len(calls)
    ds.fetch_weather_issued(CFG, "2024-06-01", "2024-06-10", cache_dir=tmp_path)
    assert len(calls) == first, "a fully cached range must not hit the API"
    ds.fetch_weather_issued(CFG, "2024-06-01", "2024-06-12", cache_dir=tmp_path)
    new = calls[first:]
    assert new and all(p["start_date"] == "2024-06-11" for p in new), \
        "only the missing tail may be fetched"
