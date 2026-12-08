"""v2.22.2: the SE1 term gets the whole Helsinki day of weather.

The term compares each forecast hour's weather with the origin day's mean,
and training took that mean over the WHOLE local day (observed hours before
the origin, forecast after). v2.22.0's coordinator handed the term the
weather list trimmed to `now`, so:

  * the term needed 12 hours of the local day and switched itself off from
    local noon to midnight (`weather w_fi: origin day too short`), and
  * before noon it averaged only the rest of the day, a different quantity
    from the one it was trained on. The live score's 06 UTC snapshot was
    built that way.

The parity test (`test_se1_live_parity.py`) did not catch it: it feeds
`live_inputs` the full day directly, and it needs the data store, which CI
does not have. These tests run anywhere, through the real `fetch_weather`
and `live_inputs`.
"""
from __future__ import annotations

import asyncio
import importlib.util
import math
import re
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

REPO = Path(__file__).resolve().parent.parent
PKG = REPO / "custom_components" / "spot_price_predictor"
HELSINKI = ZoneInfo("Europe/Helsinki")
UTC = timezone.utc


# ── modules ──────────────────────────────────────────────────────────


def _stub(name: str, **attrs) -> types.ModuleType:
    mod = sys.modules.get(name) or types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


@pytest.fixture(scope="module")
def api():
    """api_client.py with .const rewritten and aiohttp/HA stubbed."""
    _stub("homeassistant")
    _stub("homeassistant.const",
          Platform=types.SimpleNamespace(SENSOR="sensor"),
          UnitOfSpeed=types.SimpleNamespace(METERS_PER_SECOND="m/s"))
    _stub("aiohttp", ClientSession=object)
    spec = importlib.util.spec_from_file_location("_spp_const_o", PKG / "const.py")
    const = importlib.util.module_from_spec(spec)
    sys.modules["_spp_const_o"] = const
    spec.loader.exec_module(const)
    src = (PKG / "api_client.py").read_text(encoding="utf-8")
    src = src.replace("from .const import", "from _spp_const_o import")
    mod = types.ModuleType("_spp_api_client_o")
    exec(compile(src, str(PKG / "api_client.py"), "exec"), mod.__dict__)
    sys.modules["_spp_api_client_o"] = mod
    return mod


@pytest.fixture(scope="module")
def T():
    spec = importlib.util.spec_from_file_location("_spp_se1_term_o", PKG / "se1_term.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_spp_se1_term_o"] = mod
    spec.loader.exec_module(mod)
    return mod


# ── a fake Open-Meteo that honours forecast_days / past_days ──────────


def _temp(t: datetime) -> float:
    """A diurnal temperature, so a part-day mean differs from the full day."""
    return -5.0 + 4.0 * math.sin(2 * math.pi * (t.hour - 8) / 24.0)


class _Session:
    """Answers every location with the same series, starting at 00:00 UTC of
    `today` minus `past_days`, and records the request params."""

    def __init__(self, today: datetime):
        self.today = today
        self.params: list[dict] = []

    def get(self, url, params=None):
        self.params.append(dict(params or {}))
        past = int((params or {}).get("past_days", 0))
        days = int((params or {}).get("forecast_days", 8))
        start = self.today - timedelta(days=past)
        times = [start + timedelta(hours=i) for i in range(24 * (days + past))]
        payload = {"hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "wind_speed_120m": [6.0 + (t.hour % 5) for t in times],
            "global_tilted_irradiance_instant": [max(0.0, 600 - 80 * abs(t.hour - 10)) for t in times],
            "temperature_2m": [_temp(t) for t in times],
        }}
        session = self

        class _Ctx:
            async def __aenter__(self_inner):
                class _Resp:
                    def raise_for_status(self_r):
                        return None

                    async def json(self_r):
                        if "latitude" in (params or {}) and "," in str(params["latitude"]):
                            n = len(str(params["latitude"]).split(","))
                            return [payload] * n
                        return payload
                return _Resp()

            async def __aexit__(self_inner, *exc):
                return False

        session.last = payload
        return _Ctx()


def _client(api, today):
    s = _Session(today)
    return api.SpotPriceApiClient(s, None), s


def _midnight_utc(t: datetime) -> datetime:
    return t.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


# ── 1. the fetch: one past day, and the old list is recoverable exactly ──


@pytest.mark.parametrize("today", ["2026-12-08", "2026-07-01"])
def test_past_day_adds_hours_and_changes_nothing_else(api, today):
    t0 = datetime.fromisoformat(today).replace(tzinfo=UTC)
    c, s = _client(api, t0)
    plain = asyncio.run(c.fetch_weather())
    c2, s2 = _client(api, t0)
    with_past = asyncio.run(c2.fetch_weather(past_days=1))

    assert all("past_days" not in p for p in s.params)
    assert all(p.get("past_days") == 1 for p in s2.params)
    assert with_past[0]["timestamp"].startswith((t0 - timedelta(days=1)).strftime("%Y-%m-%dT00:00"))
    # every other consumer gets exactly what it got before
    assert api.weather_from(with_past, t0) == plain
    # the past day comes on top of the cap: the far end is not cut
    assert with_past[-1]["timestamp"] == plain[-1]["timestamp"]


def test_neighbour_wind_requests_the_past_day(api):
    t0 = datetime(2026, 12, 8, tzinfo=UTC)
    c, s = _client(api, t0)
    areas = {"se_north": [{"lat": 65.0, "lon": 21.0, "wind_weight": 1.0}],
             "ee": [{"lat": 59.0, "lon": 24.0, "wind_weight": 1.0}]}
    nw = asyncio.run(c.fetch_neighbour_wind(areas, past_days=1))
    assert s.params[-1].get("past_days") == 1
    assert nw["time"][0].startswith("2026-12-07T00:00")


def test_weather_from_keeps_rows_without_timestamps(api):
    rows = [{"wind_weighted": 1.0}, {"timestamp": "2026-12-07T23:00+00:00"},
            {"timestamp": "2026-12-08T00:00+00:00"}]
    out = api.weather_from(rows, datetime(2026, 12, 8, tzinfo=UTC))
    assert out == [rows[0], rows[2]]


# ── 2. the term: runs at every hour, and its input is the full-day mean ──


def _neighbour(T, start: datetime, hours: int) -> dict:
    times = [start + timedelta(hours=i) for i in range(hours)]
    out = {"time": [t.strftime("%Y-%m-%dT%H:%M+00:00") for t in times]}
    for area in T.AREAS[1:]:
        out[area] = {"wind": [7.0 + (t.hour % 3) for t in times],
                     "temp": [_temp(t) + 1.0 for t in times]}
    return out


def _prices(now: datetime) -> dict:
    start = _midnight_utc(now) - timedelta(days=10)
    hours = [start + timedelta(hours=i) for i in range(24 * 12)]
    return {z: {h: 40.0 + 10.0 * math.sin(h.hour / 3.0) + k for h in hours}
            for k, z in enumerate(("SE1", "FI", "SE2", "SE3"))}


def _live(api, T, now: datetime, trim_to_now: bool):
    """What the coordinator hands `live_inputs`: v2.22.0 (trimmed to `now`)
    or v2.22.2 (fetched with one past day)."""
    today = _midnight_utc(now)
    c, _ = _client(api, today)
    if trim_to_now:
        # v2.22.0: the Finnish list trimmed to `now` (the coordinator's
        # `_align_weather_to_now`); neighbour wind from 00:00 UTC today
        rows = api.weather_from(asyncio.run(c.fetch_weather()), now)
        nw = _neighbour(T, today, 24 * 8)
    else:
        # v2.22.2: both fetched with one past day
        rows = asyncio.run(c.fetch_weather(past_days=1))
        nw = _neighbour(T, today - timedelta(days=1), 24 * 9)
    wx = T.weather_series(rows, nw)
    # as the coordinator: the forecast runs as far as the weather does
    # (8 days from 00:00 UTC today), at most 170 hours
    end = today + timedelta(days=8)
    hours = [h for h in (now + timedelta(hours=i) for i in range(1, 171)) if h < end]
    return T.live_inputs(now, hours, _prices(now), wx, [0.0] * len(hours), 0.0, set()), wx


@pytest.mark.parametrize("day", ["2026-12-08", "2026-07-01"])
def test_term_runs_at_every_hour_of_the_day(api, T, day):
    base = datetime.fromisoformat(day).replace(tzinfo=UTC)
    failed = []
    for h in range(24):
        (inp, reason), _ = _live(api, T, base + timedelta(hours=h), trim_to_now=False)
        if inp is None:
            failed.append((h, reason))
    assert not failed, failed


def test_the_old_trimmed_list_is_refused_not_silently_averaged(api, T):
    # 14 UTC: v2.22.0 switched the term off ("origin day too short")
    (inp, reason), _ = _live(api, T, datetime(2026, 12, 8, 14, tzinfo=UTC), trim_to_now=True)
    assert inp is None and "origin day" in reason
    # 06 UTC, the live score's origin: v2.22.0 ran on 16 hours of the day;
    # now too few hours turn the term off instead of changing its input
    (inp, reason), _ = _live(api, T, datetime(2026, 12, 8, 6, tzinfo=UTC), trim_to_now=True)
    assert inp is None and "origin day" in reason


@pytest.mark.parametrize("hour", [6, 14, 21])
def test_origin_day_mean_is_the_whole_local_day(api, T, hour):
    now = datetime(2026, 12, 8, hour, tzinfo=UTC)
    (inp, reason), wx = _live(api, T, now, trim_to_now=False)
    assert inp is not None, reason
    d0 = now.astimezone(HELSINKI).date()
    start = datetime(d0.year, d0.month, d0.day, tzinfo=HELSINKI).astimezone(UTC)
    day = [start + timedelta(hours=i) for i in range(24)]
    expect = sum(wx["t_fi"][t] for t in day) / 24.0
    assert inp["wx0"]["t_fi"] == pytest.approx(expect, abs=1e-12)
    rest = [t for t in day if t >= now]
    assert abs(sum(wx["t_fi"][t] for t in rest) / len(rest) - expect) > 0.1   # the bug was not a no-op


# ── 3. the coordinator wires the untrimmed list to the term ──────────


def test_coordinator_gives_the_term_the_past_day():
    src = (PKG / "coordinator.py").read_text(encoding="utf-8")
    assert "fetch_weather(past_days=1)" in src
    assert re.search(r"fetch_neighbour_wind\(\s*nw_areas,\s*past_days=1\)", src)
    call = src[src.index("self._apply_pipeline_pre_dk(\n"):]
    call = call[:call.index("se1_data=se1_data)") + len("se1_data=se1_data)")]
    assert "weather=weather_with_past" in call, call


def test_score_restarts_on_upgrade():
    spec = importlib.util.spec_from_file_location("_spp_se1_shadow_o", PKG / "se1_shadow.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    old = {"schema_version": 1, "first_origin": "2026-11-29T07", "snapshots": {},
           "sums": {"all": {"n": 1123, "abs_without": 1.0, "abs_with": 1.0,
                            "bias_without": 0.0, "bias_with": 0.0}}}
    assert S.Se1ShadowScore.from_dict(old).summary()["all"] == {"hours": 0}
