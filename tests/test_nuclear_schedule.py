"""v2.21.0 UMM outage schedule in the spot model's nuclear term.

The runtime `nuclear_schedule` must compute unavailable MW exactly as the
study did (`src.umm_history.unavailable_mw`), and turn it into
d(h) = max(0, d_now + u(h) - u(now)).
"""
from __future__ import annotations

import asyncio
import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .test_openmeteo_time_alignment import api_client_mod  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
um = pytest.importorskip("src.umm_history")
_spec = importlib.util.spec_from_file_location(
    "_spp_nuclear_schedule",
    REPO / "custom_components" / "spot_price_predictor" / "nuclear_schedule.py")
ns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ns)

T0 = datetime(2026, 1, 10, tzinfo=timezone.utc)


def _outages():
    iso = lambda d: (T0 + timedelta(hours=d)).isoformat()   # noqa: E731
    return [
        # unit A: two overlapping messages -> the larger counts, not the sum
        {"plant": "A", "periods": [{"start": iso(10), "end": iso(40), "unavailable_mw": 800},
                                   {"start": iso(20), "end": iso(30), "unavailable_mw": 1600}]},
        {"plant": "B", "periods": [{"start": iso(0), "end": iso(60), "unavailable_mw": 500}]},
    ]


def _hours(n=72):
    return [T0 + timedelta(hours=h) for h in range(n)]


def test_unavailable_mw_matches_the_study_implementation():
    rows = [{"message_id": f"{o['plant']}{i}", "version": 1, "event_status": 1,
             "published": pd.Timestamp(T0) - pd.Timedelta(days=1),
             "unit": o["plant"], "area": "FI", "unavailable_mw": p["unavailable_mw"],
             "start": pd.Timestamp(p["start"]), "stop": pd.Timestamp(p["end"])}
            for o in _outages() for i, p in enumerate(o["periods"])]
    study = um.unavailable_mw(pd.DataFrame(rows), pd.DatetimeIndex(_hours()), "FI")
    live = ns.unavailable_mw(_outages(), _hours())
    np.testing.assert_allclose(live, np.minimum(study, ns.FLEET_CAP_MW))
    assert live[25] == 2100.0          # max(800, 1600) + 500


def test_deficit_is_the_held_value_plus_the_announced_change():
    now = T0 + timedelta(hours=5)             # B out (500), A not yet
    hours = [T0 + timedelta(hours=h) for h in (6, 15, 25, 45, 65)]
    d = ns.deficit_schedule_gw(0.6, _outages(), now, hours)
    # u: 500, 1300, 2100, 500, 0 ; u(now) = 500
    assert d == pytest.approx([0.6, 1.4, 2.2, 0.6, 0.1])


def test_returns_only_ignores_announced_increases():
    now = T0 + timedelta(hours=25)            # u(now) = 2100
    hours = [T0 + timedelta(hours=h) for h in (26, 45, 65)]   # u: 2100, 500, 0
    assert ns.deficit_schedule_gw(2.0, _outages(), now, hours, returns_only=True) ==         pytest.approx([2.0, 0.4, 0.0])
    early = T0 + timedelta(hours=5)           # u(now) = 500, rises to 2100 later
    assert ns.deficit_schedule_gw(0.6, _outages(), early, [T0 + timedelta(hours=25)],
                                  returns_only=True) == pytest.approx([0.6])


def test_deficit_never_negative_and_fallbacks():
    now = T0 + timedelta(hours=25)            # u(now) = 2100
    later = [T0 + timedelta(hours=65)]        # u = 0
    assert ns.deficit_schedule_gw(1.0, _outages(), now, later) == [0.0]
    assert ns.deficit_schedule_gw(0.7, [], now, later) == 0.7      # no schedule: held
    assert ns.deficit_schedule_gw(None, _outages(), now, later) is None


def test_umm_fetch_asks_for_nuclear_messages(api_client_mod):  # noqa: F811
    class Resp:
        status = 200

        async def json(self):
            return {"items": [{"eventStatus": 1, "productionUnits": [
                {"areaName": "FI", "fuelType": 14, "name": "U1", "installedCapacity": 890,
                 "timePeriods": [{"eventStart": "2026-01-10T00:00:00Z",
                                  "eventStop": "2026-01-12T00:00:00Z",
                                  "unavailableCapacity": 890, "availableCapacity": 0}]}]},
                {"eventStatus": 3, "productionUnits": [
                    {"areaName": "FI", "fuelType": 14, "name": "U2", "timePeriods": [{}]}]}]}

    class Ctx:
        async def __aenter__(self):
            return Resp()

        async def __aexit__(self, *a):
            return False

    class Session:
        calls = []

        def get(self, url, params=None, **kw):
            self.calls.append(list(params or []))
            return Ctx()

    s = Session()
    out = asyncio.run(api_client_mod.SpotPriceApiClient(s).fetch_nuclear_outage_schedule())
    assert [o["plant"] for o in out] == ["U1"]          # cancelled message dropped
    p = dict(s.calls[0])
    assert p["fuelTypes"] == "14" and "publicationStartDate" in p
    assert sorted(v for k, v in s.calls[0] if k == "messageTypes") == ["1", "2"]
