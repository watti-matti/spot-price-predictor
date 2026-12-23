"""The PV-aware D(k) must use the published price where there is one.

The grid D(k) and the CVaR have done so since v2.20.3, but the PV-aware
curves kept using the forecast. A Finnish day's 00-01 hour is published a
day before the rest, so even an "unpublished" tomorrow was affected: when
that hour cost more than forecast, the PV curve showed a cheaper night than
the grid curve without any sun.

These tests run the coordinator's own methods with Home Assistant stubbed.
"""
from __future__ import annotations

import importlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pytest

CC = Path(__file__).resolve().parent.parent / "custom_components" / "spot_price_predictor"
TZ = ZoneInfo("Europe/Helsinki")
START = datetime(2026, 12, 24, tzinfo=TZ).astimezone(timezone.utc)
DAY = "2026-12-24"
KEYS = [(f"dk_{end}_eur_kwh", f"dk_{end}_pv_eur_kwh") for end in ("cheap", "peak")]


@pytest.fixture
def coordinator_mod(monkeypatch):
    def module(name, **attrs):
        m = ModuleType(name)
        m.__getattr__ = lambda attr: MagicMock(name=f"{name}.{attr}")
        vars(m).update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    class Base:
        def __class_getitem__(cls, _item):
            return cls

    for name in ("homeassistant", "homeassistant.config_entries", "homeassistant.core",
                 "homeassistant.const", "homeassistant.util",
                 "homeassistant.helpers", "homeassistant.helpers.aiohttp_client"):
        module(name, __path__=[])
    module("homeassistant.helpers.update_coordinator",
           DataUpdateCoordinator=Base, UpdateFailed=Exception)
    before = set(sys.modules)
    package = ModuleType("spp_pv_dk")   # SPP's own modules are the real ones
    package.__path__ = [str(CC)]
    monkeypatch.setitem(sys.modules, "spp_pv_dk", package)
    yield importlib.import_module("spp_pv_dk.coordinator")
    for name in set(sys.modules) - before:
        if name.startswith("spp_pv_dk."):
            del sys.modules[name]


def _coordinator(mod, predicted):
    """A coordinator whose model predicts ``predicted`` (EUR/MWh per hour)."""
    c = object.__new__(mod.SpotPriceCoordinator)
    vars(c).update(
        hass=None, _tz=TZ, holidays=set(), _pv_enabled=True,
        day_rate=0.05, night_rate=0.03, seller_margin=0.005, energy_tax=0.02,
        vat_multiplier=1.255, pv_sell_commission=0.002, pv_export_grid_fee=0.0,
        annual_consumption_kwh=8760.0, consumption_profile_entity=None,
        _issued=None, _se1_shadow=None, _price_verifier=None,
        _published_local_dates=set(), _forecast_history={}, _pv_nowcast_diag={},
        _bias_record_forecasts=lambda *a, **k: None,
        model=NS(duration_model=NS(
            segments={"all": {"hours": list(range(24))}},
            predict_day=lambda _f: {"duration_curve": [50.0] * 24,
                                    "segment_curves": {"all": [50.0] * 24}})),
    )
    mean = np.array(predicted, dtype=float)
    c._pipeline = NS(
        se1_mode="off", _ar1_phi=0.9, _ridge_coef=np.zeros(3), _spike_artifact={},
        nuclear_deficit_gw=lambda _m: None, save_state=lambda: None,
        compute_duration_curves=lambda *_a: [],
        compute_forecast=lambda **_k: {
            "mean_eur_mwh": mean, "mean_uncorrected_eur_mwh": mean,
            **{f"{q}_eur_mwh": mean for q in ("P5", "P25", "P50", "P75", "P95")}})
    return c


def _rows(n, pv):
    return [{"timestamp": (START + timedelta(hours=h)).isoformat(),
             "wind": 5.0, "solar": 0.0, "temp": 0.0,
             "consumer_eur_kwh": 0.0, "sell_eur_kwh": 0.0, "effective_eur_kwh": 0.0,
             "net_household_cost_eur": 0.0, "is_export_hour": False,
             "pv_production_kwh": pv(h), "baseload_kwh": 1.0} for h in range(n)]


def _run(mod, published, pv=lambda h: 0.0):
    """One day: hour 0 is forecast cheapest. ``published``: hour -> EUR/MWh."""
    predicted = [20.0] + [40.0 + h for h in range(1, 24)]
    c = _coordinator(mod, predicted)
    rows = _rows(24, pv)
    spot = [{"timestamp": (START + timedelta(hours=h)).isoformat(), "price_eur_mwh": p}
            for h, p in published.items()]
    diagnostics, grid = c._apply_pipeline_pre_dk(rows, spot_prices=spot)
    assert "error" not in diagnostics
    [day] = c._compute_duration_forecast(rows, [], None, None, START)
    return c, rows, {**day, **grid[DAY]}


PUBLISHED = {
    "nothing": {},
    "only the first hour": {0: 90.0},
    "the whole day": {h: 150.0 - 3 * h for h in range(24)},
}


@pytest.mark.parametrize("published", PUBLISHED.values(), ids=PUBLISHED)
def test_without_sun_the_pv_curve_is_the_grid_curve(coordinator_mod, published):
    c, rows, day = _run(coordinator_mod, published)
    rebuilt = c._pv_dk_by_local_date(rows)[DAY]
    for grid, pv in KEYS:
        assert day[pv] == pytest.approx(day[grid], abs=2e-4)
        assert rebuilt[pv] == pytest.approx(day[grid], abs=2e-4)


def test_with_sun_the_published_price_is_what_pv_saves(coordinator_mod):
    """Hour 12 has 2 kWh of sun for 1 kWh of use: one more kWh is free."""
    published = PUBLISHED["the whole day"]
    c, rows, day = _run(coordinator_mod, published, pv=lambda h: 2.0 if h == 12 else 0.0)
    assert rows[12]["published_effective_eur_kwh"] == 0.0
    assert day["dk_cheap_pv_eur_kwh"][0] == 0.0
    paid = [r["published_consumer_eur_kwh"] for h, r in enumerate(rows) if h != 12]
    assert day["dk_cheap_pv_eur_kwh"][23] == pytest.approx(sum(paid) / 24, abs=2e-4)


def test_the_row_keeps_its_forecast_beside_the_published_price(coordinator_mod):
    _c, rows, _day = _run(coordinator_mod, PUBLISHED["only the first hour"])
    first = rows[0]
    assert first["effective_eur_kwh"] == first["consumer_eur_kwh"]
    assert first["published_effective_eur_kwh"] == first["published_consumer_eur_kwh"]
    assert first["published_effective_eur_kwh"] > first["effective_eur_kwh"]
    assert "published_effective_eur_kwh" not in rows[1]


def test_today_uses_the_published_prices_of_the_hours_that_passed(coordinator_mod):
    c, rows, day = _run(coordinator_mod, PUBLISHED["the whole day"])
    c._forecast_history = {r["timestamp"]: r for r in rows[:15]}
    rebuilt = c._pv_dk_by_local_date(rows[15:])[DAY]
    assert rebuilt["dk_cheap_pv_eur_kwh"] == pytest.approx(day["dk_cheap_eur_kwh"], abs=2e-4)


def test_without_pv_no_pv_price_is_added(coordinator_mod):
    c = _coordinator(coordinator_mod, [50.0] * 24)
    c._pv_enabled = False
    rows = [{k: v for k, v in r.items() if "effective" not in k}
            for r in _rows(24, lambda h: 0.0)]
    c._apply_pipeline_pre_dk(rows, spot_prices=[
        {"timestamp": rows[0]["timestamp"], "price_eur_mwh": 90.0}])
    assert "published_consumer_eur_kwh" in rows[0]
    assert "published_effective_eur_kwh" not in rows[0]
