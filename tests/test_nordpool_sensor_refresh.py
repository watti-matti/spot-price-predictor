"""The Nordpool-derived sensors must follow the Nordpool entity.

They read the entity's state when they are written. As plain coordinator
entities they were written only on a coordinator refresh (every 6 hours),
so tomorrow's prices, published around 14:00 local, did not appear until
the next refresh. They now subscribe to the entity's state changes and to
an hourly tick (for the day/night transfer-tariff switch).

Home Assistant is not installed in the test environment, so the few
modules sensor.py imports are stubbed.
"""
from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"
PKG = "spp_sensor_refresh"

CALLS: dict[str, list] = {"state": [], "time": []}


def _mod(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class _Enum:
    def __getattr__(self, name):
        return name


class _CoordinatorEntity:
    def __init__(self, coordinator):
        self.coordinator = coordinator
        self.removers: list = []
        self.writes = 0
        self.added = False

    async def async_added_to_hass(self):
        self.added = True

    def async_on_remove(self, fn):
        self.removers.append(fn)

    def async_write_ha_state(self):
        self.writes += 1


def _track_state(hass, entity_ids, action):
    CALLS["state"].append((list(entity_ids), action))
    return lambda: None


def _track_time(hass, action, **kw):
    CALLS["time"].append((kw, action))
    return lambda: None


@pytest.fixture(scope="module")
def sensor_mod():
    saved = {k: v for k, v in sys.modules.items() if k.startswith("homeassistant")}
    _mod("homeassistant")
    _mod("homeassistant.components")
    _mod("homeassistant.components.sensor", SensorEntity=object,
         SensorDeviceClass=_Enum(), SensorStateClass=_Enum())
    _mod("homeassistant.config_entries", ConfigEntry=object)
    _mod("homeassistant.const", UnitOfSpeed=_Enum(), Platform=_Enum())
    _mod("homeassistant.core", Event=object, HomeAssistant=object,
         callback=lambda f: f)
    _mod("homeassistant.helpers")
    _mod("homeassistant.helpers.entity_platform", AddEntitiesCallback=object)
    _mod("homeassistant.helpers.event",
         async_track_state_change_event=_track_state,
         async_track_time_change=_track_time)
    _mod("homeassistant.helpers.update_coordinator",
         CoordinatorEntity=_CoordinatorEntity)
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(CC)]
    sys.modules[PKG] = pkg
    _mod(f"{PKG}.coordinator", SpotPriceCoordinator=object)
    for name in ("const", "sensor"):
        spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", CC / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{PKG}.{name}"] = mod
        spec.loader.exec_module(mod)
    yield sys.modules[f"{PKG}.sensor"]
    for k in [k for k in sys.modules if k.startswith(("homeassistant", PKG))]:
        del sys.modules[k]
    sys.modules.update(saved)


class _Entry:
    entry_id = "e1"

    def __init__(self, nordpool: str):
        self.data = {"nordpool_entity": nordpool}


@pytest.mark.parametrize("cls_name", ["SpotElectricityPriceSensor",
                                      "SpotElectricitySellingPriceSensor"])
def test_sensor_follows_the_nordpool_entity(sensor_mod, cls_name):
    CALLS["state"].clear(); CALLS["time"].clear()
    s = getattr(sensor_mod, cls_name)(object(), _Entry("nordpool_kwh_fi_eur_3_10_0255"), None)
    s.hass = object()
    asyncio.run(s.async_added_to_hass())
    assert s.added, "the coordinator entity's own setup must still run"
    # the bare object id is normalised, as the state lookup does
    assert CALLS["state"][0][0] == ["sensor.nordpool_kwh_fi_eur_3_10_0255"]
    assert CALLS["time"][0][0] == {"minute": 0, "second": 5}
    assert len(s.removers) == 2, "both listeners must be removed on unload"
    CALLS["state"][0][1](object())          # Nordpool publishes new prices
    CALLS["time"][0][1](None)               # top of the hour
    assert s.writes == 2


def test_only_the_hourly_tick_without_a_nordpool_entity(sensor_mod):
    CALLS["state"].clear(); CALLS["time"].clear()
    s = sensor_mod.SpotElectricityPriceSensor(object(), _Entry(""), None)
    s.hass = object()
    asyncio.run(s.async_added_to_hass())
    # The price then comes from the coordinator's rows, one per hour.
    assert CALLS["state"] == [] and len(CALLS["time"]) == 1 and len(s.removers) == 1
