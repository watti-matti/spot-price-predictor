"""SPP must work on a Home Assistant that is not the author's (v2.22.12).

A review found that the example dashboard's main chart failed without a
Nordpool sensor and PV selling, prices of exactly 0 were dropped, cents
were read as euros, services used an API Home Assistant has dropped, and
the PV estimate used the Finnish average weather instead of the roof's.
"""
from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from .test_nordpool_sensor_refresh import sensor_mod  # noqa: F401 (fixture)

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"
UTC = timezone.utc
NOW = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)


def _hass(**attrs):
    state = attrs.pop("state", "0.05")
    return NS(states=NS(get=lambda e: NS(state=state, attributes=attrs)))


def _raw(*values):
    return [{"start": NOW + timedelta(hours=i), "value": v} for i, v in enumerate(values)]


def _coord(**data):
    rows = [{"timestamp": (NOW + timedelta(hours=i)).isoformat(),
             "published_spot_eur_mwh": 40.0 + i, "pv_power_w": 1500 + i}
            for i in range(3)]
    rows.append({"timestamp": (NOW + timedelta(hours=3)).isoformat()})   # not published
    return NS(data={"forecast": rows, **data})


def _sensor(mod, cls, hass, coord=None, **options):
    return getattr(mod, cls)(coord or _coord(), NS(entry_id="e", data=options), hass)


# ── published prices ───────────────────────────────────────────────

def test_zero_and_negative_prices_are_kept(sensor_mod):
    rows = sensor_mod._process_nordpool_data(_hass(raw_today=_raw(0.05, 0.0, -0.01)), "x")
    assert [r["price_eur_kwh"] for r in rows] == [0.05, 0.0, -0.01]


@pytest.mark.parametrize("attrs,value", [
    ({"unit_of_measurement": "EUR/kWh", "currency": "EUR"}, 0.05),
    ({"unit_of_measurement": "€/kWh"}, 0.05),
    ({"unit_of_measurement": "c/kWh", "currency": "EUR"}, 5.0),
    ({"unit_of_measurement": "EUR/kWh", "price_in_cents": True}, 5.0),
    ({"unit_of_measurement": "EUR/MWh"}, 50.0),
    ({}, 0.05),
])
def test_every_nordpool_unit_becomes_eur_per_kwh(sensor_mod, attrs, value):
    rows = sensor_mod._process_nordpool_data(_hass(raw_today=_raw(value), **attrs), "x")
    assert rows[0]["price_eur_kwh"] == pytest.approx(0.05)


def test_vat_in_the_nordpool_sensor_is_not_added_twice(sensor_mod):
    plain = _sensor(sensor_mod, "SpotElectricityPriceSensor",
                    _hass(raw_today=_raw(0.05)), nordpool_entity="n")
    vat = _sensor(sensor_mod, "SpotElectricityPriceSensor",
                  _hass(raw_today=_raw(0.05 * 1.255), state=str(0.05 * 1.255)),
                  nordpool_entity="n", nordpool_includes_vat=True)
    assert (vat.extra_state_attributes["timeline"][0]["price_eur_kwh"]
            == pytest.approx(plain.extra_state_attributes["timeline"][0]["price_eur_kwh"]))
    assert vat.native_value == pytest.approx(plain.native_value)


@pytest.mark.parametrize("hass,options", [
    (NS(states=NS(get=lambda e: None)), {}),                          # none set
    (_hass(unit_of_measurement="EUR/kWh"), {"nordpool_entity": "n"}),  # no price list
    (_hass(raw_today=_raw(0.5), currency="SEK", state="0.5"),
     {"nordpool_entity": "n"}),                                       # not euros
])
def test_own_published_prices_when_nordpool_has_none(sensor_mod, hass, options):
    s = _sensor(sensor_mod, "SpotElectricityPriceSensor", hass, **options)
    a = s.extra_state_attributes
    assert a["source_entity"] == "spot_price_predictor"
    assert len(a["timeline"]) == 3, "an unpublished hour must not appear as published"
    assert s.native_value is not None


def test_selling_price_is_empty_until_enabled(sensor_mod):
    hass = _hass(raw_today=_raw(0.05))
    off = _sensor(sensor_mod, "SpotElectricitySellingPriceSensor", hass, nordpool_entity="n")
    assert off.native_value is None and off.extra_state_attributes["timeline"] == []
    on = _sensor(sensor_mod, "SpotElectricitySellingPriceSensor", hass,
                 nordpool_entity="n", enable_pv_selling=True)
    assert on.native_value == pytest.approx(0.048)


def test_default_install_creates_every_entity_the_dashboards_read(sensor_mod):
    made = []
    entry = NS(entry_id="e", data={})
    hass = NS(data={sensor_mod.DOMAIN: {"e": _coord()}})
    asyncio.run(sensor_mod.async_setup_entry(hass, entry, made.extend))
    ids = {"sensor.spot_price_predictor_" + e._attr_name.lower().replace(" ", "_")
           for e in made}
    for f in ("docs/yaml_examples/spp_dashboard.yaml", "ha_dashboard.yaml"):
        used = set(re.findall(r"sensor\.spot_price_predictor_\w+",
                              (REPO / f).read_text(encoding="utf-8")))
        assert used and used <= ids, (f, used - ids)


# ── household PV power ─────────────────────────────────────────────

def test_pv_power_sensor_is_available_only_with_pv(sensor_mod):
    mk = lambda c: sensor_mod.PvPowerForecastSensor(c, NS(entry_id="e", data={}))
    with_pv = mk(_coord(pv_enabled=True))
    assert with_pv.available and with_pv.native_value == 1500
    assert not mk(_coord(pv_enabled=False)).available
    assert not mk(NS(data=None)).available


def _pv_forecast(external, capacity, home=None, n=72, start=datetime(2026, 6, 1, tzinfo=UTC)):
    """Runs the real `_compute_pv_forecast`, cut out of the coordinator
    (which needs Home Assistant to import)."""
    tree = ast.parse((CC / "coordinator.py").read_text(encoding="utf-8"))
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef))
    fn = next(x for x in cls.body if getattr(x, "name", "") == "_compute_pv_forecast")
    spec = importlib.util.spec_from_file_location("pv_estimate_portable", CC / "pv_estimate.py")
    pv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pv)
    ns = {"datetime": datetime, "timedelta": timedelta, "timezone": UTC and timezone,
          "Any": object, "estimate_pv_kwh_per_hour": pv.estimate_pv_kwh_per_hour}
    exec(compile(ast.Module([fn], []), "coordinator", "exec"), ns)
    me = NS(_pv_enabled=True, _home_irradiance=home or {}, pv_capacity_kwp=capacity,
            pv_tilt_deg=30.0, pv_azimuth_deg=90.0, pv_efficiency=0.85,
            _read_external_pv_forecast=lambda: external,
            _local_date_str=lambda ts: ts.strftime("%Y-%m-%d"),
            _apply_pv_nowcast=lambda out, s: out)
    weather = [{"solar_weighted": 500.0 if 4 <= i % 24 <= 18 else 0.0} for i in range(n)]
    return ns["_compute_pv_forecast"](me, weather, n, start), me._pv_known


def test_days_the_external_forecast_does_not_cover_are_not_zero():
    start = datetime(2026, 6, 1, tzinfo=UTC)
    external = {start + timedelta(hours=h): 2.0 for h in range(6, 18)}     # day 1 only
    out, known = _pv_forecast(external, capacity=0.0)
    assert out[12] == 2.0 and out[2] == 0.0
    assert all(known[:24]) and not any(known[24:]), "a missing day is unknown, not zero"
    out, known = _pv_forecast(external, capacity=5.0)
    assert all(known) and out[12] == 2.0 and out[36] > 0.0, "the estimate fills later days"


def test_estimate_uses_home_irradiance_without_a_second_correction():
    start = datetime(2026, 6, 1, tzinfo=UTC)
    home = {start + timedelta(hours=h): 800.0 for h in range(24)}
    out, _ = _pv_forecast(None, capacity=5.0, home=home, n=48)
    assert out[12] == pytest.approx(0.8 * 5.0 * 0.85)       # already on the panel plane
    assert 0.0 < out[36] < 0.5 * 5.0 * 0.85                 # national value, corrected


def test_home_irradiance_request():
    src = (CC / "api_client.py").read_text(encoding="utf-8")
    fn = next(x for x in ast.walk(ast.parse(src))
              if getattr(x, "name", "") == "fetch_home_irradiance")
    seen = {}

    class _Resp:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        def raise_for_status(self): pass
        async def json(self):
            return {"hourly": {"time": ["2026-06-01T10:00", "2026-06-01T11:00"],
                               "global_tilted_irradiance": [400.0, None]}}

    def get(url, params):
        seen.update(params)
        return _Resp()
    ns = {"datetime": datetime, "timedelta": timedelta, "timezone": timezone,
          "API_OPENMETEO_FORECAST": "u"}
    exec(compile(ast.Module([fn], []), "api", "exec"), ns)
    out = asyncio.run(ns["fetch_home_irradiance"](
        NS(_session=NS(get=get)), 61.23456, 24.98765, 30, 90))
    assert (seen["latitude"], seen["longitude"]) == (61.2, 25.0), "home address leaked"
    assert seen["azimuth"] == -90.0                          # east, counted from south
    assert out == {datetime(2026, 6, 1, 9, tzinfo=UTC): 400.0}   # mean of 09-10


# ── the package itself ─────────────────────────────────────────────

def test_runtime_uses_only_declared_packages():
    manifest = json.loads((CC / "manifest.json").read_text(encoding="utf-8"))
    declared = {re.split(r"[<>=]", r)[0] for r in manifest["requirements"]}
    allowed = declared | set(sys.stdlib_module_names) | {"homeassistant", "voluptuous", "aiohttp"}
    own = {p.stem for p in CC.glob("*.py")}
    for path in CC.glob("*.py"):
        if path.name == "retrain.py":        # training only, full checkout
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom)
                     and node.level == 0 else [])
            for n in names:
                assert n.split(".")[0] in allowed | own, f"{path.name} imports {n}"


def test_no_removed_home_assistant_api():
    for path in CC.glob("*.py"):
        assert "hass.components" not in path.read_text(encoding="utf-8"), path.name


def test_device_version_is_the_manifest_version(sensor_mod):
    manifest = json.loads((CC / "manifest.json").read_text(encoding="utf-8"))
    info = sensor_mod._device_info(NS(entry_id="e"))
    assert info["sw_version"] == manifest["version"]


def test_retraining_is_refused_without_the_training_code(tmp_path):
    from .test_retrain import retrain
    assert retrain.training_code_available(REPO)
    assert not retrain.training_code_available(tmp_path)


def test_every_setting_has_a_label():
    keys = set(re.findall(r'^(CONF_\w+)\s*=\s*"(\w+)"', (CC / "const.py").read_text(encoding="utf-8"), re.M))
    keys = dict(keys)
    flow = (CC / "config_flow.py").read_text(encoding="utf-8")
    opts = flow[flow.index("class SpotPriceOptionsFlow"):]
    pat = r"vol\.(?:Optional|Required)\(\s*(CONF_\w+)"
    for f in ("strings.json", "translations/en.json", "translations/fi.json"):
        j = json.loads((CC / f).read_text(encoding="utf-8"))
        setup = {k for s in j["config"]["step"].values() for k in s["data"]}
        assert {keys[c] for c in re.findall(pat, flow)} - {"se1_term"} <= setup, f
        assert {keys[c] for c in re.findall(pat, opts)} <= set(j["options"]["step"]["init"]["data"]), f


def test_solar_chart_switches_to_own_pv_power_in_watts():
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load((REPO / "docs/yaml_examples/spp_dashboard.yaml").read_text(encoding="utf-8"))
    cards = [c for c in doc["views"][0]["cards"][0]["cards"] if c["type"] == "conditional"]
    assert len(cards) == 2
    rules = [c["conditions"][0] for c in cards]
    assert rules[0]["entity"] == rules[1]["entity"] == "sensor.spot_price_predictor_pv_power_forecast"
    assert rules[0]["state_not"] == rules[1]["state"] == ["unavailable", "unknown"]
    own, finland = (c["card"]["series"][1] for c in cards)
    assert own["unit"] == "W" and "f.pv_power_w" in own["data_generator"]
    assert finland["unit"] == "W/m²" and "f.solar" in finland["data_generator"]
