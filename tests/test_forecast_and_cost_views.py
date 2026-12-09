"""Guard for docs/yaml_examples/forecast_and_cost_views.yaml.

The two views promise to show only data Spot Price Predictor itself
provides, and never to splice the forecast onto published prices or to
clip prices at zero. These tests keep those promises true when the
integration's attribute names change.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
VIEWS = REPO / "docs" / "yaml_examples" / "forecast_and_cost_views.yaml"
SRC = "\n".join(
    (REPO / "custom_components" / "spot_price_predictor" / f).read_text(encoding="utf-8")
    for f in ("coordinator.py", "sensor.py"))


def _series():
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(VIEWS.read_text(encoding="utf-8"))
    out = []

    def walk(c):
        if isinstance(c, dict):
            if c.get("type") == "custom:apexcharts-card":
                out.extend(c["series"])
            for v in c.values():
                walk(v)
        elif isinstance(c, list):
            for v in c:
                walk(v)
    walk(doc)
    return out


def test_every_entity_is_spot_price_predictor():
    for s in _series():
        assert s["entity"].startswith("sensor.spot_price_predictor_"), s["entity"]


def test_every_field_read_is_produced_by_the_integration():
    names = set()
    for s in _series():
        if "attribute" in s:
            names.add(s["attribute"])
        code = s.get("data_generator", "")
        names |= set(re.findall(r"entity\.attributes\.(\w+)", code))
        names |= set(re.findall(r"\bf\.(\w+)", code))
        names |= set(re.findall(r"\bt\.(\w+)", code))
        names |= set(re.findall(r"FIELD = '(\w+)'", code))
        names |= set(re.findall(r"\bd\.(date)\b", code))
    assert names, "no fields found: the parser is out of date"
    missing = sorted(n for n in names if f'"{n}"' not in SRC)
    assert not missing, f"fields the integration does not produce: {missing}"


def test_no_clipping_and_no_splicing():
    raw = VIEWS.read_text(encoding="utf-8")
    assert "Math.max(0" not in raw            # negative prices stay visible
    for s in _series():
        code = s.get("data_generator", "")
        # a forecast series reads only forecast rows, never the published timeline
        if "forecast" in s["name"].lower():
            assert "timeline" not in code and "hass.states" not in code, s["name"]
