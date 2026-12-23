"""Guard for docs/yaml_examples/spp_dashboard.yaml (Forecast, Cost by
duration, DtACI and SE1 term views).

The views promise to show only data Spot Price Predictor itself
provides, and never to splice the forecast onto published prices or to
clip prices at zero. These tests keep those promises true when the
integration's attribute names change.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
VIEWS = REPO / "docs" / "yaml_examples" / "spp_dashboard.yaml"
SRC = "\n".join(
    (REPO / "custom_components" / "spot_price_predictor" / f).read_text(encoding="utf-8")
    for f in ("coordinator.py", "sensor.py", "dtaci_integration.py"))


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
        names |= set(re.findall(r"CORRECTED = '(\w+)'", code))
        names |= set(re.findall(r"'(dk_\w+_eur_kwh)'", code))
        names |= set(re.findall(r"\bd\.(date)\b", code))
    assert names, "no fields found: the parser is out of date"
    missing = sorted(n for n in names if f'"{n}"' not in SRC)
    assert not missing, f"fields the integration does not produce: {missing}"


def test_cost_charts_prefer_the_bias_corrected_curve():
    """Every D(k) cost series reads the DtACI bias-corrected curve first and
    falls back to the raw one, so the chart shows what is planned on."""
    cost = [s for s in _series() if "FIELD = 'dk_" in s.get("data_generator", "")]
    assert len(cost) == 10, "expected 5 series in each of the two cost charts"
    for s in cost:
        code = s["data_generator"]
        field = re.search(r"FIELD = '(\w+)'", code)[1]
        corrected = field.replace("_eur_kwh", "_corrected_eur_kwh")
        assert f"CORRECTED = '{corrected}'" in code, s["name"]
        assert "d[CORRECTED] || d[FIELD]" in code, s["name"]
        assert "d[FIELD][" not in code, f"{s['name']} still plots the raw curve"


def test_no_clipping_and_no_splicing():
    raw = VIEWS.read_text(encoding="utf-8")
    assert "Math.max(0" not in raw            # negative prices stay visible
    for s in _series():
        code = s.get("data_generator", "")
        # a forecast series reads only forecast rows, never the published timeline
        if "forecast" in s["name"].lower():
            assert "timeline" not in code and "hass.states" not in code, s["name"]


def test_every_line_stops_where_its_data_ends():
    """apexcharts-card defaults to `extend_to: end`, drawing the last value
    flat to the end of the window: a price that does not exist."""
    for s in _series():
        if "data_generator" in s:
            assert s.get("extend_to") is False, s["name"]


def test_no_dashed_lines():
    for s in _series():
        assert "stroke_dash" not in s, s["name"]


def test_legends_show_no_end_of_window_values():
    """apexcharts-card's legend value defaults to the series' LAST point,
    a price at the end of the window that reads as current."""
    for s in _series():
        if "data_generator" in s:
            assert (s.get("show") or {}).get("legend_value") is False, s["name"]


# ── SE1 term view ──────────────────────────────────────────────────────

def _se1_markdown() -> str:
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(VIEWS.read_text(encoding="utf-8"))
    view = next(v for v in doc["views"] if v.get("title") == "SE1 term")
    stack = view["sections"][0]["cards"][0]["cards"]
    return next(c["content"] for c in stack if c["type"] == "markdown")


def _render_se1(se1_term, now_iso: str = "2026-12-27T12:00:00+00:00") -> str:
    jinja2 = pytest.importorskip("jinja2")
    from datetime import datetime
    env = jinja2.Environment(undefined=jinja2.StrictUndefined)
    env.globals.update(
        state_attr=lambda e, a: se1_term if a == "se1_term" else None,
        now=lambda: datetime.fromisoformat(now_iso),
        as_timestamp=lambda v: (v if isinstance(v, datetime)
                                else datetime.fromisoformat(v)).timestamp(),
    )
    return env.from_string(_se1_markdown()).render()


def _seg(change, hours=500):
    return {"hours": hours, "mae_without": 10.0, "mae_with": 10.0 * (1 + change / 100),
            "change_pct": change, "bias_without": 1.0, "bias_with": 0.5}


@pytest.mark.parametrize("se1_term", [
    None,                                              # attribute missing
    {"mode": "shadow", "applied": False, "reason": "no SE1 forecast",
     "score": None},                                   # never scored
    {"mode": "shadow", "applied": True, "reason": None,
     "score": {"since": "2026-11-29T06", "pending_days": 7,
               "all": {"hours": 0}, "top": {"hours": 0}}},   # nothing matured
])
def test_se1_view_renders_dashes_before_there_is_a_score(se1_term):
    out = _render_se1(se1_term)
    assert "None" not in out and "%%" not in out
    assert "❌" not in out and "✅ |\n| Top" not in out


def test_se1_view_shows_whether_the_term_helps():
    score = {"since": "2026-11-29T06", "pending_days": 7,
             "all": _seg(-4.1), "top": _seg(1.5),
             **{f"lead_day_{d}": _seg(-3.0, 100) for d in range(1, 8)}}
    out = _render_se1({"mode": "shadow", "applied": True, "reason": None, "score": score})
    assert "| 28 days | ✅ |" in out
    assert "| -4.1 % | ✅ |" in out and "| 1.5 % | ✅ |" in out
    early = _render_se1({"mode": "shadow", "applied": True, "reason": None,
                         "score": {**score, "top": _seg(2.6)}},
                        now_iso="2026-12-10T12:00:00+00:00")
    assert "| 11 days | ⏳ |" in early and "| 2.6 % | ❌ |" in early


def test_no_series_reads_an_attribute_from_history():
    """apexcharts-card takes `attribute:` values from recorded history, and
    Home Assistant does not record the forecast sensor's attributes (over
    the recorder's 16 KB limit), so such a series always shows N/A. Read
    attributes in a data_generator, which sees the current state."""
    for s in _series():
        assert "attribute" not in s, s["name"]
