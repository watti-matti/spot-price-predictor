"""v2.22.3: DtACI reports REALISED coverage, not the adaptive level.

Before v2.22.3 the diagnostics' `coverage` was 1 - alpha_eff, the level
the calibrator was aiming for, and the Lovelace card labelled it
"Realized". These tests pin the measured quantity and the card wording:
  * outcomes are recorded only once bands are live (after warm-up),
  * no figure before 7 recorded outcomes,
  * the figure equals the share of actuals inside the band held before
    each update,
  * state saved before v2.22.3 (no `hits`) still loads,
  * the card shows "–" instead of a number, and never calls the adaptive
    level "Realized".
"""
from __future__ import annotations

import importlib.util
import random
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_PKG = REPO / "custom_components" / "spot_price_predictor"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_load("custom_components.spot_price_predictor.bias_corrector", _PKG / "bias_corrector.py")
dtaci = _load("custom_components.spot_price_predictor.dtaci", _PKG / "dtaci.py")
dk = _load("custom_components.spot_price_predictor.dk_dtaci", _PKG / "dk_dtaci.py")


def test_no_outcome_recorded_before_warm_up():
    inst = dtaci.DtACI(min_warmup=5)
    for _ in range(5):
        inst.update(10.0, 11.0)
    assert len(inst.hits) == 0
    assert inst.realised_coverage() is None
    inst.update(10.0, 11.0)
    assert len(inst.hits) == 1


def test_realised_coverage_is_the_share_inside_the_band_held_before_update():
    rng = random.Random(3)
    inst = dtaci.DtACI(min_warmup=5, realised_window=1000)
    expected = []
    for _ in range(200):
        f = rng.gauss(0, 1)
        a = f + rng.gauss(0, 1)
        lo, _, hi = inst.predict_interval(f)
        warm = inst.n_updates >= inst.min_warmup and len(inst.score_window) > 0
        inst.update(f, a)
        if warm:
            expected.append(1.0 if lo <= a <= hi else 0.0)
    assert len(inst.hits) == len(expected)
    assert inst.realised_coverage() == pytest.approx(sum(expected) / len(expected))
    # the adaptive loop keeps realised coverage near the 90 % target
    assert 0.8 <= inst.realised_coverage() <= 0.97


def test_needs_seven_outcomes_and_keeps_a_rolling_window():
    inst = dtaci.DtACI(min_warmup=1, realised_window=30)
    inst.update(0.0, 1.0)                      # warm-up
    for i in range(6):
        inst.update(0.0, 1.0)
    assert len(inst.hits) == 6 and inst.realised_coverage() is None
    inst.update(0.0, 1.0)
    assert inst.realised_coverage() is not None
    for _ in range(100):
        inst.update(0.0, 1.0)
    assert len(inst.hits) == 30


def test_state_round_trip_and_pre_v2_22_3_state_loads():
    inst = dtaci.DtACI(min_warmup=2)
    for i in range(20):
        inst.update(float(i), float(i) + 0.5)
    d = inst.to_dict()
    back = dtaci.DtACI.from_dict(d)
    assert list(back.hits) == list(inst.hits)
    old = {k: v for k, v in d.items() if k not in ("hits", "realised_window")}
    legacy = dtaci.DtACI.from_dict(old)
    assert len(legacy.hits) == 0 and legacy.n_updates == inst.n_updates


def test_bundle_cold_start_reports_no_coverage_but_an_adaptive_level():
    diag = dk.DkDtACIBundle().diagnostics()
    assert diag["mean_coverage"] is None
    assert diag["n_coverage_instances"] == 0
    assert diag["mean_adaptive_level"] == pytest.approx(0.9)
    r = diag["per_k"]["cheap"][1]
    assert r["coverage"] is None and r["coverage_days"] == 0
    assert r["adaptive_level"] == pytest.approx(0.9)


def test_day_counts_start_with_the_first_live_band():
    """The per-k chart needs figures long before the percentage exists."""
    b = dk.DkDtACIBundle()
    flat = [50.0] * 24
    for day in range(1, 13):
        # Errors of 1 until the band is live, then one miss on day 8.
        f = [v + (100.0 if day == 8 else 1.0) for v in flat]
        b.update(f, f, flat, flat)
        r = b.diagnostics()["per_k"]["peak"][3]
        live = max(0, day - 5)
        assert r["coverage_days"] == live
        assert r["coverage_days_inside"] == live - (1 if day >= 8 else 0)
        assert (r["coverage"] is None) == (live < 7)
    assert r["coverage"] == pytest.approx(6 / 7, abs=1e-4)


# ---------------------------------------------------------------- the card
CARD = REPO / "docs" / "yaml_examples" / "spp_dashboard.yaml"


def _markdowns():
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(CARD.read_text(encoding="utf-8"))
    out = []

    def walk(c):
        if isinstance(c, dict):
            if c.get("type") == "markdown":
                out.append(c["content"])
            for v in c.values():
                walk(v)
        elif isinstance(c, list):
            for v in c:
                walk(v)
    # Only the DtACI view: the dashboard's other views read other sensors.
    walk([v for v in doc["views"] if v.get("title") == "DtACI"])
    assert out, "the DtACI view has no markdown cards"
    return out


def _render(tpl: str, attrs: dict) -> str:
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(undefined=jinja2.ChainableUndefined)
    env.globals["state_attr"] = lambda e, k: attrs.get(k)
    env.globals["states"] = lambda e: str(attrs.get("scored_days_state", "unknown"))
    # Home Assistant's own template globals and its `int` with a default.
    env.globals["as_datetime"] = datetime.fromisoformat
    env.globals["timedelta"] = timedelta
    return env.from_string(tpl).render()


def _attrs(diag):
    return {"dtaci_diagnostics": {"zones": {"fi": diag}},
            "dtaci_target_coverage": 0.9,
            "dtaci_fi_mean_coverage": diag["mean_coverage"],
            "dtaci_fi_coverage_instances": diag["n_coverage_instances"],
            "dtaci_fi_coverage_days": diag["min_coverage_days"],
            "dtaci_fi_mean_adaptive_level": diag["mean_adaptive_level"],
            "dtaci_fi_mean_width_eur_kwh": diag["mean_width"],
            "dtaci_fi_warm_instances": diag["n_warm_instances"],
            "dtaci_fi_total_instances": diag["n_total_instances"],
            "dtaci_warmup_status": "cold start (0/48 warm)",
            "dtaci_cold_started_at": "2026-12-08T21:14:47+00:00"}


def test_card_renders_a_dash_not_a_number_during_cold_start():
    text = "\n".join(_render(m, _attrs(dk.DkDtACIBundle().diagnostics())) for m in _markdowns())
    assert "| **Realized** | **collecting data** |" in text
    assert "Realised</b></td><td style=\"padding:6px; text-align:right;\"><b>90" not in text


def test_card_renders_measured_coverage_once_warm():
    rng = random.Random(5)
    b = dk.DkDtACIBundle()
    for _ in range(40):
        prices = sorted(rng.gauss(50, 15) for _ in range(24))
        c = [sum(prices[:k + 1]) / (k + 1) for k in range(24)]
        p = [sum(prices[::-1][:k + 1]) / (k + 1) for k in range(24)]
        b.update([v + rng.gauss(0, 2) for v in c], [v + rng.gauss(0, 2) for v in p], c, p)
    diag = b.diagnostics()
    assert diag["mean_coverage"] is not None
    text = "\n".join(_render(m, _attrs(diag)) for m in _markdowns())
    assert f"{round(diag['mean_coverage'] * 100, 1)} %" in text


def test_card_labels_only_measured_coverage_realized():
    """The card's "Realized" figure must be the measured coverage
    (dtaci_fi_mean_coverage since v2.22.3), never the adaptive level, and
    its maths must be guarded against the null it is during warm-up."""
    raw = CARD.read_text(encoding="utf-8")
    # The adaptive level is ~90 % at every k and is not a measurement, so it
    # is not charted; coverage is charted as day counts.
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(raw)
    view = next(v for v in doc["views"] if v.get("title") == "DtACI")

    def series(c):
        if isinstance(c, dict):
            if c.get("type") == "custom:apexcharts-card":
                yield from c["series"]
            for v in c.values():
                yield from series(v)
        elif isinstance(c, list):
            for v in c:
                yield from series(v)
    level = [s for s in series(view) if "adaptive_level" in s.get("data_generator", "")]
    assert not level
    counts = [s for s in series(view) if "coverage_days_inside" in s.get("data_generator", "")]
    assert [s["name"] for s in counts] == ["inside the band", "outside the band"] * 2
    for c in _markdowns():
        assert "adaptive_level" not in c
    for line in raw.splitlines():
        if "**Realized**" in line:
            assert "cov" in line and "is not none" in line, line
    assert 'dtaci_fi_mean_coverage") * 100' not in raw     # unguarded maths


def test_card_says_when_the_next_update_is_due():
    """v2.22.8: the header states the last scored day and the next one."""
    base = _attrs(dk.DkDtACIBundle().diagnostics())
    waiting = "\n".join(_render(m, {**base, "dtaci_min_n_updates": 0,
                                    "dtaci_pending_dates": ["2026-12-12"],
                                    "dtaci_next_update_date": "2026-12-12",
                                    "dtaci_last_scored_date": None})
                        for m in _markdowns())
    assert "last scored day none yet" in waiting
    assert "next update when 2026-12-12 begins" in waiting
    idle = "\n".join(_render(m, {**base, "dtaci_min_n_updates": 3,
                                 "dtaci_pending_dates": [],
                                 "dtaci_next_update_date": None,
                                 "dtaci_last_scored_date": "2026-12-14"})
                     for m in _markdowns())
    assert "updates so far 3" in idle and "last scored day 2026-12-14" in idle
    assert "tomorrow's is recorded at the first update before about 13:45" in idle


def _numeric(rule, value):
    """Home Assistant's numeric_state condition of a conditional card."""
    if value is None:                                    # unavailable
        return False
    return value > rule.get("above", -1e9) and value < rule.get("below", 1e9)


def _visible(value):
    """The DtACI view's cards that show at this many scored days."""
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(CARD.read_text(encoding="utf-8"))
    view = next(v for v in doc["views"] if v.get("title") == "DtACI")
    out = []
    for c in view["sections"][0]["cards"][0]["cards"][1:]:   # after the key figures
        if c["type"] == "conditional":
            rule, = c["conditions"]
            assert rule["condition"] == "numeric_state"
            assert rule["entity"] == "sensor.spot_price_predictor_dtaci_scored_days"
            if not _numeric(rule, value):
                continue
            c = c["card"]
        out.append(c["header"]["title"] if "header" in c else c["content"])
    return "\n".join(out)


def test_cards_are_hidden_until_they_have_data():
    """A card is shown exactly when the calibrator has something to put in
    it, and never as an empty or all-zero chart. The day each one appears
    is the date the collecting-data table announced from the start."""
    start = date(2026, 12, 23)
    b = dk.DkDtACIBundle()
    v = [float(i) for i in range(24)]
    announced: dict[str, set] = {}
    appeared: dict[str, str] = {}
    for n in range(0, 14):
        diag = b.diagnostics()
        r = diag["per_k"]["cheap"][12]
        band = b.predict_intervals(v, v)["cheap"]
        has_band = band["upper"][11] > band["lower"][11]
        scored = (start + timedelta(days=n - 1)).isoformat()
        shown = _visible(n)
        assert ("Band half-width" in shown) == has_band, n
        assert ("D(k) reconciliation" in shown) == has_band, n
        assert ("D_cheap(k): days" in shown) == (r["coverage_days"] > 0), n
        assert ("D_peak(k): days" in shown) == (r["coverage_days"] > 0), n
        assert ("Bias below is provisional" in shown) == (not r["bias_warm"]), n
        head = _render(_markdowns()[0], {
            **_attrs(diag), "dtaci_min_n_updates": n, "scored_days_state": n,
            "dtaci_next_update_date": (start + timedelta(days=n)).isoformat()})
        assert ("Collecting data" in head) == (diag["mean_coverage"] is None), n
        assert ("**Mean width** | **collecting data**" in head) == (not has_band), n
        assert "need SPP" not in head
        rows = dict(re.findall(r"^ *\| ([^|]+) \| \d+ of \d+ \| (\S+) \|$", head, re.M))
        for name, day in rows.items():
            announced.setdefault(name, set()).add(day)
        for name in set(announced) - set(rows) - set(appeared):
            appeared[name] = scored
        b.update(v, v, [x + n for x in v], [x + n for x in v])
    assert {k: {d} for k, d in appeared.items()} == announced
    assert sorted(appeared.values()) == ["2026-12-27", "2026-12-28", "2026-12-29", "2027-01-03"]


def test_no_chart_and_an_explanation_without_the_scored_days_sensor():
    """DtACI off, or an integration older than the dashboard."""
    shown = _visible(None)
    assert "days the actual price" not in shown and "half-width" not in shown
    text = _render(_markdowns()[0], {**_attrs(dk.DkDtACIBundle().diagnostics()),
                                     "dtaci_min_n_updates": 0})
    assert "The charts need SPP v2.23.1 or later" in text
    assert "0 of 5 | – |" in text                         # no recorded forecast, no date


def test_card_says_when_coverage_can_first_appear_agrees_with_the_sensor():
    """The table's last date is the sensor's dtaci_coverage_expected_date."""
    b = dk.DkDtACIBundle()
    v = [float(i) for i in range(24)]
    for n in range(3):
        b.update(v, v, [x + n for x in v], [x + n for x in v])
    text = _render(_markdowns()[0], {**_attrs(b.diagnostics()), "dtaci_min_n_updates": 3,
                                     "dtaci_next_update_date": "2026-12-26"})
    assert "| Realized coverage in % | 3 of 12 | 2027-01-03 |" in text
