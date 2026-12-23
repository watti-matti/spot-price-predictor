"""DtACI must not lose a day's update to a Home Assistant restart.

The D(k) forecast for day D can only be recorded honestly BEFORE D's
prices are published (v2.20.2 issue-time discipline). Until v2.22.5 the
recorded forecasts lived only in memory, so a restart between publication
(~13:45 Finnish time on D-1) and the first cycle on D lost the forecast,
and D was never fed to the bundle: bias and coverage stopped advancing.

These tests run the coordinator's own DtACI methods (taken from its
source; the coordinator itself needs Home Assistant to import) on a fake
coordinator across a simulated restart.
"""
from __future__ import annotations

import ast
import json
import logging
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .test_dtaci_ui_wiring import _PKG, _synth_dk, integration

_METHODS = ("_dtaci_init_bundles", "_dtaci_record_forecasts",
            "_dtaci_reconcile_actuals", "_dtaci_save", "_dtaci_update_status")


def _coordinator_methods() -> dict[str, Any]:
    src = (_PKG / "coordinator.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and any(
                   isinstance(m, ast.FunctionDef) and m.name == _METHODS[0]
                   for m in n.body))
    funcs = [m for m in cls.body
             if isinstance(m, ast.FunctionDef) and m.name in _METHODS]
    assert {f.name for f in funcs} == set(_METHODS)
    for f in funcs:
        f.decorator_list = []
    module = ast.Module(body=funcs, type_ignores=[])
    namespace: dict[str, Any] = {
        # Relative imports resolve to the modules test_dtaci_ui_wiring
        # registered in sys.modules.
        "__package__": "custom_components.spot_price_predictor",
        "__name__": "custom_components.spot_price_predictor.coordinator",
        "Any": Any, "Path": Path, "datetime": datetime,
        "timedelta": timedelta, "timezone": timezone,
        "DOMAIN": "spot_price_predictor", "DTACI_ZONES": ("fi",),
        "DTACI_TARGET_COVERAGE": 0.9,
        "_kp": SimpleNamespace(CALIBRATION_PROTOCOL="test-protocol"),
        "_LOGGER": logging.getLogger("test_dtaci_pending_restart"),
    }
    exec(compile(module, str(_PKG / "coordinator.py"), "exec"), namespace)
    return {name: namespace[name] for name in _METHODS}


M = _coordinator_methods()


def _start(config_dir: Path, published: set[str], model: str = "model-a"):
    """A freshly started coordinator: empty memory, state on disk."""
    c = SimpleNamespace(
        hass=SimpleNamespace(config=SimpleNamespace(
            path=lambda *p: str(config_dir.joinpath(*p)))),
        _pipeline=SimpleNamespace(
            model_fingerprint=model,
            calibration_keys={model.removesuffix("+se1"),
                              model.removesuffix("+se1") + "+se1"} if model else None),
        _published_local_dates=set(published),
        _dk_forecast_history={}, _dk_reconciled_dates=set(),
        _dtaci_bundles={}, _dtaci_state_dir=None,
        _dtaci_cold_started_at=None,
    )
    M["_dtaci_init_bundles"](c)
    assert c._dtaci_bundles, "bundle init failed"
    return c


def _entry(date_str: str, source: str, cheap, peak) -> dict[str, Any]:
    return {"date": date_str, "source": source,
            "dk_cheap_eur_kwh": list(cheap), "dk_peak_eur_kwh": list(peak)}


def _updates(c) -> int:
    return c._dtaci_bundles["fi"].instances["cheap_4"].n_updates


def _day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def test_restart_after_publication_still_scores_the_day(tmp_path: Path):
    rng = random.Random(1)
    day = _day()
    fc_cheap, fc_peak = _synth_dk(rng)
    ac_cheap, ac_peak = _synth_dk(rng, base=0.12)

    # D-1 morning: the forecast for D is recorded and saved.
    before = _start(tmp_path, published=set())
    M["_dtaci_record_forecasts"](before, [_entry(day, "forecast", fc_cheap, fc_peak)])
    M["_dtaci_save"](before)

    # Restart after publication: D is published, so it cannot be recorded
    # again; the saved forecast must be what scores it.
    after = _start(tmp_path, published={day})
    M["_dtaci_record_forecasts"](after, [_entry(day, "forecast", ac_cheap, ac_peak)])
    assert after._dk_forecast_history[day]["fi"]["cheap"] == fc_cheap, (
        "the pre-publication forecast must survive the restart unchanged")
    n = M["_dtaci_reconcile_actuals"](after, [_entry(day, "actual", ac_cheap, ac_peak)])
    assert n == 1 and _updates(after) == 1, "the day after a restart was not scored"
    M["_dtaci_save"](after)

    # A further restart must not feed the same day twice.
    again = _start(tmp_path, published={day})
    assert _updates(again) == 1
    n = M["_dtaci_reconcile_actuals"](again, [_entry(day, "actual", ac_cheap, ac_peak)])
    assert n == 0 and _updates(again) == 1, "a day was fed twice after a restart"


def test_pending_forecasts_are_dropped_when_the_model_changes(tmp_path: Path):
    """Forecasts issued by the previous model would teach the fresh
    bundles that model's error."""
    rng = random.Random(2)
    day = _day()
    fc_cheap, fc_peak = _synth_dk(rng)
    old = _start(tmp_path, published=set(), model="model-a")
    M["_dtaci_record_forecasts"](old, [_entry(day, "forecast", fc_cheap, fc_peak)])
    M["_dtaci_save"](old)

    new = _start(tmp_path, published={day}, model="model-b")
    assert new._dk_forecast_history == {}
    ac_cheap, ac_peak = _synth_dk(rng)
    assert M["_dtaci_reconcile_actuals"](
        new, [_entry(day, "actual", ac_cheap, ac_peak)]) == 0


def test_pending_state_is_not_removed_by_the_stale_zone_cleanup(tmp_path: Path):
    _start(tmp_path, published=set())
    state_dir = tmp_path / ".storage" / "spot_price_predictor_dtaci"
    assert not Path(integration.PENDING_STATE_FILE).match(integration.BUNDLE_STATE_GLOB)
    c = _start(tmp_path, published=set())
    M["_dtaci_save"](c)
    assert (state_dir / integration.PENDING_STATE_FILE).exists()
    _start(tmp_path, published=set())
    assert (state_dir / integration.PENDING_STATE_FILE).exists()


def test_old_reconciled_keys_are_pruned(tmp_path: Path):
    c = _start(tmp_path, published=set())
    old = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
    c._dk_reconciled_dates = {("fi", old), ("fi", _day())}
    M["_dtaci_record_forecasts"](c, [])
    assert c._dk_reconciled_dates == {("fi", _day())}


def test_unreadable_pending_state_starts_empty(tmp_path: Path):
    path = tmp_path / integration.PENDING_STATE_FILE
    path.write_text("{not json", encoding="utf-8")
    assert integration.load_pending(path) == ({}, set())
    path.write_text(json.dumps({"forecasts": {"2026-12-10": {"fi": {
        "cheap": [0.1] * 3, "peak": [0.2] * 3}}}}), encoding="utf-8")
    assert integration.load_pending(path) == ({}, set()), "short arrays must be dropped"


def test_update_status_reports_pending_and_scored_days(tmp_path: Path):
    """v2.22.8: the card says when the next update is due."""
    rng = random.Random(3)
    day = _day()
    fc_cheap, fc_peak = _synth_dk(rng)
    c = _start(tmp_path, published=set())
    assert M["_dtaci_update_status"](c) == {
        "pending_dates": [], "next_update_date": None,
        "last_scored_date": None, "scored_days": 0}

    M["_dtaci_record_forecasts"](c, [_entry(day, "forecast", fc_cheap, fc_peak)])
    M["_dtaci_save"](c)
    after = _start(tmp_path, published={day})
    status = M["_dtaci_update_status"](after)
    assert status["pending_dates"] == [day] and status["next_update_date"] == day

    ac_cheap, ac_peak = _synth_dk(rng)
    M["_dtaci_reconcile_actuals"](after, [_entry(day, "actual", ac_cheap, ac_peak)])
    status = M["_dtaci_update_status"](after)
    assert status == {"pending_dates": [], "next_update_date": None,
                      "last_scored_date": day, "scored_days": 1}


def test_an_unknown_model_neither_resets_nor_teaches(tmp_path: Path):
    """The model's files could not be read at this start."""
    rng = random.Random(4)
    day = _day()
    cheap, peak = _synth_dk(rng)
    before = _start(tmp_path, published=set())
    M["_dtaci_record_forecasts"](before, [_entry(day, "forecast", cheap, peak)])
    M["_dtaci_reconcile_actuals"](before, [_entry(day, "actual", cheap, peak)])
    M["_dtaci_save"](before)

    broken = _start(tmp_path, published=set(), model=None)
    assert _updates(broken) == 1
    later = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
    M["_dtaci_record_forecasts"](broken, [_entry(later, "forecast", cheap, peak)])
    assert later not in broken._dk_forecast_history
    M["_dtaci_save"](broken)

    assert _updates(_start(tmp_path, published=set())) == 1


def test_switching_the_se1_term_back_restores_the_scored_days(tmp_path: Path):
    rng = random.Random(5)
    day = _day()
    cheap, peak = _synth_dk(rng)

    def score(c, n):
        for i in range(n):
            c._dk_reconciled_dates.clear()
            M["_dtaci_record_forecasts"](c, [_entry(day, "forecast", cheap, peak)])
            M["_dtaci_reconcile_actuals"](c, [_entry(day, "actual", cheap, peak)])
        M["_dtaci_save"](c)
    shadow = _start(tmp_path, published=set())
    assert shadow._dtaci_cold_started_at is None
    score(shadow, 5)

    on = _start(tmp_path, published=set(), model="model-a+se1")
    assert _updates(on) == 0 and on._dtaci_cold_started_at and not on._dk_reconciled_dates
    score(on, 2)

    back = _start(tmp_path, published=set())
    assert _updates(back) == 5 and back._dtaci_cold_started_at is None
    assert ("fi", day) in back._dk_reconciled_dates
    again = _start(tmp_path, published=set(), model="model-a+se1")
    assert _updates(again) == 2
    assert again._dtaci_cold_started_at == on._dtaci_cold_started_at

    # A new model starts all of them again.
    assert _updates(_start(tmp_path, published=set(), model="model-b")) == 0
    assert _updates(_start(tmp_path, published=set())) == 0
