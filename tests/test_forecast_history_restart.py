"""The rolling forecast history must survive a Home Assistant restart.

It holds the last 24 h of forecast rows. Until v2.22.6 it lived only in
memory, so after a restart the published forecast began at the restart
instead of at the start of the day, and today's PV-aware D(k) (which needs
today's elapsed hours) was missing, leaving the PV cost chart a day short.

The coordinator needs Home Assistant to import, so these tests run its
own methods, taken from its source, on a fake coordinator.
"""
from __future__ import annotations

import ast
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_PKG = Path(__file__).parent.parent / "custom_components" / "spot_price_predictor"
_METHODS = ("_issued_init", "_forecast_history_save")


class _Stub:
    @classmethod
    def from_dict(cls, raw):
        return cls()


def _methods() -> dict[str, Any]:
    tree = ast.parse((_PKG / "coordinator.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and any(
        isinstance(m, ast.FunctionDef) and m.name == _METHODS[0] for m in n.body))
    funcs = [m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name in _METHODS]
    assert {f.name for f in funcs} == set(_METHODS)
    ns: dict[str, Any] = {
        "Any": Any, "Path": Path, "json": json, "datetime": datetime,
        "timedelta": timedelta, "timezone": timezone,
        "DOMAIN": "spot_price_predictor",
        "_kp": SimpleNamespace(IssuedForecastLedger=_Stub),
        "_se1s": SimpleNamespace(Se1ShadowScore=_Stub),
        "_LOGGER": logging.getLogger("test_forecast_history_restart"),
    }
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "coordinator.py", "exec"), ns)
    return {n: ns[n] for n in _METHODS}


M = _methods()


def _start(config_dir: Path):
    c = SimpleNamespace(
        hass=SimpleNamespace(config=SimpleNamespace(
            path=lambda *p: str(config_dir.joinpath(*p)))),
        _issued=None, _issued_path=None, _se1_shadow=None, _se1_shadow_path=None,
        _forecast_history={}, _forecast_history_path=None,
    )
    M["_issued_init"](c)
    return c


def _row(ts: datetime, **extra) -> dict[str, Any]:
    return {"timestamp": ts.isoformat(), "consumer_eur_kwh": 0.1, **extra}


def test_history_survives_a_restart(tmp_path: Path):
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    before = _start(tmp_path)
    rows = [_row(now - timedelta(hours=h), forecast_origin="issued",
                 published_consumer_eur_kwh=0.12) for h in range(1, 13)]
    before._forecast_history = {r["timestamp"]: r for r in rows}
    M["_forecast_history_save"](before)

    after = _start(tmp_path)
    assert sorted(after._forecast_history) == sorted(r["timestamp"] for r in rows)
    first = after._forecast_history[rows[-1]["timestamp"]]
    assert first["forecast_origin"] == "issued", "the issued forecast must be kept as issued"


def test_rows_older_than_24_hours_are_not_loaded(tmp_path: Path):
    now = datetime.now(timezone.utc)
    c = _start(tmp_path)
    old, recent = _row(now - timedelta(hours=30)), _row(now - timedelta(hours=2))
    c._forecast_history = {r["timestamp"]: r for r in (old, recent)}
    M["_forecast_history_save"](c)
    assert list(_start(tmp_path)._forecast_history) == [recent["timestamp"]]


def test_unreadable_history_starts_empty(tmp_path: Path):
    storage = tmp_path / ".storage"
    storage.mkdir()
    (storage / "spot_price_predictor_forecast_history.json").write_text(
        "{not json", encoding="utf-8")
    assert _start(tmp_path)._forecast_history == {}
