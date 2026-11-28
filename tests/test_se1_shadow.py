"""v2.22.0: live score of the FI-SE1 term, and the issued SE1 row fields."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PKG = REPO / "custom_components" / "spot_price_predictor"
sys.path.insert(0, str(PKG))
import se1_shadow as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("_spp_known_prices", PKG / "known_prices.py")
kp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kp)

D0 = datetime(2026, 1, 10, tzinfo=timezone.utc)


def _key(h):
    return h.strftime("%Y-%m-%dT%H:00")


def _hours(origin, n=72):
    return [origin + timedelta(hours=i) for i in range(1, n + 1)]


def test_one_snapshot_per_day_from_06_utc():
    sc = S.Se1ShadowScore()
    h = _hours(D0.replace(hour=5))
    assert not sc.record(D0.replace(hour=5), [_key(x) for x in h], h, [50] * 72, [55] * 72, {})
    h = _hours(D0.replace(hour=6))
    assert sc.record(D0.replace(hour=6, minute=20), [_key(x) for x in h], h, [50] * 72, [55] * 72, {})
    assert not sc.record(D0.replace(hour=9), [_key(x) for x in h], h, [50] * 72, [55] * 72, {})
    assert len(sc.snapshots) == 1


def test_published_hours_are_not_kept_and_scoring_by_lead_and_top():
    sc = S.Se1ShadowScore()
    o = D0.replace(hour=6)
    h = _hours(o, 48)
    published_at_origin = {_key(x): 10.0 for x in h[:15]}            # through o + 15 h
    sc.record(o, [_key(x) for x in h], h, [100.0] * 48, [90.0] * 48, published_at_origin)
    snap = next(iter(sc.snapshots.values()))
    assert len(snap) == 33 and _key(h[15]) in snap and _key(h[14]) not in snap
    actual = {_key(x): (130.0 if i == 20 else 95.0) for i, x in enumerate(h)}
    assert sc.reconcile(actual) == 33
    s = sc.summary()
    assert s["all"]["hours"] == 33
    assert s["all"]["mae_without"] == pytest.approx((32 * 5 + 30) / 33, abs=0.01)
    assert s["all"]["mae_with"] == pytest.approx((32 * 5 + 40) / 33, abs=0.01)
    assert s["top"]["hours"] == 1 and s["top"]["change_pct"] == pytest.approx(100 * (40 / 30 - 1), abs=0.1)
    assert s["lead_day_1"]["hours"] + s["lead_day_2"]["hours"] == 33
    assert sc.reconcile(actual) == 0                                   # each hour scored once


def test_round_trip_and_prune():
    sc = S.Se1ShadowScore()
    o = D0.replace(hour=6)
    h = _hours(o, 30)
    sc.record(o, [_key(x) for x in h], h, [1.0] * 30, [2.0] * 30, {})
    sc.reconcile({_key(h[0]): 1.5})
    back = S.Se1ShadowScore.from_dict(json.loads(json.dumps(sc.to_dict())))
    assert back.summary() == sc.summary()
    back.prune(o + timedelta(days=S.KEEP_DAYS + 1))
    assert back.snapshots == {}
    assert S.Se1ShadowScore.from_dict({"schema_version": 99}).summary()["all"] == {"hours": 0}


def test_issued_ledger_keeps_se1_fields():
    led = kp.IssuedForecastLedger()
    vals = {"spot_eur_mwh": 40.0, "P5_eur_mwh": 1, "P25_eur_mwh": 2, "P50_eur_mwh": 3,
            "P75_eur_mwh": 4, "P95_eur_mwh": 5, "se1_eur_mwh": 55.0, "se1_weight": 0.6,
            "fi_with_se1_eur_mwh": 49.0, "fi_without_se1_eur_mwh": 40.0, "other": 9.0}
    led.record("2026-01-10T12:00", vals, "2026-01-10T06:00+00:00", {})
    got = led.get("2026-01-10T12:00")
    assert got["se1_weight"] == 0.6 and got["fi_with_se1_eur_mwh"] == 49.0 and "other" not in got
    assert set(kp.SE1_FIELDS) == {"se1_eur_mwh", "se1_weight", "fi_with_se1_eur_mwh", "fi_without_se1_eur_mwh"}
