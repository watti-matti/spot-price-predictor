"""v2.20.2: published prices are shown as published, the L3 AR term is
anchored on the last known hour, and the calibrators learn only from
forecasts made before the answer was known.

Before this release:
  * the AR anchor was the error of the LAST reconciled hour, which once
    tomorrow's prices were published was tomorrow 23:00, but its decay was
    counted from the first forecast hour. Tomorrow's realised error was
    blended into every hour before it, the known window included;
  * DtACI and the per-lead verifier overwrote each day's stored forecast on
    every cycle until the day turned into today, so they kept, and scored,
    a forecast made after that day's prices were published;
  * the bias corrector learned from the AR-inclusive forecast.
"""
from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from .test_pipeline import pipeline_mod

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"
LEGACY = REPO / "tests" / "fixtures" / "v2_17_1"

_spec = importlib.util.spec_from_file_location("known_prices", CC / "known_prices.py")
kp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kp)


def _ts(start: datetime, n: int) -> np.ndarray:
    return np.array([(start + timedelta(hours=h)).replace(tzinfo=None)
                     for h in range(n)], dtype="datetime64[ns]")


def _run(p, ts):
    n = len(ts)
    return p.compute_forecast(ts, np.full(n, 6.0), np.zeros(n), np.full(n, 5.0),
                              enable_fan_chart=False)


# ── known_prices ───────────────────────────────────────────────────

def test_published_prices_average_quarter_hours_into_the_hour():
    rows = [{"timestamp": f"2026-11-08T12:{m:02d}:00+00:00", "price_eur_mwh": v}
            for m, v in ((0, 10.0), (15, 20.0), (30, 30.0), (45, 40.0))]
    rows += [{"timestamp": "2026-11-08T13:00:00Z", "price_eur_mwh": 50.0},
             {"timestamp": "bad", "price_eur_mwh": 1.0},
             {"timestamp": "2026-11-08T14:00:00Z", "price_eur_mwh": None}]
    got = kp.published_by_hour(rows)
    assert got == {"2026-11-08T12:00": 25.0, "2026-11-08T13:00": 50.0}
    assert kp.known_until(got) == datetime(2026, 11, 8, 13, tzinfo=timezone.utc)
    assert kp.known_until({}) is None


# ── L3 AR anchoring ────────────────────────────────────────────────

def test_ar_is_counted_from_the_anchor_hour_and_zero_before_it(tmp_path):
    p = pipeline_mod.Pipeline(LEGACY, tmp_path / "s")
    now = datetime(2026, 11, 8, 14, tzinfo=timezone.utc)
    anchor = now + timedelta(hours=10)                 # last published hour
    hrs = _ts(anchor - timedelta(hours=2), 3)          # anchor is the latest
    p.update_with_actuals(np.array([50.0, 50.0, 50.0]), np.array([50.0, 50.0, 70.0]),
                          timestamps=hrs)
    out = _run(p, _ts(now + timedelta(hours=1), 30))
    ar = out["ar_eur_mwh"]
    h = np.arange(1, 31) - 10                          # hours after the anchor
    assert (ar[h <= 0] == 0).all(), "known hours must carry no AR term"
    np.testing.assert_allclose(ar[h > 0], p._ar1_phi ** h[h > 0] * 20.0)


def test_the_anchor_is_the_latest_hour_not_the_last_element(tmp_path):
    p = pipeline_mod.Pipeline(LEGACY, tmp_path / "s")
    t0 = datetime(2026, 11, 8, 10, tzinfo=timezone.utc)
    hrs = _ts(t0, 3)[[2, 0, 1]]                        # latest hour first
    p.update_with_actuals(np.array([40.0, 40.0, 40.0]), np.array([55.0, 41.0, 42.0]),
                          timestamps=hrs)
    assert p._last_eta == pytest.approx(15.0)
    assert p._last_eta_ts == np.datetime64("2026-11-08T12:00:00")


def test_the_anchor_error_excludes_the_bias_correction(tmp_path):
    p = pipeline_mod.Pipeline(LEGACY, tmp_path / "s")
    start = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
    for d in range(20):        # warm the 12 UTC bin (+8 bias); a fresh install gates 14 updates
        t = _ts(start + timedelta(days=d), 1)
        p.update_with_actuals(np.array([40.0]), np.array([48.0]), timestamps=t)
    bias = p._bias.bias_estimate if hasattr(p._bias, "bias_estimate") else None
    t = _ts(start + timedelta(days=20), 1)
    p.update_with_actuals(np.array([40.0]), np.array([58.0]), timestamps=t)
    corrected = p._bias.correct(40.0, 12)
    assert p._last_eta == pytest.approx(58.0 - corrected)
    assert p._last_eta < 18.0, "the structural +8 must not be carried by AR"
    assert bias is not None


def test_model_only_mean_excludes_the_ar_term(tmp_path):
    p = pipeline_mod.Pipeline(LEGACY, tmp_path / "s")
    now = datetime(2026, 11, 8, 14, tzinfo=timezone.utc)
    p.update_with_actuals(np.array([60.0]), np.array([90.0]),
                          timestamps=_ts(now, 1))
    out = _run(p, _ts(now + timedelta(hours=1), 24))
    assert np.abs(out["ar_eur_mwh"]).max() > 1.0
    diff = out["mean_uncorrected_eur_mwh"] - out["mean_model_eur_mwh"]
    big = out["mean_model_eur_mwh"] > 10.0             # floor inactive
    np.testing.assert_allclose(diff[big], out["ar_eur_mwh"][big], atol=1e-6)


def test_without_timestamps_the_previous_ar_behaviour_is_kept(tmp_path):
    p = pipeline_mod.Pipeline(LEGACY, tmp_path / "s")
    p.update_with_actuals(np.array([50.0]), np.array([60.0]))
    out = _run(p, _ts(datetime(2026, 11, 8, tzinfo=timezone.utc), 5))
    np.testing.assert_allclose(out["ar_eur_mwh"], p._ar1_phi ** np.arange(1, 6) * 10.0)


# ── coordinator wiring (source guards: coordinator.py needs HA) ────

COORD = (CC / "coordinator.py").read_text(encoding="utf-8")


def test_forecast_rows_keep_the_issued_forecast_beside_the_published_price():
    """v2.20.3: the forecast fields hold a forecast, never the published
    price (v2.20.2 replaced them, hiding model errors exactly where they
    are visible); the published price goes in separate fields."""
    assert 'f["spot_eur_mwh"] = round(spot, 4)' in COORD
    assert 'spot = fc["spot_eur_mwh"]' in COORD
    assert 'f["published_spot_eur_mwh"] = round(float(known), 4)' in COORD
    assert 'f["forecast_origin"] = origin' in COORD
    assert "spot = float(known) if known is not None" not in COORD
    assert "self._issued.record(key, current, issued_at, published)" in COORD
    assert "compute_duration_curves(shown, timestamps)" in COORD


def test_ledger_keeps_the_last_forecast_before_publication():
    led = kp.IssuedForecastLedger()
    k = "2026-11-12T10:00"
    led.record(k, {"spot_eur_mwh": 50.0, "P5_eur_mwh": 30.0}, "t1", {})
    led.record(k, {"spot_eur_mwh": 55.0, "P5_eur_mwh": 33.0}, "t2", {})
    # published now: later forecasts must not overwrite the issued one
    led.record(k, {"spot_eur_mwh": 90.0}, "t3", {k: 91.0})
    assert led.get(k) == {"spot_eur_mwh": 55.0, "P5_eur_mwh": 33.0, "issued_at": "t2"}


def test_ledger_round_trips_and_prunes():
    led = kp.IssuedForecastLedger()
    led.record("2026-11-01T00:00", {"spot_eur_mwh": 1.0}, "a", {})
    led.record("2026-11-12T00:00", {"spot_eur_mwh": 2.0}, "b", {})
    back = kp.IssuedForecastLedger.from_dict(led.to_dict())
    assert back.entries == led.entries
    back.prune(datetime(2026, 11, 12, 6, tzinfo=timezone.utc))
    assert list(back.entries) == ["2026-11-12T00:00"]
    assert kp.IssuedForecastLedger.from_dict({"schema_version": 99, "entries": {}}).entries == {}
    assert kp.IssuedForecastLedger.from_dict(None).entries == {}


def test_bias_corrector_records_the_model_only_forecast():
    assert 'out.get("mean_model_eur_mwh", out["mean_uncorrected_eur_mwh"])' in COORD


def test_calibrators_skip_days_whose_prices_are_published():
    rec = COORD[COORD.index("def _dtaci_record_forecasts"):COORD.index("def _dtaci_reconcile_actuals")]
    assert "if date_str in self._published_local_dates:" in rec
    assert 'and d.get("date") not in self._published_local_dates' in COORD
    i = COORD.index("self._price_verifier.record_forecast(")
    assert "if date_str in self._published_local_dates:" in COORD[i - 600:i]


def test_old_calibrator_state_is_discarded_once():
    assert kp.CALIBRATION_PROTOCOL == "issue-time-v1"
    assert '{_kp.CALIBRATION_PROTOCOL}' in COORD
    spec = importlib.util.spec_from_file_location(
        "pfv_kw", CC / "price_forecast_verifier.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError:
        pytest.skip("verifier needs its package import here")
    assert mod.SCHEMA_VERSION == 2
    old = mod.PriceForecastVerifier.from_dict({"schema_version": 1, "n": {"1": 9}})
    assert old.n == {}


def _counts_at(now_local, published_cet_days):
    """Rows and known rows per Finnish date for a 170 h forecast from
    `now_local`, with whole CET delivery days published."""
    from zoneinfo import ZoneInfo
    hel, cet = ZoneInfo("Europe/Helsinki"), ZoneInfo("Europe/Paris")
    start = now_local.replace(minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    rows, known = {}, {}
    for h in range(170):
        ts = start + timedelta(hours=h)
        d = ts.astimezone(hel).strftime("%Y-%m-%d")
        rows[d] = rows.get(d, 0) + 1
        if ts.astimezone(cet).strftime("%Y-%m-%d") in published_cet_days:
            known[d] = known.get(d, 0) + 1
    return rows, known


def test_a_finnish_day_is_published_only_when_all_its_hours_are():
    """v2.22.9: the 00-01 hour of a Finnish day comes with the PREVIOUS CET
    delivery day. Flagging a date on any known hour marked the day after
    tomorrow as published every afternoon, so DtACI stopped recording it a
    day early."""
    from zoneinfo import ZoneInfo
    hel = ZoneInfo("Europe/Helsinki")
    # 12-11 15:00 local: CET days up to 12-12 are published.
    rows, known = _counts_at(datetime(2026, 12, 11, 15, tzinfo=hel),
                             {"2026-12-11", "2026-12-12"})
    assert known["2026-12-13"] == 1                     # the leaked hour
    pub = kp.fully_published_dates(rows, known)
    assert pub == {"2026-12-11", "2026-12-12"}
    # 12-11 09:00 local, before the gate: tomorrow is still a forecast.
    rows, known = _counts_at(datetime(2026, 12, 11, 9, tzinfo=hel),
                             {"2026-12-10", "2026-12-11"})
    assert known["2026-12-12"] == 1
    assert kp.fully_published_dates(rows, known) == {"2026-12-11"}
    assert kp.fully_published_dates({}, {}) == set()


def test_coordinator_flags_only_fully_published_dates():
    assert "_kp.fully_published_dates(rows_by_date, known_by_date)" in COORD
    assert "published_dates.add(" not in COORD
