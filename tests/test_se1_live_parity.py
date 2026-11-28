"""v2.22.0: the live SE1 inputs reproduce the study's inputs.

Replays forecast origins from the data store through `se1_term.live_inputs`,
giving it only what was published at each origin, and requires the design
matrix (and so the SE1 forecast) to equal the study builder's
(`studies/build_se1_model.py`, which reproduces the study rows to 1e-13).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
STORE = REPO / "data_store"
pytestmark = pytest.mark.skipif(not (STORE / "market_prices.parquet").exists(), reason="no data store")


@pytest.fixture(scope="module")
def env():
    for p in (REPO, REPO / "studies", REPO / "custom_components" / "spot_price_predictor"):
        sys.path.insert(0, str(p))
    import build_se1_model as B
    import se1_term as T
    import holidays as live_holidays
    return B, T, B.Store(STORE), live_holidays


def _live_args(S, B, T, p0):
    from datetime import timezone
    inp, y, hs, known = S.inputs(p0, issued=True)
    idx = S.idx
    to_dt = lambda i: idx[i].to_pydatetime().astimezone(timezone.utc)   # noqa: E731
    pub_last = p0 + B.PUB
    prices = {}
    for z in ("SE1",) + T.NEAR:
        v = S.pz[z]
        lo = p0 - 24 * 10
        prices[z] = {to_dt(i): float(v[i]) for i in range(lo, pub_last + 1) if np.isfinite(v[i])}
    # weather: the origin day's hours as the study averaged them, then the target hours
    d0 = S.dcode[p0]
    h0 = np.flatnonzero(S.dcode == d0)
    ld0 = np.clip(np.ceil((h0 - p0) / 24.0).astype(int), 1, 7)
    wx = {}
    for k in T.WX:
        day = np.where((h0 > p0) & np.isfinite(S.iss[k][ld0 - 1, h0]), S.iss[k][ld0 - 1, h0], S.an[k][h0])
        wx[k] = {to_dt(i): float(v) for i, v in zip(h0, day)}
        wx[k].update({to_dt(i): float(v) for i, v in zip(hs, inp["wx"][k])})
    wx["ghi"] = {to_dt(i): float(v) for i, v in zip(hs, inp["ghi"])}
    return inp, to_dt(p0), [to_dt(i) for i in hs], prices, wx


def test_training_uses_the_integration_holiday_calendar(env):
    import inspect
    B, T, S, live_holidays = env
    import exp_weather_free_l1 as W
    src = Path(inspect.getsourcefile(W.build_holiday_set)).resolve()
    assert src == (REPO / "custom_components" / "spot_price_predictor" / "holidays.py").resolve()


@pytest.mark.parametrize("origin", ["2025-01-15", "2025-03-30", "2025-07-02", "2025-10-26",
                                    "2025-12-24", "2026-03-29", "2026-06-19", "2026-11-10"])
def test_live_inputs_reproduce_study_design(env, origin):
    import pandas as pd
    B, T, S, live_holidays = env
    p0 = S.idx.get_indexer([pd.Timestamp(f"{origin} 06:00", tz="UTC")])[0]
    inp, now, hours, prices, wx = _live_args(S, B, T, p0)
    live, reason = T.live_inputs(now, hours, prices, wx, inp["u_h"], inp["u0"],
                                 set(live_holidays.build_holiday_set(2021, 2028)))
    assert live is not None, reason
    Xs, Xl = T.design(inp), T.design(live)
    ok = np.isfinite(Xs).all(1)
    assert ok.mean() > 0.95
    assert np.allclose(Xl[ok], Xs[ok], atol=1e-9), np.abs(Xl[ok] - Xs[ok]).max(0).argmax()
