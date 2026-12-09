"""ENTSO-E parser and key safety; UMM as-known-at reconstruction.
Network calls are mocked."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
ec = pytest.importorskip("src.entsoe_client")
um = pytest.importorskip("src.umm_history")

NS = "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"


def _doc(res, points, curve="A01", start="2026-11-01T23:00Z", end="2026-11-02T01:00Z"):
    pts = "".join(f"<Point><position>{p}</position><price.amount>{v}</price.amount></Point>"
                  for p, v in points)
    return (f'<Publication_MarketDocument xmlns="{NS}"><TimeSeries><curveType>{curve}</curveType>'
            f"<Period><timeInterval><start>{start}</start><end>{end}</end></timeInterval>"
            f"<resolution>{res}</resolution>{pts}</Period></TimeSeries>"
            "</Publication_MarketDocument>").encode()


def test_a03_curve_is_forward_filled():
    s = ec.parse_timeseries(_doc("PT15M", [(1, 10), (5, 30)], curve="A03"), "price.amount")
    assert len(s) == 8
    assert s.iloc[:4].tolist() == [10, 10, 10, 10] and s.iloc[4:].tolist() == [30] * 4
    assert str(s.index.tz) == "UTC"


def test_acknowledgement_means_no_data():
    ack = b'<Acknowledgement_MarketDocument xmlns="urn:x"><Reason/></Acknowledgement_MarketDocument>'
    with pytest.raises(ec.EntsoeNoData):
        ec.parse_timeseries(ack, "price.amount")


def test_errors_never_contain_the_key(monkeypatch):
    secret = "SECRET-KEY-123"

    class Boom(Exception):
        pass

    def get(url, params=None, timeout=None):
        raise Boom(f"connection to {url}?securityToken={params['securityToken']} failed")

    monkeypatch.setattr(ec.requests, "get", get)
    monkeypatch.setattr(ec.time, "sleep", lambda s: None)
    c = ec.EntsoeClient(key=secret, retries=2)
    with pytest.raises(ec.EntsoeError) as e:
        c._get({"documentType": "A44"})
    assert secret not in str(e.value) and "securityToken" not in str(e.value)


def test_hourly_mean_of_15_minute_prices(monkeypatch):
    class R:
        status_code = 200
        content = _doc("PT15M", [(i, i) for i in range(1, 9)])

    monkeypatch.setattr(ec.requests, "get", lambda *a, **k: R())
    c = ec.EntsoeClient(key="k", min_interval_s=0)
    s = c.day_ahead_prices("SE3", datetime(2026, 11, 1, 23, tzinfo=timezone.utc),
                           datetime(2026, 11, 2, 1, tzinfo=timezone.utc))
    assert s.tolist() == [2.5, 6.5]


def _msgs():
    t = lambda x: pd.Timestamp(x, tz="UTC")   # noqa: E731
    return pd.DataFrame([
        # v1 published 1.1.: unit out 10.1.-20.1., 1000 MW
        {"message_id": "a", "version": 1, "published": t("2026-01-01"), "event_status": 1,
         "unit": "U", "area": "SE3", "unavailable_mw": 1000, "start": t("2026-01-10"), "stop": t("2026-01-20")},
        # v2 published 15.1.: outage extended to 25.1.
        {"message_id": "a", "version": 2, "published": t("2026-01-15"), "event_status": 1,
         "unit": "U", "area": "SE3", "unavailable_mw": 1000, "start": t("2026-01-10"), "stop": t("2026-01-25")},
        # cancelled message
        {"message_id": "b", "version": 1, "published": t("2026-01-01"), "event_status": 1,
         "unit": "V", "area": "SE3", "unavailable_mw": 500, "start": t("2026-01-10"), "stop": t("2026-01-30")},
        {"message_id": "b", "version": 2, "published": t("2026-01-05"), "event_status": 3,
         "unit": "V", "area": "SE3", "unavailable_mw": 500, "start": t("2026-01-10"), "stop": t("2026-01-30")},
    ])


def test_umm_uses_only_versions_published_by_the_origin():
    hrs = pd.DatetimeIndex([pd.Timestamp("2026-01-22", tz="UTC")])
    early = um.as_known_at(_msgs(), pd.Timestamp("2026-01-12", tz="UTC"))
    late = um.as_known_at(_msgs(), pd.Timestamp("2026-01-16", tz="UTC"))
    assert um.unavailable_mw(early, hrs, "SE3")[0] == 0        # v1 ended 20.1., b cancelled
    assert um.unavailable_mw(late, hrs, "SE3")[0] == 1000      # v2 extension now known
    before_cancel = um.as_known_at(_msgs(), pd.Timestamp("2026-01-03", tz="UTC"))
    assert um.unavailable_mw(before_cancel, hrs, "SE3")[0] == 500   # b still active, a ends 20.1.


def test_a75_keeps_generation_and_drops_pumping_consumption():
    """A75 documents carry generation (inBiddingZone_Domain) and pumping
    consumption (outBiddingZone_Domain) in one document; only the first
    may be read as generation."""
    def ts(domain, v):
        return (f"<TimeSeries><{domain}>X</{domain}><curveType>A01</curveType>"
                "<Period><timeInterval><start>2026-11-01T23:00Z</start>"
                "<end>2026-11-02T00:00Z</end></timeInterval><resolution>PT60M</resolution>"
                f"<Point><position>1</position><quantity>{v}</quantity></Point></Period></TimeSeries>")
    doc = (f'<GL_MarketDocument xmlns="{NS}">'
           + ts("inBiddingZone_Domain.mRID", 900) + ts("outBiddingZone_Domain.mRID", 50)
           + "</GL_MarketDocument>").encode()
    s = ec.parse_timeseries(doc, "quantity", require="inBiddingZone_Domain.mRID")
    assert list(s.values) == [900.0]
