"""ENTSO-E Transparency Platform client (offline studies and training).

Key safety: the API key travels in the URL query string, so this module
never logs or re-raises anything that could contain the URL. Every failure
becomes an `EntsoeError` with a generic message (HTTP status or exception
type only). The key is read from the environment variable
`ENTSO_E_API_KEY` or passed in explicitly; it is never written anywhere.

Datasets used by SPP studies:
  A44  day-ahead prices                     (EUR/MWh, hourly or 15 min)
  A65  total load: A01 day-ahead forecast, A31 week-ahead, A16 realised (MW)
  A72  hydro reservoir filling              (MWh, weekly)
  A68  installed capacity per type          (MW, yearly)
  A75  actual generation per production type (MW, hourly or 15 min)

Responses are parsed into UTC-indexed pandas Series. Curve type A03
(repeated values omitted) is forward-filled within each period.
"""
from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
import zipfile
import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

API_URL = "https://web-api.tp.entsoe.eu/api"

ZONES = {
    "FI": "10YFI-1--------U", "SE1": "10Y1001A1001A44P", "SE2": "10Y1001A1001A45N",
    "SE3": "10Y1001A1001A46L", "SE4": "10Y1001A1001A47J", "EE": "10Y1001A1001A39I",
    "LV": "10YLV-1001A00074", "LT": "10YLT-1001A0008Q", "DE_LU": "10Y1001A1001A82H",
    "PL": "10YPL-AREA-----S", "DK1": "10YDK-1--------W", "DK2": "10YDK-2--------M",
    "NO1": "10YNO-1--------2", "NO2": "10YNO-2--------T", "NO3": "10YNO-3--------J",
    "NO4": "10YNO-4--------9", "NO5": "10Y1001A1001A48H",
    # control areas / countries for datasets not published per bidding zone
    "SE": "10YSE-1--------K", "NO": "10YNO-0--------C",
}

_RES = {"PT15M": timedelta(minutes=15), "PT30M": timedelta(minutes=30),
        "PT60M": timedelta(hours=1), "P1D": timedelta(days=1), "P7D": timedelta(days=7)}


class EntsoeError(RuntimeError):
    """A request failed. The message never contains the URL or the key."""


class EntsoeNoData(EntsoeError):
    """The platform answered with an acknowledgement: no matching data."""


def _fmt(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def _ns(root) -> dict:
    return {"n": root.tag.split("}")[0].strip("{")}


def parse_timeseries(xml: bytes, value_tag: str, require: str | None = None) -> pd.Series:
    """Parse every TimeSeries/Period of a market document into one Series.

    `require`: keep only TimeSeries that carry this child element (A75 puts
    generation under inBiddingZone_Domain and pumping consumption under
    outBiddingZone_Domain in the same document)."""
    root = ET.fromstring(xml)
    ns = _ns(root)
    if root.tag.endswith("Acknowledgement_MarketDocument"):
        raise EntsoeNoData("no data for this query")
    parts = []
    for ts in root.findall("n:TimeSeries", ns):
        if require and ts.find(f"n:{require}", ns) is None:
            continue
        curve = ts.findtext("n:curveType", default="A01", namespaces=ns)
        for per in ts.findall("n:Period", ns):
            start = pd.Timestamp(per.findtext("n:timeInterval/n:start", namespaces=ns))
            end = pd.Timestamp(per.findtext("n:timeInterval/n:end", namespaces=ns))
            step = _RES[per.findtext("n:resolution", namespaces=ns)]
            n = int(round((end - start) / step))
            vals = np.full(n, np.nan)
            for pt in per.findall("n:Point", ns):
                pos = int(pt.findtext("n:position", namespaces=ns))
                v = pt.findtext(f"n:{value_tag}", namespaces=ns)
                if v is not None and 1 <= pos <= n:
                    vals[pos - 1] = float(v)
            s = pd.Series(vals, index=pd.date_range(start, periods=n, freq=step))
            if curve == "A03":
                s = s.ffill()
            parts.append(s)
    if not parts:
        raise EntsoeNoData("document without time series")
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.index = s.index.tz_convert("UTC")
    return s


class EntsoeClient:
    def __init__(self, key: str | None = None, timeout: float = 120.0,
                 min_interval_s: float = 0.25, retries: int = 3):
        self._key = key or os.environ.get("ENTSO_E_API_KEY")
        if not self._key:
            raise EntsoeError("no ENTSO-E API key (set ENTSO_E_API_KEY)")
        self._timeout = timeout
        self._min_interval = min_interval_s
        self._retries = retries
        self._last = 0.0
        self.requests_made = 0

    def _get(self, params: dict) -> bytes:
        q = dict(params, securityToken=self._key)
        for attempt in range(self._retries):
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests_made += 1
            try:
                r = requests.get(API_URL, params=q, timeout=self._timeout)
            except Exception as e:                      # noqa: BLE001
                err = f"request failed ({type(e).__name__})"
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 200:
                return r.content
            if r.status_code == 400 and b"Acknowledgement" in r.content[:400]:
                raise EntsoeNoData("no data for this query")
            err = f"HTTP {r.status_code}"
            if r.status_code in (429, 500, 502, 503, 504, 599):
                time.sleep(10 * (attempt + 1))
                continue
            break
        raise EntsoeError(err)

    def _chunked(self, params: dict, value_tag: str, start: datetime, end: datetime,
                 days: int = 365, zipped: bool = False, require: str | None = None) -> pd.Series:
        parts, t = [], start
        while t < end:
            u = min(end, t + timedelta(days=days))
            try:
                raw = self._get(dict(params, periodStart=_fmt(t), periodEnd=_fmt(u)))
                if zipped or raw[:2] == b"PK":
                    with zipfile.ZipFile(io.BytesIO(raw)) as z:
                        for name in z.namelist():
                            try:
                                parts.append(parse_timeseries(z.read(name), value_tag, require))
                            except EntsoeNoData:
                                pass
                else:
                    parts.append(parse_timeseries(raw, value_tag, require))
            except EntsoeNoData:
                pass
            t = u
        if not parts:
            return pd.Series(dtype=float)
        s = pd.concat(parts).sort_index()
        return s[~s.index.duplicated(keep="last")]

    # --- datasets -------------------------------------------------------
    def day_ahead_prices(self, zone: str, start: datetime, end: datetime) -> pd.Series:
        """A44, hourly mean EUR/MWh (15-minute periods are averaged)."""
        code = ZONES[zone]
        s = self._chunked({"documentType": "A44", "in_Domain": code, "out_Domain": code,
                           "contract_MarketAgreement.type": "A01"},
                          "price.amount", start, end)
        return s.resample("1h").mean() if len(s) else s

    def load(self, zone: str, start: datetime, end: datetime, process: str = "A01") -> pd.Series:
        """A65 total load, hourly mean MW. process A01 day-ahead forecast,
        A31 week-ahead (daily min/max: returned as given), A16 realised."""
        s = self._chunked({"documentType": "A65", "processType": process,
                           "outBiddingZone_Domain": ZONES[zone]}, "quantity", start, end)
        if process != "A31" and len(s):
            s = s.resample("1h").mean()
        return s

    def reservoir(self, zone: str, start: datetime, end: datetime) -> pd.Series:
        """A72 hydro reservoir filling, MWh at each week start."""
        return self._chunked({"documentType": "A72", "processType": "A16",
                              "in_Domain": ZONES[zone]}, "quantity", start, end, days=380)

    def physical_flows(self, from_zone: str, to_zone: str, start: datetime,
                       end: datetime) -> pd.Series:
        """A11 realised cross-border physical flow from_zone -> to_zone, hourly mean MW."""
        s = self._chunked({"documentType": "A11", "out_Domain": ZONES[from_zone],
                           "in_Domain": ZONES[to_zone]}, "quantity", start, end)
        return s.resample("1h").mean() if len(s) else s

    def actual_generation(self, zone: str, psr_type: str, start: datetime,
                          end: datetime) -> pd.Series:
        """A75 realised generation of one production type (psrType, e.g. B19
        wind onshore, B14 nuclear, B12 hydro reservoir, B11 run-of-river,
        B07 oil shale), hourly mean MW. Pumping consumption is excluded."""
        s = self._chunked({"documentType": "A75", "processType": "A16",
                           "in_Domain": ZONES[zone], "psrType": psr_type},
                          "quantity", start, end, require="inBiddingZone_Domain.mRID")
        return s.resample("1h").mean() if len(s) else s
