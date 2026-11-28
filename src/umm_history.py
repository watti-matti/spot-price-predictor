"""Nord Pool UMM history with publication times (keyless).

Every version of every unavailability message is kept, with its
publication time, so a study can rebuild the outage schedule exactly as it
was known at any forecast origin (`as_known_at`). Production and
generation unavailability only (messageType 1 and 2).
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

UMM_URL = "https://ummapi.nordpoolgroup.com/messages"
NUCLEAR = 14
PAGE = 2000


def fetch_messages(start: datetime, end: datetime, fuel_types=(NUCLEAR,),
                   chunk_days: int = 31, sleep_s: float = 0.3) -> pd.DataFrame:
    """One row per (message version, unit, time period)."""
    rows, t = [], start
    while t < end:
        u = min(end, t + timedelta(days=chunk_days))
        skip = 0
        while True:
            params = {"limit": PAGE, "skip": skip, "includeOutdated": "true",
                      "messageTypes": [1, 2],   # repeated params; a comma list matches nothing
                      "publicationStartDate": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "publicationStopDate": u.strftime("%Y-%m-%dT%H:%M:%SZ")}
            if fuel_types:
                params["fuelTypes"] = list(fuel_types)
            for attempt in range(4):
                try:
                    r = requests.get(UMM_URL, params=params, timeout=90,
                                     headers={"Accept": "application/json"})
                    r.raise_for_status()
                    d = r.json()
                    break
                except Exception:                       # noqa: BLE001
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f"UMM fetch failed for {t.date()}..{u.date()}")
            items = d.get("items", [])
            for it in items:
                for key in ("productionUnits", "generationUnits"):
                    for pu in it.get(key) or []:
                        for tp in pu.get("timePeriods") or []:
                            rows.append({
                                "message_id": it.get("messageId"),
                                "version": it.get("version"),
                                "published": it.get("publicationDate"),
                                "event_status": it.get("eventStatus"),
                                "unavailability_type": it.get("unavailabilityType"),
                                "unit": pu.get("name"), "area": pu.get("areaName"),
                                "fuel": pu.get("fuelType"),
                                "installed_mw": pu.get("installedCapacity"),
                                "unavailable_mw": tp.get("unavailableCapacity"),
                                "start": tp.get("eventStart"), "stop": tp.get("eventStop")})
            skip += len(items)
            if not items or skip >= d.get("total", 0):
                break
            time.sleep(sleep_s)
        t = u
    df = pd.DataFrame(rows)
    if len(df):
        for c in ("published", "start", "stop"):
            df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
        df = df.drop_duplicates()
    return df


def as_known_at(msgs: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """The latest published version of each message as of `origin`,
    dropping messages that were cancelled (eventStatus 3) by then."""
    m = msgs[msgs["published"] <= origin]
    if m.empty:
        return m
    last = m.groupby("message_id")["version"].transform("max")
    m = m[m["version"] == last]
    return m[m["event_status"] != 3]


def unavailable_mw(known: pd.DataFrame, hours: pd.DatetimeIndex, area: str) -> np.ndarray:
    """Sum of unavailable MW in `area` at each hour, one value per unit
    (the largest if a unit has overlapping messages)."""
    k = known[known["area"] == area]
    out = np.zeros(len(hours))
    if k.empty:
        return out
    h = hours.values
    per_unit = {}
    for unit, g in k.groupby("unit"):
        v = np.zeros(len(hours))
        for s, e, mw in zip(g["start"].values, g["stop"].values, g["unavailable_mw"].values):
            sel = (h >= s) & (h < e)
            v[sel] = np.maximum(v[sel], float(mw or 0.0))
        per_unit[unit] = v
    for v in per_unit.values():
        out += v
    return out


def fetch_transmission(start: datetime, end: datetime, chunk_days: int = 31,
                       sleep_s: float = 0.3) -> pd.DataFrame:
    """Transmission unavailability (messageType 3), every message version.

    One row per (message version, border direction, time period). The
    direction is from `from_area` to `to_area` (the message's in/out area
    names, matching its "A -> B" unit name).
    """
    rows, t = [], start
    while t < end:
        u = min(end, t + timedelta(days=chunk_days))
        skip = 0
        while True:
            params = {"limit": PAGE, "skip": skip, "includeOutdated": "true",
                      "messageTypes": [3],
                      "publicationStartDate": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "publicationStopDate": u.strftime("%Y-%m-%dT%H:%M:%SZ")}
            for attempt in range(6):
                try:
                    r = requests.get(UMM_URL, params=params, timeout=90,
                                     headers={"Accept": "application/json"})
                    r.raise_for_status()
                    d = r.json()
                    break
                except Exception:                       # noqa: BLE001
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f"UMM fetch failed for {t.date()}..{u.date()}")
            items = d.get("items", [])
            for it in items:
                for tu in it.get("transmissionUnits") or []:
                    for tp in tu.get("timePeriods") or []:
                        rows.append({
                            "message_id": it.get("messageId"),
                            "version": it.get("version"),
                            "published": it.get("publicationDate"),
                            "event_status": it.get("eventStatus"),
                            "unavailability_type": it.get("unavailabilityType"),
                            "unit": tu.get("name"),
                            "from_area": tu.get("inAreaName"), "to_area": tu.get("outAreaName"),
                            "installed_mw": tu.get("installedCapacity"),
                            "unavailable_mw": tp.get("unavailableCapacity"),
                            "available_mw": tp.get("availableCapacity"),
                            "start": tp.get("eventStart"), "stop": tp.get("eventStop")})
            skip += len(items)
            if not items or skip >= d.get("total", 0):
                break
            time.sleep(sleep_s)
        t = u
    df = pd.DataFrame(rows)
    if len(df):
        for c in ("published", "start", "stop"):
            df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
        df = df.drop_duplicates()
    return df
