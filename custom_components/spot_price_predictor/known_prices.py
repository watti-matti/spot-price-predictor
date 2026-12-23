"""Published (known) day-ahead prices, kept apart from the model forecast.

Day-ahead prices for tomorrow are published around 14:00 local. From then
on those hours have a TRUE price. The forecast rows keep the forecast as it
was ISSUED before publication (v2.20.3) and carry the published price in
separate fields, so the two can be compared hour by hour. Neither is ever
blended into the other.

The same boundary decides what the calibrators may learn from: a day's
forecast is recorded for DtACI and the per-lead-time verifier only until
all of that day's prices are published, so they calibrate real day-ahead
errors rather than forecasts made after the answer was known. (A Finnish
day's 00-01 hour belongs to the previous CET delivery day and is published
a day earlier; see `fully_published_dates`.)

Pure module, no Home Assistant imports.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable

#: What the calibrators learn from. "issue-time-v1": a day's forecast is
#: recorded only before its prices are published. Part of the DtACI state
#: key, so state learned under the previous protocol (forecasts recorded
#: after publication, already pulled toward the answer) is discarded once.
CALIBRATION_PROTOCOL = "issue-time-v1"


def hour_key(ts: datetime) -> str:
    """Canonical UTC hour key, the same as the bias-reconciliation ledger."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00")


def published_by_hour(spot_prices: Iterable[dict[str, Any]] | None) -> dict[str, float]:
    """UTC hour key -> published price (EUR/MWh).

    Quarter-hour entries are averaged into their hour, the hourly basis the
    model and the forecast rows use. Entries without a parseable timestamp
    or price are skipped.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for entry in spot_prices or []:
        ts_str = entry.get("timestamp") or ""
        price = entry.get("price_eur_mwh")
        if not ts_str or price is None:
            continue
        try:
            ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            value = float(price)
        except (TypeError, ValueError):
            continue
        k = hour_key(ts)
        sums[k] = sums.get(k, 0.0) + value
        counts[k] = counts.get(k, 0) + 1
    return {k: sums[k] / counts[k] for k in sums}


def known_until(published: dict[str, float]) -> datetime | None:
    """Start of the last published hour (UTC), or None."""
    if not published:
        return None
    return datetime.strptime(max(published), "%Y-%m-%dT%H:00").replace(tzinfo=timezone.utc)


def fully_published_dates(rows_by_date: dict[str, int],
                          known_by_date: dict[str, int]) -> set[str]:
    """Local dates whose forecast rows are ALL published (v2.22.9).

    A day-ahead delivery day runs 00-24 CET, which is 01-01 in Finland, so
    a Finnish date's first hour is published a day before its other 23.
    Counting a date as published on any known hour therefore flagged the
    day after tomorrow as published every afternoon, so DtACI and the
    per-lead verifier stopped recording each day's forecast a day early.
    """
    return {d for d, n in rows_by_date.items()
            if n > 0 and known_by_date.get(d, 0) >= n}


# ── The issued forecast, kept beside the published price ───────────
#
# v2.20.3. When an hour's price is published, the forecast shown for that
# hour must stay what the model said BEFORE the price was known, so the
# published price and the genuine forecast can be compared side by side.
# v2.20.2 replaced it with the published price instead, which made the
# forecast look perfect exactly where its errors are visible.

#: Forecast fields frozen per hour.
ISSUED_FIELDS: tuple[str, ...] = (
    "spot_eur_mwh", "P5_eur_mwh", "P25_eur_mwh", "P50_eur_mwh",
    "P75_eur_mwh", "P95_eur_mwh",
    # v2.22.0 FI-SE1 term, as issued (present only while the term runs)
    "se1_eur_mwh", "se1_weight", "fi_with_se1_eur_mwh", "fi_without_se1_eur_mwh",
)
SE1_FIELDS: tuple[str, ...] = ISSUED_FIELDS[6:]
ISSUED_SCHEMA_VERSION = 1
ISSUED_KEEP_HOURS = 72          # keep 3 days of past hours for charts


def decision_effective_eur_kwh(row: dict[str, Any]) -> float | None:
    """The PV-aware price of a forecast row for decisions: from the published
    price where there is one, else from the forecast. None without PV."""
    value = row.get("published_effective_eur_kwh")
    return row.get("effective_eur_kwh") if value is None else value


def shown_forecast(current: dict[str, float],
                   kept: dict[str, Any] | None) -> tuple[dict[str, float], bool]:
    """The forecast fields to show for an hour whose price is PUBLISHED.

    `current` is this cycle's forecast (computed after publication), `kept`
    the issued-forecast ledger entry. Returns (fields, issued): with a kept
    entry the issued values win (issued=True); without one the current
    forecast is shown and flagged recomputed (issued=False). The v2.22 SE1
    fields are shown only as issued: a recomputed SE1 value is dropped,
    because it would compare the term with a price it already knew."""
    fc = {k: v for k, v in current.items() if k not in SE1_FIELDS}
    if kept and "spot_eur_mwh" in kept:
        return {**fc, **{k: v for k, v in kept.items() if k in ISSUED_FIELDS}}, True
    return fc, False


class IssuedForecastLedger:
    """UTC hour key -> the forecast as last issued before publication.

    `record` overwrites an hour only while its price is unpublished, so
    the value kept is the last forecast made before the answer was known.
    """

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}

    def record(self, key: str, values: dict[str, float], issued_at: str,
               published: dict[str, float]) -> None:
        if key in published:
            return
        self.entries[key] = {
            **{f: float(values[f]) for f in ISSUED_FIELDS if f in values},
            "issued_at": issued_at,
        }

    def get(self, key: str) -> dict[str, Any] | None:
        return self.entries.get(key)

    def prune(self, now: datetime) -> None:
        cutoff = hour_key(now.astimezone(timezone.utc)
                          .replace(minute=0, second=0, microsecond=0)
                          - _hours(ISSUED_KEEP_HOURS))
        for k in [k for k in self.entries if k < cutoff]:
            del self.entries[k]

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": ISSUED_SCHEMA_VERSION, "entries": self.entries}

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "IssuedForecastLedger":
        led = cls()
        if (isinstance(raw, dict)
                and raw.get("schema_version") == ISSUED_SCHEMA_VERSION
                and isinstance(raw.get("entries"), dict)):
            led.entries = {str(k): dict(v) for k, v in raw["entries"].items()
                           if isinstance(v, dict)}
        return led


def _hours(n: int):
    from datetime import timedelta
    return timedelta(hours=n)
