"""Published (known) day-ahead prices, kept apart from the model forecast.

v2.20.2. Day-ahead prices for tomorrow are published around 14:00 local.
From then on those hours have a TRUE price, and the integration shows it,
marked `price_source: "published"`, instead of a model value pulled toward
it. The model forecast starts after the last published hour.

The same boundary decides what the calibrators may learn from: a day's
forecast is recorded for DtACI and the per-lead-time verifier only while
none of that day's prices are published, so they calibrate real day-ahead
errors rather than forecasts made after the answer was known.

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
