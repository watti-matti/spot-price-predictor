"""Hourly FI nuclear deficit over the forecast horizon from the UMM outage
schedule.

NOT WIRED INTO THE LIVE FORECAST. Tested 2024-01 .. 2026-11 (study model,
issued weather; studies/results/step1_umm_nuclear.md):
  full schedule   overall +0.3 %, outage ends +5.8 %, outage starts -6.6 %
  returns only    overall +0.6 %, outage ends +5.8 % (holdout 2024-H1
                  +11 %), but top-10 % price hours -1.9 %
The nuclear term's coefficient over-reacts when an outage starts, and the
held deficit was masking under-forecast peaks; both belong to the Step 2
redesign (available capacity in residual load), which will reuse this.

The spot model's nuclear term used to hold today's measured deficit flat
for all seven days. The schedule says when announced outages start and
end, so the horizon deficit becomes

    d(h) = max(0, d_now + u(h) - u(now))

the measured sustained deficit now, plus the CHANGE in unavailable
capacity the schedule announces between now and hour h. Using the change
rather than the UMM level itself keeps the measured deficit as the anchor:
the UMM MW and the measured deficit differ by about 0.1 GW on average.
Measured on 2024-10 .. 2026-11 (studies/results/step1_umm_nuclear.md),
this forecasts the realised deficit with MAE 0.132 GW against 0.165 GW
for the flat hold.

`unavailable_mw` follows `src.umm_history.unavailable_mw` exactly (the
study implementation): per unit the largest overlapping value, summed
over units, capped at the fleet's capacity.

No Home Assistant imports, so the studies and tests load it directly.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

FLEET_CAP_MW = 4400.0


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))


def unavailable_mw(outages: Iterable[dict[str, Any]],
                   hours: list[datetime]) -> list[float]:
    """Unavailable FI nuclear MW at each hour from
    `SpotPriceApiClient.fetch_nuclear_outage_schedule()` entries
    ({plant, periods: [{start, end, unavailable_mw}]})."""
    per_unit: dict[str, list[float]] = {}
    for entry in outages or []:
        unit = str(entry.get("plant", ""))
        v = per_unit.setdefault(unit, [0.0] * len(hours))
        for p in entry.get("periods") or []:
            try:
                s, e = _parse(p["start"]), _parse(p["end"])
                mw = float(p.get("unavailable_mw") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
            for i, h in enumerate(hours):
                if s <= h < e and mw > v[i]:
                    v[i] = mw
    total = [0.0] * len(hours)
    for v in per_unit.values():
        total = [a + b for a, b in zip(total, v)]
    return [min(t, FLEET_CAP_MW) for t in total]


def deficit_schedule_gw(deficit_now_gw: float | None,
                        outages: Iterable[dict[str, Any]] | None,
                        now: datetime, hours: list[datetime],
                        returns_only: bool = False) -> list[float] | float | None:
    """Per-hour deficit (GW) over `hours`, or the held `deficit_now_gw`
    when there is no schedule, or None when there is no measured deficit
    (the caller then passes none: full availability, as before).
    `returns_only` uses only announced decreases (units coming back)."""
    if deficit_now_gw is None:
        return None
    outages = list(outages or [])
    if not outages or not hours:
        return deficit_now_gw
    u = unavailable_mw(outages, [now] + list(hours))
    u0 = u[0]
    return [max(0.0, deficit_now_gw + (min(x - u0, 0.0) if returns_only else x - u0) / 1000.0)
            for x in u[1:]]
