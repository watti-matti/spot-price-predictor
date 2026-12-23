"""Live scoring of the v2.22.0 FI-SE1 term against the published prices.

Once per UTC day, the first forecast issued at or after 06 UTC (the study's
origin) is kept for every hour not yet published: the forecast WITHOUT the
term (R, what the integration publishes in shadow mode) and WITH it. When an
hour's price is published, both absolute errors go into running sums by lead
day and for the expensive hours (published price >= 123.5 EUR/MWh, the
study's top-10 % threshold). Nothing here changes a forecast.

The score runs in `shadow` and `on` alike. These numbers show whether the
term, on by default since v2.23.0, helps on live data: all hours better, and
the expensive hours no more than 2 % worse.

No Home Assistant imports; state is JSON.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

# 2 (v2.22.2): restarts the score. Version-1 totals were scored with the
# origin-day weather mean taken over the rest of the day only (the live list
# was trimmed to `now`), not over the whole day the study used.
SCHEMA_VERSION = 2
ORIGIN_HOUR_UTC = 6
TOP_PRICE = 123.5                 # study's top-10 % threshold (EUR/MWh)
KEEP_DAYS = 9                     # a snapshot matures within 170 h
SEGMENTS = ("all", "top") + tuple(f"lead_day_{d}" for d in range(1, 8))


def _empty() -> dict[str, float]:
    return {"n": 0, "abs_without": 0.0, "abs_with": 0.0, "bias_without": 0.0, "bias_with": 0.0}


class Se1ShadowScore:
    def __init__(self) -> None:
        self.snapshots: dict[str, dict[str, list[float]]] = {}   # origin -> hour -> [lead, R, S]
        self.sums: dict[str, dict[str, float]] = {s: _empty() for s in SEGMENTS}
        self.first_origin: str | None = None

    # -- recording ---------------------------------------------------------
    def record(self, now: datetime, hour_keys: Sequence[str], hours: Sequence[datetime],
               without: Sequence[float], with_: Sequence[float],
               published: Mapping[str, float]) -> bool:
        """Keep this cycle's forecast if it is the day's first at or after
        06 UTC. Returns True when a snapshot was taken."""
        now = now.astimezone(timezone.utc)
        if now.hour < ORIGIN_HOUR_UTC:
            return False
        day = now.strftime("%Y-%m-%d")
        if any(k.startswith(day) for k in self.snapshots):
            return False
        origin = now.replace(minute=0, second=0, microsecond=0)
        snap = {}
        for key, h, r, s in zip(hour_keys, hours, without, with_):
            if key in published or h <= origin:
                continue
            lead = (h.astimezone(timezone.utc) - origin).total_seconds() / 3600.0
            if r == r and s == s:
                snap[key] = [lead, float(r), float(s)]
        if not snap:
            return False
        self.snapshots[origin.strftime("%Y-%m-%dT%H")] = snap
        self.first_origin = self.first_origin or origin.strftime("%Y-%m-%dT%H")
        return True

    # -- scoring -------------------------------------------------------------
    def reconcile(self, published: Mapping[str, float]) -> int:
        """Score every kept hour whose price is now published. Returns the count."""
        n = 0
        for origin, snap in self.snapshots.items():
            for key in [k for k in snap if k in published]:
                lead, r, s = snap.pop(key)
                act = float(published[key])
                segs = ["all", f"lead_day_{min(7, max(1, int((lead - 1e-9) // 24) + 1))}"]
                if act >= TOP_PRICE:
                    segs.append("top")
                for seg in segs:
                    a = self.sums[seg]
                    a["n"] += 1
                    a["abs_without"] += abs(r - act)
                    a["abs_with"] += abs(s - act)
                    a["bias_without"] += r - act
                    a["bias_with"] += s - act
                n += 1
        return n

    def prune(self, now: datetime) -> None:
        cutoff = (now.astimezone(timezone.utc) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%dT%H")
        for k in [k for k in self.snapshots if k < cutoff or not self.snapshots[k]]:
            del self.snapshots[k]

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"since": self.first_origin, "pending_days": len(self.snapshots)}
        for seg, a in self.sums.items():
            if a["n"] == 0:
                out[seg] = {"hours": 0}
                continue
            mw, ms = a["abs_without"] / a["n"], a["abs_with"] / a["n"]
            out[seg] = {"hours": int(a["n"]), "mae_without": round(mw, 2), "mae_with": round(ms, 2),
                        "change_pct": round(100.0 * (ms / mw - 1.0), 1) if mw > 0 else None,
                        "bias_without": round(a["bias_without"] / a["n"], 2),
                        "bias_with": round(a["bias_with"] / a["n"], 2)}
        return out

    # -- persistence ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "snapshots": self.snapshots,
                "sums": self.sums, "first_origin": self.first_origin}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "Se1ShadowScore":
        obj = cls()
        if isinstance(raw, Mapping) and raw.get("schema_version") == SCHEMA_VERSION:
            obj.snapshots = {str(k): {str(h): [float(x) for x in v] for h, v in (s or {}).items()}
                             for k, s in (raw.get("snapshots") or {}).items()}
            for seg in SEGMENTS:
                src = (raw.get("sums") or {}).get(seg) or {}
                obj.sums[seg] = {k: float(src.get(k, 0.0)) for k in _empty()}
                obj.sums[seg]["n"] = int(obj.sums[seg]["n"])
            obj.first_origin = raw.get("first_origin")
        return obj
