"""SE1 hourly price model and the gated FI-SE1 term (v2.22.0).

Pure numpy, no Home Assistant imports: the offline builder
(`studies/build_se1_model.py`) and the integration build the design with the
same function, so the live model is the trained model by construction.

The model (studies/results/step3_neighbour_model_improvements.md, the
`+near+shape` variant; live feature set from step3_se1_live_features.md):

    S1(h) = a + f(x(h)),   f = ridge on standardised features

with a = the origin day's SE1 mean (published). Features per target hour h,
all known at the 06 UTC origin:

  base   lead-day dummies x (7-day level - a); held same-hour deviation of the
         latest published day, and x exp(-lead/48); last week's price - a if
         published, and its published flag; wind proxy + temperature for FI /
         SE north / SE south / EE at h (as issued) and their change from the
         origin day's mean; Swedish nuclear unavailable at h (UMM as known)
         and its change from the origin; the weather changes and the outage
         terms x (7-day level / 100); local hour x day type (72), annual (4)
  ctx    for each connected zone c (FI, SE2, SE3): latest published day mean
         of c - a, the same x exp(-lead/120), and c's change against its own
         7-day mean x exp(-lead/120)
  shape  local hour x (7-day level / 100) (24); FI irradiance as issued (kW/m2),
         x 6-hour block (4), x (7-day level / 100)

NO4 and the SE1+SE2 reservoir are not used: they are not available live and
dropping them costs 0.1 points on the holdout (step3_se1_live_features.md).

The FI term (studies/results/step3_fi_se1_asym.md):

    FI = R + (b0 + b1 lead/168) * logistic((c - (R - S1)) / k) * (S1 - R)

R is the production point forecast after the bias corrector. The weight
fades smoothly once the FI forecast is well above SE1 (Finland short and
importing at the limit, prices separate) and is full when the two are close
or SE1 is above Finland.
"""
from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SPEC_VERSION = 1
AREAS = ("fi", "se_north", "se_south", "ee")
WX = tuple(f"{k}_{a}" for a in AREAS for k in ("w", "t"))     # w_fi, t_fi, w_se_north, ...
NEAR = ("FI", "SE2", "SE3")
N_LEAD_DAYS = 7


# Swedish nuclear (UMM area SE3): reactor capacity in MW, and how message unit
# names map to reactors. Unit-level messages of a reactor take the largest
# overlapping value; generator-level messages are summed per reactor; each
# reactor is capped at its capacity (studies/diag_se_nuclear_outages.py).
REACTOR_MW = {"F1": 1120, "F2": 1121, "F3": 1172, "R3": 1074, "R4": 1134, "O3": 1400}
GENERATOR = {"g31": "R3", "g32": "R3", "g41": "R4", "g42": "R4", "forsmarkblock1g11": "F1"}
UNIT = {"forsmarkblock1": "F1", "forsmarkblock2": "F2", "forsmarkblock3": "F3",
        "ringhalsblock3": "R3", "ringhalsblock4": "R4", "ringhals4": "R4",
        "oskarshamn3": "O3", "g3": "O3"}


def _unit_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _to_ns(ts) -> int:
    if isinstance(ts, datetime):
        return int(ts.timestamp() * 1e9)
    return int(datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp() * 1e9)


def unmapped_se_units(outages: Iterable[Mapping[str, Any]]) -> set[str]:
    """Unit names in SE3 nuclear entries that the reactor map does not know."""
    return {str(e.get("plant", "")) for e in outages or []
            if _unit_key(e.get("plant", "")) not in UNIT
            and _unit_key(e.get("plant", "")) not in GENERATOR}


def se_out_gw(outages: Iterable[Mapping[str, Any]], hours: Sequence[datetime]) -> np.ndarray:
    """Unavailable Swedish nuclear (GW) at each hour from SE3 outage entries
    ({plant, periods: [{start, end, unavailable_mw}]}, as returned by
    `fetch_nuclear_outages_by_area()["SE3"]`)."""
    h = np.array([_to_ns(t) for t in hours], dtype=np.int64)
    per_key: dict[str, np.ndarray] = {}
    for e in outages or []:
        key = _unit_key(e.get("plant", ""))
        if key not in UNIT and key not in GENERATOR:
            continue
        v = per_key.setdefault(key, np.zeros(len(h)))
        for p in e.get("periods") or []:
            try:
                s, t = _to_ns(p["start"]), _to_ns(p["end"])
                mw = float(p.get("unavailable_mw") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
            sel = (h >= s) & (h < t)
            v[sel] = np.maximum(v[sel], mw)
    out = np.zeros(len(h))
    for r, cap in REACTOR_MW.items():
        uv = np.zeros(len(h))
        for k, rr in UNIT.items():            # unit-level names of one reactor: one unit, max
            if rr == r and k in per_key:
                uv = np.maximum(uv, per_key[k])
        gv = np.zeros(len(h))
        for k, rr in GENERATOR.items():       # generators: summed
            if rr == r and k in per_key:
                gv = gv + per_key[k]
        out += np.minimum(np.maximum(uv, gv), cap)
    return out / 1000.0


def turbine(wind_ms, temp_c):
    """Wind proxy: logistic power curve x air density (as in the study)."""
    w = np.asarray(wind_ms, dtype=float)
    t = np.asarray(temp_c, dtype=float)
    return 1.0 / (1.0 + np.exp(-(w - 7.5) / 1.5)) * (101325.0 / (287.05 * (t + 273.15))) / 1.225


def feature_names(near: Sequence[str] = NEAR) -> list[str]:
    n = [f"lvl_minus_a_ld{d}" for d in range(1, N_LEAD_DAYS + 1)]
    n += ["held_dev", "held_dev_decay", "lag168", "lag168_published"]
    n += [f"{k}" for k in WX] + [f"d_{k}" for k in WX]
    n += ["se_nuc_out", "d_se_nuc_out"]
    n += [f"d_{k}_x_lvl" for k in WX] + ["se_nuc_out_x_lvl", "d_se_nuc_out_x_lvl"]
    n += [f"hour_dtype_{dt}_{h}" for dt in range(3) for h in range(24)]
    n += ["cos_year", "sin_year", "cos_2year", "sin_2year"]
    for c in near:
        n += [f"{c}_minus_a", f"{c}_minus_a_slow", f"{c}_ch7_slow"]
    n += [f"hour_{h}_x_lvl" for h in range(24)]
    n += ["ghi"] + [f"ghi_block{b}" for b in range(4)] + ["ghi_x_lvl"]
    return n


def design(inp: Mapping[str, Any]) -> np.ndarray:
    """Feature matrix (H x n) for one origin.

    `inp` keys (arrays have one value per target hour, H of them):
      a, lvl           origin-day SE1 mean, SE1 7-day mean of daily means
      lead             hours from the origin (1..)
      lhour, dtype     local hour (0..23), day type (0 workday, 1 Sat, 2 Sun/holiday)
      doy              local day of year of the target hour
      held_dev         SE1 price at the same local hour of the latest published
                       day minus that day's mean
      lag, pub         SE1 price 168 h earlier minus a where published (else 0),
                       and the published flag
      wx[k], wx0[k]    for k in WX: weather at h (as issued) and the origin
                       day's mean
      u_h, u0          Swedish nuclear unavailable at h and at the origin (GW)
      ctx              list of (latest published day mean - a, day mean - 7-day
                       mean) per zone in NEAR order
      ghi              FI irradiance at h (kW/m2, as issued)
    """
    lead = np.asarray(inp["lead"], dtype=float)
    H = len(lead)
    a, lvl = float(inp["a"]), float(inp["lvl"])
    sc = lvl / 100.0
    ld = np.clip(np.ceil(lead / 24.0).astype(int), 1, N_LEAD_DAYS)
    LD = np.eye(N_LEAD_DAYS)[ld - 1]
    decay = np.exp(-lead / 48.0)
    slow = np.exp(-lead / 120.0)
    lhour = np.asarray(inp["lhour"], dtype=int)
    dtype = np.asarray(inp["dtype"], dtype=int)
    th = 2 * np.pi * (np.asarray(inp["doy"], dtype=float) - 1) / 365.25
    held_dev = np.asarray(inp["held_dev"], dtype=float)
    pub = np.asarray(inp["pub"], dtype=bool)
    lag = np.where(pub, np.asarray(inp["lag"], dtype=float), 0.0)
    wxh = [np.asarray(inp["wx"][k], dtype=float) for k in WX]
    dwx = [w - float(inp["wx0"][k]) for w, k in zip(wxh, WX)]
    u_h = np.asarray(inp["u_h"], dtype=float)
    du = u_h - float(inp["u0"])
    Hd = np.zeros((H, 72))
    Hd[np.arange(H), dtype * 24 + lhour] = 1.0
    cal = np.column_stack([Hd, np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)])
    base = np.column_stack(
        [LD * (lvl - a), held_dev, held_dev * decay, lag, pub.astype(float)]
        + wxh + dwx + [u_h, du] + [x * sc for x in dwx] + [u_h * sc, du * sc] + [cal])
    ctx = []
    for d_c, ch7 in inp["ctx"]:
        ctx += [np.full(H, d_c), np.full(H, d_c) * slow, np.full(H, ch7) * slow]
    ghi = np.asarray(inp["ghi"], dtype=float)
    blk6 = np.eye(4)[lhour // 6]
    H24 = np.eye(24)[lhour]
    shape = np.column_stack([H24 * sc, ghi, blk6 * ghi[:, None], ghi * sc])
    return np.hstack([base, np.column_stack(ctx), shape])


def fit_ridge(X: np.ndarray, target: np.ndarray, alpha: float = 10.0) -> dict:
    """Ridge on standardised features; the intercept is not penalised."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    A = Z.T @ Z + alpha * np.diag([0.0] + [1.0] * (Z.shape[1] - 1))
    b = np.linalg.solve(A, Z.T @ target)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": b.tolist(), "alpha": alpha}


def predict(model: Mapping[str, Any], X: np.ndarray, a: float) -> np.ndarray:
    """SE1 forecast: a + ridge(X). Missing features count as 0 (as in the study)."""
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    b = np.asarray(model["coef"], dtype=float)
    Xe = np.nan_to_num(np.asarray(X, dtype=float))
    return float(a) + np.hstack([np.ones((len(Xe), 1)), (Xe - mu) / sd]) @ b


def gate_weight(R, S1, lead, gate: Mapping[str, float]) -> np.ndarray:
    """g = (b0 + b1 lead/168) * logistic((c - (R - S1)) / k)."""
    x = np.asarray(R, dtype=float) - np.asarray(S1, dtype=float)
    l = np.asarray(lead, dtype=float) / 168.0
    z = np.clip((float(gate["c"]) - x) / float(gate["k"]), -50, 50)
    return (float(gate["b0"]) + float(gate["b1"]) * l) / (1.0 + np.exp(-z))


def apply_term(R, S1, lead, gate: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """FI = R + g (S1 - R). Returns (FI, g); hours with a non-finite S1 keep R."""
    R = np.asarray(R, dtype=float)
    S1 = np.asarray(S1, dtype=float)
    g = gate_weight(R, S1, lead, gate)
    ok = np.isfinite(S1) & np.isfinite(g)
    g = np.where(ok, g, 0.0)
    return np.where(ok, R + g * (S1 - R), R), g


def gate_design(R, S1, lead, c: float, k: float) -> np.ndarray:
    """Columns whose least-squares coefficients on act - R are (b0, b1)."""
    R = np.asarray(R, dtype=float)
    d = np.asarray(S1, dtype=float) - R
    gt = 1.0 / (1.0 + np.exp(-np.clip((c + d) / k, -50, 50)))     # x = -d
    return np.column_stack([d * gt, d * gt * np.asarray(lead, dtype=float) / 168.0])


def validate(artifact: Mapping[str, Any]) -> None:
    """Refuse an artifact the runtime cannot serve."""
    if artifact.get("spec_version") != SPEC_VERSION:
        raise ValueError(f"se1 artifact spec {artifact.get('spec_version')} != {SPEC_VERSION}")
    names = artifact.get("feature_names") or []
    if names != feature_names(tuple(artifact.get("near") or ())):
        raise ValueError("se1 feature names do not match the runtime design")
    m = artifact.get("model") or {}
    if not (len(m.get("mu", [])) == len(m.get("sd", [])) == len(names) == len(m.get("coef", [])) - 1):
        raise ValueError("se1 model dimensions do not match the feature list")
    vals = list(m["mu"]) + list(m["sd"]) + list(m["coef"])
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        raise ValueError("non-finite se1 model value")
    g = artifact.get("gate") or {}
    for key in ("c", "k", "b0", "b1"):
        if not isinstance(g.get(key), (int, float)) or not math.isfinite(g[key]):
            raise ValueError(f"se1 gate parameter {key} missing")
    if g["k"] <= 0:
        raise ValueError("se1 gate k must be positive")


# ── Live inputs (v2.22.0 step 3) ──────────────────────────────────────

LOCAL_TZ = "Europe/Helsinki"
MIN_DAY_HOURS = 20            # a day mean needs at least 20 hourly prices (as in training)


def _parse_utc(ts) -> datetime | None:
    from datetime import timezone
    try:
        if isinstance(ts, datetime):
            d = ts
        else:
            d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def hourly_prices(entries: Iterable[Mapping[str, Any]]) -> dict[datetime, float]:
    """{UTC hour: mean price} from {timestamp, price_eur_mwh} entries
    (15-minute entries are averaged into their hour, as in training)."""
    acc: dict[datetime, list[float]] = {}
    for e in entries or []:
        t = _parse_utc(e.get("timestamp"))
        try:
            v = float(e.get("price_eur_mwh"))
        except (TypeError, ValueError):
            continue
        if t is None or not math.isfinite(v):
            continue
        acc.setdefault(t.replace(minute=0, second=0, microsecond=0), []).append(v)
    return {t: sum(v) / len(v) for t, v in acc.items()}


def live_inputs(now: datetime, hours: Sequence[datetime],
                prices: Mapping[str, Mapping[datetime, float]],
                weather: Mapping[str, Mapping[datetime, float]],
                se_out: Sequence[float], se_out_now: float,
                holidays: set[str]) -> tuple[dict | None, str]:
    """Design inputs for the forecast hours, from live data.

    now        the forecast origin (UTC)
    hours      forecast target hours (UTC, after `now`)
    prices     {"SE1"|"FI"|"SE2"|"SE3": {UTC hour: EUR/MWh}}, at least 8 days back
    weather    {k: {UTC hour: value}} for k in WX and "ghi"; FI wind proxy and
               temperature, SE north / SE south / EE the same, ghi in kW/m2. Hours
               of the origin's local day before `now` count toward its mean.
    se_out     Swedish nuclear unavailable (GW) at each target hour; se_out_now at `now`
    holidays   local dates "YYYY-MM-DD" counted as Sundays

    Returns (inputs, "") or (None, reason) when a required input is missing.
    """
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    tz = ZoneInfo(LOCAL_TZ)
    now = _parse_utc(now)
    hrs = [_parse_utc(h) for h in hours]
    if now is None or any(h is None for h in hrs) or not hrs:
        return None, "bad timestamps"
    local = lambda t: t.astimezone(tz)                         # noqa: E731
    d0 = local(now).date()

    def midnight_utc(d):
        return datetime(d.year, d.month, d.day, tzinfo=tz).astimezone(now.tzinfo)

    def day_hours(d):
        s, e = midnight_utc(d), midnight_utc(d + timedelta(days=1))
        n = int(round((e - s).total_seconds() / 3600))
        return [s + timedelta(hours=i) for i in range(n)]

    def day_mean(z, d):
        vals = [prices.get(z, {}).get(t) for t in day_hours(d)]
        vals = [v for v in vals if v is not None and math.isfinite(v)]
        return sum(vals) / len(vals) if len(vals) >= MIN_DAY_HOURS else float("nan")

    def p7(z, d):
        v = [day_mean(z, d - timedelta(days=i)) for i in range(7)]
        v = [x for x in v if math.isfinite(x)]
        return sum(v) / len(v) if len(v) >= 5 else float("nan")

    for z in ("SE1",) + NEAR:
        if not math.isfinite(day_mean(z, d0)) or not math.isfinite(p7(z, d0)):
            return None, f"{z} prices: origin day or 7-day history incomplete"
    a, lvl = day_mean("SE1", d0), p7("SE1", d0)
    se1 = prices["SE1"]

    lead, lhour, dtype, doy, held_dev, lag, pub = [], [], [], [], [], [], []
    for t in hrs:
        lt = local(t)
        dt_ = lt.date()
        lead.append((t - now).total_seconds() / 3600.0)
        lhour.append(lt.hour)
        doy.append(lt.timetuple().tm_yday)
        dtype.append(2 if (dt_.isoformat() in holidays or lt.weekday() == 6)
                     else (1 if lt.weekday() == 5 else 0))
        src = min(dt_ - timedelta(days=1), d0)
        off = min(int(round((t - midnight_utc(dt_)).total_seconds() / 3600)), 23)
        hp = se1.get(midnight_utc(src) + timedelta(hours=off))
        hm = day_mean("SE1", src)
        held_dev.append(hp - hm if hp is not None and math.isfinite(hm) else float("nan"))
        lp = se1.get(t - timedelta(hours=168))
        pub.append(lp is not None)
        lag.append(lp - a if lp is not None else 0.0)
    if not all(math.isfinite(x) for x in held_dev):
        return None, "SE1 latest published day incomplete"

    wx, wx0 = {}, {}
    for k in WX + ("ghi",):
        series = weather.get(k) or {}
        v = [series.get(t) for t in hrs]
        if any(x is None or not math.isfinite(x) for x in v):
            return None, f"weather {k} missing for some forecast hours"
        wx[k] = np.asarray(v, dtype=float)
        if k != "ghi":
            # The origin day's mean over the WHOLE local day, as in training
            # (past hours as observed, the rest as forecast). Needs the hours
            # before `now`: with only the rest of the day the mean is a
            # different quantity (v2.22.0 got the list trimmed to `now`).
            # Too few hours turn the term off rather than change its input.
            today = [series.get(t) for t in day_hours(d0)]
            today = [x for x in today if x is not None and math.isfinite(x)]
            if len(today) < MIN_DAY_HOURS:
                return None, (f"weather {k}: origin day has {len(today)} hours, "
                              f"needs {MIN_DAY_HOURS}")
            wx0[k] = sum(today) / len(today)
    u = np.asarray(se_out, dtype=float)
    if u.shape != (len(hrs),) or not np.isfinite(u).all():
        return None, "Swedish nuclear schedule missing"
    inp = {"a": a, "lvl": lvl, "lead": np.asarray(lead), "lhour": np.asarray(lhour),
           "dtype": np.asarray(dtype), "doy": np.asarray(doy), "held_dev": np.asarray(held_dev),
           "lag": np.asarray(lag), "pub": np.asarray(pub, dtype=bool),
           "wx": {k: wx[k] for k in WX}, "wx0": wx0, "u_h": u, "u0": float(se_out_now),
           "ctx": [(day_mean(c, d0) - a, day_mean(c, d0) - p7(c, d0)) for c in NEAR],
           "ghi": wx["ghi"]}
    return inp, ""


def weather_series(weather_rows: Iterable[Mapping[str, Any]] | None,
                   neighbour_wind: Mapping[str, Any] | None) -> dict[str, dict[datetime, float]]:
    """{k: {UTC hour: value}} for k in WX and "ghi" from the live fetches:
    `fetch_weather()` rows (wind_weighted, temp_weighted, solar_weighted,
    timestamp) and `fetch_neighbour_wind()` ({"time": [...], area: {"wind",
    "temp"}}). Wind becomes the training's proxy, irradiance kW/m2."""
    wx: dict[str, dict[datetime, float]] = {k: {} for k in WX + ("ghi",)}
    for row in weather_rows or []:
        t = _parse_utc(row.get("timestamp"))
        if t is None:
            continue
        w, tc = row.get("wind_weighted"), row.get("temp_weighted")
        if w is not None and tc is not None:
            wx["w_fi"][t] = float(turbine(w, tc))
            wx["t_fi"][t] = float(tc)
        if row.get("solar_weighted") is not None:
            wx["ghi"][t] = float(row["solar_weighted"]) / 1000.0
    times = (neighbour_wind or {}).get("time") or []
    for i, ts in enumerate(times):
        t = _parse_utc(ts)
        if t is None:
            continue
        for area in AREAS[1:]:
            v = (neighbour_wind or {}).get(area) or {}
            try:
                w, tc = float(v["wind"][i]), float(v["temp"][i])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            if math.isfinite(w) and math.isfinite(tc):
                wx[f"w_{area}"][t] = float(turbine(w, tc))
                wx[f"t_{area}"][t] = tc
    return wx
