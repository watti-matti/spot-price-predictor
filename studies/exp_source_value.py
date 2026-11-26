"""Step 1: does each candidate data source add forecast value?

Added-value (encompassing) test on the honest baseline: the study arm of
v2.20 scored with weather as issued (exp_weather_free_l1 --issued-weather
--dump). For every candidate source:

  residual  e = actual - baseline forecast          (per origin, per hour)
  CONTROL   e ~ 1 + u + u^2                          u = lead / 168
  SOURCE    e ~ 1 + u + u^2 + x_j + x_j * u          x_j = the source's features
  PLACEBO   SOURCE with x_j taken from an origin 182 days away (alignment
            destroyed, distribution kept): what the extra parameters alone buy

All fits are robust (Huber) ridge, refitted each month on rows whose target
hour is already in the past (expanding window from 2024-07), and evaluated
on the following month. CONTROL absorbs whatever bias the baseline has, so
SOURCE - CONTROL is the value of the information itself.

Availability at the origin (07 UTC, day D) is enforced per source:
  prices (ENTSO-E A44)   hours published by p0 + 15 h (today's prices)
  load DA (ENTSO-E A65)  day-ahead forecast for local dates <= D (published
                         by 10 CET on D-1); later hours: realised load one
                         week earlier (realised known up to p0 - 2 h)
  reservoir (A72)        weekly points dated <= p0 - 10 days
  UMM nuclear            latest message version published <= p0
  neighbour weather      the forecast issued ceil(lead / 24) days before
ENTSO-E keeps only the final version of a load forecast; revisions after
publication are not visible (noted as a limitation).

Statistics per segment: MAE change vs CONTROL, DM t (HAC lag 7, per-origin
loss differences) and a moving-block bootstrap 95 % CI (14-origin blocks).

usage: python studies/exp_source_value.py --rows <issued baseline rows>
           --store <data_store used by that run> [--market data_store]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src import umm_history as um   # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = "WN+gate_cap_s9_dtl_b3|P+ARp"
FIRST_EVAL = pd.Timestamp("2024-10-01", tz="UTC")
PUBLISHED_AHEAD_H = 15
HUBER_K = 1.345


# ---------------------------------------------------------------- stats
def hac_t(d, lag=7):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return float("nan"), float("nan")
    m = d.mean()
    x = d - m
    v = x @ x / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (x[k:] @ x[:-k]) / n
    return float(m), float(m / np.sqrt(v / n)) if v > 0 else float("nan")


def block_ci(a, b, block=14, reps=1000, seed=1):
    """95 % CI of the % MAE change 100 * (1 - sum b / sum a), per-origin
    absolute-error sums a (control) and b (candidate)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    nb = int(np.ceil(n / block))
    out = np.empty(reps)
    for r in range(reps):
        st = rng.integers(0, n - block + 1, nb)
        ix = (st[:, None] + np.arange(block)).ravel()[:n]
        out[r] = 100 * (1 - b[ix].sum() / a[ix].sum())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ---------------------------------------------------------------- fitting
def huber_ridge(X, y, alpha=1.0, iters=8):
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    Z = np.column_stack([X[:, 0], (X[:, 1:] - mu) / sd])
    w = np.ones(len(y))
    P = alpha * np.eye(Z.shape[1])
    P[0, 0] = 0.0
    for _ in range(iters):
        Zw = Z * w[:, None]
        beta = np.linalg.solve(Z.T @ Zw + P, Zw.T @ y)
        r = y - Z @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        a = np.abs(r) / (HUBER_K * s)
        w = np.where(a <= 1, 1.0, 1.0 / a)
    return beta, mu, sd


def huber_predict(fit, X):
    beta, mu, sd = fit
    return np.column_stack([X[:, 0], (X[:, 1:] - mu) / sd]) @ beta


def monthly_oos(R, X):
    """Expanding-window monthly refit; prediction of the residual."""
    pred = np.full(len(R), np.nan)
    om = R["o_ts"].dt.tz_localize(None).dt.to_period("M")
    for m in sorted(om.unique()):
        m0 = m.start_time.tz_localize("UTC")
        if m0 < FIRST_EVAL:
            continue
        tr = (R["t_ts"] < m0).values & np.isfinite(X).all(1) & np.isfinite(R["e"].values)
        te = (om == m).values
        if tr.sum() < 5000 or not te.any():
            continue
        f = huber_ridge(X[tr], R["e"].values[tr])
        Xt = np.nan_to_num(X[te])
        pred[te] = huber_predict(f, Xt)
    return pred


# ---------------------------------------------------------------- features
def per_origin(series_by_origin, R):
    return series_by_origin.reindex(R["o_ts"]).values


def price_features(R, P, zones):
    """Latest known 24 h mean price per zone (asinh scale), as of p0 + 15 h."""
    cols = []
    for z in zones:
        s = P[z].copy()
        known_end = R["o_ts"] + pd.Timedelta(hours=PUBLISHED_AHEAD_H)
        roll = s.rolling(24, min_periods=18).mean()
        v = roll.reindex(pd.DatetimeIndex(known_end)).values
        cols.append(np.arcsinh(v / 50.0))
    return cols


def load_features(R, LDA, LACT, zones, local_tz="Europe/Stockholm"):
    """Known load in GW at the target hour, minus the trailing 28-day mean of
    realised load known at the origin (an anomaly, so seasonality the
    baseline already has does not dominate)."""
    t, o = R["t_ts"], R["o_ts"]
    da_known = (t.dt.tz_convert(local_tz).dt.date.values
                <= o.dt.tz_convert(local_tz).dt.date.values)
    cols = []
    for z in zones:
        da = LDA[z].reindex(pd.DatetimeIndex(t)).values
        lags = np.ceil(((t - o).dt.total_seconds() / 3600 + 2) / 168).astype(int).values
        persist = LACT[z].reindex(pd.DatetimeIndex(t - pd.to_timedelta(168 * lags, unit="h"))).values
        known = np.where(da_known & np.isfinite(da), da, persist)
        trail = LACT[z].rolling(24 * 28, min_periods=24 * 14).mean()
        ref = trail.reindex(pd.DatetimeIndex(o - pd.Timedelta(hours=2))).values
        cols.append((known - ref) / 1000.0)
    return cols


def reservoir_features(R, RES, groups):
    """Year-on-year change of the latest published weekly filling, TWh."""
    cols = []
    for zs in groups:
        s = RES[[z for z in zs if z in RES]].sum(1, min_count=1).dropna()
        yoy = (s - s.shift(52)) / 1e6
        known_at = R["o_ts"] - pd.Timedelta(days=10)
        v = yoy.reindex(yoy.index.union(pd.DatetimeIndex(known_at.unique()))).sort_index().ffill()
        cols.append(v.reindex(pd.DatetimeIndex(known_at)).values)
    return cols


def umm_features(R, M, areas, delta_from_origin=False):
    """Unavailable nuclear GW at the target hour as known at the origin."""
    cols = {a: np.zeros(len(R)) for a in areas}
    for o, g in R.groupby("o_ts").indices.items():
        known = um.as_known_at(M, o)
        hrs = pd.DatetimeIndex(R["t_ts"].values[g])
        for a in areas:
            v = um.unavailable_mw(known, hrs, a)
            if delta_from_origin:
                v = v - um.unavailable_mw(known, pd.DatetimeIndex([o]), a)[0]
            cols[a][g] = v / 1000.0
    return [cols[a] for a in areas]


def weather_features(R, W, areas, gw):
    """Wind power proxy (GW) from the issued wind forecast for each lead."""
    lead_day = np.clip(np.ceil(R["lead"].values / 24.0).astype(int), 1, 7)
    cols = []
    for a in areas:
        M = np.vstack([W[f"{a}_wind_speed_weighted_l{L}"].reindex(pd.DatetimeIndex(R["t_ts"])).values
                       for L in range(1, 8)])
        w = M[lead_day - 1, np.arange(len(R))]
        cols.append(gw[a] / (1 + np.exp(-(w - 7.5) / 1.5)))
    return cols


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--market", type=Path, default=REPO / "data_store")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--only", default=None, help="comma list of candidate names")
    args = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location("wfl1", REPO / "studies" / "exp_weather_free_l1.py")
    wfl1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wfl1)
    idx = wfl1.load_frame(args.store).index          # the frame the rows index into
    R = pd.read_parquet(args.rows, columns=["t", "o", "lead", "act", BASE])
    R["t_ts"] = pd.Series(idx[R["t"].values], index=R.index)
    R["o_ts"] = pd.Series(idx[R["o"].values], index=R.index)
    R["e"] = R["act"] - R[BASE]
    fi = pd.read_parquet(args.store / "fi_prices.parquet")["price_eur_mwh"]
    p90 = float(np.nanpercentile(fi[(fi.index >= "2023-01-01") & (fi.index < "2024-07-01")], 90))
    u = R["lead"].values / 168.0
    ctrl = np.column_stack([np.ones(len(R)), u, u ** 2])

    mk = args.market
    P = pd.read_parquet(mk / "market_prices.parquet")
    LDA = pd.read_parquet(mk / "market_load_da.parquet")
    LACT = pd.read_parquet(mk / "market_load_actual.parquet")
    RES = pd.read_parquet(mk / "market_reservoir.parquet")
    M = pd.read_parquet(mk / "market_umm_nuclear.parquet")
    W = pd.read_parquet(mk / "market_neighbour_weather_issued.parquet")
    W.index = pd.DatetimeIndex(W.index).tz_convert("UTC") if W.index.tz else W.index.tz_localize("UTC")
    unit = R["t_ts"].dt.unit
    for F in (P, LDA, LACT, RES, W):
        F.index = F.index.as_unit(unit)
    for c in ("published", "start", "stop"):
        M[c] = M[c].dt.as_unit(unit)

    cand = {
        "prices_existing_fresh (SE1, SE3, EE today)": lambda: price_features(R, P, ["SE1", "SE3", "EE"]),
        "prices_nordic_extra (SE2, SE4, NO4, DK1)": lambda: price_features(R, P, ["SE2", "SE4", "NO4", "DK1"]),
        "prices_continental (DE-LU, PL, LT, LV)": lambda: price_features(R, P, ["DE_LU", "PL", "LT", "LV"]),
        "load_FI": lambda: load_features(R, LDA, LACT, ["FI"]),
        "load_SE (SE1-SE4)": lambda: load_features(R, LDA, LACT, ["SE1", "SE2", "SE3", "SE4"]),
        "load_EE": lambda: load_features(R, LDA, LACT, ["EE"]),
        "reservoir (SE, NO yoy)": lambda: reservoir_features(
            R, RES, [("SE1", "SE2", "SE3", "SE4"), ("NO1", "NO2", "NO3", "NO4", "NO5")]),
        "umm_nuclear_SE3": lambda: umm_features(R, M, ["SE3"]),
        "umm_nuclear_FI_change": lambda: umm_features(R, M, ["FI"], delta_from_origin=True),
        "weather_se_north": lambda: weather_features(R, W, ["se_north"], {"se_north": 8.6}),
        "weather_se_south": lambda: weather_features(R, W, ["se_south"], {"se_south": 5.7}),
        "weather_ee": lambda: weather_features(R, W, ["ee"], {"ee": 0.7}),
    }
    if args.only:
        keep = args.only.split(",")
        cand = {k: v for k, v in cand.items() if any(k.startswith(x) for x in keep)}

    print("fitting CONTROL", flush=True)
    R["CONTROL"] = R[BASE] + monthly_oos(R, ctrl)
    # the smooth form gets its own control: the same price-level terms with
    # no source data, so a smooth candidate is credited only for its data
    blev = np.arcsinh(R[BASE].values / 50.0)
    blev = blev - np.nanmean(blev)
    ctrl_s = np.column_stack([ctrl, blev, blev ** 2])
    print("fitting CONTROL_smooth", flush=True)
    R["CONTROL_smooth"] = R[BASE] + monthly_oos(R, ctrl_s)
    ev = R["CONTROL"].notna().values
    D = R[ev].copy()
    month = D["t_ts"].dt.month
    segs = {"all": np.ones(len(D), bool),
            "winter (Nov-Feb)": month.isin([11, 12, 1, 2]).values,
            "top-10 % hours": (D["act"] >= p90).values,
            "lead days 1-2": (D["lead"] <= 48).values,
            "lead days 3-5": ((D["lead"] > 48) & (D["lead"] <= 120)).values,
            "lead days 6-7": (D["lead"] > 120).values}

    def score(col, ctl="CONTROL"):
        out = {}
        for s, m in segs.items():
            d = D[m]
            ac = (d[ctl] - d["act"]).abs()
            ab = (d[col] - d["act"]).abs()
            a = ac.groupby(d["o"]).sum().values
            b = ab.groupby(d["o"]).sum().values
            n = ac.groupby(d["o"]).count().values
            _, t = hac_t(a - b)          # per-origin error sums: same weighting as gain_pct
            lo, hi = block_ci(a, b)
            out[s] = {"mae": float(ab.mean()), "control_mae": float(ac.mean()),
                      "gain_pct": float(100 * (1 - ab.sum() / ac.sum())),
                      "ci95": [lo, hi], "dm_t": t}
        return out

    res = {"protocol": {"baseline": BASE, "first_eval": str(FIRST_EVAL.date()),
                        "eval_end": str(D["t_ts"].max()), "origins": int(D["o"].nunique()),
                        "hours": int(len(D)), "p90": p90},
           "baseline_vs_control": {}, "candidates": {}}
    D["BASE"] = D[BASE]
    res["baseline_vs_control"] = score("BASE")
    res["control_smooth_vs_control"] = score("CONTROL_smooth")
    for k, v in res["control_smooth_vs_control"].items():
        print(f"   CONTROL_smooth vs CONTROL  {k:18s} {v['gain_pct']:+6.2f} %  t {v['dm_t']:+5.2f}", flush=True)
    # feature redundancy: ENTSO-E A44 vs the keyless sources the model reads now
    try:
        NB = pd.read_parquet(args.store / "fi_neighbor_prices.parquet")
        NB = NB.resample("1h").mean()      # quarter-hours since 2025-10, as the model reads them
        NB.index = NB.index.as_unit(P.index.unit)
        red = {}
        for z, c in (("SE1", "se1"), ("SE3", "se3"), ("EE", "ee")):
            j = pd.concat([P[z], NB[c]], axis=1, join="inner").dropna()
            red[z] = {"hours": int(len(j)), "mean_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().mean()),
                      "share_identical_0.01": float(((j.iloc[:, 0] - j.iloc[:, 1]).abs() < 0.01).mean())}
        res["a44_vs_current_sources"] = red
        print("A44 vs current price sources:", red, flush=True)
    except Exception as e:                            # noqa: BLE001
        print("redundancy check skipped:", type(e).__name__)

    def shift_origins(cols, days=182):
        """Placebo: each origin gets the features of the origin `days` away."""
        o = R["o"].values
        uniq = np.unique(o)
        rank = {v: i for i, v in enumerate(uniq)}
        k = len(uniq) // 2
        src_o = uniq[(np.vectorize(rank.get)(o) + k) % len(uniq)]
        key = pd.MultiIndex.from_arrays([o, R["lead"].values])
        out = []
        for c in cols:
            s = pd.Series(c, index=key)
            out.append(s.reindex(pd.MultiIndex.from_arrays([src_o, R["lead"].values])).values)
        return out

    def design(Z, form):
        if form == "linear":                 # x, x * u
            return np.column_stack([ctrl, Z, Z * u[:, None]])
        # smooth: + x * (baseline price level) + x^2, still no thresholds
        return np.column_stack([ctrl_s, Z, Z * u[:, None], Z * blev[:, None], Z ** 2])

    def run(cols, form):
        Xs = np.column_stack(cols)
        Xs = np.where(np.isfinite(Xs), Xs, np.nanmean(Xs, 0))
        D["CAND"] = (R[BASE] + monthly_oos(R, design(Xs, form)))[ev].values
        ctl = "CONTROL" if form == "linear" else "CONTROL_smooth"
        D["CAND"] = D["CAND"].fillna(D[ctl])
        pl = np.column_stack(shift_origins(cols))
        pl = np.where(np.isfinite(pl), pl, np.nanmean(pl, 0))
        D["PLAC"] = (R[BASE] + monthly_oos(R, design(pl, form)))[ev].values
        D["PLAC"] = D["PLAC"].fillna(D[ctl])
        return score("CAND", ctl), score("PLAC", ctl)

    all_cols = {}
    for name, fn in cand.items():
        cols = fn()
        all_cols[name] = cols
        cover = float(np.isfinite(np.column_stack(cols)).all(1)[ev].mean())
        res["candidates"][name] = {"coverage": cover}
        for form in ("linear", "smooth"):
            print(f"candidate {name}  [{form}]", flush=True)
            sc, sp = run(cols, form)
            res["candidates"][name][form] = {"source": sc,
                                             "placebo": {k: v["gain_pct"] for k, v in sp.items()}}
            for k in segs:
                v = sc[k]
                print(f"   {k:18s} gain {v['gain_pct']:+6.2f} %  CI [{v['ci95'][0]:+5.2f}, {v['ci95'][1]:+5.2f}]"
                      f"  t {v['dm_t']:+5.2f}   placebo {sp[k]['gain_pct']:+6.2f} %", flush=True)
        print(f"   coverage {cover:.1%}", flush=True)

    # every source together (linear form, fewer parameters): joint value
    if len(all_cols) > 1:
        print("candidate ALL sources together  [linear]", flush=True)
        sc, sp = run([c for cols in all_cols.values() for c in cols], "linear")
        res["all_sources_linear"] = {"source": sc, "placebo": {k: v["gain_pct"] for k, v in sp.items()}}
        for k in segs:
            v = sc[k]
            print(f"   {k:18s} gain {v['gain_pct']:+6.2f} %  CI [{v['ci95'][0]:+5.2f}, {v['ci95'][1]:+5.2f}]"
                  f"  t {v['dm_t']:+5.2f}   placebo {sp[k]['gain_pct']:+6.2f} %", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    jp = args.out / "exp_source_value.json"
    jp.write_text(json.dumps(res, indent=1))
    print(f"wrote {jp}")


if __name__ == "__main__":
    main()
