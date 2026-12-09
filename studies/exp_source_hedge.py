"""Which data sources add genuinely new information to the current model?

A hedged added-value test. It extends `exp_source_value.py` (Step 1,
2026-11-26) in three ways:
  1. the baseline is today's model, not v2.20: the v2.21 recipe with L3 plus
     the v2.22 FI-SE1 term switched on (`recipe_L3+gate_15_10`), or, with
     --baseline off, the same recipe without the term (what runs live while
     the term is in shadow);
  2. never-tested ENTSO-E sources are added: realised generation per type
     (A75), realised border flows (A11) and Nord Pool transmission UMM;
  3. a candidate counts as new information only if it passes EVERY hedge
     criterion below. The criteria were fixed in this docstring before the
     first run; nothing is tuned on the evaluation rows.

Residual test, as in Step 1 (fits on rows whose target hour has elapsed,
monthly expanding refit, robust Huber ridge, scored the next month):
  residual  e = actual - baseline forecast
  CONTROL   e ~ 1 + u + u^2                           u = lead / 168
  SOURCE    e ~ CONTROL + x + x*u                     (linear form)
            e ~ CONTROL_s + x + x*u + x*lvl + x^2     (smooth form)
CONTROL absorbs the baseline's own bias, so SOURCE - CONTROL is the value
of the data. Only hours not yet published at the 06 UTC origin are scored
(lead >= 16 h). Evaluation: origins from 2025-03 to the end of the rows.

Hedge criteria (all must hold, per candidate and form):
  C1 significance   all-hours MAE gain > 0 with DM t >= 2 (per-origin loss
                    differences, Bartlett HAC 7)
  C2 multiplicity   Romano-Wolf step-down family-wise p <= 0.05 over every
                    candidate x form in the run (moving-block bootstrap of
                    origins, 14-origin blocks, 2000 draws): the family size
                    is the price of testing many sources
  C3 placebo        the gain beats all 8 placebos, each the same features
                    taken from an origin shifted by k/9 of the span
                    (k = 1..8): alignment destroyed, distribution kept
  C4 stability      gain > 0 in both halves of the evaluation span, and in
                    at least 60 % of the evaluation months
  C5 tail guard     winter (Nov-Feb) and top-10 % price hours no worse
                    than -1 %
  C6 shrinkage      out-of-sample gain >= 0.5 x in-sample gain (the fit's
                    gain on its own training rows); a source whose
                    in-sample gain mostly vanishes out of sample is fitting
                    noise
  C7 encompassing   survivors of C1-C6 are fitted jointly; each must still
                    give DM t >= 2 against the joint model without it

Controls: a pure-noise feature (must fail) and the neighbour wind weather
the model already uses (should fail as redundant).

Availability at the origin o (06 UTC, day D), per source:
  A44 prices          hours published by o + 15 h (today's prices)
  A65 load            day-ahead forecast for local dates <= D, else the
                      realised load one week earlier
  A72 reservoirs      weekly points dated <= o - 10 days
  UMM nuclear / tx    the latest message version published <= o
  A11 flows           realised up to o - 3 h
  A75 generation      realised up to o - 3 h
  neighbour weather   the forecast issued ceil(lead / 24) days before

Robustness: --rows exp_weather_free_l1_nf_rows.parquet --baseline off gives
the recipe from 2024-07, so the residual fits get eight more months of
training (same evaluation window), or, with --first-eval 2024-10, a longer
evaluation window.

usage: python studies/exp_source_hedge.py [--baseline on|off] [--only a,b]
           [--rows R] [--first-eval YYYY-MM] [--tag T]
"""
from __future__ import annotations

import argparse
import importlib.util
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sv = _load("sv", REPO / "studies" / "exp_source_value.py")

ROWS = REPO / "studies/results/exp_fi_se1_asym_noNO4noRes_rows.parquet"
BASELINES = {"on": "recipe_L3+gate_15_10", "off": "WN+gate_cap_s9_dtl_b3_nwc|P+ARp"}
FIRST_EVAL = pd.Timestamp("2025-03-01", tz="UTC")
REALISED_LAG_H = 3
N_PLACEBO = 8
RW_DRAWS = 2000
BLOCK = 14
GW = {"se_north": 8.6, "se_south": 5.7, "ee": 0.7}


# ---------------------------------------------------------------- fitting
def monthly_oos(R, X):
    """Expanding monthly refit. Returns the out-of-sample prediction and,
    per row of every month's training set, the in-sample prediction summed
    as (abs-error sum of fit, abs-error sum of zero-correction)."""
    pred = np.full(len(R), np.nan)
    is_fit, is_ctl = 0.0, 0.0
    om = R["o_ts"].dt.tz_localize(None).dt.to_period("M")
    e = R["e"].values
    for m in sorted(om.unique()):
        m0 = m.start_time.tz_localize("UTC")
        if m0 < FIRST_EVAL:
            continue
        tr = (R["t_ts"] < m0).values & np.isfinite(X).all(1) & np.isfinite(e)
        te = (om == m).values
        if tr.sum() < 5000 or not te.any():
            continue
        f = sv.huber_ridge(X[tr], e[tr])
        pred[te] = sv.huber_predict(f, np.nan_to_num(X[te]))
        is_fit += np.abs(e[tr] - sv.huber_predict(f, X[tr])).sum()
        is_ctl += np.abs(e[tr]).sum()
    return pred, (is_fit, is_ctl)


# ---------------------------------------------------------------- features
def realised_at_origin(R, s, window_h, lag_h=REALISED_LAG_H):
    """Mean of a realised hourly series over the window ending o - lag."""
    s = s.resample("h").mean()                  # contiguous: windows are hours
    roll = s.rolling(window_h, min_periods=max(1, window_h * 2 // 3)).mean()
    return roll.reindex(pd.DatetimeIndex(R["o_ts"] - pd.Timedelta(hours=lag_h))).values


def flow_features(R, F):
    """Net import into FI per border, GW, last 24 h known at the origin."""
    cols = []
    for z in ("SE1", "SE3", "EE", "NO4"):
        net = F.get(f"{z}>FI", 0) - F.get(f"FI>{z}", 0)
        cols.append(realised_at_origin(R, net, 24) / 1000.0)
    return cols


def transmission_features(R, T):
    """Unavailable border capacity (GW) at the target hour as known at the
    origin, import into FI and export out of FI."""
    T = T.copy()
    T["area"] = T["from_area"] + ">" + T["to_area"]
    imp = [d for d in T["area"].unique() if d.endswith(">FI")]
    exp = [d for d in T["area"].unique() if d.startswith("FI>")]
    ci, ce = np.zeros(len(R)), np.zeros(len(R))
    for o, g in R.groupby("o_ts").indices.items():
        known = um.as_known_at(T, o)
        hrs = pd.DatetimeIndex(R["t_ts"].values[g])
        ci[g] = sum(um.unavailable_mw(known, hrs, d) for d in imp) / 1000.0
        ce[g] = sum(um.unavailable_mw(known, hrs, d) for d in exp) / 1000.0
    return [ci, ce]


def wind_proxy(W, area, lead_day, t):
    M = np.vstack([W[f"{area}_wind_speed_weighted_l{L}"].reindex(t).values for L in range(1, 8)])
    w = M[np.clip(lead_day, 1, 7) - 1, np.arange(len(t))]
    return GW[area] / (1 + np.exp(-(w - 7.5) / 1.5))


def wind_scaled_features(R, G, W):
    """Issued SE wind proxy, rescaled by how much SE wind the grid actually
    produced per unit of proxy over the 28 days before the origin. The
    proxy for past hours is the lead-1 forecast, so the ratio is
    origin-known. Columns: (ratio - 1) * proxy, north and south."""
    t = pd.DatetimeIndex(R["t_ts"])
    lead_day = np.ceil(R["lead"].values / 24.0).astype(int)
    cols = []
    for area, zones in (("se_north", ("SE1", "SE2")), ("se_south", ("SE3", "SE4"))):
        gen = G[[f"{z}_B19" for z in zones]].sum(1, min_count=1) / 1000.0
        past = GW[area] / (1 + np.exp(-(W[f"{area}_wind_speed_weighted_l1"] - 7.5) / 1.5))
        j = pd.concat([gen, past], axis=1).resample("h").mean()
        j[j.isna().any(axis=1)] = np.nan       # both or neither
        ratio = (j.iloc[:, 0].rolling(24 * 28, min_periods=24 * 14).sum()
                 / j.iloc[:, 1].rolling(24 * 28, min_periods=24 * 14).sum())
        ratio = ratio.reindex(ratio.index.union(pd.DatetimeIndex(R["o_ts"].unique()))).ffill()
        r = ratio.reindex(pd.DatetimeIndex(R["o_ts"] - pd.Timedelta(hours=REALISED_LAG_H))).values
        prox = wind_proxy(W, area, lead_day, t)
        cols.append((r / np.nanmedian(r) - 1.0) * prox)
    return cols


def wind_nowcast_features(R, G, W):
    """Realised SE wind minus its lead-1 proxy over the last 6 h known at
    the origin (forecast-error persistence), fading with lead (e-fold 24 h)."""
    fade = np.exp(-R["lead"].values / 24.0)
    cols = []
    for area, zones in (("se_north", ("SE1", "SE2")), ("se_south", ("SE3", "SE4"))):
        gen = G[[f"{z}_B19" for z in zones]].sum(1, min_count=1) / 1000.0
        past = GW[area] / (1 + np.exp(-(W[f"{area}_wind_speed_weighted_l1"] - 7.5) / 1.5))
        err = (gen - past.reindex(gen.index))
        cols.append(realised_at_origin(R, err, 6) * fade)
    return cols


def nuclear_actual_features(R, G):
    """SE3 nuclear: last 24 h output minus the 365-day max of daily means
    (a deficit, GW), and its change over the last 3 days."""
    s = G["SE3_B14"] / 1000.0
    # the cap known on day d uses daily means up to d - 1 (no same-day hours)
    cap = s.resample("1D").mean().rolling(365, min_periods=60).max().shift(1)
    s = s.resample("h").mean()
    cap = cap.reindex(s.index, method="ffill")
    now = realised_at_origin(R, s - cap, 24)
    before = realised_at_origin(R, s - cap, 24, lag_h=REALISED_LAG_H + 72)
    return [now, now - before]


def hydro_features(R, G):
    """SE1-SE3 + NO4 hydro output (GW): 7-day mean minus the 28-day mean,
    and 7-day mean minus the same week a year earlier."""
    cols = [c for c in G.columns if c.endswith(("_B12", "_B11")) and G[c].notna().any()]
    s = G[cols].sum(1, min_count=len(cols) - 1) / 1000.0
    m7 = realised_at_origin(R, s, 24 * 7)
    m28 = realised_at_origin(R, s, 24 * 28)
    m7y = realised_at_origin(R, s, 24 * 7, lag_h=REALISED_LAG_H + 24 * 364)
    return [m7 - m28, m7 - m7y]


def oil_shale_features(R, G):
    """Estonian oil shale output (GW): last 24 h level and minus 28-day mean."""
    s = G["EE_B07"] / 1000.0
    a = realised_at_origin(R, s, 24)
    return [a, a - realised_at_origin(R, s, 24 * 28)]


def noise_features(R, seed=7):
    rng = np.random.default_rng(seed)
    o = R["o"].values
    per_o = pd.Series(rng.standard_normal(o.max() + 1))
    return [per_o.values[o], rng.standard_normal(len(R))]


# ---------------------------------------------------------------- stats
def per_origin_sums(D, col, ctl, mask):
    d = D[mask]
    a = (d[ctl] - d["act"]).abs().groupby(d["o"]).sum()
    b = (d[col] - d["act"]).abs().groupby(d["o"]).sum()
    return a, b


def romano_wolf(diffs: pd.DataFrame, draws=RW_DRAWS, block=BLOCK, seed=3):
    """One-sided step-down family-wise p-values for mean(diff) > 0.
    diffs: origins x tests, aligned on the same origins."""
    X = diffs.values
    n, k = X.shape
    mu = X.mean(0)
    se = np.array([abs(mu[j] / sv.hac_t(X[:, j])[1]) if np.isfinite(sv.hac_t(X[:, j])[1])
                   and sv.hac_t(X[:, j])[1] != 0 else np.inf for j in range(k)])
    t = mu / se
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    tstar = np.empty((draws, k))
    for r in range(draws):
        st = rng.integers(0, n - block + 1, nb)
        ix = (st[:, None] + np.arange(block)).ravel()[:n]
        tstar[r] = (X[ix].mean(0) - mu) / se
    order = np.argsort(-t)
    p = np.empty(k)
    prev = 0.0
    for s, j in enumerate(order):
        rest = order[s:]
        mx = tstar[:, rest].max(1)
        pj = max(prev, float((mx >= t[j]).mean()))
        p[j] = pj
        prev = pj
    return dict(zip(diffs.columns, p)), dict(zip(diffs.columns, t))


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=list(BASELINES), default="on")
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--market", type=Path, default=REPO / "data_store")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--only", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--first-eval", default=None,
                    help="first evaluation month (default 2025-03)")
    args = ap.parse_args()
    global FIRST_EVAL
    if args.first_eval:
        FIRST_EVAL = pd.Timestamp(args.first_eval, tz="UTC")
    base = BASELINES[args.baseline]
    mk = args.market

    # rows index into the frame of the store they were built on; find its
    # start by matching the actual prices (the store keeps a rolling 4 years)
    fi = pd.read_parquet(mk / "fi_prices.parquet")["price_eur_mwh"]
    fi.index = pd.DatetimeIndex(fi.index).tz_convert("UTC")
    fi = fi.resample("h").mean()
    R = pd.read_parquet(args.rows, columns=["t", "o", "lead", "act", base])
    R = R[R["lead"] >= 16].reset_index(drop=True)   # hours unpublished at the origin
    sub = R.iloc[::97]
    best = None
    for k in range(-24 * 400, 24 * 30):
        ts = fi.index[0] + pd.to_timedelta(sub["t"].values + k, unit="h")
        v = fi.reindex(ts).values
        ok = np.isfinite(v)
        if ok.sum() < 0.9 * len(sub):
            continue
        err = np.mean(np.abs(v[ok] - sub["act"].values[ok]))
        if best is None or err < best[0]:
            best = (err, k)
        if err < 1e-6:
            break
    assert best and best[0] < 1e-3, f"rows do not align with the price store ({best})"
    t0 = fi.index[0] + pd.Timedelta(hours=best[1])
    R["t_ts"] = t0 + pd.to_timedelta(R["t"].values, unit="h")
    R["o_ts"] = t0 + pd.to_timedelta(R["o"].values, unit="h")
    assert (R["o_ts"].dt.hour == 6).all(), "origins are not 06 UTC"
    R["e"] = R["act"] - R[base]
    p90 = float(np.nanpercentile(fi[(fi.index >= "2023-01-01") & (fi.index < "2024-07-01")], 90))
    u = R["lead"].values / 168.0
    ctrl = np.column_stack([np.ones(len(R)), u, u ** 2])
    blev = np.arcsinh(R[base].values / 50.0)
    blev = blev - np.nanmean(blev)
    ctrl_s = np.column_stack([ctrl, blev, blev ** 2])

    def rd(name):
        d = pd.read_parquet(mk / f"market_{name}.parquet")
        if isinstance(d.index, pd.DatetimeIndex):
            d.index = (d.index.tz_convert("UTC") if d.index.tz else d.index.tz_localize("UTC")).as_unit("ns")
        return d

    P, LDA, LACT, RES = rd("prices"), rd("load_da"), rd("load_actual"), rd("reservoir")
    F, W = rd("flows"), rd("neighbour_weather_issued")
    G = rd("generation") if (mk / "market_generation.parquet").exists() else None
    M = pd.read_parquet(mk / "market_umm_nuclear.parquet")
    T = pd.read_parquet(mk / "market_umm_transmission.parquet")
    T = T[(T["from_area"] == "FI") | (T["to_area"] == "FI")]
    for X in (M, T):
        for c in ("published", "start", "stop"):
            X[c] = X[c].dt.as_unit("ns")
    R["t_ts"] = R["t_ts"].dt.as_unit("ns")
    R["o_ts"] = R["o_ts"].dt.as_unit("ns")

    cand = {
        "control_noise": lambda: noise_features(R),
        "control_weather_se_north (in model)": lambda: sv.weather_features(R, W, ["se_north"], GW),
        "A44 prices SE1/SE3/EE today": lambda: sv.price_features(R, P, ["SE1", "SE3", "EE"]),
        "A44 prices SE2/SE4/NO4/DK1": lambda: sv.price_features(R, P, ["SE2", "SE4", "NO4", "DK1"]),
        "A44 prices DE/PL/LT/LV": lambda: sv.price_features(R, P, ["DE_LU", "PL", "LT", "LV"]),
        "A65 load FI": lambda: sv.load_features(R, LDA, LACT, ["FI"]),
        "A65 load SE1-SE4": lambda: sv.load_features(R, LDA, LACT, ["SE1", "SE2", "SE3", "SE4"]),
        "A65 load EE": lambda: sv.load_features(R, LDA, LACT, ["EE"]),
        "A72 reservoirs SE/NO yoy": lambda: sv.reservoir_features(
            R, RES, [("SE1", "SE2", "SE3", "SE4"), ("NO1", "NO2", "NO3", "NO4", "NO5")]),
        "UMM nuclear SE3": lambda: sv.umm_features(R, M, ["SE3"]),
        "UMM nuclear FI change": lambda: sv.umm_features(R, M, ["FI"], delta_from_origin=True),
        "UMM transmission FI borders": lambda: transmission_features(R, T),
        "A11 flows net import FI": lambda: flow_features(R, F),
        "A75 SE wind capacity scale": lambda: wind_scaled_features(R, G, W),
        "A75 SE wind nowcast error": lambda: wind_nowcast_features(R, G, W),
        "A75 SE3 nuclear output": lambda: nuclear_actual_features(R, G),
        "A75 SE/NO4 hydro output": lambda: hydro_features(R, G),
        "A75 EE oil shale output": lambda: oil_shale_features(R, G),
    }
    if args.only:
        keep = args.only.split(",")
        cand = {k: v for k, v in cand.items() if any(k.startswith(x) for x in keep)}

    print(f"baseline {base}; fitting controls", flush=True)
    c_pred, c_is = monthly_oos(R, ctrl)
    cs_pred, cs_is = monthly_oos(R, ctrl_s)
    R["CONTROL"] = R[base] + c_pred
    R["CONTROL_smooth"] = R[base] + cs_pred
    ev = R["CONTROL"].notna().values & R["CONTROL_smooth"].notna().values
    D = R[ev].copy()
    month = D["t_ts"].dt.month
    eo = np.sort(D["o_ts"].unique())
    mid = eo[len(eo) // 2]
    segs = {"all": np.ones(len(D), bool),
            "winter": month.isin([11, 12, 1, 2]).values,
            "top10": (D["act"] >= p90).values,
            "half1": (D["o_ts"] < mid).values,
            "half2": (D["o_ts"] >= mid).values}
    D["om"] = D["o_ts"].dt.tz_localize(None).dt.to_period("M").astype(str)

    def gain(col, ctl, mask):
        d = D[mask]
        return float(100 * (1 - (d[col] - d["act"]).abs().sum() / (d[ctl] - d["act"]).abs().sum()))

    def design(Z, form):
        if form == "linear":
            return np.column_stack([ctrl, Z, Z * u[:, None]])
        return np.column_stack([ctrl_s, Z, Z * u[:, None], Z * blev[:, None], Z ** 2])

    def fill(cols):
        Xs = np.column_stack(cols).astype(float)
        return np.where(np.isfinite(Xs), Xs, np.nanmean(Xs, 0))

    def shift(cols, k):
        o = R["o"].values
        uniq = np.unique(o)
        rank = pd.Series(np.arange(len(uniq)), index=uniq)
        src = uniq[(rank.reindex(o).values + k) % len(uniq)]
        key = pd.MultiIndex.from_arrays([o, R["lead"].values])
        out = []
        for c in cols:
            s = pd.Series(np.asarray(c, float), index=key)
            s = s[~s.index.duplicated()]
            out.append(s.reindex(pd.MultiIndex.from_arrays([src, R["lead"].values])).values)
        return out

    def fit_col(Xs, form):
        ctl = "CONTROL" if form == "linear" else "CONTROL_smooth"
        pred, isg = monthly_oos(R, design(Xs, form))
        col = (R[base] + pred)[ev].values
        return np.where(np.isfinite(col), col, D[ctl].values), ctl, isg

    res = {"protocol": {"baseline": base, "first_eval": str(FIRST_EVAL.date()),
                        "eval_end": str(D["t_ts"].max()), "origins": int(D["o"].nunique()),
                        "hours": int(len(D)), "p90": p90, "split": str(pd.Timestamp(mid)),
                        "criteria": "C1 t>=2; C2 RW p<=0.05; C3 beats 8 placebos; "
                                    "C4 both halves and >=60 % months; C5 winter, top10 >= -1 %; "
                                    "C6 OOS >= 0.5 IS; C7 leave-one-out from joint t>=2"},
           "baseline_mae": {s: float((D[base] - D["act"]).abs()[m].mean()) for s, m in segs.items()},
           "control_vs_baseline": {s: gain("CONTROL", base, m) for s, m in segs.items()},
           "candidates": {}}
    # in-sample gain of the controls over no correction, for C6 reference
    diffs = {}
    feats = {}
    nU = len(np.unique(R["o"].values))
    for name, fn in cand.items():
        cols = fn()
        feats[name] = cols
        Xs = fill(cols)
        cover = float(np.isfinite(np.column_stack(cols).astype(float)).all(1)[ev].mean())
        res["candidates"][name] = {"coverage": cover}
        for form in ("linear", "smooth"):
            col, ctl, isg = fit_col(Xs, form)
            D["CAND"] = col
            ctl_is = c_is if form == "linear" else cs_is
            is_gain = float(100 * (1 - isg[0] / ctl_is[0]))
            g = {s: gain("CAND", ctl, m) for s, m in segs.items()}
            a, b = per_origin_sums(D, "CAND", ctl, segs["all"])
            _, t = sv.hac_t((a - b).values)
            tw = sv.hac_t(np.subtract(*per_origin_sums(D, "CAND", ctl, segs["winter"])).values)[1]
            tt = sv.hac_t(np.subtract(*per_origin_sums(D, "CAND", ctl, segs["top10"])).values)[1]
            mg = D.groupby("om").apply(
                lambda d: 1 - (d["CAND"] - d["act"]).abs().sum() / (d[ctl] - d["act"]).abs().sum(),
                include_groups=False)
            plac = []
            for k in range(1, N_PLACEBO + 1):
                Xp = fill(shift(cols, int(round(k * nU / (N_PLACEBO + 1)))))
                D["PLAC"], _, _ = fit_col(Xp, form)
                plac.append(gain("PLAC", ctl, segs["all"]))
            diffs[(name, form)] = (a - b)
            res["candidates"][name][form] = {
                "gain_pct": g, "dm_t": float(t), "dm_t_winter": float(tw), "dm_t_top10": float(tt),
                "is_gain_pct": is_gain, "month_pos_share": float((mg > 0).mean()),
                "months": int(len(mg)), "placebo_gain_pct": plac}
            print(f"{name:38s} {form:6s} all {g['all']:+6.2f} % t {t:+5.2f} | win {g['winter']:+6.2f} "
                  f"top {g['top10']:+6.2f} | halves {g['half1']:+5.2f}/{g['half2']:+5.2f} "
                  f"months+ {(mg > 0).mean():4.0%} | IS {is_gain:+5.2f} | placebo max {max(plac):+5.2f}",
                  flush=True)

    # C2: Romano-Wolf over the whole family
    Dd = pd.DataFrame({f"{n}|{f}": v for (n, f), v in diffs.items()}).dropna()
    p_rw, t_rw = romano_wolf(Dd)
    survivors = []
    for name in cand:
        for form in ("linear", "smooth"):
            r = res["candidates"][name][form]
            g = r["gain_pct"]
            crit = {
                "C1": g["all"] > 0 and r["dm_t"] >= 2,
                "C2": p_rw[f"{name}|{form}"] <= 0.05,
                "C3": g["all"] > max(r["placebo_gain_pct"]),
                "C4": g["half1"] > 0 and g["half2"] > 0 and r["month_pos_share"] >= 0.6,
                "C5": g["winter"] >= -1 and g["top10"] >= -1,
                "C6": r["is_gain_pct"] > 0 and g["all"] >= 0.5 * r["is_gain_pct"],
            }
            r["rw_p"] = p_rw[f"{name}|{form}"]
            r["criteria"] = crit
            r["passes_c1_c6"] = all(crit.values())
        best = [f for f in ("linear", "smooth") if res["candidates"][name][f]["passes_c1_c6"]]
        if best:
            survivors.append((name, best[0]))        # linear first: fewer parameters
    print("survivors of C1-C6:", survivors, flush=True)

    # C7: leave-one-out from the joint model of the survivors
    res["encompassing"] = {}
    if len(survivors) >= 2:
        def joint(members):
            Z = [design(fill(feats[n]), f)[:, (3 if f == "linear" else 5):] for n, f in members]
            X = np.column_stack([ctrl_s] + Z)
            pred, _ = monthly_oos(R, X)
            return np.where(np.isfinite((R[base] + pred)[ev].values),
                            (R[base] + pred)[ev].values, D["CONTROL_smooth"].values)
        D["JOINT"] = joint(survivors)
        res["encompassing"]["joint_gain_vs_control_smooth"] = gain("JOINT", "CONTROL_smooth", segs["all"])
        for i, (n, f) in enumerate(survivors):
            D["LOO"] = joint([s for j, s in enumerate(survivors) if j != i])
            a, b = per_origin_sums(D, "JOINT", "LOO", segs["all"])
            _, t = sv.hac_t((a - b).values)
            gj = gain("JOINT", "LOO", segs["all"])
            res["encompassing"][n] = {"gain_over_joint_without": gj, "dm_t": float(t), "C7": gj > 0 and t >= 2}
            print(f"C7 {n:38s} adds {gj:+5.2f} % over the others, t {t:+5.2f}", flush=True)
    elif len(survivors) == 1:
        res["encompassing"][survivors[0][0]] = {"C7": True, "note": "only survivor"}

    res["new_information"] = [n for n, f in survivors
                              if res["encompassing"].get(n, {}).get("C7", False)]
    print("NEW INFORMATION:", res["new_information"], flush=True)
    jp = args.out / f"exp_source_hedge_{args.baseline}{args.tag}.json"
    jp.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {jp}")


if __name__ == "__main__":
    main()
