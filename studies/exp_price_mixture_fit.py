"""Step 3: the FITTED FI coupling mixture, monthly expanding refit.

Inputs per (06 UTC origin, forecast hour), all out of sample and known at
the origin:
  P_SE1, P_EE, P_SE3   exp_neighbour_hourly_model.py rows (monthly refit)
  P_OWN                the v2.21 recipe forecast (harness rows, monthly refit)
  weather              FI wind proxy at the target hour, as issued for its lead
  supply               Swedish nuclear out at the target hour, UMM as known
  persistence          same-hour coupling state of the latest published day,
                       and that day's SE1 / EE / OWN shares
  calendar             local hour (cyclic), day type, annual, lead

1. Coupling probabilities pi_k(h), k in {SE1, EE, OWN}: multinomial
   logistic regression; degree-2 polynomial of the continuous drivers
   (the price forecasts, their spreads, FI wind, Swedish outage), no splits.
2. Combination, linear in coefficients, smooth in lead (l = lead / 168):
       FI = c0 + c1 l + sum_k (a_k + b_k l) * pi_k * P_k
   Least squares on the training rows' out-of-sample inputs.
Both are refit every month on rows whose target hour is realised before the
month starts (from 2024-07, the first out-of-sample neighbour forecasts).
Only hours not yet published at the origin are used or scored.

Arms
  recipe        P_OWN
  mix_fixed     sum pi_k P_k with the fitted pi, no combination fit
  mix_fit       the fitted combination
  mix_fit_own   the fitted combination without P_SE3 in the pi drivers (control)

Run: python studies/exp_price_mixture_fit.py [--eval-start 2025-01-01]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "studies"))
import exp_weather_free_l1 as W  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = "WN+gate_cap_s9_dtl_b3_nwc|P"
BASE_AR = BASE + "+ARp"
P90 = 123.5
TOL = 0.5
STATES = ("SE1", "EE", "OWN")
MAX_FIT = 40_000          # rows per logistic fit (fixed-stride sample of the training rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--eval-start", default="2025-01-01")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--neighbour-rows", type=Path,
                    default=REPO / "studies/results/exp_neighbour_hourly_model_rows.parquet")
    ap.add_argument("--neighbour-col", default="model",
                    help="forecast column, e.g. 'm:+near+shape' in the ablation rows")
    args = ap.parse_args()
    eval_start = pd.Timestamp(args.eval_start, tz="UTC")

    df = W.load_frame(args.data_store)
    idx = df.index
    E = pd.read_parquet(args.neighbour_rows)
    print(f"neighbour forecasts: {args.neighbour_rows.name} [{args.neighbour_col}]")
    R = pd.read_parquet(REPO / "studies/results/exp_weather_free_l1_nf_rows.parquet")
    M = R[["o", "t", "lead", "act", BASE, BASE_AR]]
    for z in ("SE1", "EE", "SE3"):
        Ez = E[E.zone == z][["o", "t", args.neighbour_col, "act", "known", "se_out_known"]].rename(
            columns={args.neighbour_col: f"P_{z}", "act": f"A_{z}", "known": f"k_{z}", "se_out_known": f"u_{z}"})
        M = M.merge(Ez, on=["o", "t"])
    M = M[~M.k_SE1.values].reset_index(drop=True)
    M["se_out"] = M["u_SE1"]
    M = M.drop(columns=[c for c in M.columns if c.startswith(("k_", "u_"))])
    t, o = M.t.values, M.o.values
    ts = idx[t]

    # realised coupling state (the classifier's target)
    fi, s1, ee = df.fi.values, df.se1.values, df.ee.values
    state = np.where(np.abs(fi - s1) < TOL, 0, np.where(np.abs(fi - ee) < TOL, 1, 2))
    state = np.where(np.isfinite(fi) & np.isfinite(s1) & np.isfinite(ee), state, -1)
    M["y"] = state[t]

    # persistence: same-hour state and state shares of the latest published day
    loc = idx.tz_convert("Europe/Helsinki")
    dcode = pd.factorize(loc.strftime("%Y-%m-%d"))[0]
    first = np.r_[0, np.flatnonzero(np.diff(dcode)) + 1]
    src = np.minimum(dcode[t] - 1, dcode[o])
    M["prev_state"] = state[first[src] + np.minimum(t - first[dcode[t]], 23)]
    for k, s in enumerate(STATES):
        sh = np.bincount(dcode[state >= 0], weights=(state[state >= 0] == k).astype(float),
                         minlength=dcode.max() + 1) / np.maximum(
            np.bincount(dcode[state >= 0], minlength=dcode.max() + 1), 1)
        M[f"sh_{s}"] = sh[src]

    # FI wind at the target hour, as issued for its lead
    I = pd.read_parquet(args.data_store / "fi_weather_issued.parquet")
    I.index = pd.DatetimeIndex(I.index)
    I = (I.tz_localize("UTC") if I.index.tz is None else I.tz_convert("UTC")).reindex(idx)
    ld = np.clip(np.ceil((t - o) / 24.0).astype(int), 1, 7)
    WL = np.vstack([I[f"wind_speed_weighted_l{L}"].values for L in range(1, 8)])
    wind = WL[ld - 1, t]
    wind = np.where(np.isfinite(wind), wind, df.wind_speed_weighted.values[t])
    M["fi_calm"] = 1 - 1 / (1 + np.exp(-(wind - 7.5) / 1.5))
    hol = W.build_holiday_set(2021, 2028)
    is_hol = pd.Index(loc.strftime("%Y-%m-%d")).isin(list(hol))
    dtype = np.where(is_hol | (loc.weekday == 6), 2, np.where(loc.weekday == 5, 1, 0))
    M["hour"], M["dtype"], M["doy"] = loc.hour.values[t], dtype[t], loc.dayofyear.values[t]
    M["l"] = M.lead / 168.0
    M = M[(M.y >= 0) & (M.prev_state >= 0)].reset_index(drop=True)
    ts = idx[M.t.values]
    M["ts"] = ts

    def pi_design(d, with_se3=True):
        cont = ["P_SE1", "P_EE", BASE, "fi_calm", "se_out"] + (["P_SE3"] if with_se3 else [])
        Xc = d[cont].values.copy()
        spreads = np.column_stack([d.P_EE - d.P_SE1, d[BASE] - d.P_SE1, d.P_EE - d[BASE]])
        Xc = np.column_stack([Xc, spreads])
        Xp = PolynomialFeatures(2, include_bias=False).fit_transform(Xc)
        cyc = np.column_stack([np.sin(2 * np.pi * d.hour / 24), np.cos(2 * np.pi * d.hour / 24),
                               np.sin(4 * np.pi * d.hour / 24), np.cos(4 * np.pi * d.hour / 24),
                               np.sin(2 * np.pi * d.doy / 365.25), np.cos(2 * np.pi * d.doy / 365.25),
                               d.dtype == 1, d.dtype == 2, d.l])
        prev = np.column_stack([(d.prev_state == k) for k in range(3)])
        return np.column_stack([Xp, cyc, prev, d[["sh_SE1", "sh_EE", "sh_OWN"]].values]).astype(float)

    def comb_design(d, pi):
        P = np.column_stack([d.P_SE1, d.P_EE, d[BASE]])
        mix = pi * P
        l = d.l.values[:, None]
        return np.column_stack([np.ones(len(d)), d.l.values, mix, mix * l])

    arms = {a: np.full(len(M), np.nan) for a in ("mix_fixed", "mix_fit", "mix_fit_own", "pi_EE")}
    coef_log = []
    months = pd.date_range(eval_start, ts.max(), freq="MS")
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr = np.asarray(ts < m0)
        ev = np.asarray((ts >= m0) & (ts < m1) & (idx[M.o.values] >= m0))
        if not ev.any():
            continue
        Dt, De = M[tr], M[ev]
        for arm, se3 in (("mix_fit", True), ("mix_fit_own", False)):
            Xt, Xe = pi_design(Dt, se3), pi_design(De, se3)
            sc = StandardScaler().fit(Xt)
            sub = np.arange(0, len(Dt), max(1, len(Dt) // MAX_FIT))   # fixed stride sample
            clf = LogisticRegression(C=0.3, max_iter=4000)
            clf.fit(sc.transform(Xt[sub]), Dt.y.values[sub])
            # out-of-fold pi for the combination fit: 3 time blocks of the training rows
            pi_t = np.zeros((len(Dt), 3))
            blk = np.array_split(np.arange(len(Dt)), 3)
            for b in blk:
                msk = np.ones(len(Dt), bool); msk[b] = False
                if len(np.unique(Dt.y.values[msk])) < 3:
                    pi_t[b] = clf.predict_proba(sc.transform(Xt[b]))
                    continue
                fit_i = np.flatnonzero(msk)
                fit_i = fit_i[:: max(1, len(fit_i) // MAX_FIT)]
                s2 = StandardScaler().fit(Xt[fit_i])
                c2 = LogisticRegression(C=0.3, max_iter=4000).fit(s2.transform(Xt[fit_i]), Dt.y.values[fit_i])
                pi_t[b] = c2.predict_proba(s2.transform(Xt[b]))
            pi_e = clf.predict_proba(sc.transform(Xe))
            Ct, Ce = comb_design(Dt, pi_t), comb_design(De, pi_e)
            beta = np.linalg.lstsq(Ct, Dt.act.values, rcond=None)[0]
            arms[arm][ev] = Ce @ beta
            if arm == "mix_fit":
                P = np.column_stack([De.P_SE1, De.P_EE, De[BASE]])
                arms["mix_fixed"][ev] = (pi_e * P).sum(1)
                arms["pi_EE"][ev] = pi_e[:, 1]
                coef_log.append({"month": str(m0.date()), "rows": int(tr.sum()),
                                 "beta": [float(b) for b in beta]})
        print(f"  {m0:%Y-%m}  train rows {tr.sum():,}", flush=True)

    S = M[np.isfinite(arms["mix_fit"])].copy()
    for a in arms:
        S[a] = arms[a][S.index]
    S["recipe"], S["recipe_L3"] = S[BASE], S[BASE_AR]
    y = S.act.values
    mo = S.ts.dt.month.values
    win = np.isin(mo, [11, 12, 1, 2])
    segs = {"all": np.ones(len(S), bool), "winter": win, "top-10 %": y >= P90,
            "Nov 2026": (S.ts >= pd.Timestamp("2026-11-01", tz="UTC")).values,
            "winter, SE out >= 2 GW": win & (S.se_out >= 2).values,
            "summer, SE out >= 2 GW": np.isin(mo, [5, 6, 7, 8]) & (S.se_out >= 2).values,
            "price < 20": y < 20}
    ldy = (S.lead.values - 1) // 24 + 1
    for L in range(1, 8):
        segs[f"lead day {L}"] = ldy == L
    show = ("recipe", "recipe_L3", "mix_fixed", "mix_fit", "mix_fit_own")
    eb = np.abs(S.recipe.values - y)
    res = {"protocol": {"eval_start": str(eval_start.date()), "rows": int(len(S)),
                        "origins": int(S.o.nunique())}, "segments": {}, "coef": coef_log}
    print(f"\n{len(S):,} forecast hours, {S.o.nunique()} origins, {S.ts.min():%Y-%m} .. {S.ts.max():%Y-%m}")
    print(f"{'segment':24s} {'hours':>7s} " + " ".join(f"{a:>24s}" for a in show))
    for s, m in segs.items():
        cells, rs = [], {}
        for a in show:
            e = np.abs(S[a].values - y)
            d = pd.Series((e - eb)[m]).groupby(S.o.values[m]).sum().values
            tt = -W.hac_t(d)[1] if a != "recipe" and len(d) > 8 else 0.0
            rs[a] = {"mae": float(e[m].mean()), "dm_t": float(tt)}
            cells.append(f"{e[m].mean():6.2f} {100 * (e[m].mean() / eb[m].mean() - 1):+6.1f}% t{tt:+5.1f}")
        res["segments"][s] = {"hours": int(m.sum()), **rs}
        print(f"{s:24s} {m.sum():7d} " + " ".join(f"{c:>24s}" for c in cells))
    top = y >= P90
    res["bias"] = {}
    for a in show:
        v = S[a].values
        th = np.percentile(v, 90)
        b = {"own_top10": float(np.mean((v - y)[v >= th])), "actual_top10": float(np.mean((v - y)[top])),
             "overall": float(np.mean(v - y))}
        res["bias"][a] = b
        print(f"bias {a:12s} at own top-10 % {b['own_top10']:+6.1f}   at actual top-10 % "
              f"{b['actual_top10']:+6.1f}   overall {b['overall']:+5.1f}")
    # coupling skill of the fitted pi vs climatology of the training states
    p = args.out / f"exp_price_mixture_fit{args.tag}.json"
    p.write_text(json.dumps(res, indent=1))
    S.drop(columns=["ts"]).to_parquet(args.out / f"exp_price_mixture_fit{args.tag}_rows.parquet")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
