"""Step 3 (revised coupling): bias-corrected neighbours and a full-time FI-SE1 term.

The user's market model (2026-11-28): all zone prices clear at the same time
in one auction; Finland is not a consequence of SE1 or EE. Flow runs mostly
FI -> EE, so Estonia takes Finland's price rather than setting it. The
FI-SE1 link is two-way and is applied in every hour, not gated by a
predicted coupling state.

1. Bias correction of the neighbour forecasts, as production does for FI:
   SPP's PerHourBiasCorrector (24 UTC-hour bins, half-life 3 d, adaptive
   init, 5x winsorisation). Updated causally: at origin o each target hour
   t <= o is fed once, with its shortest-lead out-of-sample forecast (lead
   16..39 h, the earliest issued after which t was still unpublished).
   The FI recipe rows already carry the production corrector.
2. FI = R + g * (S1 - R), with R the FI recipe (with or without L3) and S1
   the bias-corrected SE1 forecast. g is linear in coefficients and smooth:
       g = b0 + b1 l                      (arm 'lin')
       g = b0 + b1 l + b2 |S1-R|/100      (arm 'gap', a smooth shrink of
                                           large disagreements)
       g = ... + b3 R/100                 (arm 'lvl', varies with FI's level)
   Least squares on act - R, monthly expanding refit on rows realised before
   the month (from 2024-07). Only hours unpublished at the origin are used.
Selection window 2025-01 .. 2025-06, holdout 2025-07 .. 2026-11. Choice rule:
best all-hours MAE with the top-10 % hours no worse than the base by > 2 %.

Run: python studies/exp_fi_se1_term.py [--neighbour-col m:+near+shape]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
FIT_FROM = pd.Timestamp("2025-01-01", tz="UTC")
SELECT_END = pd.Timestamp("2025-07-01", tz="UTC")


def bias_correct(Z: pd.DataFrame, col: str, idx: pd.DatetimeIndex) -> np.ndarray:
    """Causal per-hour bias correction of Z[col]; Z has o, t, lead, act."""
    Z = Z.reset_index(drop=True)
    # shortest-lead forecast of each target hour: the update fed once t is realised
    first = Z.loc[Z.groupby("t").lead.idxmin(), ["t", col, "act"]].sort_values("t")
    upd_t, upd_f, upd_a = first.t.values, first[col].values, first.act.values
    corr = W.PerHourBiasCorrector()
    out = np.full(len(Z), np.nan)
    j = 0
    hours = idx.hour.values
    gi = Z.groupby("o").indices
    for o in sorted(gi):
        rows = gi[o]
        while j < len(upd_t) and upd_t[j] <= o:
            if np.isfinite(upd_a[j]) and np.isfinite(upd_f[j]):
                corr.update(upd_f[j], upd_a[j], int(hours[upd_t[j]]))
            j += 1
        out[rows] = [corr.correct(f, int(hours[t])) for f, t in
                     zip(Z[col].values[rows], Z.t.values[rows])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--neighbour-col", default="m:+near+shape")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    args = ap.parse_args()

    idx = W.load_frame(args.data_store).index
    A = pd.read_parquet(REPO / "studies/results/exp_neighbour_hourly_ablation_rows.parquet")
    R = pd.read_parquet(REPO / "studies/results/exp_weather_free_l1_nf_rows.parquet")

    # 1. neighbour bias correction (on each zone's own rows) and its effect
    nb = {}
    for z in ("SE1", "SE3", "EE"):
        Z = A[(A.zone == z) & ~A.known.values][["o", "t", "lead", "act", args.neighbour_col]].reset_index(drop=True)
        Z["bc"] = bias_correct(Z, args.neighbour_col, idx)
        ts = idx[Z.t.values]
        res = {}
        for name, m in (("selection", (ts >= FIT_FROM) & (ts < SELECT_END)), ("holdout", ts >= SELECT_END)):
            m = np.asarray(m)
            y = Z.act.values[m]
            win = np.isin(ts[m].month, [11, 12, 1, 2])
            top = y >= np.percentile(Z.act.values, 90)
            r = {}
            for c in (args.neighbour_col, "bc"):
                e = np.abs(Z[c].values[m] - y)
                r["raw" if c != "bc" else "corrected"] = {
                    "all": float(e.mean()), "winter": float(e[win].mean()), "top10": float(e[top].mean()),
                    "bias": float((Z[c].values[m] - y).mean())}
            res[name] = r
            print(f"{z} {name:9s} raw {r['raw']['all']:6.2f} / winter {r['raw']['winter']:6.2f} / top {r['raw']['top10']:6.2f}"
                  f" bias {r['raw']['bias']:+5.1f}  ->  corrected {r['corrected']['all']:6.2f} / {r['corrected']['winter']:6.2f}"
                  f" / {r['corrected']['top10']:6.2f} bias {r['corrected']['bias']:+5.1f}")
        nb[z] = res
        Z = Z.rename(columns={args.neighbour_col: f"P_{z}", "bc": f"C_{z}", "act": f"A_{z}"})
        nb[z + "_rows"] = Z[["o", "t", f"P_{z}", f"C_{z}"]]

    # 2. FI rows with the corrected SE1 forecast
    M = R[["o", "t", "lead", "act", BASE, BASE_AR]].merge(nb["SE1_rows"], on=["o", "t"])
    for z in ("SE3", "EE"):
        M = M.merge(nb[z + "_rows"], on=["o", "t"])
    M["ts"] = idx[M.t.values]
    M["l"] = M.lead / 168.0
    print(f"\nFI rows {len(M):,}  {M.ts.min():%Y-%m} .. {M.ts.max():%Y-%m}")

    arms = {}
    for rname, rcol in (("recipe", BASE), ("recipe_L3", BASE_AR)):
        for s1name, s1col in (("S1raw", "P_SE1"), ("S1bc", "C_SE1")):
            d = (M[s1col] - M[rcol]).values
            X = {"lin": np.column_stack([d, d * M.l.values]),
                 "gap": np.column_stack([d, d * M.l.values, d * np.abs(d) / 100.0]),
                 "lvl": np.column_stack([d, d * M.l.values, d * np.abs(d) / 100.0,
                                         d * M[rcol].values / 100.0])}
            for form, Xf in X.items():
                pred = np.full(len(M), np.nan)
                for m0 in pd.date_range(FIT_FROM, M.ts.max(), freq="MS"):
                    m1 = m0 + pd.offsets.MonthBegin(1)
                    tr = np.asarray(M.ts < m0)
                    ev = np.asarray((M.ts >= m0) & (M.ts < m1) & (idx[M.o.values] >= m0))
                    if not ev.any():
                        continue
                    b = np.linalg.lstsq(Xf[tr], (M.act.values - M[rcol].values)[tr], rcond=None)[0]
                    pred[ev] = M[rcol].values[ev] + Xf[ev] @ b
                arms[f"{rname}+{s1name}_{form}"] = pred
    S = M[np.isfinite(arms[next(iter(arms))])].copy()
    for a, v in arms.items():
        S[a] = v[S.index]
    y = S.act.values
    mo = S.ts.dt.month.values
    win = np.isin(mo, [11, 12, 1, 2])
    ldy = (S.lead.values - 1) // 24 + 1
    out = {"neighbour_bias_correction": {z: nb[z] for z in ("SE1", "SE3", "EE")}, "windows": {}}
    for wname, wm in (("selection", (S.ts < SELECT_END).values), ("holdout", (S.ts >= SELECT_END).values)):
        segs = {"all": wm, "winter": wm & win, "top-10 %": wm & (y >= P90),
                "lead day 1": wm & (ldy == 1), "lead day 2": wm & (ldy == 2), "lead day 7": wm & (ldy == 7)}
        print(f"\n== {wname}: {wm.sum():,} hours, {S.o[wm].nunique()} origins")
        print(f"{'arm':34s}" + "".join(f"{s:>20s}" for s in segs))
        wres = {}
        for base_name, base_col in (("recipe", BASE), ("recipe_L3", BASE_AR)):
            eb = np.abs(S[base_col].values - y)
            cands = [base_name] + [a for a in arms if a.startswith(base_name + "+")]
            for a in cands:
                v = S[base_col].values if a == base_name else S[a].values
                e = np.abs(v - y)
                cells, rs = [], {}
                for s, m in segs.items():
                    dd = pd.Series((e - eb)[m]).groupby(S.o.values[m]).sum().values
                    tt = -W.hac_t(dd)[1] if a != base_name and len(dd) > 8 else 0.0
                    ch = 100 * (e[m].mean() / eb[m].mean() - 1)
                    rs[s] = {"mae": float(e[m].mean()), "change_pct": float(ch), "dm_t": float(tt)}
                    cells.append(f"{e[m].mean():7.2f} {ch:+5.1f}% t{tt:+4.1f}" if a != base_name
                                 else f"{e[m].mean():7.2f}")
                wres[a] = rs
                print(f"{a:34s}" + "".join(f"{c:>20s}" for c in cells))
        out["windows"][wname] = wres
    # choice rule on the selection window only
    sel = out["windows"]["selection"]
    choice = {}
    for base_name in ("recipe", "recipe_L3"):
        ok = [a for a in sel if a.startswith(base_name + "+") and sel[a]["top-10 %"]["change_pct"] <= 2.0]
        best = min(ok, key=lambda a: sel[a]["all"]["mae"]) if ok else base_name
        if ok and sel[best]["all"]["mae"] >= sel[base_name]["all"]["mae"]:
            best = base_name
        choice[base_name] = best
        h = out["windows"]["holdout"][best]
        print(f"\nchoice on selection window vs {base_name}: {best}  -> holdout "
              + ", ".join(f"{s} {h[s]['change_pct']:+.1f}%" for s in ("all", "winter", "top-10 %")))
    out["choice"] = choice
    # fitted coefficients' last month for the chosen arms are not logged; the form is fixed
    p = args.out / "exp_fi_se1_term.json"
    p.write_text(json.dumps(out, indent=1))
    S.drop(columns=["ts"]).to_parquet(args.out / "exp_fi_se1_term_rows.parquet")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
