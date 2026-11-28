"""Step 3: FI-SE1 term with an asymmetric smooth weight.

FI = R + g * d,  d = S1 - R,  x = R - S1 = -d
When the recipe is far above SE1 (x >> 0) Finland is short and imports at the
limit; the prices separate and S1 should get almost no weight. When the two
are close, or SE1 is above Finland, the link holds them together.

Arms (all smooth, no thresholds; least squares on act - R, monthly expanding
refit from 2024-07; only hours unpublished at the origin):
  gap          b0 + b1 l + b2 |d|/100                       (previous best, symmetric)
  basis        d * [1, l, s(x;0), s(x;30), s(x;60)]          s = logistic((x - c) / 15)
               linear in coefficients: the fit chooses the weight's shape in x
  gate_c_k     g = (b0 + b1 l) * s((c - x) / k)              fixed smooth gate, fitted b
               c in {0, 15, 30, 50}, k in {10, 25}: c and k chosen on the
               selection window only (peak guard), reported on the holdout
Selection window 2025-01 .. 2025-06, holdout 2025-07 .. 2026-11. Choice rule:
best all-hours MAE with the top-10 % hours no more than 2 % worse than the base.

Run: python studies/exp_fi_se1_asym.py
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


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--neighbour-col", default="m:+near+shape")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--neighbour-rows", type=Path,
                    default=REPO / "studies/results/exp_neighbour_hourly_ablation_rows.parquet")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    idx = W.load_frame(args.data_store).index
    A = pd.read_parquet(args.neighbour_rows)
    print(f"SE1 forecasts: {args.neighbour_rows.name} [{args.neighbour_col}]")
    R = pd.read_parquet(REPO / "studies/results/exp_weather_free_l1_nf_rows.parquet")
    S1 = A[(A.zone == "SE1") & ~A.known.values][["o", "t", args.neighbour_col]].rename(
        columns={args.neighbour_col: "S1"})
    M = R[["o", "t", "lead", "act", BASE, BASE_AR]].merge(S1, on=["o", "t"]).reset_index(drop=True)
    M["ts"] = idx[M.t.values]
    l = (M.lead / 168.0).values
    ts = M.ts
    months = pd.date_range(FIT_FROM, ts.max(), freq="MS")
    splits = []
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr = np.asarray(ts < m0)
        ev = np.asarray((ts >= m0) & (ts < m1) & (idx[M.o.values] >= m0))
        if ev.any():
            splits.append((tr, ev))

    def walk(Xf, base):
        pred = np.full(len(M), np.nan)
        target = M.act.values - base
        for tr, ev in splits:
            b = np.linalg.lstsq(Xf[tr], target[tr], rcond=None)[0]
            pred[ev] = base[ev] + Xf[ev] @ b
        return pred

    arms, gates = {}, []
    for rname, rcol in (("recipe", BASE), ("recipe_L3", BASE_AR)):
        base = M[rcol].values
        d = M.S1.values - base
        x = -d
        arms[f"{rname}+gap"] = walk(np.column_stack([d, d * l, d * np.abs(d) / 100]), base)
        arms[f"{rname}+basis"] = walk(np.column_stack(
            [d, d * l] + [d * sig((x - c) / 15.0) for c in (0, 30, 60)]), base)
        for c in (0, 15, 30, 50):
            for k in (10, 25):
                gt = sig((c - x) / k)
                a = f"{rname}+gate_{c}_{k}"
                arms[a] = walk(np.column_stack([d * gt, d * gt * l]), base)
                gates.append(a)

    S = M[np.isfinite(arms["recipe+gap"])].copy()
    for a, v in arms.items():
        S[a] = v[S.index]
    y = S.act.values
    win = np.isin(S.ts.dt.month.values, [11, 12, 1, 2])
    ldy = (S.lead.values - 1) // 24 + 1
    res = {}
    for wname, wm in (("selection", (S.ts < SELECT_END).values), ("holdout", (S.ts >= SELECT_END).values)):
        segs = {"all": wm, "winter": wm & win, "top-10 %": wm & (y >= P90),
                "lead day 1": wm & (ldy == 1), "lead day 7": wm & (ldy == 7)}
        wres = {}
        for base_name, base_col in (("recipe", BASE), ("recipe_L3", BASE_AR)):
            eb = np.abs(S[base_col].values - y)
            for a in [base_name] + [k for k in arms if k.startswith(base_name + "+")]:
                v = S[base_col].values if a == base_name else S[a].values
                e = np.abs(v - y)
                rs = {}
                for s, m in segs.items():
                    dd = pd.Series((e - eb)[m]).groupby(S.o.values[m]).sum().values
                    tt = -W.hac_t(dd)[1] if a != base_name and len(dd) > 8 else 0.0
                    rs[s] = {"mae": float(e[m].mean()), "change_pct": float(100 * (e[m].mean() / eb[m].mean() - 1)),
                             "dm_t": float(tt)}
                rs["bias_top10"] = float((v - y)[segs["top-10 %"]].mean())
                wres[a] = rs
        res[wname] = wres

    def row(w, a):
        r = res[w][a]
        return "".join(f"{r[s]['mae']:7.2f} {r[s]['change_pct']:+5.1f}% t{r[s]['dm_t']:+4.1f}  "
                       for s in ("all", "winter", "top-10 %", "lead day 1", "lead day 7")) + f"bias@top {r['bias_top10']:+6.1f}"
    choice = {}
    for base_name in ("recipe", "recipe_L3"):
        for w in ("selection", "holdout"):
            print(f"\n== {w}, base {base_name}   (all / winter / top-10 % / lead day 1 / lead day 7)")
            for a in [base_name] + [k for k in arms if k.startswith(base_name + "+")]:
                print(f"{a:24s} {row(w, a)}")
        sel = res["selection"]
        ok = [a for a in sel if a.startswith(base_name + "+") and sel[a]["top-10 %"]["change_pct"] <= 2.0
              and sel[a]["all"]["mae"] < sel[base_name]["all"]["mae"]]
        best = min(ok, key=lambda a: sel[a]["all"]["mae"]) if ok else base_name
        choice[base_name] = best
        h = res["holdout"][best]
        print(f"\nCHOICE vs {base_name} (selection window, peak guard): {best} -> holdout "
              + ", ".join(f"{s} {h[s]['change_pct']:+.1f}% (t {h[s]['dm_t']:+.1f})"
                          for s in ("all", "winter", "top-10 %", "lead day 1")))
    p = args.out / f"exp_fi_se1_asym{args.tag}.json"
    p.write_text(json.dumps({"windows": res, "choice": choice}, indent=1))
    S.drop(columns=["ts"]).to_parquet(args.out / f"exp_fi_se1_asym{args.tag}_rows.parquet")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
