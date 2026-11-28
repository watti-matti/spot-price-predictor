"""Step 3: the full-time FI-SE1 term, weighted by transfer headroom known at the origin.

FI = R + d * g,   d = S1 - R
  R   the FI recipe with L3 (production) or without
  S1  the SE1 forecast (+near+shape, raw)
  g   smooth, linear in coefficients:
      'gap' (previous best)   b0 + b1 l + b2 |d|/100
      'head'                  'gap' + c1 cap_in + c2 fi_nuc_out + c3 |gap_prev|/100 + c4 cap_ee
      'head_l'                'head' with each headroom term also x l

Headroom inputs for target hour t, all known at the 06 UTC origin o:
  cap_in      available import capacity SE1 -> FI plus SE3 -> FI (GW): the latest installed
              capacity in the transmission UMM as known at o, minus the
              reductions in force at t (UMM as known at o)
  cap_ee      available export capacity FI -> EE (GW), the same way
  fi_nuc_out  Finnish nuclear unavailable at t (GW), production UMM as known at o
  gap_prev    FI - SE1 price at the same local hour of the latest published day
Fit: least squares on act - R, monthly expanding refit (rows realised before the
month, from 2024-07). Only hours unpublished at the origin. Selection window
2025-01 .. 2025-06, holdout 2025-07 .. 2026-11; choice rule: best all-hours MAE
with the top-10 % hours no more than 2 % worse than the base.

Run: python studies/exp_fi_se1_headroom.py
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
sys.path.insert(0, str(REPO))
import exp_weather_free_l1 as W  # noqa: E402
from src import umm_history as UM  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = "WN+gate_cap_s9_dtl_b3_nwc|P"
BASE_AR = BASE + "+ARp"
P90 = 123.5
FIT_FROM = pd.Timestamp("2025-01-01", tz="UTC")
SELECT_END = pd.Timestamp("2025-07-01", tz="UTC")


def tx_available(tx: pd.DataFrame, frm: str, to: str, o: pd.Timestamp,
                 hours: pd.DatetimeIndex) -> np.ndarray:
    """Available capacity frm -> to (MW) at each hour, from messages known at o."""
    k = UM.as_known_at(tx, o)
    k = k[(k.from_area == frm) & (k.to_area == to)]
    if k.empty:
        return np.full(len(hours), np.nan)
    inst = float(k.sort_values("published").installed_mw.dropna().iloc[-1])
    red = np.zeros(len(hours))
    h = hours.values
    for s, e, un in zip(k.start.values, k.stop.values, k.unavailable_mw.values):
        sel = (h >= s) & (h < e)
        red[sel] = np.maximum(red[sel], float(un or 0.0))   # overlapping messages: largest reduction
    return np.clip(inst - red, 0, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--neighbour-col", default="m:+near+shape")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    args = ap.parse_args()

    df = W.load_frame(args.data_store)
    idx = df.index
    A = pd.read_parquet(REPO / "studies/results/exp_neighbour_hourly_ablation_rows.parquet")
    R = pd.read_parquet(REPO / "studies/results/exp_weather_free_l1_nf_rows.parquet")
    S1 = A[(A.zone == "SE1") & ~A.known.values][["o", "t", args.neighbour_col]].rename(
        columns={args.neighbour_col: "S1"})
    M = R[["o", "t", "lead", "act", BASE, BASE_AR]].merge(S1, on=["o", "t"]).reset_index(drop=True)
    M["ts"] = idx[M.t.values]
    M["l"] = M.lead / 168.0

    # headroom inputs, origin by origin
    tx = pd.read_parquet(args.data_store / "market_umm_transmission.parquet")
    tx = tx[(tx.from_area == "FI") | (tx.to_area == "FI")].reset_index(drop=True)
    nuc = pd.read_parquet(args.data_store / "market_umm_nuclear.parquet")
    print("transmission directions touching FI:",
          tx.groupby(["from_area", "to_area"])
          .message_id.nunique().to_dict())
    cap_in = np.full(len(M), np.nan); cap_ee = np.full(len(M), np.nan); nuc_out = np.zeros(len(M))
    gi = M.groupby("o").indices
    for o in sorted(gi):
        rows = gi[o]
        ot = idx[o]
        hrs = idx[M.t.values[rows]]
        cap_in[rows] = tx_available(tx, "SE1", "FI", ot, hrs) + tx_available(tx, "SE3", "FI", ot, hrs)
        cap_ee[rows] = tx_available(tx, "FI", "EE", ot, hrs)
        nuc_out[rows] = UM.unavailable_mw(UM.as_known_at(nuc, ot), hrs, "FI")
    M["cap_in"], M["cap_ee"], M["fi_nuc_out"] = cap_in / 1000, cap_ee / 1000, nuc_out / 1000
    for c in ("cap_in", "cap_ee"):
        miss = M[c].isna().mean()
        print(f"{c}: missing {miss:.1%}, mean {M[c].mean():.2f} GW, by year "
              f"{M.groupby(M.ts.dt.year)[c].mean().round(2).to_dict()}")
        M[c] = M[c].fillna(M[c].median())
    print(f"fi_nuc_out mean {M.fi_nuc_out.mean():.2f} GW")

    # latest published day's FI - SE1 gap at the same local hour
    loc = idx.tz_convert("Europe/Helsinki")
    dcode = pd.factorize(loc.strftime("%Y-%m-%d"))[0]
    first = np.r_[0, np.flatnonzero(np.diff(dcode)) + 1]
    t, o = M.t.values, M.o.values
    pub_last = o + getattr(W, "PUBLISHED_AHEAD_H", 15)   # last published hour at the origin
    src = np.minimum(dcode[t] - 1, dcode[np.minimum(pub_last, len(idx) - 1)])
    # the source day must be fully published: its last hour <= o + 15 h
    last_h = np.r_[first[1:] - 1, len(idx) - 1]
    src = np.where(last_h[src] <= pub_last, src, src - 1)
    sh = first[src] + np.minimum(t - first[dcode[t]], last_h[src] - first[src])
    gp = (df.fi.values - df.se1.values)[sh]
    M["gap_prev"] = np.where(np.isfinite(gp), gp, 0.0)
    print(f"gap_prev: mean |gap| {np.abs(M.gap_prev).mean():.1f}, share > 0.5: {(np.abs(M.gap_prev) > 0.5).mean():.1%}")

    arms = {}
    for rname, rcol in (("recipe", BASE), ("recipe_L3", BASE_AR)):
        d = (M.S1 - M[rcol]).values
        l = M.l.values
        H = np.column_stack([M.cap_in, M.fi_nuc_out, np.abs(M.gap_prev) / 100, M.cap_ee])
        X = {"gap": np.column_stack([d, d * l, d * np.abs(d) / 100]),
             "head": np.column_stack([d, d * l, d * np.abs(d) / 100, d[:, None] * H]),
             "head_l": np.column_stack([d, d * l, d * np.abs(d) / 100, d[:, None] * H,
                                        (d * l)[:, None] * H])}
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
            arms[f"{rname}+{form}"] = pred
    S = M[np.isfinite(arms["recipe+gap"])].copy()
    for a, v in arms.items():
        S[a] = v[S.index]
    y = S.act.values
    win = np.isin(S.ts.dt.month.values, [11, 12, 1, 2])
    ldy = (S.lead.values - 1) // 24 + 1
    lowcap = (S.cap_in < S.cap_in.quantile(0.2)).values
    out = {"windows": {}}
    for wname, wm in (("selection", (S.ts < SELECT_END).values), ("holdout", (S.ts >= SELECT_END).values)):
        segs = {"all": wm, "winter": wm & win, "top-10 %": wm & (y >= P90),
                "FI nuc out >= 0.5 GW": wm & (S.fi_nuc_out >= 0.5).values,
                "lead day 1": wm & (ldy == 1), "lead day 7": wm & (ldy == 7)}
        print(f"\n== {wname}: {wm.sum():,} hours, {S.o[wm].nunique()} origins")
        print(f"{'arm':22s}" + "".join(f"{s:>22s}" for s in segs))
        wres = {}
        for base_name, base_col in (("recipe", BASE), ("recipe_L3", BASE_AR)):
            eb = np.abs(S[base_col].values - y)
            for a in [base_name] + [k for k in arms if k.startswith(base_name + "+")]:
                v = S[base_col].values if a == base_name else S[a].values
                e = np.abs(v - y)
                cells, rs = [], {}
                for s, m in segs.items():
                    if m.sum() == 0:
                        cells.append(f"{'-':>8s}"); continue
                    dd = pd.Series((e - eb)[m]).groupby(S.o.values[m]).sum().values
                    tt = -W.hac_t(dd)[1] if a != base_name and len(dd) > 8 else 0.0
                    ch = 100 * (e[m].mean() / eb[m].mean() - 1)
                    rs[s] = {"hours": int(m.sum()), "mae": float(e[m].mean()), "change_pct": float(ch),
                             "dm_t": float(tt)}
                    cells.append(f"{e[m].mean():7.2f} {ch:+5.1f}% t{tt:+4.1f}" if a != base_name
                                 else f"{e[m].mean():7.2f}")
                wres[a] = rs
                print(f"{a:22s}" + "".join(f"{c:>22s}" for c in cells))
        out["windows"][wname] = wres
    sel = out["windows"]["selection"]
    out["choice"] = {}
    for base_name in ("recipe", "recipe_L3"):
        ok = [a for a in sel if a.startswith(base_name + "+") and sel[a]["top-10 %"]["change_pct"] <= 2.0
              and sel[a]["all"]["mae"] < sel[base_name]["all"]["mae"]]
        best = min(ok, key=lambda a: sel[a]["all"]["mae"]) if ok else base_name
        out["choice"][base_name] = best
        h = out["windows"]["holdout"][best]
        print(f"choice vs {base_name}: {best} -> holdout "
              + ", ".join(f"{s} {h[s]['change_pct']:+.1f}%" for s in ("all", "winter", "top-10 %")))
    # what the fitted headroom weights look like at the last refit
    p = args.out / "exp_fi_se1_headroom.json"
    p.write_text(json.dumps(out, indent=1))
    S.drop(columns=["ts"]).to_parquet(args.out / "exp_fi_se1_headroom_rows.parquet")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
