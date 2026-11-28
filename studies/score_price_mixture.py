"""Score the FI coupling mixture on hours NOT yet published at the origin.

FI(h) = pi_SE1 * P_SE1 + pi_EE * P_EE + pi_OWN * P_OWN, with P_SE1 / P_EE from
exp_neighbour_hourly_model.py, P_OWN the v2.21 recipe (harness rows), pi from
exp_coupling_state.py --dump. DM t: HAC lag 7 on per-origin error sums.

Run: python studies/score_price_mixture.py COUPLING_PROBS [HOURLY_ROWS]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "studies"))
import exp_weather_free_l1 as W  # noqa: E402

BASE = "WN+gate_cap_s9_dtl_b3_nwc|P"
P90 = 123.5


def main() -> None:
    C = pd.read_parquet(sys.argv[1]).drop(columns=["lead"], errors="ignore")
    rows = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "studies/results/exp_neighbour_hourly_model_rows.parquet"
    E = pd.read_parquet(rows)
    R = pd.read_parquet(REPO / "studies/results/exp_weather_free_l1_nf_rows.parquet")
    keep = ["o", "t", "lead", "act", BASE] + (["WN+gate_cap_s9_dtl_b3_nwc|P+ARp"]
                                               if "WN+gate_cap_s9_dtl_b3_nwc|P+ARp" in R else [])
    M = R[keep].merge(C, on=["o", "t"])
    for z in ("SE1", "EE"):
        Ez = E[E.zone == z][["o", "t", "model", "lag168", "act", "known", "se_out_known"]]
        Ez = Ez.rename(columns={"model": f"m_{z}", "lag168": f"l_{z}", "act": f"a_{z}",
                                "known": f"k_{z}", "se_out_known": f"u_{z}"})
        M = M.merge(Ez, on=["o", "t"])
    M = M[~M.k_SE1.values].reset_index(drop=True)          # forecast hours only
    idx = W.load_frame(REPO / "data_store").index
    ts = idx[M.t.values]
    mo = ts.month
    pi = M[["p_full_SE1", "p_full_EE", "p_full_OWN"]].values
    own = M[BASE].values
    arms = {"FI recipe": own,
            "mix, hourly model": pi[:, 0] * M.m_SE1 + pi[:, 1] * M.m_EE + pi[:, 2] * own,
            "mix, ACTUAL (ORACLE)": pi[:, 0] * M.a_SE1 + pi[:, 1] * M.a_EE + pi[:, 2] * own}
    if BASE + "+ARp" in M:
        arms["FI recipe + L3"] = M[BASE + "+ARp"].values
    win = np.isin(mo, [11, 12, 1, 2])
    segs = {"all": np.ones(len(M), bool), "winter": win, "top-10 %": (M.act >= P90).values,
            "Nov 2026": (ts >= pd.Timestamp("2026-11-01", tz="UTC")),
            "winter, SE out >= 2 GW": win & (M.u_SE1 >= 2).values,
            "summer, SE out >= 2 GW": np.isin(mo, [5, 6, 7, 8]) & (M.u_SE1 >= 2).values}
    ld = (M.lead.values - 1) // 24 + 1
    for L in range(1, 8):
        segs[f"lead day {L}"] = ld == L
    y = M.act.values
    eb = np.abs(own - y)
    print(f"{len(M):,} forecast hours, {M.o.nunique()} origins, {ts.min():%Y-%m} .. {ts.max():%Y-%m}")
    print(f"{'segment':24s} {'hours':>7s} " + " ".join(f"{a:>26s}" for a in arms))
    for s, m in segs.items():
        cells = []
        for a, v in arms.items():
            e = np.abs(np.asarray(v) - y)
            d = pd.Series((e - eb)[m]).groupby(M.o.values[m]).sum().values
            t = W.hac_t(d)[1] if a != "FI recipe" else 0.0
            cells.append(f"{e[m].mean():6.2f} {100 * (e[m].mean() / eb[m].mean() - 1):+6.1f}% t{-t:+5.1f}")
        print(f"{s:24s} {m.sum():7d} " + " ".join(f"{c:>26s}" for c in cells))
    top = y >= P90
    for a, v in arms.items():
        v = np.asarray(v)
        th = np.percentile(v, 90)
        print(f"bias {a:24s} at own top-10 % {np.mean((v - y)[v >= th]):+6.1f}   at actual top-10 % "
              f"{np.mean((v - y)[top]):+6.1f}   overall {np.mean(v - y):+5.1f}")


if __name__ == "__main__":
    main()
