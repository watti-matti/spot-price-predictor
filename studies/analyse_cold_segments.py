"""Does the cold term help where it was supposed to?

The harness scores p90+, 0-20, outage and normal, but not temperature,
which is the whole question. This reads its per-hour dump and asks the
five things Step 2a's residual-load term failed:

  all hours    no worse
  winter       better (Nov-Feb)
  top-10 %     better at the ACTUAL expensive hours
  own peaks    the arm's own top-10 % bias must not blow up -- Step 2a
               went +0.7 to +6 EUR/MWh, lifting days that did not spike
  cheap hours  price < 20 not materially worse

plus the one the holdout motivated: the deep-cold bands themselves.

The knot is chosen on the FIRST HALF only and reported on the second, so
no number below is from the window that picked the form.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ROWS = REPO / "studies" / "results" / "exp_weather_free_l1_cold_rows.parquet"
RECIPE = "WN+gate_cap_s9_dtl_b3_nwc"
ARMS = ["cd1", "cd3", "cdh", "cda"]
K = "P"                       # held nuclear deficit, as production feeds it
SPLIT = pd.Timestamp("2025-07-01", tz="UTC")


def hac_t(x, lag=7):
    """DM t on the per-origin loss differential, Bartlett HAC(7)."""
    x = np.asarray(x)[np.isfinite(x)]
    if len(x) < 10:
        return float("nan"), len(x)
    m, T = float(x.mean()), len(x)
    c = x - m
    s = float(c @ c / T)
    for l in range(1, lag + 1):
        s += 2.0 * (1.0 - l / (lag + 1.0)) * float(c[l:] @ c[:-l] / T)
    return m / np.sqrt(max(s, 1e-12) / T), T


def main() -> None:
    R = pd.read_parquet(ROWS)
    # the frame's temperature, joined back on the positional index the dump keeps
    sys.path.insert(0, str(REPO / "studies"))
    import exp_weather_free_l1 as H
    df = H.load_frame(REPO / "data_store")
    idx = df.index
    R["ts"] = idx[R["t"].values]
    R["temp"] = df["temperature_weighted"].values[R["t"].values]
    base = f"{RECIPE}|{K}"
    cols = {"recipe": base, **{a: f"{RECIPE}_{a}|{K}" for a in ARMS}}
    missing = [c for c in cols.values() if c not in R.columns]
    if missing:
        raise SystemExit(f"missing columns: {missing}\nhave: "
                         f"{[c for c in R.columns if '|' in c][:12]}")
    for nm, c in cols.items():
        R[f"e_{nm}"] = (R[c] - R["act"]).abs()
        R[f"b_{nm}"] = R[c] - R["act"]
    print(f"  {len(R):,} hours, {R.o.nunique()} origins, "
          f"{R.ts.min().date()} .. {R.ts.max().date()}")

    p90 = R.act.quantile(0.90)
    SEGS = [
        ("all hours", None),
        ("winter Nov-Feb", R.ts.dt.month.isin([11, 12, 1, 2])),
        (f"top-10 % actual (>={p90:.0f})", R.act >= p90),
        ("price < 20", R.act < 20),
        ("temp > +5 C", R.temp > 5),
        ("temp 0 .. +5 C", (R.temp > 0) & (R.temp <= 5)),
        ("temp -2 .. 0 C", (R.temp > -2) & (R.temp <= 0)),
        ("temp -5 .. -2 C", (R.temp > -5) & (R.temp <= -2)),
        ("temp <= -5 C", R.temp <= -5),
    ]

    for wname, wmask in (("SELECTION  2024-07 .. 2025-06", R.ts < SPLIT),
                         ("HOLDOUT    2025-07 .. 2026-11", R.ts >= SPLIT)):
        W = R[wmask]
        print("\n" + "=" * 92)
        print(f"{wname}   {len(W):,} h, {W.o.nunique()} origins")
        print("=" * 92)
        print(f"  {'segment':22s} {'hours':>6s} {'recipe':>7s} "
              + "".join(f"{a:>16s}" for a in ARMS))
        for sname, smask in SEGS:
            S = W if smask is None else W[smask[W.index]]
            if len(S) < 200:
                continue
            b = S.e_recipe.mean()
            line = f"  {sname:22s} {len(S):6d} {b:7.2f} "
            for a in ARMS:
                m = S[f"e_{a}"].mean()
                d = (S[f"e_{a}"] - S.e_recipe).groupby(S.o).mean()
                t, _ = hac_t(d.values)
                # Signed so NEGATIVE means the recipe wins: d is the arms loss minus
                # the recipe's, so d > 0 (arm worse) gives t > 0, and we print -t.
                line += f"  {100 * (b - m) / b:+6.2f}% t{-t:+5.1f}"
            print(line)
        # Step 2a's killer: bias at each arm's OWN top-10 % hours
        print(f"\n  {'bias at own top-10 % hours':22s} {'':6s} "
              f"{W[W[cols['recipe']] >= W[cols['recipe']].quantile(0.9)].b_recipe.mean():7.2f} "
              + "".join(
                  f"  {W[W[cols[a]] >= W[cols[a]].quantile(0.9)][f'b_{a}'].mean():+13.2f}"
                  for a in ARMS))
        print(f"  {'bias at actual top-10 %':22s} {'':6s} "
              f"{W[W.act >= p90].b_recipe.mean():7.2f} "
              + "".join(f"  {W[W.act >= p90][f'b_{a}'].mean():+13.2f}"
                        for a in ARMS))
        print(f"  {'bias, all hours':22s} {'':6s} {W.b_recipe.mean():7.2f} "
              + "".join(f"  {W[f'b_{a}'].mean():+13.2f}" for a in ARMS))


if __name__ == "__main__":
    main()
