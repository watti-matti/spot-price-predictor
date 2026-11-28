"""Step 3: hourly SE1 / SE3 / EE price models, each driven by its own market,
and the FI coupling mixture built from them.

    FI(h) = pi_SE1(h) * P_SE1(h) + pi_EE(h) * P_EE(h) + pi_OWN(h) * P_OWN(h)

P_OWN is the v2.21 recipe forecast (harness rows), pi the coupling-state
model (exp_coupling_state.py --dump).

Per zone z, one row per (06 UTC origin, target hour 1..170 h). Target
y - a, a = the origin day's mean price of z (published). Inputs, all known
at the origin:
  anchors     7-day mean - a, by lead day; the held same-hour deviation from
              its day mean, with a lead decay; the week-earlier price if
              published
  weather     target-hour turbine wind proxy and temperature for FI, SE
              north, SE south, EE (analysis for training, the forecast as
              issued for each hour's lead in scoring), and the change from
              the origin day's mean
  supply      Swedish nuclear out (GW) at the target hour from the UMM
              schedule AS KNOWN AT THE ORIGIN, and its change from the
              origin hour; SE1+SE2 reservoir (latest weekly value at least
              7 days old)
  calendar    local hour x day type (workday / Saturday / Sunday+holiday),
              annual Fourier
  tightness   weather changes, nuclear out and its change, each x the 7-day
              price level / 100 (the response scales with how tight the
              market is: smooth products, no splits)
Hours already published at the origin (t <= origin + 15 h) use the actual
price. Ridge on standardised columns, monthly expanding refit.

Run: python studies/exp_neighbour_hourly_model.py [--coupling PROBS] [--eval-start 2024-07-01]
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
import diag_se_nuclear_outages as DG  # noqa: E402
from src import umm_history as UM  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ZONES = ("SE1", "SE3", "EE")
AREAS = ("fi", "se_north", "se_south", "ee")
TRAIN_FROM = pd.Timestamp("2023-01-15", tz="UTC")
ALPHA = 10.0
H = W.HORIZON
PUB = W.PUBLISHED_AHEAD_H
RROWS = REPO / "studies" / "results" / "exp_weather_free_l1_nf_rows.parquet"
BASE = "WN+gate_cap_s9_dtl_b3_nwc|P"


def utc(fr):
    fr.index = pd.DatetimeIndex(fr.index)
    return fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")


def turbine(w, t):
    return 1 / (1 + np.exp(-(w - 7.5) / 1.5)) * (101325 / (287.05 * (t + 273.15))) / 1.225


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--eval-start", default="2024-07-01")
    ap.add_argument("--coupling", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    st = args.data_store
    eval_start = pd.Timestamp(args.eval_start, tz="UTC")

    df = W.load_frame(st)                      # the harness's hourly index
    idx = df.index
    n = len(idx)
    P = utc(pd.read_parquet(st / "market_prices.parquet")).resample("h").mean().reindex(idx)
    fw = utc(pd.read_parquet(st / "fi_weather.parquet")).resample("h").mean().reindex(idx)
    nw = utc(pd.read_parquet(st / "market_neighbour_weather.parquet")).resample("h").mean().reindex(idx)
    fiw = utc(pd.read_parquet(st / "fi_weather_issued.parquet")).reindex(idx)
    nwi = utc(pd.read_parquet(st / "market_neighbour_weather_issued.parquet")).reindex(idx)
    res_w = utc(pd.read_parquet(st / "market_reservoir.parquet"))
    res_n = (res_w["SE1"] + res_w["SE2"]).dropna()

    def col(a, kind, lead=None):
        c = ("wind_speed_weighted" if kind == "w" else "temperature_weighted") if a == "fi" else \
            (f"{a}_wind_speed_weighted" if kind == "w" else f"{a}_temperature_weighted")
        return c if lead is None else f"{c}_l{lead}"

    an, iss = {}, {}
    for a in AREAS:
        A, I = (fw, fiw) if a == "fi" else (nw, nwi)
        an[f"w_{a}"] = turbine(A[col(a, "w")].values, A[col(a, "t")].values)
        an[f"t_{a}"] = A[col(a, "t")].values
        WL = np.vstack([I[col(a, "w", L)].values for L in range(1, 8)])
        TL = np.vstack([I[col(a, "t", L)].values for L in range(1, 8)])
        iss[f"w_{a}"], iss[f"t_{a}"] = turbine(WL, TL), TL
    WX = list(an)

    loc = idx.tz_convert("Europe/Helsinki")
    dcode = pd.factorize(loc.strftime("%Y-%m-%d"))[0]
    first = np.r_[0, np.flatnonzero(np.diff(dcode)) + 1]
    hol = W.build_holiday_set(2021, 2028)
    is_hol = pd.Index(loc.strftime("%Y-%m-%d")).isin(list(hol))
    dtype = np.where(is_hol | (loc.weekday == 6), 2, np.where(loc.weekday == 5, 1, 0))
    lhour = loc.hour.values
    th = 2 * np.pi * (loc.dayofyear.values - 1) / 365.25

    def daymean(v):
        ok = np.isfinite(v)
        s = np.bincount(dcode[ok], weights=v[ok], minlength=dcode.max() + 1)
        c = np.bincount(dcode[ok], minlength=dcode.max() + 1)
        return np.where(c >= 20, s / np.maximum(c, 1), np.nan)

    pz = {z: P[z].values for z in ZONES}
    dm = {z: daymean(pz[z]) for z in ZONES}
    p7 = {z: pd.Series(dm[z]).rolling(7, min_periods=5).mean().values for z in ZONES}
    dwx = {k: daymean(v) for k, v in an.items()}

    origins = np.flatnonzero((idx.hour == W.ORIGIN_HOUR) & (idx >= TRAIN_FROM))
    origins = origins[origins + H < n]
    umm = pd.read_parquet(st / "market_umm_nuclear.parquet")
    umm = umm[umm.area == "SE3"]
    print(f"{len(origins)} origins; Swedish nuclear schedule as known at each origin ...", flush=True)
    out_known = {}
    for p0 in origins:
        hh = idx[np.arange(p0, p0 + H + 1)]
        out_known[p0] = DG.se_out_gw(UM.as_known_at(umm, idx[p0]), hh)

    cal_cols = 72 + 4
    n_feat = None
    blocks = {z: {"X": [], "y": [], "a": [], "o": [], "t": [], "issued": []} for z in ZONES}

    def rows(p0, issued):
        hs = np.arange(p0 + 1, p0 + 1 + H)
        lead = hs - p0
        ld = np.clip(np.ceil(lead / 24.0).astype(int), 1, 7)
        d0 = dcode[p0]
        src = np.minimum(dcode[hs] - 1, d0)
        pos_held = first[src] + np.minimum(hs - first[dcode[hs]], 23)
        pub = (hs - 168) <= p0 + PUB
        if issued:
            wxh = {}
            for k in WX:
                v = iss[k][ld - 1, hs]
                wxh[k] = np.where(np.isfinite(v), v, an[k][hs])
            h0 = np.flatnonzero(dcode == d0)
            ld0 = np.clip(np.ceil((h0 - p0) / 24.0).astype(int), 1, 7)
            wx0 = {k: float(np.mean(np.where((h0 > p0) & np.isfinite(iss[k][ld0 - 1, h0]),
                                             iss[k][ld0 - 1, h0], an[k][h0]))) for k in WX}
        else:
            wxh = {k: an[k][hs] for k in WX}
            wx0 = {k: dwx[k][d0] for k in WX}
        uo = out_known[p0]
        u_h, du = uo[1:], uo[1:] - uo[0]
        r_ok = res_n[res_n.index <= idx[p0] - pd.Timedelta(days=7)]
        resv = float(r_ok.iloc[-1]) / 1e6 if len(r_ok) else np.nan    # TWh
        Hd = np.zeros((H, 72))
        Hd[np.arange(H), dtype[hs] * 24 + lhour[hs]] = 1.0
        cal = np.column_stack([Hd, np.cos(th[hs]), np.sin(th[hs]), np.cos(2 * th[hs]), np.sin(2 * th[hs])])
        LD = np.eye(7)[ld - 1]
        out = {}
        for z in ZONES:
            a = dm[z][d0]
            lvl = p7[z][d0]
            held_dev = pz[z][pos_held] - dm[z][src]
            decay = np.exp(-lead / 48.0)
            lag = np.where(pub, pz[z][np.maximum(hs - 168, 0)] - a, 0.0)
            dwx_ = [wxh[k] - wx0[k] for k in WX]
            sc = lvl / 100.0
            X = np.column_stack(
                [LD * (lvl - a), held_dev, held_dev * decay, lag, pub.astype(float)]
                + [wxh[k] for k in WX] + dwx_
                + [u_h, du, np.full(H, resv), np.full(H, resv) * np.cos(th[hs])]
                + [x * sc for x in dwx_] + [u_h * sc, du * sc]
                + [cal])
            out[z] = (X, pz[z][hs] - a, np.full(H, a), hs, pz[z][hs], hs <= p0 + PUB)
        return out

    ev_o = origins[idx[origins] >= eval_start]
    tr_rows = {z: [] for z in ZONES}   # (X, y, target hours)
    print("building rows ...", flush=True)
    for p0 in origins:
        r = rows(p0, issued=False)
        for z in ZONES:
            X, y, a, hs, act, known = r[z]
            tr_rows[z].append((X.astype(np.float32), y, hs))
    TRS = {}
    for z in ZONES:
        X = np.vstack([r[0] for r in tr_rows[z]]); y = np.concatenate([r[1] for r in tr_rows[z]])
        hs = np.concatenate([r[2] for r in tr_rows[z]])
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        TRS[z] = (X[ok], y[ok], hs[ok])
    del tr_rows
    ev_rows = {z: {} for z in ZONES}
    for p0 in ev_o:
        r = rows(p0, issued=True)
        for z in ZONES:
            ev_rows[z][p0] = r[z]

    months = pd.date_range(eval_start, idx[ev_o[-1]], freq="MS")
    recs = []
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        cut = idx.get_indexer([m0])[0]
        sel_o = [p0 for p0 in ev_o if m0 <= idx[p0] < m1]
        if not sel_o:
            continue
        for z in ZONES:
            Xa, ya, ha = TRS[z]
            keep = ha < cut
            X, y = Xa[keep].astype(np.float64), ya[keep]
            mu, sd = X.mean(0), X.std(0) + 1e-9
            Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
            A = Z.T @ Z + ALPHA * np.diag([0.0] + [1.0] * (Z.shape[1] - 1))
            b = np.linalg.solve(A, Z.T @ y)
            for p0 in sel_o:
                Xe, ye, a, hs, act, known = ev_rows[z][p0]
                Ze = np.hstack([np.ones((len(Xe), 1)), (np.nan_to_num(Xe) - mu) / sd])
                pred = a + Ze @ b
                pred = np.where(known & np.isfinite(act), act, pred)
                src = np.minimum(dcode[hs] - 1, dcode[p0])
                held = pz[z][first[src] + np.minimum(hs - first[dcode[hs]], 23)]
                pub = (hs - 168) <= p0 + PUB
                lag168 = np.where(pub, pz[z][hs - 168], held)
                recs.append(pd.DataFrame({"zone": z, "o": p0, "t": hs, "lead": hs - p0, "act": act,
                                          "model": pred, "held": held, "lag168": lag168,
                                          "known": known, "se_out_known": out_known[p0][1:],
                                          "se_out_change": out_known[p0][1:] - out_known[p0][0]}))
        print(f"  {m0:%Y-%m}", flush=True)
    E = pd.concat(recs, ignore_index=True)
    E = E[np.isfinite(E.act)]
    E["ts"] = idx[E.t.values]
    mo = E.ts.dt.month
    E["winter"] = mo.isin([11, 12, 1, 2])
    E["lead_day"] = (E.lead - 1) // 24 + 1
    fut = ~E.known

    res = {"protocol": {"eval_start": str(eval_start.date()), "alpha": ALPHA}, "zones": {}}
    print("\nHourly MAE (EUR/MWh) on hours not yet published at the origin")
    print(f"{'zone':4s} {'segment':26s} {'lag168':>7s} {'held':>7s} {'model':>7s}  {'vs lag168':>9s} {'vs held':>8s}")
    for z in ZONES:
        Ez = E[(E.zone == z) & fut]
        segs = {"all": Ez.index, "winter": Ez.index[Ez.winter.values],
                "winter, SE out >= 2 GW (known)": Ez.index[Ez.winter.values & (Ez.se_out_known >= 2).values],
                "summer, SE out >= 2 GW (known)": Ez.index[Ez.ts.dt.month.isin([5, 6, 7, 8]).values
                                                         & (Ez.se_out_known >= 2).values],
                "outage starts (known, >= +1 GW)": Ez.index[(Ez.se_out_change >= 1).values],
                "outage ends (known, <= -1 GW)": Ez.index[(Ez.se_out_change <= -1).values]}
        for L in range(1, 8):
            segs[f"lead day {L}"] = Ez.index[(Ez.lead_day == L).values]
        rz = {}
        for s, ix in segs.items():
            d = E.loc[ix]
            if len(d) < 200:
                continue
            m = {k: float(np.mean(np.abs(d[k] - d.act))) for k in ("lag168", "held", "model")}
            rz[s] = {**m, "n": len(d)}
            print(f"{z:4s} {s:32s} {m['lag168']:7.1f} {m['held']:7.1f} {m['model']:7.1f}  "
                  f"{1 - m['model'] / m['lag168']:+9.1%} {1 - m['model'] / m['held']:+8.1%}")
        res["zones"][z] = rz

    # ── the FI coupling mixture ───────────────────────────────────
    if args.coupling is not None:
        R = pd.read_parquet(RROWS)[["o", "t", "lead", "act", BASE]]
        C = pd.read_parquet(args.coupling).drop(columns=["lead"], errors="ignore")
        M = R.merge(C, on=["o", "t"])
        for z in ("SE1", "EE", "SE3"):
            Ez = E[E.zone == z][["o", "t", "model", "lag168", "act"]].rename(
                columns={"model": f"m_{z}", "lag168": f"l_{z}", "act": f"a_{z}"})
            M = M.merge(Ez, on=["o", "t"], how="inner")
        pi = M[["p_full_SE1", "p_full_EE", "p_full_OWN"]].values
        own = M[BASE].values
        arms = {"FI recipe": own,
                "mix, neighbours = lag168": pi[:, 0] * M.l_SE1 + pi[:, 1] * M.l_EE + pi[:, 2] * own,
                "mix, neighbours = hourly model": pi[:, 0] * M.m_SE1 + pi[:, 1] * M.m_EE + pi[:, 2] * own,
                "mix, neighbours = ACTUAL (ORACLE)": pi[:, 0] * M.a_SE1 + pi[:, 1] * M.a_EE + pi[:, 2] * own}
        ts = idx[M.t.values]
        mo = ts.month
        out_k = E[E.zone == "SE1"].set_index(["o", "t"]).se_out_known.reindex(
            pd.MultiIndex.from_arrays([M.o, M.t])).values
        segs = {"all": np.ones(len(M), bool), "winter": np.isin(mo, [11, 12, 1, 2]),
                "top-10 % (>= 123.5)": (M.act >= 123.5).values,
                "Nov 2026": (ts >= pd.Timestamp("2026-11-01", tz="UTC")),
                "winter, SE out >= 2 GW": np.isin(mo, [11, 12, 1, 2]) & (out_k >= 2),
                "lead day 1": (M.lead <= 24).values, "lead days 2-3": ((M.lead > 24) & (M.lead <= 72)).values,
                "lead days 4-7": (M.lead > 72).values}
        print(f"\nFI mixture, {len(M):,} hours ({ts.min():%Y-%m} .. {ts.max():%Y-%m}); "
              "pi trained once to 2025-07 on analysis weather")
        print(f"{'arm':36s} " + " ".join(f"{s:>22s}" for s in segs))
        base = {s: np.mean(np.abs(own - M.act.values)[m]) for s, m in segs.items()}
        res["fi_mixture"] = {}
        for a, v in arms.items():
            e = np.abs(np.asarray(v) - M.act.values)
            res["fi_mixture"][a] = {s: float(np.mean(e[m])) for s, m in segs.items()}
            print(f"{a:36s} " + " ".join(f"{np.mean(e[m]):8.2f} ({100 * (np.mean(e[m]) / base[s] - 1):+6.1f}%)"
                                          for s, m in segs.items()))
        top = M.act.values >= 123.5
        for a, v in arms.items():
            v = np.asarray(v)
            th_ = np.percentile(v, 90)
            print(f"  bias {a:34s} own top-10 % {np.mean((v - M.act.values)[v >= th_]):+6.1f}   "
                  f"actual top-10 % {np.mean((v - M.act.values)[top]):+6.1f}")
    p = args.out / f"exp_neighbour_hourly_model{args.tag}.json"
    p.write_text(json.dumps(res, indent=1))
    E.drop(columns=["ts"]).to_parquet(args.out / f"exp_neighbour_hourly_model{args.tag}_rows.parquet")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
