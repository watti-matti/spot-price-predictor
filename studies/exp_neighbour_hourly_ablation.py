"""Step 3: improving the hourly SE1 / SE3 / EE price models, one addition at a time.

Same protocol as exp_neighbour_hourly_model.py: one row per (06 UTC origin,
target hour 1..170 h); target y - a with a = the origin day's mean (published);
ridge, monthly expanding refit, scored from --eval-start on hours not yet
published at the origin. Every input is known at the origin; weather is the
analysis in training and the forecast as issued for each hour's lead in scoring.

Feature groups
  base     the v1 model: anchors (7-day mean - a by lead day, held same-hour
           shape with lead decay, last week's price if published), target-hour
           wind proxy + temperature for FI / SE north / SE south / EE and their
           change from the origin day, Swedish nuclear out (UMM as known) and
           its change, SE1+SE2 reservoir, local hour x day type, annual,
           tightness products (weather / outage x 7-day level)
  ctx      the latest published day's mean of each CONNECTED zone (NEAR, fixed
           a priori) minus a, and its change over the last 7 days; x lead decay
           so their pull fades with the horizon
  shape    local hour x 7-day level / 100 (the daily profile scales with the
           price level); FI irradiance as issued and x local hour block
Training options
  wt       recency weights, half-life 365 days (flow-based go-live 2024-10,
           Aurora Line 2025: the recent market counts more)
  asinh    target asinh(y / s) - asinh(a / s), back-transformed (spikes);
           s = the zone's training median price, at least 20 EUR/MWh

Selection: the variant per zone is chosen on the eval months before
SELECT_END and reported on the months after (holdout).

Run: python studies/exp_neighbour_hourly_ablation.py [--eval-start 2024-07-01]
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
CTX = ("FI", "SE1", "SE2", "SE3", "SE4", "EE", "LV", "LT", "PL", "DE_LU", "NO4", "DK1")
AREAS = ("fi", "se_north", "se_south", "ee")
TRAIN_FROM = pd.Timestamp("2023-01-15", tz="UTC")
ALPHA = 10.0
H = W.HORIZON
PUB = W.PUBLISHED_AHEAD_H
S_ASINH = 20.0
HALF_LIFE_H = 365 * 24
# zones physically connected to each modelled zone (fixed a priori)
NEAR = {"SE1": ("FI", "SE2", "SE3", "NO4"),
        "SE3": ("SE1", "SE2", "SE4", "FI", "DK1", "NO4"),
        "EE": ("FI", "LV", "LT", "SE3", "SE4", "PL")}
SELECT_END = pd.Timestamp("2025-07-01", tz="UTC")   # choose on [eval start, here), report after
VARIANTS = {
    "base":                  (("base",), False, False),
    "+near":                 (("base", "ctx"), False, False),
    "+near+shape":           (("base", "ctx", "shape"), False, False),
    "+near+shape+wt":        (("base", "ctx", "shape"), True, False),
    "+near+shape+asinh":     (("base", "ctx", "shape"), False, True),
    "+near+shape+wt+asinh":  (("base", "ctx", "shape"), True, True),
}


def utc(fr):
    fr.index = pd.DatetimeIndex(fr.index)
    return fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")


def turbine(w, t):
    return 1 / (1 + np.exp(-(w - 7.5) / 1.5)) * (101325 / (287.05 * (t + 273.15))) / 1.225


def main() -> None:
    global ZONES
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--eval-start", default="2024-07-01")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--zones", default=",".join(ZONES))
    ap.add_argument("--near-drop", default="", help="connected zones to leave out, e.g. NO4")
    ap.add_argument("--no-reservoir", action="store_true", help="leave out the SE1+SE2 reservoir terms")
    args = ap.parse_args()
    ZONES = tuple(args.zones.split(","))
    drop = set(filter(None, args.near_drop.split(",")))
    near = {z: tuple(c for c in NEAR[z] if c not in drop) for z in NEAR}
    print(f"zones {ZONES}; connected zones {[(z, near[z]) for z in ZONES]}; "
          f"reservoir {'off' if args.no_reservoir else 'on'}", flush=True)
    st = args.data_store
    eval_start = pd.Timestamp(args.eval_start, tz="UTC")
    variants = {v: VARIANTS[v] for v in args.variants.split(",")}

    df = W.load_frame(st)
    idx = df.index
    n = len(idx)
    P = utc(pd.read_parquet(st / "market_prices.parquet")).resample("h").mean().reindex(idx)
    P["FI"] = df["fi"].values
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
    an["ghi"] = fw["solar_irradiance_weighted"].values / 1000
    iss["ghi"] = np.vstack([fiw[f"solar_irradiance_weighted_l{L}"].values for L in range(1, 8)]) / 1000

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

    pz = {z: P[z].values for z in CTX}
    dm = {z: daymean(pz[z]) for z in CTX}
    p7 = {z: pd.Series(dm[z]).rolling(7, min_periods=5).mean().values for z in CTX}
    dwx = {k: daymean(an[k]) for k in WX}

    origins = np.flatnonzero((idx.hour == W.ORIGIN_HOUR) & (idx >= TRAIN_FROM))
    origins = origins[origins + H < n]
    umm = pd.read_parquet(st / "market_umm_nuclear.parquet")
    umm = umm[umm.area == "SE3"]
    print(f"{len(origins)} origins; Swedish nuclear schedule as known at each origin ...", flush=True)
    out_known = {p0: DG.se_out_gw(UM.as_known_at(umm, idx[p0]), idx[np.arange(p0, p0 + H + 1)])
                 for p0 in origins}

    def rows(p0, issued):
        hs = np.arange(p0 + 1, p0 + 1 + H)
        lead = hs - p0
        ld = np.clip(np.ceil(lead / 24.0).astype(int), 1, 7)
        d0 = dcode[p0]
        src = np.minimum(dcode[hs] - 1, d0)
        pos_held = first[src] + np.minimum(hs - first[dcode[hs]], 23)
        pub = (hs - 168) <= p0 + PUB

        def at(k):
            if not issued:
                return an[k][hs]
            v = iss[k][ld - 1, hs]
            return np.where(np.isfinite(v), v, an[k][hs])

        wxh = {k: at(k) for k in WX + ["ghi"]}
        if issued:
            h0 = np.flatnonzero(dcode == d0)
            ld0 = np.clip(np.ceil((h0 - p0) / 24.0).astype(int), 1, 7)
            wx0 = {k: float(np.mean(np.where((h0 > p0) & np.isfinite(iss[k][ld0 - 1, h0]),
                                             iss[k][ld0 - 1, h0], an[k][h0]))) for k in WX}
        else:
            wx0 = {k: dwx[k][d0] for k in WX}
        uo = out_known[p0]
        u_h, du = uo[1:], uo[1:] - uo[0]
        r_ok = res_n[res_n.index <= idx[p0] - pd.Timedelta(days=7)]
        resv = float(r_ok.iloc[-1]) / 1e6 if len(r_ok) else np.nan
        Hd = np.zeros((H, 72))
        Hd[np.arange(H), dtype[hs] * 24 + lhour[hs]] = 1.0
        H24 = np.eye(24)[lhour[hs]]
        cal = np.column_stack([Hd, np.cos(th[hs]), np.sin(th[hs]), np.cos(2 * th[hs]), np.sin(2 * th[hs])])
        LD = np.eye(7)[ld - 1]
        decay = np.exp(-lead / 48.0)
        slow = np.exp(-lead / 120.0)
        blk6 = np.eye(4)[lhour[hs] // 6]
        out = {}
        for z in ZONES:
            a = dm[z][d0]
            lvl = p7[z][d0]
            sc = lvl / 100.0
            held_dev = pz[z][pos_held] - dm[z][src]
            lag = np.where(pub, pz[z][np.maximum(hs - 168, 0)] - a, 0.0)
            dwx_ = [wxh[k] - wx0[k] for k in WX]
            base = np.column_stack(
                [LD * (lvl - a), held_dev, held_dev * decay, lag, pub.astype(float)]
                + [wxh[k] for k in WX] + dwx_
                + [u_h, du] + ([] if args.no_reservoir else
                               [np.full(H, resv), np.full(H, resv) * np.cos(th[hs])])
                + [x * sc for x in dwx_] + [u_h * sc, du * sc] + [cal])
            ctx = []
            for c in near[z]:
                d_c = dm[c][d0] - a
                ch7 = dm[c][d0] - p7[c][d0]
                ctx += [np.full(H, d_c), np.full(H, d_c) * slow, np.full(H, ch7) * slow]
            ctx = np.column_stack(ctx)
            shape = np.column_stack([H24 * sc, wxh["ghi"], blk6 * wxh["ghi"][:, None],
                                     wxh["ghi"] * sc])
            out[z] = {"base": base, "ctx": ctx, "shape": shape,
                      "y": pz[z][hs], "a": np.full(H, a), "hs": hs, "known": hs <= p0 + PUB}
        return out

    print("building rows ...", flush=True)
    TR = {z: {g: [] for g in ("base", "ctx", "shape", "y", "a", "hs")} for z in ZONES}
    for p0 in origins:
        r = rows(p0, issued=False)
        for z in ZONES:
            for g in TR[z]:
                TR[z][g].append(r[z][g].astype(np.float32) if g in ("base", "ctx", "shape") else r[z][g])
    for z in ZONES:
        for g in TR[z]:
            TR[z][g] = np.concatenate(TR[z][g]) if g in ("y", "a", "hs") else np.vstack(TR[z][g])
        ok = (np.isfinite(TR[z]["base"]).all(1) & np.isfinite(TR[z]["ctx"]).all(1)
              & np.isfinite(TR[z]["shape"]).all(1) & np.isfinite(TR[z]["y"]) & np.isfinite(TR[z]["a"]))
        for g in TR[z]:
            TR[z][g] = TR[z][g][ok]
    ev_o = origins[idx[origins] >= eval_start]
    EV = {p0: rows(p0, issued=True) for p0 in ev_o}

    def fit_predict(z, groups, wt, asinh, keep, cut, p0s):
        X = np.hstack([TR[z][g][keep] for g in groups]).astype(np.float64)
        y, a = TR[z]["y"][keep], TR[z]["a"][keep]
        S_ = max(S_ASINH, float(np.median(y)))
        tgt = (np.arcsinh(y / S_) - np.arcsinh(a / S_)) if asinh else y - a
        w = 0.5 ** ((cut - TR[z]["hs"][keep]) / HALF_LIFE_H) if wt else np.ones(len(y))
        mu = np.average(X, axis=0, weights=w)
        sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w)) + 1e-9
        Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
        Zw = Z * w[:, None]
        A = Z.T @ Zw + ALPHA * np.diag([0.0] + [1.0] * (Z.shape[1] - 1))
        b = np.linalg.solve(A, Zw.T @ tgt)
        preds = {}
        for p0 in p0s:
            r = EV[p0][z]
            Xe = np.nan_to_num(np.hstack([r[g] for g in groups]))
            Ze = np.hstack([np.ones((len(Xe), 1)), (Xe - mu) / sd])
            f = Ze @ b
            pr = S_ * np.sinh(np.arcsinh(r["a"] / S_) + f) if asinh else r["a"] + f
            preds[p0] = np.where(r["known"] & np.isfinite(r["y"]), r["y"], pr)
        return preds

    months = pd.date_range(eval_start, idx[ev_o[-1]], freq="MS")
    recs = []
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        cut = idx.get_indexer([m0])[0]
        p0s = [p0 for p0 in ev_o if m0 <= idx[p0] < m1]
        if not p0s:
            continue
        for z in ZONES:
            keep = TR[z]["hs"] < cut
            P_v = {v: fit_predict(z, g, wt, ash, keep, cut, p0s) for v, (g, wt, ash) in variants.items()}
            for p0 in p0s:
                r = EV[p0][z]
                hs = r["hs"]
                src = np.minimum(dcode[hs] - 1, dcode[p0])
                held = pz[z][first[src] + np.minimum(hs - first[dcode[hs]], 23)]
                pub = (hs - 168) <= p0 + PUB
                d = {"zone": z, "o": p0, "t": hs, "lead": hs - p0, "act": r["y"], "known": r["known"],
                     "lag168": np.where(pub, pz[z][hs - 168], held), "held": held,
                     "se_out_known": out_known[p0][1:]}
                d.update({f"m:{v}": P_v[v][p0] for v in variants})
                recs.append(pd.DataFrame(d))
        print(f"  {m0:%Y-%m}", flush=True)

    E = pd.concat(recs, ignore_index=True)
    E = E[np.isfinite(E.act) & ~E.known]
    ts = idx[E.t.values]
    mo = ts.month
    E["lead_day"] = (E.lead - 1) // 24 + 1
    win = np.isin(mo, [11, 12, 1, 2])
    cols = ["lag168"] + [f"m:{v}" for v in variants]
    res = {"protocol": {"eval_start": str(eval_start.date()), "alpha": ALPHA,
                        "half_life_h": HALF_LIFE_H, "asinh_scale": S_ASINH}, "zones": {}}
    for z in ZONES:
        zm = (E.zone == z).values
        p90 = float(np.percentile(E.act.values[zm], 90))
        sel_w = np.asarray(ts < SELECT_END)
        hold = ~sel_w
        segs = {"SELECT all": zm & sel_w, "SELECT winter": zm & sel_w & win,
                "HOLDOUT all": zm & hold, "HOLDOUT winter": zm & hold & win,
                f"HOLDOUT top-10 % (>= {p90:.0f})": zm & hold & (E.act.values >= p90),
                "HOLDOUT winter, SE out >= 2 GW": zm & hold & win & (E.se_out_known.values >= 2)}
        for L in (1, 3, 7):
            segs[f"HOLDOUT lead day {L}"] = zm & hold & (E.lead_day.values == L)
        print(f"\n{z}: hourly MAE (EUR/MWh), change vs base; DM t vs base (positive = better)")
        print(f"  {'segment':26s} " + " ".join(f"{c[2:] if c.startswith('m:') else c:>24s}" for c in cols))
        rz = {}
        for s, m in segs.items():
            b = np.abs(E["m:base"].values - E.act.values)
            cells, rs = [], {}
            for c in cols:
                e = np.abs(E[c].values - E.act.values)
                dd = pd.Series((e - b)[m]).groupby(E.o.values[m]).sum().values
                tt = -W.hac_t(dd)[1] if c != "m:base" and len(dd) > 8 else 0.0
                rs[c] = {"mae": float(e[m].mean()), "dm_t_vs_base": float(tt),
                         "bias": float(np.mean((E[c].values - E.act.values)[m]))}
                cells.append(f"{e[m].mean():6.2f} {100 * (e[m].mean() / b[m].mean() - 1):+6.1f}% t{tt:+5.1f}")
            rz[s] = {"hours": int(m.sum()), **rs}
            print(f"  {s:26s} " + " ".join(f"{c:>24s}" for c in cells))
        res["zones"][z] = rz
        if (zm & sel_w).any():
            pick = min(cols[1:], key=lambda c: rz["SELECT all"][c]["mae"])
            res["zones"][z]["chosen"] = pick
            print(f"  chosen on the selection window (all hours): {pick[2:]}")
    p = args.out / f"exp_neighbour_hourly_ablation{args.tag}.json"
    p.write_text(json.dumps(res, indent=1))
    E.to_parquet(args.out / f"exp_neighbour_hourly_ablation{args.tag}_rows.parquet")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
