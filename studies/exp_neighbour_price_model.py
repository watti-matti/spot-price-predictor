"""Step 3.1: can the neighbours' price level be forecast better than persistence?

The coupling mixture (Step 3.2) needs a forecast of the SE1 and EE price
levels for D+1..D+7. The plan's gate comes from the oracle bound
(exp_neighbour_oracle_bound.json): a neighbour forecast pays off only if it
removes >= 50 % of the PERSISTENCE error at D+1..D+3.

Target: the local-day (Europe/Helsinki) mean price of zone z on day D.
Origin: 06 UTC on local day d0; prices are published through day d0, so
D = d0 + k for k = 1..7.

Only information known at the origin:
  prices     day d0 mean of z and of SE3 / FI / LT / DE_LU / PL / SE1 / EE,
             the 7-day mean d0-6..d0, and day D-7 (same weekday last week)
  weather    target-day means of the turbine wind proxy (FI, SE north,
             SE south, EE) and temperature; training uses analysis weather,
             scoring the forecast as issued for each hour's lead
  calendar   target-day and origin-day workday flags, annual Fourier

Models (all predict y - p_d0, ridge, monthly expanding refit):
  pers      p_d0                               (the baseline)
  week      p_{D-7}
  lin       linear in the features
  lvl       lin + every weather change x the 7-day price level (the wind
            response scales with how tight the market is; smooth, no splits)

Run: python studies/exp_neighbour_price_model.py [--eval-start 2024-07-01]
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

ZONES = ("EE", "SE1")
CTX = ("FI", "SE1", "SE3", "EE", "LT", "DE_LU", "PL")
AREAS = ("fi", "se_north", "se_south", "ee")
ORIGIN_HOUR = 6
TRAIN_FROM = pd.Timestamp("2023-01-15", tz="UTC")
ALPHA = 3.0


def turbine(w, t):
    return 1 / (1 + np.exp(-(w - 7.5) / 1.5)) * (101325 / (287.05 * (t + 273.15))) / 1.225


def utc(fr):
    fr.index = pd.DatetimeIndex(fr.index)
    return fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--eval-start", default="2024-07-01")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    st = args.data_store
    eval_start = pd.Timestamp(args.eval_start, tz="UTC")

    # ── hourly frame ────────────────────────────────────────────
    P = utc(pd.read_parquet(st / "market_prices.parquet")).resample("h").mean()
    fi = utc(pd.read_parquet(st / "fi_prices.parquet")).resample("h").mean()
    P["FI"] = fi["price_eur_mwh"]
    idx = pd.date_range(max(P.index[0], fi.index[0]), P.index[-1], freq="h", tz="UTC")
    P = P.reindex(idx)
    fw = utc(pd.read_parquet(st / "fi_weather.parquet")).resample("h").mean().reindex(idx)
    nw = utc(pd.read_parquet(st / "market_neighbour_weather.parquet")).resample("h").mean().reindex(idx)
    fiw = utc(pd.read_parquet(st / "fi_weather_issued.parquet")).reindex(idx)
    nwi = utc(pd.read_parquet(st / "market_neighbour_weather_issued.parquet")).reindex(idx)
    n = len(idx)

    def cols(area, kind, lead=None):
        base = {"fi": ("wind_speed_weighted", "temperature_weighted")}.get(
            area, (f"{area}_wind_speed_weighted", f"{area}_temperature_weighted"))
        c = base[0] if kind == "w" else base[1]
        return c if lead is None else f"{c}_l{lead}"

    def src(area):
        return (fw, fiw) if area == "fi" else (nw, nwi)

    # analysis weather, hourly: wind proxy and temperature per area
    an = {}
    for a in AREAS:
        A, _ = src(a)
        w, t = A[cols(a, "w")].values, A[cols(a, "t")].values
        an[f"w_{a}"], an[f"t_{a}"] = turbine(w, t), t
    # issued weather per lead (7, n)
    iss = {}
    for a in AREAS:
        _, I = src(a)
        WL = np.vstack([I[cols(a, "w", L)].values for L in range(1, 8)])
        TL = np.vstack([I[cols(a, "t", L)].values for L in range(1, 8)])
        iss[f"w_{a}"], iss[f"t_{a}"] = turbine(WL, TL), TL

    loc = idx.tz_convert("Europe/Helsinki")
    dstr = loc.strftime("%Y-%m-%d")
    dcode, days = pd.factorize(dstr)
    nd = len(days)
    hol = W.build_holiday_set(2021, 2028)
    dday = pd.to_datetime(days)
    workday = np.array([(d.weekday() < 5) and (d.strftime("%Y-%m-%d") not in hol) for d in dday], float)
    doy = 2 * np.pi * (dday.dayofyear.values - 1) / 365.25

    def daymean(v):
        ok = np.isfinite(v)
        s = np.bincount(dcode[ok], weights=v[ok], minlength=nd)
        c = np.bincount(dcode[ok], minlength=nd)
        return np.where(c >= 20, s / np.maximum(c, 1), np.nan)

    dp = {z: daymean(P[z].values) for z in CTX}
    dwx = {k: daymean(v) for k, v in an.items()}
    p7 = {z: pd.Series(dp[z]).rolling(7, min_periods=5).mean().values for z in CTX}
    hours_of = [np.flatnonzero(dcode == d) for d in range(nd)]

    WX = [f"w_{a}" for a in AREAS] + [f"t_{a}" for a in AREAS]

    def features(z, d0, D, wx_D, wx_0):
        """One row: origin day d0, target day D, target/origin weather means."""
        ctx = [dp[c][d0] for c in CTX if c != z]
        dwx_ = [wx_D[k] - wx_0[k] for k in WX]
        cal = [workday[D], workday[d0], workday[D] * workday[d0],
               np.cos(doy[D]), np.sin(doy[D]), np.cos(2 * doy[D]), np.sin(2 * doy[D])]
        lvl = p7[z][d0]
        return ([dp[z][d0], lvl, dp[z][D - 7]] + ctx + [wx_D[k] for k in WX]
                + dwx_ + cal, [x * lvl / 100.0 for x in dwx_])

    # ── training rows: every (d0, k) with analysis weather ─────────
    def build_rows(d0s, issued):
        rows = []
        for d0 in d0s:
            if d0 < 8 or d0 + 7 >= nd:
                continue
            p0 = idx.get_indexer([pd.Timestamp(f"{days[d0]} {ORIGIN_HOUR:02d}:00", tz="UTC")])[0]
            if p0 < 0:
                continue
            def issued_mean(hh):
                """Day-mean weather as known at p0: analysis up to the origin,
                the forecast issued for each later hour's lead after it."""
                lead = np.clip(np.ceil((hh - p0) / 24.0).astype(int), 1, 7)
                out = {}
                for key in WX:
                    v = iss[key][lead - 1, hh]
                    v = np.where(np.isfinite(v) & (hh > p0), v, an[key][hh])
                    out[key] = float(np.mean(v))
                return out

            wx_0 = issued_mean(hours_of[d0]) if issued else {k: dwx[k][d0] for k in WX}
            for k in range(1, 8):
                D = d0 + k
                if issued:
                    wx_D = issued_mean(hours_of[D])
                else:
                    wx_D = {key: dwx[key][D] for key in WX}
                for z in ZONES:
                    f_lin, f_int = features(z, d0, D, wx_D, wx_0)
                    rows.append({"zone": z, "d0": d0, "k": k, "D": D, "y": dp[z][D],
                                 "p0": dp[z][d0], "pw": dp[z][D - 7],
                                 "x_lin": f_lin, "x_int": f_int})
        return pd.DataFrame(rows)

    d_first = int(np.searchsorted(pd.to_datetime(days).tz_localize("Europe/Helsinki"), TRAIN_FROM))
    all_d0 = np.arange(d_first, nd - 1)
    print(f"days {days[0]} .. {days[-1]}; building analysis rows", flush=True)
    TR = build_rows(all_d0, issued=False)
    ev_d0 = [d for d in all_d0 if pd.Timestamp(days[d], tz="Europe/Helsinki") >= eval_start]
    print("building issued-weather rows", flush=True)
    EV = build_rows(ev_d0, issued=True)
    EV = EV[np.isfinite(EV["y"])]

    def mat(df, model):
        X = np.vstack(df["x_lin"].values)
        if model == "lvl":
            X = np.hstack([X, np.vstack(df["x_int"].values)])
        return X

    months = pd.date_range(eval_start, pd.Timestamp(days[-1], tz="UTC"), freq="MS")
    EV["month0"] = [pd.Timestamp(days[d], tz="UTC").to_period("M").to_timestamp().tz_localize("UTC")
                    for d in EV["d0"]]
    preds = {m: np.full(len(EV), np.nan) for m in ("lin", "lvl")}
    for m0 in months:
        # training: target day strictly before the month's first origin day
        d_cut = int(np.searchsorted(pd.to_datetime(days).tz_localize("UTC"), m0))
        sel_ev = (EV["month0"] == m0).values
        if not sel_ev.any():
            continue
        for z in ZONES:
            tr = TR[(TR.zone == z) & (TR.D < d_cut)]
            tr = tr[np.isfinite(np.vstack(tr["x_lin"].values)).all(1) & np.isfinite(tr.y)]
            ev = sel_ev & (EV.zone == z).values
            for model in ("lin", "lvl"):
                X = mat(tr, model)
                mu, sd = X.mean(0), X.std(0) + 1e-9
                Xs = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
                y = (tr.y - tr.p0).values
                A = Xs.T @ Xs + ALPHA * np.diag([0.0] + [1.0] * (Xs.shape[1] - 1))
                b = np.linalg.solve(A, Xs.T @ y)
                Xe = mat(EV[ev], model)
                Xe = np.hstack([np.ones((len(Xe), 1)), (np.nan_to_num(Xe) - mu) / sd])
                preds[model][ev] = EV.loc[ev, "p0"].values + Xe @ b
        print(f"  {m0:%Y-%m}", flush=True)

    EV["lin"], EV["lvl"] = preds["lin"], preds["lvl"]
    EV["pers"], EV["week"] = EV["p0"], EV["pw"]
    EV = EV[np.isfinite(EV[["lin", "lvl", "pers", "week"]]).all(1)]
    mo = pd.to_datetime([days[d] for d in EV["D"]]).month
    EV["winter"] = np.isin(mo, [11, 12, 1, 2])

    out = {"protocol": {"eval_start": str(eval_start.date()), "origin_hour_utc": ORIGIN_HOUR,
                        "train_from": str(TRAIN_FROM.date()), "alpha": ALPHA},
           "results": {}}
    print("\nMAE of the local-day mean price (EUR/MWh); 'removed' = share of the "
          "persistence error removed (gate >= 50 % at D+1..D+3)")
    for z in ZONES:
        for seg, msk in (("all", np.ones(len(EV), bool)), ("winter", EV["winter"].values)):
            print(f"\n{z} {seg}")
            print("   k   pers   week    lin    lvl   removed(lin) removed(lvl)")
            res = {}
            for k in list(range(1, 8)) + ["1-3"]:
                kk = [1, 2, 3] if k == "1-3" else [k]
                d = EV[(EV.zone == z).values & msk & EV.k.isin(kk).values]
                mae = {m: float(np.mean(np.abs(d[m] - d.y))) for m in ("pers", "week", "lin", "lvl")}
                rm = {m: 1 - mae[m] / mae["pers"] for m in ("lin", "lvl")}
                res[str(k)] = {**mae, "removed_lin": rm["lin"], "removed_lvl": rm["lvl"], "n": len(d)}
                print(f"  {str(k):>3s} {mae['pers']:6.1f} {mae['week']:6.1f} {mae['lin']:6.1f} "
                      f"{mae['lvl']:6.1f}   {rm['lin']:+7.1%}     {rm['lvl']:+7.1%}")
            out["results"][f"{z}_{seg}"] = res
    p = args.out / f"exp_neighbour_price_model{args.tag}.json"
    p.write_text(json.dumps(out, indent=1))
    EV["d0_date"] = [days[d] for d in EV["d0"]]
    EV["D_date"] = [days[d] for d in EV["D"]]
    EV.drop(columns=["x_lin", "x_int", "month0"]).to_parquet(args.out / f"exp_neighbour_price_model{args.tag}_rows.parquet")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
