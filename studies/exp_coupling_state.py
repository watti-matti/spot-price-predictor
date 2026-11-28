"""Can Finland's coupling state be predicted from forecast-time drivers?

State per hour (observed from prices, within 0.5 EUR/MWh):
  SE1  FI = SE1 (includes fully coupled FI = SE1 = SE3)
  EE   FI = EE and FI != SE1
  OWN  everything else (FI on its own price; includes the rare FI = SE3 only)

Only information available when the forecast is made (daily origin 06 UTC,
170 h horizon):
  target hour   FI wind GW potential, FI solar GW, FI temperature, northern
                Swedish (SE1/SE2) wind power fraction, hour and season as
                smooth cyclic terms, day type
  at origin     sustained nuclear deficit; coupling-state shares and the
                same-hour state of the latest published day; latest
                published SE1 / SE3 / EE day-mean prices
Smooth model: multinomial logistic regression on standardised features with
degree-2 polynomial terms of the continuous drivers. No thresholds.

Baselines, scored the same way:
  climatology   states by hour, day type and season only (same model form)
  persistence   P(state | same-hour state of the latest published day, lead)
                estimated on the training period

Train: origins 2023-01-08 .. 2025-06-30. Test: 2025-07-01 .. 2026-11-18.

Run: python studies/exp_coupling_state.py --data-store DIR --se-weather PARQUET
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("wfl1", REPO / "studies" / "exp_weather_free_l1.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

STATES = ("SE1", "EE", "OWN")
TOL = 0.5
TRAIN_END = pd.Timestamp("2025-07-01", tz="UTC")
TEST_END = pd.Timestamp("2026-11-19", tz="UTC")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, required=True)
    ap.add_argument("--se-weather", type=Path, default=None,
                    help="parquet with se_north_wind (m/s); default: the data store's "
                         "market_neighbour_weather se_north wind")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dump", type=Path, default=None, help="write test-period probabilities")
    ap.add_argument("--issued", action="store_true",
                    help="score test origins with the weather AS ISSUED for each lead "
                         "(training keeps analysis weather); without it the target-hour "
                         "weather is the analysis, which is not known at the origin")
    args = ap.parse_args()

    df = W.load_frame(args.data_store)
    if args.se_weather is not None:
        se = pd.read_parquet(args.se_weather)
    else:
        se = pd.read_parquet(args.data_store / "market_neighbour_weather.parquet")
        se = se.rename(columns={"se_north_wind_speed_weighted": "se_north_wind"})
    se.index = pd.DatetimeIndex(se.index)
    se = (se.tz_localize("UTC") if se.index.tz is None else se.tz_convert("UTC")).resample("h").mean()
    df = df.join(se[["se_north_wind"]], how="left")
    idx = df.index
    n = len(df)
    loc = idx.tz_convert("Europe/Helsinki")
    hol = W.build_holiday_set(2021, 2028)
    is_hol = pd.Index(loc.strftime("%Y-%m-%d")).isin(list(hol))
    dtype = np.where(is_hol | (loc.weekday == 6), 2, np.where(loc.weekday == 5, 1, 0))
    day = pd.factorize(loc.strftime("%Y-%m-%d"))[0]

    fi, s1, s3, ee = (df[c].values for c in ("fi", "se1", "se3", "ee"))
    state = np.where(np.abs(fi - s1) < TOL, 0, np.where(np.abs(fi - ee) < TOL, 1, 2))
    state = np.where(np.isfinite(fi) & np.isfinite(s1) & np.isfinite(ee), state, -1)

    T = df["temperature_weighted"].values
    frac = lambda ws: 1 / (1 + np.exp(-(ws - 7.5) / 1.5))
    wind_gw = frac(df["wind_speed_weighted"].values) * df["wind_capacity_mw"].values / 1000
    solar_gw = df["solar_irradiance_weighted"].values / 1000 * df["solar_capacity_mw"].values / 1000
    se_wind = frac(df["se_north_wind"].values)
    nuc = pd.Series(df["nuclear_mw"].values * 4372.0, index=idx)
    trail = nuc.rolling(24, min_periods=12).max()
    ref = nuc.rolling(25, center=True, min_periods=12).max().rolling("180D", min_periods=720).max()
    deficit_trail = ((ref - trail).clip(lower=0) / 1000).values

    # daily aggregates, by day code
    def daymean(v):
        ok = np.isfinite(v)
        s = np.bincount(day[ok], weights=v[ok], minlength=day.max() + 1)
        c = np.bincount(day[ok], minlength=day.max() + 1)
        return np.where(c >= 20, s / np.maximum(c, 1), np.nan)
    lvl = {z: daymean(v) for z, v in (("se1", s1), ("se3", s3), ("ee", ee))}
    share = {k: daymean(np.where(state >= 0, (state == k).astype(float), np.nan)) for k in range(3)}
    hour = loc.hour.values
    # same-hour state on each day (by day code, local hour)
    same_hour = np.full((day.max() + 1, 24), -1)
    same_hour[day, hour] = state

    iw = None
    if args.issued:
        def _u(fr):
            fr.index = pd.DatetimeIndex(fr.index)
            return (fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")).reindex(idx)
        FI_ = _u(pd.read_parquet(args.data_store / "fi_weather_issued.parquet"))
        NW_ = _u(pd.read_parquet(args.data_store / "market_neighbour_weather_issued.parquet"))
        L7 = range(1, 8)
        ws_l = np.vstack([FI_[f"wind_speed_weighted_l{L}"].values for L in L7])
        gh_l = np.vstack([FI_[f"solar_irradiance_weighted_l{L}"].values for L in L7])
        t_l = np.vstack([FI_[f"temperature_weighted_l{L}"].values for L in L7])
        se_l = np.vstack([NW_[f"se_north_wind_speed_weighted_l{L}"].values for L in L7])
        wcap_v = df["wind_capacity_mw"].values / 1000
        scap_v = df["solar_capacity_mw"].values / 1000
        iw = {"wind_gw": frac(ws_l) * wcap_v, "solar_gw": gh_l / 1000 * scap_v,
              "temp": t_l, "se_wind": frac(se_l)}
        base_w = {"wind_gw": wind_gw, "solar_gw": solar_gw, "temp": T, "se_wind": se_wind}

    def wx_at(name, hs, p0):
        if iw is None or idx[p0] < TRAIN_END:
            return {"wind_gw": wind_gw, "solar_gw": solar_gw, "temp": T, "se_wind": se_wind}[name][hs]
        lead = np.clip(np.ceil((hs - p0) / 24.0).astype(int), 1, 7)
        v = iw[name][lead - 1, hs]
        return np.where(np.isfinite(v), v, base_w[name][hs])

    rows = []
    for p0 in np.where((idx.hour == W.ORIGIN_HOUR) & (idx >= pd.Timestamp("2023-01-08", tz="UTC"))
                       & (idx < TEST_END))[0]:
        hs = np.arange(p0 + 1, min(p0 + 1 + W.HORIZON, n))
        hs = hs[state[hs] >= 0]
        if len(hs) < 100:
            continue
        src = np.minimum(day[hs] - 1, day[p0])                  # latest published day
        rows.append(pd.DataFrame({
            "o": p0, "t": hs, "lead": (hs - p0 - 1) // 24 + 1, "y": state[hs],
            "wind_gw": wx_at("wind_gw", hs, p0), "solar_gw": wx_at("solar_gw", hs, p0),
            "temp": wx_at("temp", hs, p0),
            "se_wind": wx_at("se_wind", hs, p0), "deficit": deficit_trail[p0 - 1],
            "lvl_se1": lvl["se1"][src], "lvl_se3": lvl["se3"][src], "lvl_ee": lvl["ee"][src],
            "sh_se1": share[0][src], "sh_ee": share[1][src],
            "prev_state": same_hour[src, hour[hs]],
            "hour": hour[hs], "dtype": dtype[hs], "doy": loc.dayofyear.values[hs],
        }))
    D = pd.concat(rows, ignore_index=True).dropna()
    D = D[D.prev_state >= 0]
    D["ts"] = idx[D.t.values]
    train = (idx[D.o.values] < TRAIN_END)
    test = ~train
    print(f"rows: train {train.sum():,}  test {test.sum():,} (origins {D[test].o.nunique()})")
    print("state shares, test:", {s: f"{(D.y[test] == k).mean():.0%}" for k, s in enumerate(STATES)})

    def cyc(d):
        return np.column_stack([np.sin(2 * np.pi * d.hour / 24), np.cos(2 * np.pi * d.hour / 24),
                                np.sin(4 * np.pi * d.hour / 24), np.cos(4 * np.pi * d.hour / 24),
                                np.sin(2 * np.pi * d.doy / 365.25), np.cos(2 * np.pi * d.doy / 365.25),
                                d.dtype == 1, d.dtype == 2]).astype(float)

    cont = ["wind_gw", "solar_gw", "temp", "se_wind", "deficit", "lvl_se1", "lvl_se3", "lvl_ee",
            "sh_se1", "sh_ee"]

    def design(d, which):
        if which == "climatology":
            return cyc(d)
        poly = PolynomialFeatures(2, include_bias=False)
        Xc = poly.fit_transform(d[cont].values)
        prev = np.column_stack([(d.prev_state == k).astype(float) for k in range(3)])
        return np.column_stack([Xc, prev, cyc(d)])

    res = {"states": STATES, "models": {}}
    probs = {}
    for which in ("climatology", "full"):
        Xtr, Xte = design(D[train], which), design(D[test], which)
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=0.5, max_iter=3000)
        m.fit(sc.transform(Xtr), D.y[train])
        probs[which] = m.predict_proba(sc.transform(Xte))
    # persistence: P(y | prev_state, lead) from training
    tab = (D[train].groupby(["prev_state", "lead"]).y.value_counts(normalize=True)
           .unstack(fill_value=0).reindex(columns=range(3), fill_value=0))
    pp = tab.reindex(pd.MultiIndex.from_arrays([D[test].prev_state, D[test].lead])).values
    probs["persistence"] = np.nan_to_num(pp, nan=1 / 3) + 1e-6
    probs["persistence"] /= probs["persistence"].sum(1, keepdims=True)

    yte = D.y[test].values
    Dt = D[test].reset_index(drop=True)

    def score(p, mask=None):
        mask = np.ones(len(yte), bool) if mask is None else mask
        pm, ym = p[mask], yte[mask]
        ll = -np.log(np.clip(pm[np.arange(len(ym)), ym], 1e-12, 1)).mean()
        acc = (pm.argmax(1) == ym).mean()
        brier = ((pm - np.eye(3)[ym]) ** 2).sum(1).mean()
        return ll, acc, brier

    segs = {"all": None,
            "winter (Nov-Feb)": np.isin(Dt.ts.dt.month, [11, 12, 1, 2]),
            "Nov 2026": (Dt.ts >= pd.Timestamp("2026-11-01", tz="UTC")).values}
    for L in (1, 2, 4, 7):
        segs[f"lead day {L}"] = (Dt.lead == L).values
    print(f"\n{'segment':18s} {'model':12s} {'logloss':>8s} {'acc':>6s} {'brier':>6s} {'skill vs clim':>13s}")
    for sname, mask in segs.items():
        base = score(probs["climatology"], mask)[0]
        for which in ("climatology", "persistence", "full"):
            ll, acc, br = score(probs[which], mask)
            res["models"].setdefault(which, {})[sname] = {"logloss": ll, "acc": acc, "brier": br,
                                                          "skill": 1 - ll / base}
            print(f"{sname:18s} {which:12s} {ll:8.3f} {acc:6.1%} {br:6.3f} {1 - ll / base:+13.1%}")
    # calibration of the full model for the expensive EE state
    pe = probs["full"][:, 1]
    bins = np.clip((pe * 10).astype(int), 0, 9)
    print("\nEE-state calibration (full model): predicted prob bin -> observed share, n")
    for b in range(10):
        m = bins == b
        if m.sum() > 200:
            print(f"  {b / 10:.1f}-{(b + 1) / 10:.1f}: {(yte[m] == 1).mean():.2f}  (n={m.sum():,})")
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))
    if args.dump:
        out = Dt[["o", "t", "lead", "y"]].copy()
        for which in ("climatology", "persistence", "full"):
            for k, st in enumerate(STATES):
                out[f"p_{which}_{st}"] = probs[which][:, k]
        out.to_parquet(args.dump)
        print(f"wrote {args.dump}")


if __name__ == "__main__":
    main()
