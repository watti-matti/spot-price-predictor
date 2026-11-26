"""Train the v2.20.0 model: weather-independent FI seasonality, per-day-type
intraday profiles blended by price level, capacity-aware wind/solar, and
price-gated nuclear service-break modulation.

Writes BOTH artifacts, because they are one model:

  seasonal_components_default.json   components["fi"] replaced (P_hour_dt,
                                     P_day, P_week); se1/se3/ee refitted on
                                     the training window; other inputs kept
  spike_model_default.json           L2 ridge, L3 AR(1), L4 tails, plus the
                                     capacity_reference / nuclear /
                                     intraday_blend blocks the runtime reads

The fitting code is the code the evidence was measured with
(studies/exp_weather_free_l1.py, configuration WN+gate_cap_s9_dtl_b3 with
production's L3), so what is trained is exactly what was evaluated. See
studies/results/exp_weather_free_l1.md.

    L1  P_hour_dt (workday / Saturday / Sunday+holiday, local hour), P_day,
        P_week circular-smoothed over 9 weeks, fitted on
        price - W - N, where W = wind + solar + temperature anomaly terms
        and N = the nuclear term, backfitted with L2 to max|dseas| < 0.1
    L2  ridge (alpha 1) on is_workday, Y_wind_gw, Y_solar_gw, Y_temp,
        SE1/SE3/EE lagged 168 h, is_holiday [, Y_fi_lag168]; wind/solar <= 0
        plus deficit_gw x (1, sigmoid((P_base - 60) / 15)), both >= 0
    stage 2  intraday shape per (anchor 10/45/100 EUR/MWh, day type, hour),
        blended by the day's forecast level (ridge 10)
    L3  AR(1) phi on the in-sample residual; the runtime feeds it the latest
        reconciled error, as before
    L4  GPD POT tails and Normal body on the post-AR residual

Y_fi_lag168 is left OUT by default: the coordinator passes zeros for it,
so a model trained with it would be served a different input than it was
fitted on. Measured on production: supplying it changes nothing (-0.2 %).

Run:
  python studies/build_weather_free_model.py --data-store DIR \
      [--train-from 2021-11-03] [--train-to 2026-11-03] [--out-dir output/v2_20_candidate]
  add --install to write the artifacts into the integration's data dir.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"
sys.path.insert(0, str(REPO / "studies"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_spec = importlib.util.spec_from_file_location("wfl1", REPO / "studies" / "exp_weather_free_l1.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)
_spec = importlib.util.spec_from_file_location("fnw", REPO / "studies" / "fetch_neighbour_weather.py")
_fnw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fnw)
_spec = importlib.util.spec_from_file_location("pmf", REPO / "studies" / "peak_model_feasibility.py")
_pmf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pmf)

sd, pf = W.sd, W.pf
VERSION = "v2.20.0/weather-free-daytype-blend"
VERSION_NW = "v2.21.0/neighbour-wind"
SMOOTH = 9
HOURLY = "dtl"
NUC_FORM = "gate"
ANCHORS = (10.0, 45.0, 100.0)
GATE_MID, GATE_WIDTH = 60.0, 15.0


def _snapshot_id(store: Path, idx, fi) -> str:
    """The data store manifest's snapshot id, or a content hash without one."""
    try:
        return json.loads((store / "manifest.json").read_text(encoding="utf-8"))["snapshot_id"]
    except Exception:
        return hashlib.sha256(f"{idx[0]}|{idx[-1]}|{np.nansum(fi):.3f}".encode()).hexdigest()[:16]


def _turbine(w, t):
    return (1 / (1 + np.exp(-(w - 7.5) / 1.5))
            * (101325 / (287.05 * (t + 273.15))) / 1.225)


def build(store: Path, train_from: str, train_to: str | None,
          use_lag168: bool = False, neighbour_wind: Path | None = None,
          log=print) -> tuple[dict, dict, dict]:
    """`neighbour_wind`: a market_neighbour_weather.parquet (analysis
    weather at the SE north / SE south / EE wind sites). With it, L2 gets
    each area's wind proxy x FI calm (study arm WN+gate_cap_s9_dtl_b3_nwc)."""
    W.GATE_MID, W.GATE_WIDTH = GATE_MID, GATE_WIDTH
    df = W.load_frame(store)
    idx = df.index
    ts = idx.values
    n = len(df)
    t0 = pd.Timestamp(train_from, tz="UTC")
    t1 = pd.Timestamp(train_to, tz="UTC") if train_to else idx[-1] + pd.Timedelta(hours=1)

    fi = df["fi"].values
    T = df["temperature_weighted"].values
    loc = idx.tz_convert("Europe/Helsinki")
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in W.HOLIDAYS else 0.0 for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1 - is_hol)
    rho = (1 / (1 + np.exp(-(df["wind_speed_weighted"].values - 7.5) / 1.5))
           * (101325 / (287.05 * (T + 273.15))) / 1.225)
    ghi = df["solar_irradiance_weighted"].values
    seff = ghi * (1 - 0.004 * np.maximum(0, T + 0.03 * ghi - 25))
    wcap = df["wind_capacity_mw"].values / 1000
    scap = df["solar_capacity_mw"].values / 1000
    Yt = T - sd.compute_seasonal_part(ts, W.SEASONAL["components"]["temp"])

    nuc = pd.Series(df["nuclear_mw"].values * 4372.0, index=idx)
    nuc_level = nuc.rolling(25, center=True, min_periods=12).max()
    nref = nuc_level.rolling(W.NUC_REF_WINDOW, min_periods=24 * 30).max()
    deficit = ((nref - nuc_level).clip(lower=0) / 1000).values

    base_ok = (np.isfinite(fi) & np.isfinite(rho) & np.isfinite(seff) & np.isfinite(Yt)
               & np.isfinite(deficit) & np.isfinite(wcap) & np.isfinite(scap))
    tr = np.asarray((idx >= t0) & (idx < t1)) & base_ok
    log(f"training rows {tr.sum():,}  ({idx[tr][0]} .. {idx[tr][-1]})")

    # neighbour L1s refitted on the window, shipped depths
    seas_neigh, Yz = {}, {}
    for z in ("se1", "se3", "ee"):
        depth = tuple(k for k in ("P_hour", "P_day", "P_week") if k in W.SEASONAL["components"][z])
        okz = tr & np.isfinite(df[z].values)
        c = sd.fit_components(df[z].values[okz], ts[okz], depth=depth)
        seas_neigh[z] = c
        Yz[z] = np.nan_to_num(W.lag(df[z].values - sd.compute_seasonal_part(ts, c), 168))

    def phys(v):
        c = sd.fit_components(v[tr], ts[tr], depth=W.PHYS_DEPTH, smooth=W.PHYS_SMOOTH)
        return c, v - sd.compute_seasonal_part(ts, c)

    c_wind, Yw = phys(rho * wcap)
    c_solar, Ys = phys(seff / 1000 * scap)

    feats = ["is_workday", "Y_wind_gw", "Y_solar_gw", "Y_temp",
             "Y_se1_lag168", "Y_se3_lag168", "Y_ee_lag168", "is_holiday"]
    if use_lag168:
        feats = ["Y_fi_lag168"] + feats
    # neighbour wind (Step 1): per area the turbine proxy, deseasonalised,
    # alone and x FI calm; all <= 0
    nw_cols, c_nw = {}, {}
    if neighbour_wind is not None:
        A = pd.read_parquet(neighbour_wind)
        A.index = pd.DatetimeIndex(A.index)
        A = (A.tz_localize("UTC") if A.index.tz is None else A.tz_convert("UTC")).reindex(idx)
        calm = 1.0 - 1 / (1 + np.exp(-(df["wind_speed_weighted"].values - 7.5) / 1.5))
        for a in _fnw.AREAS:
            r = _turbine(A[f"{a}_wind_speed_weighted"].values, A[f"{a}_temperature_weighted"].values)
            r = np.where(np.isfinite(r), r, float(np.nanmean(r[tr])))
            c, y = phys(r)
            c_nw[f"nw_{a}"] = c
            nw_cols[f"Y_nw_{a}"] = y
            nw_cols[f"Y_nw_{a}_calm"] = y * calm
        feats += [f"Y_nw_{a}" for a in _fnw.AREAS] + [f"Y_nw_{a}_calm" for a in _fnw.AREAS]
    i_w = 1 + feats.index("Y_wind_gw")
    i_s = 1 + feats.index("Y_solar_gw")
    i_t = 1 + feats.index("Y_temp")
    nb = 1 + len(feats)
    hi = {i_w: 0.0, i_s: 0.0}
    hi.update({1 + feats.index(k): 0.0 for k in nw_cols})
    lo = {nb: 0.0, nb + 1: 0.0}

    def base_cols(seas):
        cols = {"is_workday": is_wd, "Y_wind_gw": Yw, "Y_solar_gw": Ys, "Y_temp": Yt,
                "Y_se1_lag168": Yz["se1"], "Y_se3_lag168": Yz["se3"],
                "Y_ee_lag168": Yz["ee"], "is_holiday": is_hol,
                "Y_fi_lag168": np.nan_to_num(W.lag(fi - seas, 168)), **nw_cols}
        return np.column_stack([np.ones(n)] + [cols[f] for f in feats])

    def fit_l2(seas):
        Y = fi - seas
        Xb = base_cols(seas)
        ok = tr & np.isfinite(Xb).all(1) & np.isfinite(Y)
        cb = W.bounded_ridge(Xb[ok], Y[ok], W.ALPHA, hi=hi)
        g = W.gate(pf.apply_floor(seas + Xb @ cb))
        for _ in range(W.GATE_ITERS):
            X = np.column_stack([Xb, deficit, deficit * g])
            cf = W.bounded_ridge(X[ok], Y[ok], W.ALPHA, lo=lo, hi=hi)
            g = W.gate(pf.apply_floor(seas + Xb @ cf[:nb]))
        return cf, X, ok

    comp = W.fit_l1(fi[tr], ts[tr], SMOOTH, HOURLY)
    seas = W.seas_part(ts, comp)
    for it in range(W.MAX_BACKFIT):
        cf, X, ok = fit_l2(seas)
        adj = (cf[i_w] * Yw + cf[i_s] * Ys + cf[i_t] * Yt + X[:, nb:] @ cf[nb:])
        comp = W.fit_l1((fi - adj)[tr], ts[tr], SMOOTH, HOURLY)
        new = W.seas_part(ts, comp)
        delta = float(np.nanmax(np.abs(new - seas)))
        seas = new
        log(f"  backfit {it + 1}: max|dseas| {delta:.4f}")
        if delta < W.BACKFIT_TOL:
            break
    cf, X, ok = fit_l2(seas)
    p_full = pf.apply_floor(seas + X @ cf)

    # stage 2: level-blended intraday shape
    day_code = pd.factorize(loc.strftime("%Y-%m-%d"))[0]
    s_all, dt_all = W.shape_part(ts, comp)
    _, hr_all = W._intraday_index(ts, HOURLY)
    okl = tr & np.isfinite(p_full)
    lvl = W.day_level(np.where(okl, p_full - s_all, 0.0),
                      np.where(okl, day_code, day_code.max() + 1))
    Wt = W.anchor_weights(lvl, ANCHORS)
    Xs = W.blend_design(dt_all[okl], hr_all[okl], Wt[okl])
    prof = np.linalg.solve(Xs.T @ Xs + W.BLEND_RIDGE * np.eye(Xs.shape[1]),
                           Xs.T @ (fi - (p_full - s_all))[okl]).reshape(len(ANCHORS), 3, 24)
    prof = prof - prof.mean(axis=2, keepdims=True)
    p_final = pf.apply_floor(p_full - s_all + W.blend_shape(dt_all, hr_all, Wt, prof))

    # L3 + L4 on the in-sample residual
    eps = np.where(okl, fi - p_final, np.nan)
    e0, e1 = eps[:-1], eps[1:]
    m = np.isfinite(e0) & np.isfinite(e1)
    phi = float(np.corrcoef(e0[m], e1[m])[0, 1])
    eta = (e1 - phi * e0)[m]
    gpd = _pmf.fit_gpd_pot(eta)
    right = gpd.get("right") if isinstance(gpd, dict) else None
    k_hill = max(50, len(eta) // 100)
    resid_mae = float(np.nanmean(np.abs(eps)))
    log(f"  phi {phi:.3f}  sigma(eta) {eta.std():.2f}  in-sample MAE {resid_mae:.2f}")

    last = np.where(tr)[0][-1]
    names = ["intercept"] + feats
    coef = dict(zip(names + ["deficit*one", "deficit*gate"], map(float, cf)))
    version = VERSION_NW if nw_cols else VERSION
    log("  coefficients: " + "  ".join(f"{k} {v:+.3f}" for k, v in coef.items()))

    seasonal = json.loads((CC / "data" / "seasonal_components_default.json").read_text(encoding="utf-8"))
    window = [str(idx[tr][0]), str(idx[tr][-1])]
    seasonal["version"] = version
    seasonal["components"]["fi"] = {"P_hour_dt": np.asarray(comp["P_hour_dt"]).tolist(),
                                    "hourly": HOURLY, "P_day": comp["P_day"],
                                    "P_week": comp["P_week"]}
    for z in ("se1", "se3", "ee"):
        seasonal["components"][z] = seas_neigh[z]
    seasonal["depths"]["fi"] = ["P_hour_dt", "P_day", "P_week"]
    seasonal.setdefault("per_input_fit_window", {})
    for z in ("fi", "se1", "se3", "ee"):
        seasonal["per_input_fit_window"][z] = window
    seasonal["train_window"] = window
    seasonal["notes"] = (
        "v2.20.0: FI fitted on the weather- and nuclear-free price "
        "(price - W - N, backfitted with L2), with one intraday profile per "
        "day type (workday / Saturday / Sunday+holiday, local hour) and "
        f"P_week circular-smoothed over {SMOOTH} weeks. se1/se3/ee refitted "
        "on the same window; weather inputs unchanged. Producer: "
        "studies/build_weather_free_model.py.")

    spike = {
        "version": version,
        "layer": "L2 ridge + L3 AR(1) + L4 GPD POT, with v2.20.0 blocks",
        "ridge_features": feats,
        "ridge_coef": [float(v) for v in cf[:nb]],
        "ar1_phi": phi,
        "gpd_right": right if isinstance(right, dict) and "shape" in right else None,
        "hill_right_alpha": float(_pmf.hill_estimator(eta, k=k_hill)),
        "hill_left_alpha": float(_pmf.hill_estimator(-eta, k=k_hill)),
        "physics_seasonal": {"wind_gw": c_wind, "solar_gw": c_solar, **c_nw},
        "capacity_reference": {"wind_mw": float(wcap[last] * 1000),
                               "solar_mw": float(scap[last] * 1000)},
        "nuclear": {"form": NUC_FORM, "measure": "sustained (24 h max)",
                    "coef": {"one": float(cf[nb]), "gate": float(cf[nb + 1])},
                    "gate_mid": GATE_MID, "gate_width": GATE_WIDTH,
                    "reference_mw": float(nref.values[last])},
        "intraday_blend": {"anchors": list(ANCHORS), "profiles": prof.tolist(),
                           "ridge": W.BLEND_RIDGE},
        **({"neighbour_wind": {
            "areas": {a: [{k: site[k] for k in ("lat", "lon", "wind_weight")}
                          for site in _fnw.AREAS[a]] for a in _fnw.AREAS},
            "variables": {"wind": "wind_speed_120m", "temperature": "temperature_2m"},
            "calm": {"mid": 7.5, "width": 1.5},
            "source": "Open-Meteo forecast, one multi-site request"}} if nw_cols else {}),
        "stats": {"n_train": int(okl.sum()), "eta_train_mean": float(eta.mean()),
                  "eta_train_sigma": float(eta.std()),
                  "eta_train_skew": float(((eta - eta.mean()) ** 3).mean() / eta.std() ** 3),
                  "eta_train_excess_kurt": float(((eta - eta.mean()) ** 4).mean() / eta.std() ** 4 - 3),
                  "in_sample_mae": resid_mae},
        "train_window": window,
        "data_store_snapshot": _snapshot_id(store, idx, fi),
        "notes": (
            "v2.20.0 weather-free day-type model. Capacity-aware wind/solar "
            "(GW), price-gated nuclear service-break term, level-blended "
            "intraday shape; production L3 kept. Evidence: "
            "studies/results/exp_weather_free_l1.md. Producer: "
            "studies/build_weather_free_model.py."),
    }
    meta = {"train_window": window, "coef": coef, "ar1_phi": phi,
            "in_sample_mae": resid_mae, "built_at": datetime.now(timezone.utc).isoformat()}
    return seasonal, spike, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--train-from", default="2021-11-03")
    ap.add_argument("--train-to", default=None, help="exclusive end (UTC date)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "output" / "v2_20_candidate")
    ap.add_argument("--with-lag168", action="store_true")
    ap.add_argument("--neighbour-wind", type=Path, default=None,
                    help="market_neighbour_weather.parquet: add the neighbour wind block")
    ap.add_argument("--install", action="store_true",
                    help="also write the artifacts into the integration's data dir")
    args = ap.parse_args()
    seasonal, spike, meta = build(args.data_store, args.train_from, args.train_to,
                                  use_lag168=args.with_lag168,
                                  neighbour_wind=args.neighbour_wind)
    targets = [args.out_dir] + ([CC / "data"] if args.install else [])
    for d in targets:
        d.mkdir(parents=True, exist_ok=True)
        (d / "seasonal_components_default.json").write_text(json.dumps(seasonal, indent=1), encoding="utf-8")
        (d / "spike_model_default.json").write_text(json.dumps(spike, indent=1), encoding="utf-8")
        print(f"wrote {d}")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
