"""Score the SHIPPED production model on the exact rows of an
exp_weather_free_l1 backtest, so its candidates can be compared with what
users get today.

The forecast comes from the real `Pipeline.compute_forecast`, with the
shipped artifacts, called the way `coordinator.py` calls it:

  * `recent_fi_residuals={"lag168": zeros}`: the coordinator passes zeros
    (coordinator.py, "Y_fi_lag168 cold-start prior")
  * neighbour prices at t-168 h, the local-date holiday flag, no net load
  * the bias corrector and L3 `last_eta` are fed through
    `update_with_actuals` with the RAW forecast, one origin later. That is
    the same causal scheme the study arms use (the previous origin's
    1-24 h forecasts, once realised).

Arms
  PROD        as production runs after any restart: 3-day per-hour
              corrector (the `from_dict` defaults), L3 AR on, lag168 = 0
  PROD_fresh  as a fresh install that never restarts: the 14-day /
              14-update corrector that `Pipeline.__init__` builds when no
              state file exists
  PROD_noAR   PROD without L3 (phi = 0), like the study arms
  PROD_lag    PROD with Y_fi_lag168 actually supplied where already
              published (the coordinator defect fixed)

The production artifacts were trained to 2026-06-26 (L2) and 2026-07-15
(L1), so most of the eval window is IN-SAMPLE for production. The window
after 2026-07-15 is reported separately as the fair, out-of-sample
comparison.

Run:  python studies/score_production_model.py --rows <..._rows.parquet>
          [--data-store DIR]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load(name):
    pkg = "spp_prod"
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [str(CC)]
        sys.modules[pkg] = m
    full = f"{pkg}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, CC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


pipeline_mod = _load("pipeline")
hc = _load("hourly_calibration")
holidays_mod = _load("holidays")
ns_mod = _load("nuclear_schedule")

spec = importlib.util.spec_from_file_location("wfl1", REPO / "studies" / "exp_weather_free_l1.py")
wfl1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wfl1)

PROD_OOS_FROM = pd.Timestamp("2026-07-16", tz="UTC")   # after the latest artifact window
ARMS = ("PROD", "PROD_fresh", "PROD_noAR", "PROD_lag")


def hac_t(d, lag_=7):
    return wfl1.hac_t(np.asarray(d, float), lag_)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True,
                    help="per-hour rows parquet written by exp_weather_free_l1 --dump")
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--issued-weather", type=Path, default=None,
                    help="fi_weather_issued.parquet: give each forecast hour the weather "
                         "as issued ceil(lead_h / 24) days before the hour")
    ap.add_argument("--neighbour-weather", type=Path, default=None,
                    help="directory with market_neighbour_weather[_issued].parquet, "
                         "for candidates with a neighbour_wind block")
    ap.add_argument("--oos-from", default=None, help="out-of-sample start (UTC date)")
    ap.add_argument("--umm", type=Path, default=None,
                    help="market_umm_nuclear.parquet: give candidates the hourly "
                         "deficit schedule (runtime nuclear_schedule) from the UMM "
                         "messages as known at each origin")
    ap.add_argument("--umm-arms", default="",
                    help="comma list of candidate labels that get the schedule "
                         "(default: all candidates)")
    ap.add_argument("--dump", action="store_true", help="also write the per-hour rows")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--prod-data-dir", type=Path, default=REPO / "tests" / "fixtures" / "v2_17_1",
                    help="artifacts of the production reference (default: v2.17.1)")
    ap.add_argument("--candidate", action="append", default=[],
                    help="LABEL=DIR: also run the real Pipeline on the artifacts "
                         "in DIR, fed capacity and the nuclear deficit like the "
                         "coordinator does (repeatable)")
    ap.add_argument("--compare", default="RAW,WN+gate_cap_s9_dtl|P,"
                    "WN+gate_cap_s9_dtl_lvl|P,WN+gate_cap_s9_dtl_b3|P")
    args = ap.parse_args()

    df = wfl1.load_frame(args.data_store)
    idx = df.index
    ts_all = idx.values
    fi = df["fi"].values
    R = pd.read_parquet(args.rows)
    compare = [c for c in args.compare.split(",") if c in R.columns]
    hol = holidays_mod.build_holiday_set(2021, 2028)
    loc = idx.tz_convert("Europe/Helsinki")
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0 for d in loc])

    tmp = Path(tempfile.mkdtemp(prefix="spp_prod_"))
    pipes = {}
    cands = dict(c.split("=", 1) for c in args.candidate)
    arms = list(ARMS) + list(cands)
    for a in arms:
        ddir = Path(cands[a]) if a in cands else args.prod_data_dir
        p = pipeline_mod.Pipeline(data_dir=ddir, storage_dir=tmp / a)
        if a != "PROD_fresh" and a not in cands:
            p._bias = hc.PerHourBiasCorrector()          # post-restart defaults
        if a == "PROD_noAR":
            p._ar1_phi = 0.0
        pipes[a] = p
    print("fresh-install corrector:", pipes["PROD_fresh"]._bias.halflife_days, "d,",
          pipes["PROD_fresh"]._bias.warmup_updates, "updates;  after restart:",
          pipes["PROD"]._bias.halflife_days, "d,", pipes["PROD"]._bias.warmup_updates)

    # shipped-L1 residual, for the PROD_lag arm
    Yfi = fi - pipes["PROD"]._seasonal_fi(ts_all)

    # weather as known at the origin, per lead day (issued forecasts)
    base_w = {k: df[c].values for k, c in (("wind", "wind_speed_weighted"),
                                           ("solar", "solar_irradiance_weighted"),
                                           ("temp", "temperature_weighted"))}
    iw = None
    if args.issued_weather is not None:
        I = pd.read_parquet(args.issued_weather)
        I.index = pd.DatetimeIndex(I.index)
        I = (I.tz_localize("UTC") if I.index.tz is None else I.tz_convert("UTC")).reindex(idx)
        iw = {k: np.vstack([I[f"{c}_l{L}"].values for L in range(1, 8)])
              for k, c in (("wind", "wind_speed_weighted"), ("solar", "solar_irradiance_weighted"),
                           ("temp", "temperature_weighted"))}

    # neighbour wind: analysis + issued per lead, as for the FI weather
    nwA = nwI = None
    if args.neighbour_weather is not None:
        def _utc(fr):
            fr.index = pd.DatetimeIndex(fr.index)
            return (fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")).reindex(idx)
        nwA = _utc(pd.read_parquet(args.neighbour_weather / "market_neighbour_weather.parquet"))
        fI = args.neighbour_weather / "market_neighbour_weather_issued.parquet"
        nwI = _utc(pd.read_parquet(fI)) if (iw is not None and fI.exists()) else None

    def neighbour_wind(areas, hs, p0):
        if nwA is None or not areas:
            return None
        lead = np.clip(np.ceil((hs - p0) / 24.0).astype(int), 1, 7)
        out = {}
        for a in areas:
            v = {}
            for k, c in (("wind", "wind_speed_weighted"), ("temp", "temperature_weighted")):
                base = nwA[f"{a}_{c}"].values[hs]
                if nwI is not None:
                    M = np.vstack([nwI[f"{a}_{c}_l{L}"].values for L in range(1, 8)])
                    x = M[lead - 1, hs]
                    base = np.where(np.isfinite(x), x, base)
                v[k] = base
            out[a] = v
        return out

    def weather(name, hs, p0):
        if iw is None:
            return base_w[name][hs]
        lead = np.clip(np.ceil((hs - p0) / 24.0).astype(int), 1, 7)
        v = iw[name][lead - 1, hs]
        return np.where(np.isfinite(v), v, base_w[name][hs])

    preds = {a: np.full(len(R), np.nan) for a in arms}
    praw = {a: np.full(len(R), np.nan) for a in arms}
    prev = {a: None for a in arms}
    # runtime inputs for candidate arms: the trailing-24 h max of hourly
    # nuclear output, and installed capacity, both as known at the origin
    nuc_mw = pd.Series(df["nuclear_mw"].values * 4372.0, index=idx)
    nuc_max24 = nuc_mw.rolling(24, min_periods=12).max().values
    umm = None
    if args.umm is not None:
        sys.path.insert(0, str(REPO))
        from src import umm_history as _um
        umm = pd.read_parquet(args.umm)
        umm = umm[umm["area"] == "FI"]
    umm_arms = set(a for a in args.umm_arms.split(",") if a) or set(cands)

    def schedule_at(o):
        """The UMM schedule as known at origin o, in the live fetch format."""
        k = _um.as_known_at(umm, o)
        out = []
        for unit, g in k.groupby("unit"):
            out.append({"plant": unit, "periods": [
                {"start": s_.isoformat(), "end": e_.isoformat(), "unavailable_mw": float(mw or 0.0)}
                for s_, e_, mw in zip(g["start"], g["stop"], g["unavailable_mw"])]})
        return out

    groups = R.groupby("o", sort=True).indices
    for i, (p0, rows) in enumerate(groups.items()):
        hs = R["t"].values[rows]
        tsh = ts_all[hs]
        nb = {z: df[z].values[hs - 168] for z in ("se1", "se3", "ee")}
        published = hs - 168 <= p0 + wfl1.PUBLISHED_AHEAD_H
        lag_real = np.where(published, np.nan_to_num(Yfi[hs - 168]), 0.0)
        now = pd.Timestamp(ts_all[p0]).tz_localize("UTC").to_pydatetime()
        sched = schedule_at(idx[p0]) if umm is not None else None
        hours_dt = [pd.Timestamp(t).tz_localize("UTC").to_pydatetime() for t in tsh]             if umm is not None else None
        for a, p in pipes.items():
            extra = {}
            if a in cands:
                extra = {"wind_capacity_mw": float(df["wind_capacity_mw"].values[p0]),
                         "solar_capacity_mw": float(df["solar_capacity_mw"].values[p0]),
                         "nuclear_deficit_gw": p.nuclear_deficit_gw(
                             float(nuc_max24[p0 - 1]), now=now)}
                if sched is not None and a in umm_arms and extra["nuclear_deficit_gw"] is not None:
                    extra["nuclear_deficit_gw"] = np.asarray(ns_mod.deficit_schedule_gw(
                        extra["nuclear_deficit_gw"], sched, now, hours_dt), dtype=float)
                if p.neighbour_wind_areas:
                    extra["neighbour_wind"] = neighbour_wind(p.neighbour_wind_areas, hs, p0)
            if prev[a] is not None:
                ph, pr = prev[a]
                m = (ph <= p0) & np.isfinite(fi[ph])
                if m.any():
                    p.update_with_actuals(pr[m], fi[ph][m], timestamps=ts_all[ph][m])
            out = p.compute_forecast(
                timestamps=tsh,
                wind=weather("wind", hs, p0),
                solar=weather("solar", hs, p0),
                temp=weather("temp", hs, p0),
                recent_fi_residuals={"lag168": lag_real if a == "PROD_lag"
                                     else np.zeros(len(hs))},
                neighbour_prices_lag168=nb,
                is_holiday=is_hol[hs],
                enable_fan_chart=False, **extra)
            preds[a][rows] = out["mean_eur_mwh"]
            praw[a][rows] = out["mean_uncorrected_eur_mwh"]
            lead24 = (hs - p0) <= 24
            prev[a] = (hs[lead24], out["mean_uncorrected_eur_mwh"][lead24])
        if i % 100 == 0:
            print(f"  origin {i}/{len(groups)}", flush=True)

    for a in arms:
        R[a] = preds[a]
        R[a + "#raw"] = praw[a]
    R["ts"] = idx[R["t"].values]
    oos_from = pd.Timestamp(args.oos_from, tz="UTC") if args.oos_from else PROD_OOS_FROM
    oos = R["ts"] >= oos_from
    cols = arms + compare
    p90 = float(np.nanpercentile(fi[(idx >= wfl1.TRAIN_FROM) & (idx < wfl1.EVAL_START)], 90))

    def block(mask, label):
        d = R[mask]
        base = (d["PROD"] - d["act"]).abs().groupby(d["o"]).mean()
        res = {"label": label, "hours": int(len(d)), "origins": int(d["o"].nunique()), "arms": {}}
        for c in cols:
            e = d[c] - d["act"]
            r = {"mae": float(e.abs().mean()), "bias": float(e.mean()),
                 "rmse": float(np.sqrt((e ** 2).mean())),
                 "p90_mae": float(e[d["act"] >= p90].abs().mean())}
            band = (d[c] >= 0) & (d[c] < 20)
            r["pred_0_20_mae"] = float(e[band].abs().mean())
            r["vs_PROD_pct"] = 100 * (1 - r["mae"] / float((d["PROD"] - d["act"]).abs().mean()))
            if c != "PROD":
                ev = e.abs().groupby(d["o"]).mean()
                m_, t_, _ = hac_t((base - ev).values)
                r["dm_vs_PROD"] = {"d_mae": m_, "t": t_}
            r["lead_day"] = {int(k): float(v) for k, v in
                             e.abs().groupby((d["lead"] - 1) // 24 + 1).mean().items()}
            res["arms"][c] = r
        return res

    out = {"full": block(np.ones(len(R), bool), "full eval window (mostly in-sample for PROD)"),
           "oos": block(oos.values, f"out-of-sample: targets from {oos_from.date()}"),
           "notes": {"prod_artifact": pipes["PROD"]._spike_artifact.get("version"),
                     "prod_fingerprint": pipes["PROD"].model_fingerprint}}
    for k in ("full", "oos"):
        b = out[k]
        print(f"\n=== {b['label']}  ({b['hours']:,} h, {b['origins']} origins)")
        print(f"{'arm':28s} {'MAE':>6s} {'bias':>6s} {'p90+':>6s} {'pred0-20':>8s} {'vs PROD':>8s} {'DM t':>6s}")
        for c in cols:
            r = b["arms"][c]
            t_ = r.get("dm_vs_PROD", {}).get("t", float("nan"))
            print(f"{c:28s} {r['mae']:6.2f} {r['bias']:+6.2f} {r['p90_mae']:6.2f} "
                  f"{r['pred_0_20_mae']:8.2f} {r['vs_PROD_pct']:+7.2f}% {t_:+6.2f}")
    args.out.mkdir(parents=True, exist_ok=True)
    jp = args.out / "score_production_model.json"
    jp.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {jp}")
    if args.dump:
        rp = args.out / "score_production_model_rows.parquet"
        R[["t", "o", "lead", "act"] + cols].to_parquet(rp)
        print(f"wrote {rp}")


if __name__ == "__main__":
    main()
