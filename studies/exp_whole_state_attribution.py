"""Where does v2.20.0 lose the whole-fleet state? Not in the blend.

`exp_nuclear_state_split.py` left one question open. On the 2026-11-03 ..
12-08 holdout the shipped model scores, by what the nuclear fleet was
doing at each origin:

    state              hours   v2.17.1   v2.20.0
    short >0.8 GW      3,570     36.93     32.15     +12.9 %
    whole <0.3 GW        850     62.51     69.43     -11.1 %

and in the whole state the nuclear gate is provably INERT (suppressing
the measured deficit changes the MAE by less than 0.01 EUR/MWh). So the
regression belongs to one of the other three things v2.20.0 changed, and
this study asks which:

  level blend     `intraday_blend`, which swaps the L1 day-type shape for
                  one interpolated on the day's own forecast level
  day-type shape  `P_hour_dt`, the 3 x 24 workday / Sat / Sun+holiday
                  intraday profiles
  weather-free L1 the FI seasonal fitted on price - W, with the weather
                  job handed to an amplified ridge

PART A ablates the first two at inference. The blend ablation is EXACT:
the blend is applied after the ridge and the nuclear term, so suppressing
it undoes precisely its contribution. The day-type ablation is NOT a
retrain counterfactual -- the ridge was fitted against the full L1 -- so
read it as "what does the day-type shape contribute as applied".

Note before running it that the blend CANNOT be the answer. Its profiles
are mean-zero across each day and the shape it replaces is mean-zero too,
so it moves intraday shape and never a daily level. Part A reports the
level/shape error split alongside the arms so that is visible rather than
asserted.

PART B decomposes the weather-free handover. Going weather-free is a
TRADE: L1 sheds the historical average weather contribution and the ridge
is supposed to put the forecast's own back. If the ridge's weather block
returns less than L1 shed, the model is structurally short by the
difference, and no amount of shape work can reach it.

PART C regresses what is left on the two candidate level terms that are
BOTH available at the 12:45 CET day-ahead gate -- a non-linear cold
response, and the regional scarcity the SE3/SE1 level would carry --
with Newey-West HAC(168) standard errors.

A WARNING ABOUT PART C's SUPPORT, which the output repeats: the cold
hours in this holdout are a single cold spell of five consecutive days.
HAC cannot repair that. Part C is grounds for fitting a cold term on the
full five-year history, where cold spells are many; it is not grounds for
shipping one.

    python studies/exp_whole_state_attribution.py
    python studies/exp_whole_state_attribution.py --baseline 8e086e9
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_nuclear_state_split import (  # noqa: E402
    CC, HORIZON, LAG, ORIGIN_HOUR, RESULTS, SHORT_GW, WHOLE_GW,
    build_frame, load_pipeline, neighbour_wind_inputs)

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = RESULTS / "exp_whole_state_attribution.json"

# The artifact v2.19.0 shipped: pre weather-free L1, pre day-type, pre
# blend, pre nuclear. The comparison that raised the question.
BASELINE_REF = "8e086e9"
ARTIFACTS = ("spike_model_default.json", "seasonal_components_default.json")

# The ridge's weather block, by the artifact's own feature names. v2.17.1
# carries Y_sigmoid_wind_rho / Y_solar_effective / Y_temp; v2.20+ swaps
# the first two for the capacity-scaled Y_wind_gw / Y_solar_gw; v2.21
# adds the neighbour-wind features.
WIND_F = ("Y_sigmoid_wind_rho", "Y_wind_gw")
SOLAR_F = ("Y_solar_effective", "Y_solar_gw")
TEMP_F = ("Y_temp",)
# The knot for the cold term. -2 C is where the holdout's residual bends,
# not a fitted value -- fitting the knot on the window that motivated it
# would be circular.
COLD_KNOT_C = -2.0
HAC_LAG = 168


def stage_baseline(ref: str, dest: Path) -> Path:
    """The baseline generation's own artifacts in their own data dir.

    Each generation MUST be paired with its own seasonal artifact --
    v2.17.1 has 53 weekly bin means where v2.20+ carry `P_hour_dt`, and
    mixing them would be meaningless -- so the whole data dir is staged
    and only the two artifacts replaced.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in (CC / "data").iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)
    for name in ARTIFACTS:
        blob = subprocess.run(
            ["git", "show", f"{ref}:custom_components/spot_price_predictor/"
                            f"data/{name}"],
            cwd=REPO, capture_output=True, text=True, check=True).stdout
        (dest / name).write_text(blob, encoding="utf-8")
    # A v2.17.1-era artifact has no SE1 model; drop the newer one so the
    # baseline is not quietly given a term it never had.
    (dest / "se1_model_default.json").unlink(missing_ok=True)
    return dest


def flatten_day_type(pipe) -> None:
    """One shared intraday profile: P_hour_dt -> its mean over day types."""
    comp = pipe._seasonal_artifact["components"]["fi"]
    a = np.asarray(comp["P_hour_dt"], dtype=float)
    comp["P_hour_dt"] = np.repeat(a.mean(axis=0, keepdims=True),
                                  a.shape[0], axis=0).tolist()


def hac_ols(X: np.ndarray, y: np.ndarray, lag: int = HAC_LAG):
    """OLS with Newey-West HAC standard errors.

    Lag 168 because the hourly residual of a 170 h forecast is
    autocorrelated across the whole week, so the OLS standard error would
    be several times too small.
    """
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        A = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += w * (A + A.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 1e-12))
    r2 = 1.0 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, se, float(r2)


def score(pipe, df, origins, pos, idx, decompose=False) -> pd.DataFrame:
    """One arm over every origin, cold corrector and no AR state."""
    fi = df["fi"].values
    feats = list(pipe._features)
    coef = np.asarray(pipe._ridge_coef, dtype=float)
    ix = {k: [i for i, f in enumerate(feats) if f in names]
          for k, names in (("wind", WIND_F), ("solar", SOLAR_F),
                           ("temp", TEMP_F))}
    rows = []
    for o in origins:
        i0 = pos[o]
        sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
        m24 = df["nuclear_max24_mw"].iloc[i0]
        nd = (pipe.nuclear_deficit_gw(float(m24), now=o.to_pydatetime())
              if np.isfinite(m24) else None)
        ts = pd.DatetimeIndex(idx[sl]).tz_localize(None).values.astype(
            "datetime64[ns]")
        kw = dict(
            wind=df["wind"].values[sl], solar=df["solar"].values[sl],
            temp=df["temp"].values[sl],
            neighbour_prices_lag168={z: df[z].values[sl - LAG]
                                     for z in ("se1", "se3", "ee")},
            is_holiday=df["is_holiday"].values[sl],
            wind_capacity_mw=df["wind_capacity_mw"].values[sl],
            solar_capacity_mw=df["solar_capacity_mw"].values[sl],
            neighbour_wind=neighbour_wind_inputs(df, sl))
        out = pipe.compute_forecast(timestamps=ts, nuclear_deficit_gw=nd,
                                    enable_fan_chart=False, **kw)
        rec = {"key": i0 * 1000 + np.arange(1, len(sl) + 1), "origin": i0,
               "t": idx[sl], "pred": out["mean_eur_mwh"], "act": fi[sl],
               "odef": float(nd or 0.0)}
        if decompose:
            X = pipe._build_features(ts, kw["wind"], kw["solar"], kw["temp"],
                                     np.zeros(len(sl)),
                                     neighbour_prices_lag168=kw[
                                         "neighbour_prices_lag168"],
                                     is_holiday=kw["is_holiday"],
                                     wind_capacity_mw=kw["wind_capacity_mw"],
                                     solar_capacity_mw=kw["solar_capacity_mw"],
                                     neighbour_wind=kw["neighbour_wind"])
            c = X * coef
            rec["seas"] = pipe._seasonal_fi(ts, kw["is_holiday"])
            for k, cols in ix.items():
                rec[f"c_{k}"] = (c[:, cols].sum(axis=1) if cols
                                 else np.zeros(len(sl)))
            used = sorted({i for cols in ix.values() for i in cols})
            rec["c_other"] = c[:, [i for i in range(len(feats))
                                   if i not in used]].sum(axis=1)
        rows.append(pd.DataFrame(rec))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=BASELINE_REF,
                    help="git ref holding the comparison artifacts")
    ap.add_argument("--data-dir", type=Path, default=CC / "data",
                    help="the shipped artifacts to attribute")
    ap.add_argument("--start", default="2026-11-03")
    ap.add_argument("--work", type=Path,
                    default=REPO / "studies" / "_private" / "wsa_work")
    a = ap.parse_args()

    df, meta = build_frame()
    idx, n = df.index, len(df)
    pos = {t: i for i, t in enumerate(idx)}
    fi = df["fi"].values
    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    df["lhour"] = loc.hour.values

    a.work.mkdir(parents=True, exist_ok=True)
    base_dir = stage_baseline(a.baseline, a.work / "data_baseline")
    cand = [o.replace(hour=ORIGIN_HOUR) for o in
            pd.date_range(pd.Timestamp(a.start, tz="UTC"), idx[-1],
                          freq="D", tz="UTC")]
    origins = [o for o in cand if o in pos and pos[o] + 1 + HORIZON <= n
               and np.isfinite(fi[pos[o] + 1:pos[o] + 1 + HORIZON]).all()]
    if len(origins) < 10:
        raise SystemExit(f"only {len(origins)} clean origins; refusing to "
                         f"report on so few")
    print(f"  store snapshot {meta['snapshot']}, frame {idx[0].date()} .. "
          f"{idx[-1].date()}, {len(origins)} origins from {a.start}")

    ARMS = [
        ("baseline", base_dir, None),
        ("shipped", a.data_dir, None),
        ("no-blend", a.data_dir, lambda p: setattr(p, "_blend", None)),
        ("flat-dt", a.data_dir, flatten_day_type),
        ("no-blend+flat-dt", a.data_dir,
         lambda p: (setattr(p, "_blend", None), flatten_day_type(p))),
    ]
    frames = []
    for arm, ddir, mutate in ARMS:
        store = a.work / f"state_{arm.replace('+', '_')}"
        if store.exists():
            shutil.rmtree(store)
        store.mkdir(parents=True)
        pipe = load_pipeline(ddir, store)
        if mutate is not None:
            mutate(pipe)
        f = score(pipe, df, origins, pos, idx,
                  decompose=arm in ("baseline", "shipped"))
        frames.append(f.assign(arm=arm))
        print(f"  scored {arm}")

    r = pd.concat(frames, ignore_index=True)
    r["err"] = r.pred - r.act
    keep = set.intersection(*[set(g.key) for _, g in r.groupby("arm")])
    r = r[r.key.isin(keep)].copy()
    # The nuclear state is a property of the ORIGIN, so it is taken from
    # the one artifact with a real reference. Tagging rows with each
    # model's own deficit would make the baseline -- which has no nuclear
    # block, so its tag is always 0 -- select different rows.
    r["odef"] = r.origin.map(dict(zip(r[r.arm == "shipped"].origin,
                                      r[r.arm == "shipped"].odef)))
    r["lhour"] = r.t.map(dict(zip(idx, df["lhour"].values)))
    for c in ("temp", "wind", "se3", "se1"):
        r[c] = r.t.map(dict(zip(idx, df[c].values)))
    r["se3_lag"] = r.key.map(dict(zip(
        r[r.arm == "shipped"].key,
        df["se3"].values[[pos[t] - LAG for t in r[r.arm == "shipped"].t]])))

    out: dict = {"snapshot": meta["snapshot"], "baseline_ref": a.baseline,
                 "start": a.start, "origins": len(origins),
                 "hours": len(keep), "by_state": {}}

    # ---- PART A: which component loses the whole state? --------------
    for sname, mask in (("whole", r.odef < WHOLE_GW),
                        ("short", r.odef > SHORT_GW),
                        ("all", pd.Series(True, index=r.index))):
        rr = r[mask]
        if rr.empty:
            continue
        hrs = int((rr.arm == "shipped").sum())
        print("\n" + "=" * 84)
        print(f"PART A  {sname}: {hrs:,} h, {rr.origin.nunique()} origins, "
              f"actual mean {rr[rr.arm == 'shipped'].act.mean():.2f} EUR/MWh")
        print("=" * 84)
        base = rr[rr.arm == "baseline"].err.abs().mean()
        ship = rr[rr.arm == "shipped"].err.abs().mean()
        p90 = rr[rr.arm == "baseline"].act.quantile(0.90)
        print(f"\n  {'arm':18s} {'MAE':>7s} {'bias':>8s} {'p90+':>8s} "
              f"{'vs base':>9s} {'vs ship':>9s} {'|lvl err|':>10s} "
              f"{'|shape err|':>12s}")
        rec = {"hours": hrs, "origins": int(rr.origin.nunique()),
               "act_mean": float(rr[rr.arm == "shipped"].act.mean())}
        for arm, _, _ in ARMS:
            g = rr[rr.arm == arm].copy()
            mae = g.err.abs().mean()
            g["day"] = pd.DatetimeIndex(g.t).tz_convert(
                "Europe/Helsinki").date
            dm = g.groupby(["origin", "day"]).err.transform("mean")
            rec[arm] = {
                "mae": float(mae), "bias": float(g.err.mean()),
                "p90_mae": float(g.err[g.act >= p90].abs().mean()),
                "vs_base_pct": float(100 * (base - mae) / base),
                "vs_ship_pct": float(100 * (ship - mae) / ship),
                "level_mae": float(dm.abs().mean()),
                "shape_mae": float((g.err - dm).abs().mean())}
            v = rec[arm]
            print(f"  {arm:18s} {mae:7.2f} {v['bias']:+8.2f} "
                  f"{v['p90_mae']:8.2f} {v['vs_base_pct']:+8.2f}% "
                  f"{v['vs_ship_pct']:+8.2f}% {v['level_mae']:10.2f} "
                  f"{v['shape_mae']:12.2f}")

        # ---- PART B: the weather-free handover ------------------------
        s0 = rr[rr.arm == "baseline"].set_index("key")
        s1 = rr[rr.arm == "shipped"].set_index("key")
        print(f"\n  PART B  the weather-free trade "
              f"(wind {s1.wind.mean():.2f} m/s, temp {s1.temp.mean():+.2f} C)")
        print(f"  {'arm':10s} {'L1':>8s} {'wind':>8s} {'solar':>7s} "
              f"{'temp':>7s} {'other':>7s} {'total':>8s}")
        dec = {}
        for nm, s in (("baseline", s0), ("shipped", s1)):
            dec[nm] = {k: float(s[f"c_{k}"].mean())
                       for k in ("wind", "solar", "temp")}
            dec[nm]["l1"] = float(s.seas.mean())
            dec[nm]["other"] = float(s.c_other.mean())
            d = dec[nm]
            print(f"  {nm:10s} {d['l1']:8.2f} {d['wind']:8.2f} "
                  f"{d['solar']:7.2f} {d['temp']:7.2f} {d['other']:7.2f} "
                  f"{sum(d.values()):8.2f}")
        d_l1 = dec["shipped"]["l1"] - dec["baseline"]["l1"]
        d_w = sum(dec["shipped"][k] for k in ("wind", "solar", "temp")) - \
            sum(dec["baseline"][k] for k in ("wind", "solar", "temp"))
        print(f"  L1 shed {d_l1:+.2f} going weather-free; the ridge's "
              f"weather block gave back {d_w:+.2f}")
        print(f"  net handover shortfall {d_l1 + d_w:+.2f} EUR/MWh")
        rec["_handover"] = {"decomposition": dec, "d_l1": d_l1, "d_weather": d_w,
                            "shortfall": d_l1 + d_w}
        out["by_state"][sname] = rec

    # ---- PART C: what carries the level that is left? -----------------
    rr = r[r.arm == "shipped"].copy()
    rr["res"] = rr.act - rr.pred              # positive: model too low
    rr = rr[np.isfinite(rr.res) & np.isfinite(rr.temp) & np.isfinite(rr.se3)]
    print("\n" + "=" * 84)
    print(f"PART C  the level that is left: mean under-forecast "
          f"{rr.res.mean():+.2f} EUR/MWh over {len(rr):,} hours")
    print("=" * 84)
    print(f"\n  {'temp bin':14s} {'hours':>6s} {'residual':>9s} "
          f"{'actual':>8s} {'wind':>6s}")
    rr["tb"] = pd.cut(rr.temp, [-40, -8, -5, -2, 0, 2, 5, 8, 40])
    bands = {}
    for b, g in rr.groupby("tb", observed=True):
        bands[str(b)] = {"hours": len(g), "residual": float(g.res.mean()),
                         "actual": float(g.act.mean())}
        print(f"  {str(b):14s} {len(g):6d} {g.res.mean():+9.2f} "
              f"{g.act.mean():8.2f} {g.wind.mean():6.2f}")

    hdd = np.maximum(0.0, COLD_KNOT_C - rr.temp.values)
    one = np.ones(len(rr))
    MODELS = {
        "temp, linear as the ridge has it":
            (["1", "temp"], np.c_[one, rr.temp.values]),
        f"+ cold knot below {COLD_KNOT_C:+.0f} C":
            (["1", "temp", "cold"], np.c_[one, rr.temp.values, hdd]),
        "SE3 same-hour level (NOT causal)":
            (["1", "se3"], np.c_[one, rr.se3.values]),
        "SE3 lag168 (causal, already a ridge feature)":
            (["1", "se3_lag168"], np.c_[one, rr.se3_lag.values]),
        "cold knot + SE3 lag168":
            (["1", "temp", "cold", "se3_lag168"],
             np.c_[one, rr.temp.values, hdd, rr.se3_lag.values]),
    }
    print(f"\n  HAC({HAC_LAG}) regressions on that residual")
    regs = {}
    for name, (nm, X) in MODELS.items():
        b, se, r2 = hac_ols(X, rr.res.values)
        regs[name] = {"r2": r2, "terms": {
            k: {"coef": float(c), "t": float(c / s)}
            for k, c, s in zip(nm, b, se)}}
        print(f"\n  {name}   R2 {r2:.3f}")
        for k, c, s in zip(nm, b, se):
            print(f"    {k:14s} {c:+9.3f}  (t {c / s:+6.2f})")

    cold = rr[rr.temp < COLD_KNOT_C]
    days = sorted({str(d) for d in pd.DatetimeIndex(cold.t).tz_convert(
        "Europe/Helsinki").date})
    per_day = cold.groupby(pd.DatetimeIndex(cold.t).tz_convert(
        "Europe/Helsinki").date).res.mean()
    print(f"\n  SUPPORT, which is the limit on all of Part C:")
    print(f"  {len(cold):,} hours below {COLD_KNOT_C:+.0f} C, "
          f"{cold.origin.nunique()} origins, {len(days)} calendar days")
    print(f"  days: {', '.join(days)}")
    print(f"  per-day mean residual: "
          f"{', '.join(f'{v:+.0f}' for v in per_day.values)}")
    print(f"  cold hours are {100 * len(cold) / len(rr):.1f}% of the holdout "
          f"and carry {100 * cold.res.sum() / rr.res.sum():.1f}% of the "
          f"total under-forecast")
    if len(days) < 10:
        print(f"\n  *** {len(days)} calendar days is ONE WEATHER EVENT. The "
              f"HAC t above does not fix that. Treat Part C as grounds for "
              f"fitting a cold term on the full history, not as evidence "
              f"for shipping one. ***")

    out["part_c"] = {
        "mean_residual": float(rr.res.mean()), "temp_bands": bands,
        "regressions": regs, "cold_knot_c": COLD_KNOT_C,
        "cold_support": {"hours": len(cold),
                         "origins": int(cold.origin.nunique()),
                         "calendar_days": days,
                         "per_day_residual": [float(v) for v in per_day.values],
                         "share_of_hours_pct": float(100 * len(cold) / len(rr)),
                         "share_of_underforecast_pct":
                             float(100 * cold.res.sum() / rr.res.sum())}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
