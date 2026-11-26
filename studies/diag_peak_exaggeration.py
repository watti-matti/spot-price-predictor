"""Does v2.20 exaggerate price peaks, and which term does it?

Replays the real `Pipeline` exactly as the coordinator calls it (daily
origin 06:00 UTC, 170 h horizon, causal bias-corrector and AR updates from
the previous origin's 1-24 h forecasts), on the window after the
candidate's training end. Arms:

  v2.19         shipped v2.17.1 artifacts (tests/fixtures/v2_17_1)
  v2.20         candidate artifacts, all terms on
  v2.20-nuc     nuclear term off
  v2.20-blend   level blend off
  v2.20-both    nuclear and blend off
  v2.20-AR      L3 off (phi 0)

Peak metrics, per forecast day (local date, full 24 h days only):
  * peak error: mean (forecast - actual) over the 3 hours the FORECAST
    ranks highest that day, and over the 3 the ACTUAL ranks highest
  * swing ratio: (forecast max - min) / (actual max - min)
Positive peak error with swing ratio > 1 means exaggerated peaks.

Run: python studies/diag_peak_exaggeration.py --candidate DIR [--from 2026-07-16]
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("spm", REPO / "studies" / "score_production_model.py")
spm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spm)
pipeline_mod, hc, holidays_mod, wfl1 = spm.pipeline_mod, spm.hc, spm.holidays_mod, spm.wfl1

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--from", dest="start", default="2026-07-16")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    df = wfl1.load_frame(args.data_store)
    idx = df.index
    ts_all = idx.values
    fi = df["fi"].values
    hol = holidays_mod.build_holiday_set(2021, 2028)
    loc = idx.tz_convert("Europe/Helsinki")
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0 for d in loc])
    nuc_max24 = (pd.Series(df["nuclear_mw"].values * 4372.0, index=idx)
                 .rolling(24, min_periods=12).max().values)
    ok_w = (np.isfinite(fi) & np.isfinite(df["wind_speed_weighted"].values)
            & np.isfinite(df["temperature_weighted"].values))

    tmp = Path(tempfile.mkdtemp(prefix="spp_peak_"))
    legacy = REPO / "tests" / "fixtures" / "v2_17_1"

    def make(name, ddir, mod=None):
        p = pipeline_mod.Pipeline(data_dir=ddir, storage_dir=tmp / name)
        p._bias = hc.PerHourBiasCorrector()
        if mod:
            mod(p)
        return p

    arms = {
        "v2.19": make("v219", legacy),
        "v2.20": make("v220", args.candidate),
        "v2.20-nuc": make("nonuc", args.candidate, lambda p: setattr(p, "_nuclear", None)),
        "v2.20-blend": make("noblend", args.candidate, lambda p: setattr(p, "_blend", None)),
        "v2.20-both": make("none", args.candidate,
                           lambda p: (setattr(p, "_nuclear", None), setattr(p, "_blend", None))),
        "v2.20-AR": make("noar", args.candidate, lambda p: setattr(p, "_ar1_phi", 0.0)),
    }
    new_inputs = {a for a in arms if a != "v2.19"}

    t0 = pd.Timestamp(args.start, tz="UTC")
    origins = [i for i, t in enumerate(idx) if t >= t0 and t.hour == wfl1.ORIGIN_HOUR
               and i + wfl1.HORIZON < len(idx)]
    rows = []
    prev = {a: None for a in arms}
    for p0 in origins:
        hs = np.arange(p0 + 1, p0 + 1 + wfl1.HORIZON)
        hs = hs[ok_w[hs]]
        tsh = ts_all[hs]
        nb = {z: df[z].values[hs - 168] for z in ("se1", "se3", "ee")}
        now = pd.Timestamp(ts_all[p0]).tz_localize("UTC").to_pydatetime()
        rec = {"t": hs, "o": np.full(len(hs), p0), "act": fi[hs]}
        for a, p in arms.items():
            if prev[a] is not None:
                ph, pr = prev[a]
                m = (ph <= p0) & np.isfinite(fi[ph])
                if m.any():
                    p.update_with_actuals(pr[m], fi[ph][m], timestamps=ts_all[ph][m])
            extra = {}
            if a in new_inputs:
                extra = {"wind_capacity_mw": float(df["wind_capacity_mw"].values[p0]),
                         "solar_capacity_mw": float(df["solar_capacity_mw"].values[p0]),
                         "nuclear_deficit_gw": p.nuclear_deficit_gw(float(nuc_max24[p0 - 1]), now=now)}
            out = p.compute_forecast(
                timestamps=tsh, wind=df["wind_speed_weighted"].values[hs],
                solar=df["solar_irradiance_weighted"].values[hs],
                temp=df["temperature_weighted"].values[hs],
                recent_fi_residuals={"lag168": np.zeros(len(hs))},
                neighbour_prices_lag168=nb, is_holiday=is_hol[hs],
                enable_fan_chart=False, **extra)
            rec[a] = out["mean_eur_mwh"]
            rec[a + "#raw"] = out["mean_uncorrected_eur_mwh"]   # before the bias corrector
            if a == "v2.20":
                rec["ar"] = out["ar_eur_mwh"]
                rec["deficit"] = np.full(len(hs), extra["nuclear_deficit_gw"] or 0.0)
            model = out.get("mean_model_eur_mwh", out["mean_uncorrected_eur_mwh"])
            lead24 = (hs - p0) <= 24
            prev[a] = (hs[lead24], np.asarray(model)[lead24])
        rows.append(pd.DataFrame(rec))
    R = pd.concat(rows, ignore_index=True)
    R["ts"] = idx[R["t"].values]
    lt = R["ts"].dt.tz_convert("Europe/Helsinki")
    R["day"] = lt.dt.strftime("%Y-%m-%d")
    R["lead_day"] = ((R["t"] - R["o"]) - 1) // 24 + 1
    R["od"] = R["o"].astype(str) + "_" + R["day"]
    full = R.groupby("od")["t"].transform("count") == 24
    D = R[full].copy()

    res = {"window": [str(t0.date()), str(R["ts"].max())], "origins": len(origins), "arms": {}}
    print(f"origins {len(origins)}, scored hours {len(R):,}, full forecast-days {D['od'].nunique():,}")
    print(f"{'arm':12s} {'MAE':>6s} {'bias':>6s} | {'fc-top3 err':>11s} {'act-top3 err':>12s} {'swing ratio':>11s} {'p90+ MAE':>8s}")
    p90 = np.nanpercentile(R["act"], 90)
    for a in arms:
        e = R[a] - R["act"]
        g = D.groupby("od")

        def top3(col_rank):
            return g.apply(lambda x: (x[a] - x["act"]).loc[x[col_rank].nlargest(3).index].mean(),
                           include_groups=False)
        fc_top = top3(a).mean()
        act_top = top3("act").mean()
        swing = g.apply(lambda x: (x[a].max() - x[a].min()) / max(x["act"].max() - x["act"].min(), 1.0),
                        include_groups=False).median()
        r = {"mae": float(e.abs().mean()), "bias": float(e.mean()),
             "fc_top3_err": float(fc_top), "act_top3_err": float(act_top),
             "swing_ratio_median": float(swing),
             "p90_mae": float(e[R["act"] >= p90].abs().mean())}
        r["by_lead"] = {int(k): {"mae": float(v.abs().mean()), "bias": float(v.mean())}
                        for k, v in e.groupby(R["lead_day"])}
        res["arms"][a] = r
        print(f"{a:12s} {r['mae']:6.2f} {r['bias']:+6.2f} | {fc_top:+11.2f} {act_top:+12.2f} "
              f"{swing:11.2f} {r['p90_mae']:8.2f}")

    # term sizes on the v2.20 forecast, at its own peak hours vs other hours
    D["nuc_part"] = D["v2.20"] - D["v2.20-nuc"]
    D["blend_part"] = D["v2.20"] - D["v2.20-blend"]
    D["rank"] = D.groupby("od")["v2.20"].rank(ascending=False)
    pk = D["rank"] <= 3
    print("\nv2.20 terms, mean EUR/MWh   at its top-3 hours / other hours")
    for c in ("nuc_part", "blend_part", "ar"):
        print(f"  {c:11s} {D.loc[pk, c].mean():+7.2f} / {D.loc[~pk, c].mean():+7.2f}")
    dmask = D["deficit"] >= 1.0
    print(f"\nnuclear deficit >= 1 GW on {dmask.mean():.0%} of forecast hours "
          f"(mean deficit {D['deficit'].mean():.2f} GW)")
    for lab, m in (("deficit>=1GW", dmask), ("deficit<1GW", ~dmask)):
        sub = D[m]
        if sub.empty:
            continue
        print(f"  {lab:13s} fc-top3 err  " + "  ".join(
            f"{a} {(sub.loc[sub['rank'] <= 3, a] - sub.loc[sub['rank'] <= 3, 'act']).mean():+.1f}"
            for a in ("v2.19", "v2.20", "v2.20-nuc", "v2.20-both")))
    res["terms_at_peaks"] = {c: [float(D.loc[pk, c].mean()), float(D.loc[~pk, c].mean())]
                             for c in ("nuc_part", "blend_part", "ar")}
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))
        R.drop(columns=["ts"]).to_parquet(args.out.with_suffix(".parquet"))


if __name__ == "__main__":
    main()
