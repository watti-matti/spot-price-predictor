"""Bias-corrector variants, replayed causally over saved backtest forecasts.

The per-hour corrector (3-day EMA per UTC hour, shared by every day) is
suspected of spreading spiky days' errors onto calm and cheap hours. This
replays alternatives on the raw (pre-corrector) forecasts written by
exp_weather_free_l1.py --dump, with the study's causal schedule: at each
origin the corrector first learns from the previous origin's 1-24 h
forecasts whose hours have passed, then corrects the current origin's rows.

Variants
  none        no correction
  hl3         the production corrector (3-day half-life), as a check
  hl7, hl14   slower
  half        hl3 estimate applied at 50 %
  daytype     separate hl3 correctors per (workday / Sat / Sun+holiday, hour)
  regime      separate hl3 correctors per (calm wind / windy, hour)
  dt_regime   per (day type, regime, hour)

Run: python studies/exp_bias_corrector_variants.py --rows ROWS.parquet --data-store DIR
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("wfl1", REPO / "studies" / "exp_weather_free_l1.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
PHC = W.PerHourBiasCorrector

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

VARIANTS = ("none", "hl3", "hl7", "hl14", "half", "daytype", "regime", "dt_regime")
CALM_WIND = 7.5          # m/s, the turbine curve's midpoint


def replay(R: pd.DataFrame, raw_col: str, variant: str) -> np.ndarray:
    """Causal corrector replay; returns corrected forecasts aligned to R."""
    if variant == "none":
        return R[raw_col].values.copy()
    hl = {"hl7": 7.0, "hl14": 14.0}.get(variant, 3.0)
    scale = 0.5 if variant == "half" else 1.0
    banks: dict = {}

    def key(i):
        if variant == "daytype":
            return R["dtype"].values[i]
        if variant == "regime":
            return int(R["calm"].values[i])
        if variant == "dt_regime":
            return (R["dtype"].values[i], int(R["calm"].values[i]))
        return 0

    def bank(k):
        if k not in banks:
            banks[k] = PHC(halflife_days=hl)
        return banks[k]

    out = np.full(len(R), np.nan)
    groups = R.groupby("o", sort=True).indices
    prev = None
    t_all, act_all = R["t"].values, R["act"].values
    raw_all, hour_all = R[raw_col].values, R["hour"].values
    for p0, rows in groups.items():
        if prev is not None:
            for i in prev:
                if t_all[i] <= p0 and np.isfinite(act_all[i]):
                    bank(key(i)).update(float(raw_all[i]), float(act_all[i]), int(hour_all[i]))
        for i in rows:
            c = bank(key(i))
            corrected = c.correct(float(raw_all[i]), int(hour_all[i]))
            out[i] = raw_all[i] + scale * (corrected - raw_all[i])
        lead = t_all[rows] - p0
        prev = rows[lead <= 24]
    return out


def hac_t(d, lag_=7):
    return W.hac_t(np.asarray(d, float), lag_)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--data-store", type=Path, required=True)
    ap.add_argument("--models", default="WN+gate_cap_s9_dtl_b3|P+ARp,"
                    "WN+gate_cap_s9_dtl_b3_nlc|P+ARp,WN+gate_cap_s9_dtl_b3_nco|P+ARp")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    df = W.load_frame(args.data_store)
    idx = df.index
    R = pd.read_parquet(args.rows).sort_values(["o", "t"]).reset_index(drop=True)
    R["ts"] = idx[R["t"].values]
    lt = R["ts"].dt.tz_convert("Europe/Helsinki")
    hol = W.build_holiday_set(2021, 2028)
    is_hol = pd.Index(lt.dt.strftime("%Y-%m-%d")).isin(list(hol))
    R["dtype"] = np.where(is_hol | (lt.dt.weekday == 6), 2, np.where(lt.dt.weekday == 5, 1, 0))
    R["calm"] = df["wind_speed_weighted"].values[R["t"].values] < CALM_WIND
    R["hour"] = R["ts"].dt.hour.values
    models = [m for m in args.models.split(",") if m + "#raw" in R.columns]

    ref_model = models[0]
    ref = replay(R, ref_model + "#raw", "hl3")
    chk = np.nanmax(np.abs(ref - R[ref_model].values))
    print(f"check: replayed hl3 vs the study's corrected column, max |diff| {chk:.2e}")

    periods = {"full window": np.ones(len(R), bool),
               "winter 2025-26": ((R.ts >= pd.Timestamp("2025-11-01", tz="UTC"))
                                  & (R.ts < pd.Timestamp("2026-03-01", tz="UTC"))).values,
               "Nov 2026": (R.ts >= pd.Timestamp("2026-11-01", tz="UTC")).values}
    base_err = (ref - R["act"].values)
    res = {"check_max_abs_diff": float(chk), "results": {}}
    for m in models:
        short = m.split("|")[0].replace("WN+gate_cap_s9_dtl_b3", "current").replace("current_nlc", "coupling").replace("current_nco", "calm-only")
        for v in VARIANTS:
            pred = replay(R, m + "#raw", v)
            e = pred - R["act"].values
            for pl, pm in periods.items():
                d_ref = pd.Series(np.abs(base_err[pm])).groupby(R["o"].values[pm]).mean()
                d_new = pd.Series(np.abs(e[pm])).groupby(R["o"].values[pm]).mean()
                dd, tt, _ = hac_t((d_ref - d_new).values)
                sub = R[pm]
                ee = e[pm]
                res["results"].setdefault(pl, []).append({
                    "model": short, "variant": v, "mae": float(np.abs(ee).mean()),
                    "bias": float(ee.mean()),
                    "calm_mae": float(np.abs(ee[sub.calm.values]).mean()),
                    "windy_mae": float(np.abs(ee[~sub.calm.values]).mean()),
                    "weekday_bias": float(ee[(sub.dtype == 0).values].mean()),
                    "weekend_bias": float(ee[(sub.dtype > 0).values].mean()),
                    "vs_current_hl3": float(dd), "t": float(tt)})
    for pl, rows in res["results"].items():
        print(f"\n=== {pl}  (vs current model + production corrector)")
        print(f"{'model':10s} {'corrector':10s} {'MAE':>6s} {'bias':>6s} {'calm':>6s} {'windy':>6s} {'wkday':>6s} {'wkend':>6s} {'dMAE':>6s} {'t':>6s}")
        for r in rows:
            print(f"{r['model']:10s} {r['variant']:10s} {r['mae']:6.2f} {r['bias']:+6.2f} {r['calm_mae']:6.2f} "
                  f"{r['windy_mae']:6.2f} {r['weekday_bias']:+6.1f} {r['weekend_bias']:+6.1f} "
                  f"{r['vs_current_hl3']:+6.2f} {r['t']:+6.2f}")
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
