"""Independent check of the HA-SPP weather-independent-L1 assumptions,
using SPP's OWN shipped artifacts and SPP's seasonal_decomposition module.

usage: python verify_assumptions.py <spp_repo> <data_store_dir>
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

spp, ds = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(spp / "custom_components" / "spot_price_predictor"))
import seasonal_decomposition as sd  # noqa: E402

data = spp / "custom_components" / "spot_price_predictor" / "data"
SEAS = json.load(open(data / "seasonal_components_default.json"))
SPK = json.load(open(data / "spike_model_default.json"))
feat = SPK["ridge_features"]; coef = np.array(SPK["ridge_coef"])
c = dict(zip(["intercept"] + feat, coef))
print("SPP coefs: wind %.2f  solar %.4f  temp %.3f" % (
    c["Y_sigmoid_wind_rho"], c["Y_solar_effective"], c["Y_temp"]))

pr = pd.read_parquet(ds / "fi_prices.parquet")["price_eur_mwh"]
wx = pd.read_parquet(ds / "fi_weather.parquet")
gr = pd.read_parquet(ds / "fi_grid_data.parquet")
df = pd.concat([pr.rename("fi"), wx, gr[["wind_capacity_mw", "solar_capacity_mw"]]], axis=1, sort=True)
df = df[~df.index.duplicated()].sort_index()
df[["wind_capacity_mw", "solar_capacity_mw"]] = df[["wind_capacity_mw", "solar_capacity_mw"]].ffill()
df = df.dropna(subset=["fi", "wind_speed_weighted", "solar_irradiance_weighted", "temperature_weighted"])
lo, hi = [pd.Timestamp(x) for x in SEAS["per_input_fit_window"]["fi"]]
df = df[(df.index >= lo) & (df.index <= hi)]
idx = pd.DatetimeIndex(df.index); ts = idx.values
print(f"FI L1 train window used by SPP: {lo.date()} .. {hi.date()}  rows {len(df):,}")

# --- A2: support per week bin ------------------------------------------
wk = sd._week_of_year_index(ts); yr = idx.year.values
ny = pd.Series(yr).groupby(wk).nunique()
print("A2 years per week bin:", ny.value_counts().sort_index().to_dict())

# --- A4: capacity growth ------------------------------------------------
cap = df[["wind_capacity_mw", "solar_capacity_mw"]].resample("QS").mean()
print("A4 capacity (MW, quarterly mean) first/last:\n", cap.iloc[[0, -1]].round(0).to_string())
print("   growth over SPP train window: wind %+.1f%%  solar %+.1f%%" % tuple(
    100 * (cap.iloc[-1] / cap.iloc[0] - 1)))

# --- weather contribution with SPP's shipped L2 -------------------------
T = df["temperature_weighted"].values
rho = 1 / (1 + np.exp(-(df["wind_speed_weighted"].values - 7.5) / 1.5)) * (101325 / (287.05 * (T + 273.15))) / 1.225
ghi = df["solar_irradiance_weighted"].values
seff = ghi * (1 - 0.004 * np.maximum(0, T + 0.03 * ghi - 25))
Yw = rho - sd.compute_seasonal_part(ts, SPK["physics_seasonal"]["sigmoid_wind_rho"])
Ys = seff - sd.compute_seasonal_part(ts, SPK["physics_seasonal"]["solar_effective"])
Yt = T - sd.compute_seasonal_part(ts, SEAS["components"]["temp"])
W = c["Y_sigmoid_wind_rho"] * Yw + c["Y_solar_effective"] * Ys + c["Y_temp"] * Yt
parts = {"wind": c["Y_sigmoid_wind_rho"] * Yw, "solar": c["Y_solar_effective"] * Ys, "temp": c["Y_temp"] * Yt}
print("\nA3 weather contribution W sd %.2f  (wind %.2f solar %.2f temp %.2f)" % (
    W.std(), *[v.std() for v in parts.values()]))

# A6: are weather anomalies mean-zero inside a bin? (pooled + per year)
g = pd.DataFrame({"W": W, "wk": wk, "yr": yr, **parts})
by_bin = g.groupby("wk")["W"].mean()
by_bin_year = g.groupby(["wk", "yr"])["W"].mean()
print("A6 pooled per-bin mean of W: sd %.2f  max|.| %.2f  (should be ~0 if assumption holds)" % (
    by_bin.std(), by_bin.abs().max()))
print("   per-(bin,year) mean of W: sd %.2f" % by_bin_year.std())
for k in parts:
    print("   %-5s pooled per-bin sd %.2f" % (k, g.groupby("wk")[k].mean().std()))

pw = np.array(SEAS["components"]["fi"]["P_week"])
print("A3 shipped FI P_week sd %.2f; contamination (sd of pooled bin mean of W) / P_week sd = %.0f%%" % (
    pw.std(), 100 * by_bin.std() / pw.std()))

# --- A5: replication of the annual curve, raw vs weather-free ----------
def pweek(y, mask):
    comp = sd.fit_components(y[mask], ts[mask], depth=("P_hour", "P_day", "P_week"))
    return np.array(comp["P_week"])

fi = df["fi"].values
# disjoint halves: alternate ISO-week-years would interleave; use the
# shipped study's spirit — split each bin's years into two disjoint sets
A = np.isin(yr, [2023, 2025]); B = ~A
for name, y in (("raw price", fi), ("price - W", fi - W)):
    a, b = pweek(y, A), pweek(y, B)
    print("A5 replication corr (2023+2025 vs 2024+2026), %-9s: %.3f   P_week sd %.2f" % (
        name, np.corrcoef(a, b)[0, 1], pweek(y, np.ones(len(y), bool)).std()))

# --- A7: does the capacity-blind wind coefficient drift by year? ------
print("\nA7 per-year OLS of (price - seasonal) on Yw, Ys, Yt  (blind vs capacity GW)")
seas = sd.compute_seasonal_part(ts, SEAS["components"]["fi"]); Y = fi - seas
wgw = rho * df["wind_capacity_mw"].values / 1000; sgw = seff / 1000 * df["solar_capacity_mw"].values / 1000
for k, (w_, s_) in {"blind": (rho, seff), "GW": (wgw, sgw)}.items():
    ww = w_ - sd.compute_seasonal_part(ts, sd.fit_components(w_, ts, depth=("P_hour", "P_week"), smooth={"P_week": 7}))
    ss = s_ - sd.compute_seasonal_part(ts, sd.fit_components(s_, ts, depth=("P_hour", "P_week"), smooth={"P_week": 7}))
    row = []
    for y_ in sorted(set(yr)):
        m = yr == y_
        X = np.column_stack([np.ones(m.sum()), ww[m], ss[m], Yt[m]])
        b = np.linalg.lstsq(X, Y[m], rcond=None)[0]
        row.append(f"{y_}: w {b[1]:8.2f} s {b[2]:8.4f}")
    print("  %-5s " % k + " | ".join(row))
