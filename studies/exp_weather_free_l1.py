"""How much is a weather-independent FI seasonal baseline worth, and does
modulating it by nuclear service breaks add to that?

THE IDEA. L1 (P_hour + P_day + P_week) is meant to hold calendar
seasonality only. SPP fits it on the raw price. With 3-4 years per
week-of-year bin, weather anomalies do not average out inside a bin:
measured on SPP's own artifacts, about a third of the P_week amplitude is
weather noise (studies/verify_wfree_assumptions.py). Nuclear service
breaks recur in the same weeks each year (spring and late summer), so
they are frozen into the bins as well.

  weather-free L1   fit L1 on  price - W,       W = wind + solar + temp
                    anomaly contribution from the L2 fit (backfitted)
  nuclear-free L1   fit L1 on  price - W - N,   N = beta_nuc * deficit_GW
                    The L1 becomes a full-availability baseline, and the
                    forecast adds  beta_nuc * deficit  back as modulation.

W uses DESEASONALISED weather, so the usual weather of a week stays in
L1. Only the anomalies are removed. N uses the RAW deficit, because the
point is a baseline at full nuclear availability.

FACTORS (one refit per month; each fit is backfitted to convergence)

  target   RAW    L1 on the price, as shipped
           W      L1 on price - W
           WN     L1 on price - W - N
           N      L1 on price - N  (attribution: nuclear alone)
  nuclear  +nuc   L2 has a deficit_GW column, sign-constrained >= 0
  capacity blind  SPP's shipped physics features (fraction, W/m2)
           cap    the same features times installed GW (DIAGNOSTIC: is
                  the capacity-blind W the limiting factor?)
  smooth   s5     P_week circular-smoothed over 5 bins
           fKw    K-harmonic annual Fourier at the 53 week centres
           fKd    K-harmonic annual Fourier, continuous in day of year
  intraday HOURLY: one P_hour on UTC hour (default), local hour (hl), or
                  one per day type (workday / Sat / Sun+holiday) on UTC
                  (dtu) or local (dtl) hour
  level    LEVEL: a second stage scaling the day-type swing by the day's
                  forecast level, one beta (one) or per day type (dt)

NUCLEAR FORM (NUC_FORMS): the nuclear columns are deficit x modulator,
all >= 0. The forms are lin (flat), hdd (heating degrees), calm (low
wind), tight (hdd + calm), gate (sigmoid of the model's own pre-nuclear
price, --gate-mid/--gate-width) and tgate (all of them). The gate is a
fixed point, solved in GATE_ITERS iterations.

NUCLEAR INPUT AT FORECAST TIME (same fitted model, different inputs)

  O  oracle       the realised deficit at the target hour. This is the
                  upper bound, roughly what perfect UMM knowledge gives.
                  Planned service breaks are published well ahead, so for
                  them it is close to achievable.
  P  persistence  the deficit at the origin hour, held over the horizon.
                  Causal with today's data (Fingrid 188 is real time).
  Z  zero         full availability assumed (deficit 0). This shows what
                  the nuclear-free baseline does when no nuclear input
                  is available.

PROTOCOL. Daily origins at 06:00 UTC, 170 h horizon, monthly refit on
data strictly before the scored month, training from 2023-01-01 (SPP's
shipped L1 window start). Weather at the target is the historical
forecast in the store. Neighbour prices are lagged 168 h. Y_fi_lag168 is
used only where t-168 h is already published at the origin, and is zero
otherwise. Softplus floor at -5. SPP's PerHourBiasCorrector is updated
causally with each origin's 1-24 h forecasts once they are realised.
No L3 AR term: production feeds it nothing usable, so every arm omits it.

Run:  python studies/exp_weather_free_l1.py [--data-store DIR]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"
sys.path.insert(0, str(CC))

import seasonal_decomposition as sd          # noqa: E402
import price_floor as pf                     # noqa: E402
from holidays import build_holiday_set       # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_per_hour_corrector():
    """Import hourly_calibration without running the HA package __init__."""
    pkg = "spp_cc"
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [str(CC)]
        sys.modules[pkg] = m
    name = f"{pkg}.hourly_calibration"
    spec = importlib.util.spec_from_file_location(name, CC / "hourly_calibration.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.PerHourBiasCorrector


PerHourBiasCorrector = _load_per_hour_corrector()

TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")   # --train-from overrides
P90_FROM = pd.Timestamp("2023-01-01", tz="UTC")     # fixed, so runs stay comparable
EVAL_START = pd.Timestamp("2024-07-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
PUBLISHED_AHEAD_H = 15      # at 06 UTC, prices are known through 21 UTC today
ALPHA = 1.0
MAX_BACKFIT = 10
BACKFIT_TOL = 0.1
NUC_REF_WINDOW = "180D"     # trailing max = the fleet's available capacity
OUTAGE_GW = 1.0
PHYS_DEPTH = ("P_hour", "P_week")
PHYS_SMOOTH = {"P_week": 7}
SEASONAL = json.load(open(CC / "data" / "seasonal_components_default.json"))

# name: (target, nuclear form, capacity-aware, P_week smoothing)
# nuclear form: False, or one of NUC_FORMS (columns = deficit x modulator)
FITS = {
    "RAW":          ("RAW", False, False, 1),
    "RAW+nuc":      ("RAW", "lin",  False, 1),
    "W":            ("W",   False, False, 1),
    "N+nuc":        ("N",   "lin",  False, 1),
    "WN+nuc":       ("WN",  "lin",  False, 1),
    "W_cap":        ("W",   False, True,  1),
    "WN+nuc_cap":   ("WN",  "lin",  True,  1),
    "W_s5":         ("W",   False, False, 5),
    "WN+nuc_s5":    ("WN",  "lin",  False, 5),
    "W_cap_s5":     ("W",   False, True,  5),
    "WN+nuc_cap_s5": ("WN", "lin",  True,  5),
    "W_cap_s9":     ("W",   False, True,  9),
    # controls: is the gain the weather removal, or smoothing / capacity alone?
    "RAW_s5":       ("RAW", False, False, 5),
    "RAW_s9":       ("RAW", False, False, 9),
    "RAW_cap":      ("RAW", False, True,  1),
    "RAW_cap_s9":   ("RAW", False, True,  9),
    "W_cap_s13":    ("W",   False, True,  13),
    "WN+nuc_cap_s9": ("WN", "lin",  True,  9),
    # state-dependent nuclear modulation: does a deficit bind only when tight?
    "WN+hdd_cap_s9":   ("WN", "hdd",   True, 9),
    "WN+calm_cap_s9":  ("WN", "calm",  True, 9),
    "WN+tight_cap_s9": ("WN", "tight", True, 9),
    "WN+gate_cap_s9":  ("WN", "gate",  True, 9),
    "WN+tgate_cap_s9": ("WN", "tgate", True, 9),
    # annual basis: Fourier instead of 53 smoothed bins
    "W_cap_f3w":       ("W",  False,  True, "f3w"),
    "WN+gate_cap_f2w": ("WN", "gate", True, "f2w"),
    "WN+gate_cap_f3w": ("WN", "gate", True, "f3w"),
    "WN+gate_cap_f4w": ("WN", "gate", True, "f4w"),
    "WN+gate_cap_f6w": ("WN", "gate", True, "f6w"),
    "WN+gate_cap_f3d": ("WN", "gate", True, "f3d"),
    "WN+gate_cap_f4d": ("WN", "gate", True, "f4d"),
    # intraday profile: one P_hour for all days, or one per day type
    "RAW_dtl":            ("RAW", False,  False, 1),
    "WN+gate_cap_s9_hl":  ("WN",  "gate", True,  9),
    "WN+gate_cap_s9_dtu": ("WN",  "gate", True,  9),
    "WN+gate_cap_s9_dtl": ("WN",  "gate", True,  9),
    "WN+gate_cap_s9_dtl_lvl":   ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_lvldt": ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b2":    ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b3":    ("WN", "gate", True, 9),
    # known neighbour price level (latest published day), optionally x calm wind
    "WN+gate_cap_s9_dtl_b3_nl":  ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b3_nlc": ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b3_nco": ("WN", "gate", True, 9),
    # ORACLE upper bound ONLY (never shippable): SE1/SE3/EE level x calm, with
    # a fraction of the neighbour surprise removed using ACTUAL target-day
    # prices. q = share of the persistence error removed (0 = realistic).
    "NB_q000": ("WN", "gate", True, 9),
    "NB_ORACLE_q050": ("WN", "gate", True, 9),
    "NB_ORACLE_q100": ("WN", "gate", True, 9),
    # Step 1: issued neighbour wind (SE north, SE south, EE) in L2
    "WN+gate_cap_s9_dtl_b3_nw":  ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b3_nwc": ("WN", "gate", True, 9),
    # Step 2: FI residual load (load proxy - wind - available nuclear) in L2
    "WN+gate_cap_s9_dtl_b3_nwc_rlp":  ("WN", "gate", True, 9),
    "WN_cap_s9_dtl_b3_nwc_rlpx":      ("WN", None, True, 9),
    "WN_cap_s9_dtl_b3_nwc_rlsx":      ("WN", None, True, 9),
    "WN_cap_s9_dtl_b3_nwc_rlpx_lin":  ("WN", None, True, 9),
    # Step 3: neighbour price levels in L2 (v2.21 recipe + SE1/SE3/EE level, x calm)
    "WN+gate_cap_s9_dtl_b3_nwc_nl3":  ("WN", "gate", True, 9),   # held levels (control)
    "WN+gate_cap_s9_dtl_b3_nwc_nf3":  ("WN", "gate", True, 9),   # SE1/EE forecast levels
    # Step 4: a deep-cold term in L2
    "WN+gate_cap_s9_dtl_b3_nwc_cd1":  ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b3_nwc_cd3":  ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b3_nwc_cdh":  ("WN", "gate", True, 9),
    "WN+gate_cap_s9_dtl_b3_nwc_cda":  ("WN", "gate", True, 9),
}
# Step 3 forecast arms: the SE1 and EE level for the target day comes from
# studies/exp_neighbour_price_model.py (out-of-sample, monthly refit).
#   training  day d's level as forecast one day ahead (k = 1); before the
#             first forecast, day d-1's actual level (= k = 1 persistence)
#   scoring   day d's actual level if published at the origin, else the
#             forecast made at the origin for day d
NEIGH_FC = {"WN+gate_cap_s9_dtl_b3_nwc_nf3"}
# FI residual load (Step 2), GW, from forecast-time inputs only:
#   RL = load proxy(issued temperature, calendar) - a * rho * wind capacity
#        - available nuclear (180-day reference - deficit input)
# The load proxy and the wind factor a are fitted per month on the training
# window against Fingrid's realised consumption and wind (targets only).
# Price columns (all coefficients >= 0: more residual load, higher price):
#   poly   z, z^2, z^3 of the standardised RL, z clipped to the training range
#   soft   softplus hinges at the training RL quantiles 0.5 / 0.75 / 0.9
#   lin    z only (control: the same information, no curvature)
# "x" arms drop the price-gated nuclear term: nuclear enters through RL only.
RES_LOAD = {"WN+gate_cap_s9_dtl_b3_nwc_rlp": "poly",
            "WN_cap_s9_dtl_b3_nwc_rlpx": "poly",
            "WN_cap_s9_dtl_b3_nwc_rlsx": "soft",
            "WN_cap_s9_dtl_b3_nwc_rlpx_lin": "lin"}
RL_KNOTS_Q, RL_SOFT_W = (0.5, 0.75, 0.9), 0.5
# Step 4: a deep-cold term in L2, from studies/results/whole_state_attribution.md.
# The ridge's temperature feature is the LINEAR anomaly Y_temp, so no
# coefficient can produce the +88 to +93 EUR/MWh under-forecast that holdout
# found below -2 C. These arms add hinge columns, all constrained >= 0
# (colder cannot lower the price):
#   cd1  one hinge on raw temperature at -2 C -- the knot the holdout's
#        residual bent at
#   cd3  hinges at +2 / -2 / -6 C: a piecewise-linear cold curve whose
#        >= 0 coefficients make it convex and monotone
#   cdh  ONE hinge at +17 C, which is the ordinary heating-demand threshold
#        `hdd` already used as a nuclear modulator. THE CONTROL: it asks
#        whether any heating-demand level term would do, or whether the
#        threshold has to be at deep cold.
#   cda  hinges on the temperature ANOMALY at 3 and 8 degrees below normal,
#        the form the rest of the weather block uses. Distinguishes "cold
#        for the calendar" from "cold in absolute terms".
# THE HINGE IS NOT SWEPT OUT OF THE L1, and that is the whole
# specification. A first run removed it along with the nuclear block, so
# the hinge had to REPLACE the 53-bin annual curve rather than correct it.
# One to three parameters cannot, and the diagnostics said so plainly: the
# annual curve collapsed (P_week sd 12.71 -> 7.74 for cd1, -> 5.93 for
# cdh), L1 replication fell from 0.754 to 0.582 and 0.066, the linear
# temperature coefficient was absorbed (-3.74 -> -1.63), the nuclear term
# was cannibalised (deficit*one to zero, deficit*gate 25 -> 44), and every
# arm lost 3 to 4 EUR/MWh against the recipe on a two-month smoke window.
# So L1 keeps the historical annual curve and the hinge fits only the
# cold-dependent residual that the LINEAR anomaly term leaves behind,
# which is what the holdout actually found. `--cold-in-l1` restores the
# swept behaviour for anyone who wants to reproduce that failure.
COLD = {
    "WN+gate_cap_s9_dtl_b3_nwc_cd1": "k1",
    "WN+gate_cap_s9_dtl_b3_nwc_cd3": "k3",
    "WN+gate_cap_s9_dtl_b3_nwc_cdh": "hdd",
    "WN+gate_cap_s9_dtl_b3_nwc_cda": "an2",
}
COLD_KNOTS = {"k1": (-2.0,), "k3": (2.0, -2.0, -6.0), "hdd": (17.0,),
              "an2": (-3.0, -8.0)}


def cold_cols(mode, T_, Yt_):
    """Deep-cold hinge columns in units of 10 degrees (coefficients >= 0).

    `an2` hinges on the anomaly, every other mode on raw temperature.
    """
    if not mode:
        return []
    src = Yt_ if mode == "an2" else T_
    return [np.maximum(0.0, k - src) / 10.0 for k in COLD_KNOTS[mode]]
# Neighbour wind in L2 (Step 1). Per area the turbine-curve wind proxy
# (as for FI), deseasonalised like the FI wind. Training uses analysis
# weather, scoring the weather as issued for the lead. Upper bound 0:
# more neighbour wind can only lower the FI price.
#   nw   one column per area
#   nwc  plus each column x FI calm (neighbours set the price when FI is calm)
NW_AREAS = ("se_north", "se_south", "ee")
NEIGH_WIND = {"WN+gate_cap_s9_dtl_b3_nw": "nw", "WN+gate_cap_s9_dtl_b3_nwc": "nwc",
              **{f: "nwc" for f in RES_LOAD},
              "WN+gate_cap_s9_dtl_b3_nwc_nl3": "nwc", "WN+gate_cap_s9_dtl_b3_nwc_nf3": "nwc"}
NEIGH_ORACLE_Q = {"NB_q000": 0.0, "NB_ORACLE_q050": 0.5, "NB_ORACLE_q100": 1.0}
# Extra L2 columns: the neighbours' price level as KNOWN at forecast time.
# For a target hour on local day d the model uses the mean SE3 / EE price
# of day d-1 if that day is published at the origin, else of the latest
# published day (held). Training uses day d-1, the day-ahead relationship.
#   lvl      SE3 and EE level (centred on the training mean)
#   lvlcalm  the same, plus each level x calm wind (FI couples when calm)
#   calm     ONLY level x calm wind: no effect on windy hours (FI decoupled)
NEIGH_NOW = {"WN+gate_cap_s9_dtl_b3_nl": "lvl", "WN+gate_cap_s9_dtl_b3_nlc": "lvlcalm",
             "WN+gate_cap_s9_dtl_b3_nco": "calm",
             "NB_q000": "lvlcalm3", "NB_ORACLE_q050": "lvlcalm3", "NB_ORACLE_q100": "lvlcalm3",
             "WN+gate_cap_s9_dtl_b3_nwc_nl3": "lvlcalm3", "WN+gate_cap_s9_dtl_b3_nwc_nf3": "lvlcalm3"}
# Intraday profile per fit (default "utc" = SPP's single UTC P_hour).
#   hl   one profile on LOCAL (Europe/Helsinki) hour: isolates DST
#   dtu  one profile per day type (workday / Saturday / Sunday+holiday), UTC hour
#   dtl  one profile per day type, local hour
HOURLY = {"RAW_dtl": "dtl", "WN+gate_cap_s9_hl": "hl",
          "WN+gate_cap_s9_dtu": "dtu", "WN+gate_cap_s9_dtl": "dtl",
          "WN+gate_cap_s9_dtl_lvl": "dtl", "WN+gate_cap_s9_dtl_lvldt": "dtl",
          "WN+gate_cap_s9_dtl_b2": "dtl", "WN+gate_cap_s9_dtl_b3": "dtl",
          "WN+gate_cap_s9_dtl_b3_nl": "dtl", "WN+gate_cap_s9_dtl_b3_nlc": "dtl",
          "WN+gate_cap_s9_dtl_b3_nco": "dtl",
          "NB_q000": "dtl", "NB_ORACLE_q050": "dtl", "NB_ORACLE_q100": "dtl",
          "WN+gate_cap_s9_dtl_b3_nw": "dtl", "WN+gate_cap_s9_dtl_b3_nwc": "dtl",
          **{f: "dtl" for f in RES_LOAD},
          "WN+gate_cap_s9_dtl_b3_nwc_nl3": "dtl", "WN+gate_cap_s9_dtl_b3_nwc_nf3": "dtl"}
# Level-scaled intraday profile (second stage, on top of the finished model):
#   price += beta * s(t) * (l(t) - l_bar) / l_bar
# s = the day-type profile with its daily mean removed, l = the local-day
# mean of the model's own forecast with s removed, l_bar = train mean price.
#   one  one beta for every day type       dt  one beta per day type
LEVEL = {"WN+gate_cap_s9_dtl_lvl": "one", "WN+gate_cap_s9_dtl_lvldt": "dt"}
# Level-BLENDED intraday shape (second stage): one day-type profile per
# price anchor, blended by the day's forecast level with piecewise-linear
# weights. The final shape replaces the L1 day-type shape:
#   price = p_full - s(t) + sum_k w_k(l) * prof_k[day type, local hour]
# Each anchor profile has its daily mean removed, so only the SHAPE moves.
BLEND = {"WN+gate_cap_s9_dtl_b2": (20.0, 80.0),
         "WN+gate_cap_s9_dtl_b3": (10.0, 45.0, 100.0),
         "WN+gate_cap_s9_dtl_b3_nl": (10.0, 45.0, 100.0),
         "WN+gate_cap_s9_dtl_b3_nlc": (10.0, 45.0, 100.0),
         "WN+gate_cap_s9_dtl_b3_nco": (10.0, 45.0, 100.0),
         "NB_q000": (10.0, 45.0, 100.0), "NB_ORACLE_q050": (10.0, 45.0, 100.0),
         "NB_ORACLE_q100": (10.0, 45.0, 100.0),
         "WN+gate_cap_s9_dtl_b3_nw": (10.0, 45.0, 100.0),
         "WN+gate_cap_s9_dtl_b3_nwc": (10.0, 45.0, 100.0),
         **{f: (10.0, 45.0, 100.0) for f in RES_LOAD},
         "WN+gate_cap_s9_dtl_b3_nwc_nl3": (10.0, 45.0, 100.0),
         "WN+gate_cap_s9_dtl_b3_nwc_nf3": (10.0, 45.0, 100.0)}
BLEND_RIDGE = 10.0
HOLIDAYS = build_holiday_set(2021, 2028)
# Modulators multiplying the deficit. All are known at the origin: the
# weather ones come from the target-hour weather forecast, the gate from
# the model's own price level before the nuclear term.
NUC_FORMS = {
    "lin":   ("one",),
    "hdd":   ("one", "hdd"),
    "calm":  ("one", "calm"),
    "tight": ("one", "hdd", "calm"),
    "gate":  ("one", "gate"),
    "tgate": ("one", "hdd", "calm", "gate"),
}
GATE_MID, GATE_WIDTH = 60.0, 15.0     # EUR/MWh, from the regime split in run 2
GATE_ITERS = 3
PROD_PHI = float(json.load(open(CC / "data" / "spike_model_default.json"))["ar1_phi"])
DEFAULT_FITS = ("RAW", "RAW+nuc", "W", "N+nuc", "WN+nuc", "W_cap", "WN+nuc_cap",
                "W_s5", "WN+nuc_s5", "W_cap_s5", "WN+nuc_cap_s5", "W_cap_s9")
FEATS = ["intercept", "Y_fi_lag168", "is_workday", "Y_wind", "Y_solar",
         "Y_temp", "Y_se1_lag168", "Y_se3_lag168", "Y_ee_lag168",
         "is_holiday"]
I_WIND, I_SOLAR, I_TEMP, NB = 3, 4, 5, 10     # NB = number of base columns


def nuc_columns(form, d, mods):
    """deficit x modulator columns for a nuclear form ([] if none)."""
    if not form:
        return []
    return [d * mods[m] for m in NUC_FORMS[form]]


def gate(p):
    return 1.0 / (1.0 + np.exp(-(p - GATE_MID) / GATE_WIDTH))


# ── data ────────────────────────────────────────────────────────────

def load_frame(store: Path) -> pd.DataFrame:
    def hourly(name, cols=None):
        d = pd.read_parquet(store / f"{name}.parquet")
        d.index = pd.DatetimeIndex(d.index)
        if d.index.tz is None:
            d.index = d.index.tz_localize("UTC")
        d = d.tz_convert("UTC")
        if cols:
            d = d[cols]
        return d.resample("h").mean()

    p = hourly("fi_prices").rename(columns={"price_eur_mwh": "fi"})
    w = hourly("fi_weather")
    n = hourly("fi_neighbor_prices", ["se1", "se3", "ee"])
    g = hourly("fi_grid_data", ["nuclear_mw", "wind_capacity_mw",
                                "solar_capacity_mw"])
    df = pd.concat([p, w, n, g], axis=1, sort=True)
    full = pd.date_range(df.index[0], df.index[-1], freq="h", tz="UTC")
    df = df.reindex(full)                     # contiguous: shift == hours
    df[["wind_capacity_mw", "solar_capacity_mw"]] = (
        df[["wind_capacity_mw", "solar_capacity_mw"]].ffill())
    df["nuclear_mw"] = df["nuclear_mw"].interpolate(limit=6)
    return df


def lag(a: np.ndarray, h: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    out[h:] = a[:-h]
    return out


def bounded_ridge(X, y, alpha, lo=None, hi=None):
    p = X.shape[1]
    A = np.vstack([X, np.sqrt(alpha) * np.eye(p)])
    A[len(X), 0] = 0.0                                  # intercept unpenalised
    b = np.concatenate([y, np.zeros(p)])
    lb, ub = np.full(p, -np.inf), np.full(p, np.inf)
    for i, v in (lo or {}).items():
        lb[i] = v
    for i, v in (hi or {}).items():
        ub[i] = v
    # QR first: the bounded problem is then 11 x 11 and solves in ms,
    # with exactly the same least-squares objective up to a constant
    Q, Rm = np.linalg.qr(A)
    return lsq_linear(Rm, Q.T @ b, bounds=(lb, ub), method="bvls").x


YEAR_DAYS = 365.25
ISO_WEEKS = YEAR_DAYS / 7.0


def _fourier(theta, K):
    cols = [np.ones_like(theta)]
    for k in range(1, K + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    return np.column_stack(cols)


def _parse_annual(smooth):
    """1 / odd int -> circular smoothing of P_week; 'f<K>w' / 'f<K>d' ->
    a K-harmonic annual Fourier series, on the week index (w, deployable
    as P_week[53]) or continuous in day of year (d, needs runtime code)."""
    if isinstance(smooth, str) and smooth.startswith("f"):
        return int(smooth[1:-1]), smooth[-1]
    return None, None


def _doy_theta(ts):
    t = pd.DatetimeIndex(ts)
    doy = (t.dayofyear.values - 1) + t.hour.values / 24.0
    return 2 * np.pi * doy / YEAR_DAYS


def _intraday_index(ts, hourly):
    """(day type, hour) for the intraday profile. Day type on the local
    calendar: 0 workday, 1 Saturday, 2 Sunday or public holiday."""
    t = pd.DatetimeIndex(ts)
    if t.tz is None:
        t = t.tz_localize("UTC")
    loc = t.tz_convert("Europe/Helsinki")
    hour = (loc.hour if hourly in ("hl", "dtl") else t.hour).values
    if hourly in ("dtu", "dtl"):
        hol = pd.Index(loc.strftime("%Y-%m-%d")).isin(list(HOLIDAYS))
        dtype = np.where(hol | (loc.weekday == 6), 2,
                         np.where(loc.weekday == 5, 1, 0))
    else:
        dtype = np.zeros(len(t), dtype=int)
    return dtype, hour


def shape_part(ts, comp):
    """The intraday day-type profile with each profile's daily mean removed."""
    prof = np.asarray(comp["P_hour_dt"])
    prof = prof - prof.mean(axis=1, keepdims=True)
    dtype, hour = _intraday_index(ts, comp["hourly"])
    return prof[dtype, hour], dtype


def level_columns(s, dtype, lvl, lbar, mode):
    z = s * (lvl - lbar) / lbar
    if mode == "one":
        return z[:, None]
    return np.column_stack([z * (dtype == d) for d in range(3)])


def anchor_weights(lvl, anchors):
    """Piecewise-linear (hat) weights over the anchor levels; rows sum to 1."""
    a = np.asarray(anchors, float)
    x = np.clip(lvl, a[0], a[-1])
    W = np.zeros((len(x), len(a)))
    j = np.clip(np.searchsorted(a, x, side="right") - 1, 0, len(a) - 2)
    t = (x - a[j]) / (a[j + 1] - a[j])
    W[np.arange(len(x)), j] = 1 - t
    W[np.arange(len(x)), j + 1] += t
    return W


def blend_design(dtype, hour, W):
    """Columns: one indicator per (anchor, day type, hour), times its weight."""
    cell = dtype * 24 + hour                         # 0..71
    K = W.shape[1]
    X = np.zeros((len(cell), K * 72))
    rows = np.arange(len(cell))
    for k in range(K):
        X[rows, k * 72 + cell] = W[:, k]
    return X


def blend_shape(dtype, hour, W, prof):
    """prof: (K, 3, 24) demeaned anchor profiles."""
    return (W * prof[:, dtype, hour].T).sum(axis=1)


def day_level(values, day_code):
    """Mean of `values` over each local day present in the array."""
    sums = np.bincount(day_code, weights=values)
    cnts = np.bincount(day_code)
    return (sums / np.maximum(cnts, 1))[day_code]


def fit_l1(y, ts, smooth, hourly="utc"):
    if hourly != "utc":
        # day-type (or local-hour) intraday profile first, then P_day and
        # P_week on the residual: the same sequential order as fit_components
        y = np.asarray(y, float)
        dtype, hour = _intraday_index(ts, hourly)
        prof = np.zeros((3, 24))
        for d in range(3):
            for h in range(24):
                m = (dtype == d) & (hour == h)
                if m.any():
                    prof[d, h] = float(y[m].mean())
        r = y - prof[dtype, hour]
        if _parse_annual(smooth)[0] is not None:
            raise ValueError("day-type profiles are implemented for smoothed bins only")
        comp = sd.fit_components(r, ts, depth=("P_day", "P_week"),
                                 smooth={"P_week": smooth} if smooth > 1 else None)
        comp["P_hour_dt"] = prof.tolist()
        comp["hourly"] = hourly
        return comp
    K, mode = _parse_annual(smooth)
    if K is None:
        return sd.fit_components(y, ts, depth=("P_hour", "P_day", "P_week"),
                                 smooth={"P_week": smooth} if smooth > 1 else None)
    # same sequential order as fit_components: P_hour, P_day, then annual
    comp = sd.fit_components(y, ts, depth=("P_hour", "P_day"))
    r = np.asarray(y, float) - sd.compute_seasonal_part(ts, comp)
    if mode == "w":
        theta = 2 * np.pi * (sd._week_of_year_index(ts) + 0.5) / ISO_WEEKS
    else:
        theta = _doy_theta(ts)
    coef = np.linalg.lstsq(_fourier(theta, K), r, rcond=None)[0]
    if mode == "w":
        centres = 2 * np.pi * (np.arange(53) + 0.5) / ISO_WEEKS
        comp["P_week"] = (_fourier(centres, K) @ coef).tolist()
    else:
        comp["fourier_d"] = coef.tolist()
    return comp


def seas_part(ts, comp):
    """compute_seasonal_part plus the continuous annual term, if any."""
    out = sd.compute_seasonal_part(ts, {k: v for k, v in comp.items()
                                        if k in ("P_hour", "P_day", "P_week")})
    if "fourier_d" in comp:
        c = np.asarray(comp["fourier_d"])
        out = out + _fourier(_doy_theta(ts), (len(c) - 1) // 2) @ c
    if "P_hour_dt" in comp:
        dtype, hour = _intraday_index(ts, comp["hourly"])
        out = out + np.asarray(comp["P_hour_dt"])[dtype, hour]
    return out


def annual_curve(comp):
    """The annual component at the 53 week centres, for sd / replication."""
    if "fourier_d" in comp:
        c = np.asarray(comp["fourier_d"])
        th = 2 * np.pi * (7 * np.arange(53) + 3.5) / YEAR_DAYS
        return _fourier(th, (len(c) - 1) // 2) @ c
    return np.asarray(comp["P_week"])


def hac_t(d: np.ndarray, lag_: int = 7):
    d = d[np.isfinite(d)]
    m, T = float(d.mean()), len(d)
    c = d - m
    s = float(c @ c / T)
    for l in range(1, lag_ + 1):
        s += 2 * (1 - l / (lag_ + 1)) * float(c[l:] @ c[:-l] / T)
    return m, m / np.sqrt(max(s, 1e-12) / T), T


# ── main ────────────────────────────────────────────────────────────

def main() -> None:
    global GATE_MID, GATE_WIDTH, TRAIN_FROM, EVAL_START
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--issued-weather", type=Path, default=None,
                    help="fi_weather_issued.parquet: score each forecast hour with the "
                         "weather as ISSUED ceil(lead_h / 24) days before (training "
                         "keeps the analysis weather)")
    ap.add_argument("--umm", type=Path, default=None,
                    help="market_umm_nuclear.parquet: adds nuclear inputs, as known at "
                         "the origin: Q = the held deficit + the change in FI "
                         "unavailability the UMM schedule announces; R = returns only "
                         "(the held deficit lowered when units are announced back)")
    ap.add_argument("--neighbour-weather", type=Path, default=None,
                    help="directory with market_neighbour_weather[_issued].parquet "
                         "(default: --data-store)")
    ap.add_argument("--neighbour-forecast", type=Path, default=None,
                    help="rows parquet of exp_neighbour_price_model.py (Step 3 nf arms)")
    ap.add_argument("--neighbour-forecast-model", default="lvl")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--nuclear", choices=("sustained", "hourly"), default="sustained")
    ap.add_argument("--dump", action="store_true", help="also write per-hour rows")
    ap.add_argument("--fits", default=",".join(DEFAULT_FITS),
                    help="comma list from FITS; RAW is always included")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--ar-fits", default="", help="fits that also get L3 AR arms")
    ap.add_argument("--train-from", default=None, help="training window start (UTC date)")
    ap.add_argument("--eval-start", default=None, help="first scored month (UTC date)")
    ap.add_argument("--cold-in-l1", action="store_true",
                    help="sweep the cold hinge out of the L1 target too "
                         "(reproduces the failed first specification)")
    ap.add_argument("--gate-mid", type=float, default=GATE_MID)
    ap.add_argument("--gate-width", type=float, default=GATE_WIDTH)
    args = ap.parse_args()
    GATE_MID, GATE_WIDTH = args.gate_mid, args.gate_width
    if args.train_from:
        TRAIN_FROM = pd.Timestamp(args.train_from, tz="UTC")
    if args.eval_start:
        EVAL_START = pd.Timestamp(args.eval_start, tz="UTC")
    t_start = time.time()
    keep = ["RAW"] + [f for f in args.fits.split(",") if f and f != "RAW"]
    unknown = [f for f in keep if f not in FITS]
    if unknown:
        raise SystemExit(f"unknown fits: {unknown}")
    for f in list(FITS):
        if f not in keep:
            del FITS[f]

    df = load_frame(args.data_store)
    idx = df.index
    ts = idx.values
    n = len(df)
    yr = idx.year.values
    print(f"frame {idx[0]} .. {idx[-1]}  ({n:,} hourly rows)")

    fi = df["fi"].values
    T = df["temperature_weighted"].values
    loc = idx.tz_convert("Europe/Helsinki")
    hol_set = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol_set else 0.0 for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1 - is_hol)

    # physics, exactly as the pipeline builds them
    rho = (1 / (1 + np.exp(-(df["wind_speed_weighted"].values - 7.5) / 1.5))
           * (101325 / (287.05 * (T + 273.15))) / 1.225)
    ghi = df["solar_irradiance_weighted"].values
    seff = ghi * (1 - 0.004 * np.maximum(0, T + 0.03 * ghi - 25))
    wcap = df["wind_capacity_mw"].values / 1000
    scap = df["solar_capacity_mw"].values / 1000
    Yt = T - sd.compute_seasonal_part(ts, SEASONAL["components"]["temp"])
    # tightness modulators for the nuclear interaction
    hdd = np.maximum(0.0, 17.0 - T) / 10.0                      # heating demand
    calm = 1.0 - 1 / (1 + np.exp(-(df["wind_speed_weighted"].values - 7.5) / 1.5))

    # Issued weather for SCORING (honest lead dependence): per lead N the
    # forecast issued N days before; training keeps the analysis weather.
    base_wx = {"rho": rho, "seff": seff, "Yt": Yt, "hdd": hdd, "calm": calm,
               "T": T}
    iw = None
    if args.issued_weather is not None:
        I = pd.read_parquet(args.issued_weather)
        I.index = pd.DatetimeIndex(I.index)
        I = (I.tz_localize("UTC") if I.index.tz is None else I.tz_convert("UTC")).reindex(idx)
        iw = {k: np.full((7, n), np.nan) for k in base_wx}
        for L in range(1, 8):
            TL = I[f"temperature_weighted_l{L}"].values
            WL = I[f"wind_speed_weighted_l{L}"].values
            GL = I[f"solar_irradiance_weighted_l{L}"].values
            iw["rho"][L - 1] = (1 / (1 + np.exp(-(WL - 7.5) / 1.5))
                                * (101325 / (287.05 * (TL + 273.15))) / 1.225)
            iw["seff"][L - 1] = GL * (1 - 0.004 * np.maximum(0, TL + 0.03 * GL - 25))
            iw["Yt"][L - 1] = TL - sd.compute_seasonal_part(ts, SEASONAL["components"]["temp"])
            iw["hdd"][L - 1] = np.maximum(0.0, 17.0 - TL) / 10.0
            iw["calm"][L - 1] = 1.0 - 1 / (1 + np.exp(-(WL - 7.5) / 1.5))
            iw["T"][L - 1] = TL
        print(f"issued weather: {np.isfinite(iw['rho'][0]).mean():.0%} of hours have lead-1 values")
    wx_fallback = {"n": 0, "total": 0}

    # neighbour wind: analysis for training, issued per lead for scoring
    nw_base, nw_iw = {}, None
    if any(f in NEIGH_WIND for f in FITS):
        nwd = args.neighbour_weather or args.data_store

        def _utc(fr):
            fr.index = pd.DatetimeIndex(fr.index)
            fr = fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")
            return fr.reindex(idx)

        def turbine(w, t):
            return (1 / (1 + np.exp(-(w - 7.5) / 1.5))
                    * (101325 / (287.05 * (t + 273.15))) / 1.225)

        A = _utc(pd.read_parquet(nwd / "market_neighbour_weather.parquet"))
        for a in NW_AREAS:
            nw_base[a] = turbine(A[f"{a}_wind_speed_weighted"].values,
                                 A[f"{a}_temperature_weighted"].values)
        if iw is not None:
            B = _utc(pd.read_parquet(nwd / "market_neighbour_weather_issued.parquet"))
            nw_iw = {a: np.full((7, n), np.nan) for a in NW_AREAS}
            for a in NW_AREAS:
                for L in range(1, 8):
                    nw_iw[a][L - 1] = turbine(B[f"{a}_wind_speed_weighted_l{L}"].values,
                                              B[f"{a}_temperature_weighted_l{L}"].values)
        print("neighbour wind: analysis "
              + ", ".join(f"{a} {np.isfinite(nw_base[a]).mean():.0%}" for a in NW_AREAS)
              + ("" if nw_iw is None else
                 f"; issued lead-1 {np.isfinite(nw_iw['se_north'][0]).mean():.0%}"))

    # nuclear SERVICE BREAKS, not curtailment. Realised output also dips
    # when the price is low or negative (economic curtailment), so an
    # hourly deficit is partly CAUSED by the price. A service break is
    # sustained: the fleet stays below its capacity for the whole day. So
    # the deficit is measured on the 25 h max of output, which removes
    # dips that recover within a day.
    #   training / oracle : centred 25 h max at the target
    #   persistence       : trailing 24 h max ending at the origin
    # The hourly measure (--nuclear hourly) is kept for comparison.
    nuc = pd.Series(df["nuclear_mw"].values * 4372.0, index=idx)
    if args.nuclear == "sustained":
        nuc_level = nuc.rolling(25, center=True, min_periods=12).max()
        nuc_trail = nuc.rolling(24, min_periods=12).max()
    else:
        nuc_level = nuc_trail = nuc
    nref = nuc_level.rolling(NUC_REF_WINDOW, min_periods=24 * 30).max()
    deficit = ((nref - nuc_level).clip(lower=0) / 1000).values
    deficit_trail = ((nref - nuc_trail).clip(lower=0) / 1000).values
    nref_v = nref.values
    nuc_level_v = nuc_level.values

    # Step 2 residual load: realised Fingrid consumption and wind are only
    # TARGETS for the load proxy and the wind factor (fitted on train)
    rl_on = any(f in RES_LOAD for f in FITS)
    if rl_on:
        gr = pd.read_parquet(args.data_store / "fi_grid_data.parquet")
        gr.index = pd.DatetimeIndex(gr.index)
        gr = (gr.tz_localize("UTC") if gr.index.tz is None else gr.tz_convert("UTC"))
        gr = gr.resample("h").mean().reindex(idx)
        load_act = gr["consumption_actual_mw"].values
        wind_act = gr["wind_actual_mw"].values
        lhour = loc.hour.values
        th_doy = 2 * np.pi * (loc.dayofyear.values - 1) / 365.25

        def load_design(hdd_h, hh):
            """Load proxy columns: calendar x local hour, heating demand, annual."""
            H = np.eye(24)[lhour[hh]]
            wdh = is_wd[hh][:, None]
            return np.column_stack([H, H[:, 1:] * wdh, hdd_h, hdd_h ** 2,
                                    np.cos(th_doy[hh]), np.sin(th_doy[hh]),
                                    np.cos(2 * th_doy[hh]), np.sin(2 * th_doy[hh])])

    day_code_all = pd.factorize(idx.tz_convert("Europe/Helsinki").strftime("%Y-%m-%d"))[0]
    # known neighbour level: daily means per local day, indexed by day code
    day_ord = day_code_all
    nn_day = {}
    for z in ("se1", "se3", "ee"):
        v = df[z].values
        okz = np.isfinite(v)
        sums = np.bincount(day_ord[okz], weights=v[okz], minlength=day_ord.max() + 1)
        cnts = np.bincount(day_ord[okz], minlength=day_ord.max() + 1)
        dm = np.where(cnts >= 20, sums / np.maximum(cnts, 1), np.nan)
        nn_day[z] = dm
    nn_train = {z: np.r_[np.nan, nn_day[z]][day_ord] for z in nn_day}   # day d-1
    nn_actual = {z: nn_day[z][day_ord] for z in nn_day}                  # day d: ORACLE only
    nf_k1, nf_at = {}, {}
    if any(f in NEIGH_FC for f in FITS):
        if args.neighbour_forecast is None:
            raise SystemExit("nf arms need --neighbour-forecast")
        day_str = pd.Index(pd.unique(idx.tz_convert("Europe/Helsinki").strftime("%Y-%m-%d")))
        NF = pd.read_parquet(args.neighbour_forecast)
        NF = NF[NF["d0_date"].isin(day_str) & NF["D_date"].isin(day_str)]
        c0, cD = day_str.get_indexer(NF["d0_date"]), day_str.get_indexer(NF["D_date"])
        vals = NF[args.neighbour_forecast_model].values
        for z, Z in (("se1", "SE1"), ("ee", "EE")):
            m = (NF["zone"] == Z).values
            nf_at[z] = dict(zip(zip(c0[m].tolist(), cD[m].tolist()), vals[m].tolist()))
            k1 = np.full(len(day_str), np.nan)
            mk = m & (NF["k"] == 1).values
            k1[cD[mk]] = vals[mk]
            nf_k1[z] = k1
        print("neighbour forecast: " + ", ".join(
            f"{z} {np.isfinite(nf_k1[z]).sum()} days" for z in nf_k1))

    base_ok = (np.isfinite(fi) & np.isfinite(rho) & np.isfinite(seff)
               & np.isfinite(Yt) & np.isfinite(deficit)
               & np.isfinite(wcap) & np.isfinite(scap))
    print(f"outage hours (deficit >= {OUTAGE_GW} GW) since 2023: "
          f"{(deficit[idx >= TRAIN_FROM] >= OUTAGE_GW).mean():.1%}")

    # UMM history (FI nuclear), every version with its publication time
    umm = None
    if args.umm is not None:
        sys.path.insert(0, str(REPO))
        from src import umm_history as _um
        umm = pd.read_parquet(args.umm)
        umm = umm[umm["area"] == "FI"]
        print(f"UMM: {len(umm):,} FI nuclear rows, {umm['message_id'].nunique():,} messages")

    # scored arms: (fit, nuclear input, L3 AR mode)
    #   AR "-"  none (all earlier runs)
    #   ARp     production's L3: phi_prod^h * (actual - recorded raw forecast)
    #           at the origin hour, the raw forecast being the previous
    #           origin's lead-24 value, as update_with_actuals sets last_eta
    #   ARn     proper nowcast residual: actual - this model's own forecast
    #           for the origin hour, with phi fitted on the training residual
    ar_fits = [f for f in args.ar_fits.split(",") if f]
    variants = []
    for f, (_, nucterm, _, _) in FITS.items():
        has_nuc = bool(nucterm) or f in RES_LOAD
        ks = (("O", "P", "Z") + (("Q", "R") if umm is not None else ())) if has_nuc else ("-",)
        variants += [(f, k, "-") for k in ks]
        if f in ar_fits:
            for kk in (("P", "Q", "R") if umm is not None else ("P",)) if has_nuc else ("-",):
                variants += [(f, kk, a) for a in ("ARp", "ARn")]
    vname = [f + (f"|{k}" if k != "-" else "") + (f"+{a}" if a != "-" else "")
             for f, k, a in variants]
    last_raw = {v: {} for v in vname}   # hour -> recorded raw forecast (ARp)
    phi_fit = {}
    corr = {v: PerHourBiasCorrector() for v in vname}
    prev = {v: None for v in vname}     # last origin's (hours, raw forecasts)

    rec = {k: [] for k in ("t", "o", "lead", "act", "def")}
    pred = {v: [] for v in vname}
    praw = {v: [] for v in vname}
    fitlog = {f: [] for f in FITS}
    last_fit = {}
    NBF = {}                             # fit -> (number of base columns, extra-column builder)
    LV = {}                              # level-scaling stage per fit

    months = pd.date_range(EVAL_START, idx[-1] - pd.Timedelta(hours=HORIZON),
                           freq="MS", tz="UTC")
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr = np.asarray((idx >= TRAIN_FROM) & (idx < m0)) & base_ok
        # neighbour L1s: shipped depth, refit on train
        Yz = {}
        for z in ("se1", "se3", "ee"):
            depth = tuple(k for k in ("P_hour", "P_day", "P_week")
                          if k in SEASONAL["components"][z])
            okz = tr & np.isfinite(df[z].values)
            c = sd.fit_components(df[z].values[okz], ts[okz], depth=depth)
            Yz[z] = np.nan_to_num(lag(df[z].values - sd.compute_seasonal_part(ts, c), 168))

        def phys_seasonal(v):
            return sd.compute_seasonal_part(ts, sd.fit_components(
                v[tr], ts[tr], depth=PHYS_DEPTH, smooth=PHYS_SMOOTH))

        S = {"wind": phys_seasonal(rho), "solar": phys_seasonal(seff),
             "wind_cap": phys_seasonal(rho * wcap),
             "solar_cap": phys_seasonal(seff / 1000 * scap)}
        Yw = {False: rho - S["wind"], True: rho * wcap - S["wind_cap"]}
        Ys = {False: seff - S["solar"], True: seff / 1000 * scap - S["solar_cap"]}
        S_nw = {a: phys_seasonal(np.nan_to_num(nw_base[a], nan=float(np.nanmean(nw_base[a]))))
                for a in nw_base}
        RLM = None
        if rl_on:
            all_h = np.arange(n)
            okl = tr & np.isfinite(load_act) & np.isfinite(hdd)
            bl = np.linalg.lstsq(load_design(hdd[okl], all_h[okl]), load_act[okl], rcond=None)[0]
            okw = tr & np.isfinite(wind_act) & np.isfinite(rho) & np.isfinite(wcap)
            aw = float(np.dot(rho[okw] * wcap[okw], wind_act[okw])
                       / np.dot(rho[okw] * wcap[okw], rho[okw] * wcap[okw]))   # MW per (proxy x GW capacity)

            def rl_gw(hdd_h, rho_h, wcap_h, deficit_h, ref_h, hh, bl=bl, aw=aw):
                """Residual load in GW for hours hh."""
                load = load_design(np.nan_to_num(hdd_h), hh) @ bl
                return (load - aw * rho_h * wcap_h) / 1000 - (ref_h / 1000 - deficit_h)

            rl_tr = rl_gw(hdd, rho, wcap, deficit, nref_v, all_h)
            okr = tr & np.isfinite(rl_tr)
            mu, sdv = float(np.mean(rl_tr[okr])), float(np.std(rl_tr[okr]))
            zlo, zhi = float(np.min((rl_tr[okr] - mu) / sdv)), float(np.max((rl_tr[okr] - mu) / sdv))
            knots = [float(np.quantile(rl_tr[okr], q)) for q in RL_KNOTS_Q]
            RLM = {"rl": rl_gw, "rl_tr": rl_tr, "mu": mu, "sd": sdv, "zlo": zlo, "zhi": zhi,
                   "knots": knots, "aw": aw,
                   "load_mae": float(np.mean(np.abs(load_design(hdd[okl], all_h[okl]) @ bl
                                                    - load_act[okl])))}

        def rl_cols(mode, rl):
            """Residual-load price columns (coefficients bounded >= 0)."""
            if not mode:
                return []
            r = np.nan_to_num(rl, nan=RLM["mu"])
            if mode == "soft":
                w_ = RL_SOFT_W
                return [w_ * np.logaddexp(0.0, (r - k) / w_) for k in RLM["knots"]]
            z = np.clip((r - RLM["mu"]) / RLM["sd"], RLM["zlo"], RLM["zhi"])
            return [z] if mode == "lin" else [z, z ** 2, z ** 3]

        origins = pd.date_range(m0 + pd.Timedelta(hours=ORIGIN_HOUR),
                                m1 - pd.Timedelta(hours=1), freq="D", tz="UTC")
        o_pos = [idx.get_loc(o) for o in origins if o in idx]

        models = {}
        for f, (target, nucterm, capw, smooth) in FITS.items():
            hourly = HOURLY.get(f, "utc")
            comp = fit_l1(fi[tr], ts[tr], smooth, hourly)
            seas = seas_part(ts, comp)
            k_nuc = len(NUC_FORMS[nucterm]) if nucterm else 0
            nn_mode = NEIGH_NOW.get(f)
            nn_q = NEIGH_ORACLE_Q.get(f, 0.0)
            nn_fit = ({z: nn_train[z] + nn_q * (nn_actual[z] - nn_train[z]) for z in nn_train}
                      if nn_q > 0 else nn_train)
            if f in NEIGH_FC:
                nn_fit = dict(nn_fit)
                for z in nf_k1:
                    fk = nf_k1[z][day_ord]
                    nn_fit[z] = np.where(np.isfinite(fk), fk, nn_train[z])
            nn_c = ({z: float(np.nanmean(nn_fit[z][tr])) for z in nn_fit}
                    if nn_mode else None)

            def nn_cols(lvl_by_zone, calm_h, nn_mode=nn_mode, nn_c=nn_c):
                if not nn_mode:
                    return []
                zones = ("se1", "se3", "ee") if nn_mode == "lvlcalm3" else ("se3", "ee")
                cols = [np.nan_to_num(lvl_by_zone[z] - nn_c[z]) for z in zones]
                if nn_mode in ("lvlcalm", "lvlcalm3"):
                    cols += [c * calm_h for c in list(cols)]
                elif nn_mode == "calm":
                    cols = [c * calm_h for c in cols]
                return cols

            nw_mode = NEIGH_WIND.get(f)

            def nw_cols(rho_by_area, calm_h, hh, nw_mode=nw_mode):
                if not nw_mode:
                    return []
                cols = [np.nan_to_num(rho_by_area[a] - S_nw[a][hh]) for a in NW_AREAS]
                if nw_mode == "nwc":
                    cols += [c * calm_h for c in list(cols)]
                return cols

            nb_nn = NB + {None: 0, "lvl": 2, "calm": 2, "lvlcalm": 4, "lvlcalm3": 6}[nn_mode]
            k_nw = {None: 0, "nw": 3, "nwc": 6}[nw_mode]
            nb_f = nb_nn + k_nw
            lo = {nb_f + j: 0.0 for j in range(k_nuc)}   # a deficit cannot lower the price
            rl_mode = RES_LOAD.get(f)
            k_rl = {None: 0, "lin": 1, "poly": 3, "soft": 3}[rl_mode]
            lo.update({nb_f + k_nuc + j: 0.0 for j in range(k_rl)})   # more RL, higher price
            rl_train = rl_cols(rl_mode, RLM["rl_tr"]) if rl_mode else []
            cold_mode = COLD.get(f)
            k_cold = len(COLD_KNOTS[cold_mode]) if cold_mode else 0
            # colder cannot lower the price
            lo.update({nb_f + k_nuc + k_rl + j: 0.0 for j in range(k_cold)})
            cold_train = cold_cols(cold_mode, T, Yt)
            hi = {I_WIND: 0.0, I_SOLAR: 0.0}
            hi.update({nb_nn + j: 0.0 for j in range(k_nw)})   # neighbour wind lowers the price
            g_tr = np.zeros(n)                          # gate, refined below

            def fit_l2(seas, g_tr):
                Y = fi - seas
                Xb = np.column_stack([
                    np.ones(n), np.nan_to_num(lag(Y, 168)), is_wd,
                    Yw[capw], Ys[capw], Yt, Yz["se1"], Yz["se3"], Yz["ee"], is_hol]
                    + nn_cols(nn_fit, calm) + nw_cols(nw_base, calm, slice(None)))
                ok = tr & np.isfinite(Xb).all(1) & np.isfinite(Y)
                if nucterm and "gate" in NUC_FORMS[nucterm]:
                    # fixed point: the gate is the model's own pre-nuclear level
                    cb = bounded_ridge(Xb[ok], Y[ok], ALPHA, hi=hi)
                    g_tr = gate(pf.apply_floor(seas + Xb @ cb))
                for _ in range(GATE_ITERS if nucterm and "gate" in NUC_FORMS[nucterm] else 1):
                    mods = {"one": 1.0, "hdd": hdd, "calm": calm, "gate": g_tr}
                    X = np.column_stack([Xb] + nuc_columns(nucterm, deficit, mods)
                                        + rl_train + cold_train)
                    cf = bounded_ridge(X[ok], Y[ok], ALPHA, lo=lo, hi=hi)
                    g_tr = gate(pf.apply_floor(seas + Xb @ cf[:nb_f]))
                return cf, X, g_tr

            iters, delta = 0, 0.0
            for it in range(MAX_BACKFIT):
                cf, X, g_tr = fit_l2(seas, g_tr)
                if target == "RAW":
                    break
                adj = np.zeros(n)
                if "W" in target:
                    adj += cf[I_WIND] * X[:, I_WIND] + cf[I_SOLAR] * X[:, I_SOLAR] + cf[I_TEMP] * Yt
                if "N" in target:
                    # the cold hinge stays OUT unless --cold-in-l1: see COLD
                    end = (X.shape[1] if (args.cold_in_l1 or not k_cold)
                           else nb_f + k_nuc + k_rl)
                    adj += X[:, nb_f:end] @ cf[nb_f:end]
                comp = fit_l1((fi - adj)[tr], ts[tr], smooth, hourly)
                seas_new = seas_part(ts, comp)
                delta = float(np.nanmax(np.abs(seas_new - seas)))
                seas, iters = seas_new, it + 1
                if delta < BACKFIT_TOL:
                    break
            if target != "RAW":
                # final L2 on the final L1, so seas + X @ cf rebuilds the price
                cf, X, g_tr = fit_l2(seas, g_tr)
            names = (FEATS + ({"lvl": ["nn_se3", "nn_ee"],
                               "lvlcalm": ["nn_se3", "nn_ee", "nn_se3*calm", "nn_ee*calm"],
                              "calm": ["nn_se3*calm", "nn_ee*calm"],
                              "lvlcalm3": ["nn_se1", "nn_se3", "nn_ee", "nn_se1*calm",
                                           "nn_se3*calm", "nn_ee*calm"]}
                              .get(NEIGH_NOW.get(f), []))
                     + ({"nw": [f"nw_{a}" for a in NW_AREAS],
                         "nwc": [f"nw_{a}" for a in NW_AREAS] + [f"nw_{a}*calm" for a in NW_AREAS]}
                        .get(NEIGH_WIND.get(f), []))
                     + ([f"deficit*{m}" for m in NUC_FORMS[nucterm]] if nucterm else [])
                     + {None: [], "lin": ["rl_z"], "poly": ["rl_z", "rl_z2", "rl_z3"],
                        "soft": [f"rl_sp{q}" for q in RL_KNOTS_Q]}[rl_mode]
                     + ([f"cold_{k:+.0f}" for k in COLD_KNOTS[cold_mode]]
                        if cold_mode else []))
            models[f] = (comp, seas, cf)
            NBF[f] = (nb_f, nn_cols, nn_q, nw_cols, rl_mode, cold_mode)
            if f in ar_fits:
                eta = fi - pf.apply_floor(seas + X @ cf)
                e0, e1 = eta[:-1], eta[1:]
                okp = tr[:-1] & tr[1:] & np.isfinite(e0) & np.isfinite(e1)
                phi_fit[f] = float(np.corrcoef(e0[okp], e1[okp])[0, 1])
            if f in LEVEL:
                # second stage on the training residual of the finished model
                s_all, dt_all = shape_part(ts, comp)
                p_full = pf.apply_floor(seas + X @ cf)
                okl = tr & np.isfinite(p_full)
                lvl = day_level(np.where(okl, p_full - s_all, 0.0),
                                np.where(okl, day_code_all, day_code_all.max() + 1))
                lbar = float(np.mean(fi[okl]))
                Z = level_columns(s_all, dt_all, lvl, lbar, LEVEL[f])
                beta = np.linalg.lstsq(Z[okl], (fi - p_full)[okl], rcond=None)[0]
                LV[f] = (beta, lbar)
            if f in BLEND:
                s_all, dt_all = shape_part(ts, comp)
                _, hr_all = _intraday_index(ts, comp["hourly"])
                p_full = pf.apply_floor(seas + X @ cf)
                okl = tr & np.isfinite(p_full)
                lvl = day_level(np.where(okl, p_full - s_all, 0.0),
                                np.where(okl, day_code_all, day_code_all.max() + 1))
                W = anchor_weights(lvl, BLEND[f])
                Xs = blend_design(dt_all[okl], hr_all[okl], W[okl])
                target = (fi - (p_full - s_all))[okl]
                A = Xs.T @ Xs + BLEND_RIDGE * np.eye(Xs.shape[1])
                prof = np.linalg.solve(A, Xs.T @ target).reshape(len(BLEND[f]), 3, 24)
                prof = prof - prof.mean(axis=2, keepdims=True)
                LV[f] = (prof, None)
            fitlog[f].append({"month": str(m0.date()), "iters": iters,
                              "rl": ({k: RLM[k] for k in ("mu", "sd", "knots", "aw", "load_mae")}
                                     if rl_mode else None),
                              "delta": delta, "P_week_sd": float(np.std(annual_curve(comp))),
                              "coef": dict(zip(names, map(float, cf))),
                              "level_beta": ([float(b) for b in LV[f][0]] if f in LEVEL else None),
                              "ar_phi": phi_fit.get(f),
                              "blend_amplitude": ({str(a): [float(np.ptp(LV[f][0][k, d])) for d in range(3)]
                                                   for k, a in enumerate(BLEND[f])} if f in BLEND else None)})
            last_fit[f] = (comp, cf, tr.copy(), X, nb_f)

        # ── score every origin in the month ──────────────────────
        for p0 in o_pos:
            hs = np.arange(p0 + 1, min(p0 + 1 + HORIZON, n))
            ok_h = base_ok[hs]
            hs = hs[ok_h]
            if len(hs) < HORIZON // 2:
                continue
            published = hs - 168 <= p0 + PUBLISHED_AHEAD_H
            # capacity and nuclear reference frozen at the origin
            dO = np.clip(nref_v[p0] - nuc_level_v[hs], 0, None) / 1000
            dP = np.full(len(hs), deficit_trail[p0 - 1])
            nuc_in = {"O": dO, "P": dP, "Z": np.zeros(len(hs)), "-": np.zeros(len(hs))}
            umm_known = _um.as_known_at(umm, idx[p0]) if umm is not None else None
            u0 = (min(_um.unavailable_mw(umm_known, idx[[p0]], "FI")[0], 4400.0) / 1000
                  if umm is not None else 0.0)

            def q_deficit(hh, returns_only=False):
                """Held deficit + the change the UMM schedule announces
                (only its decreases if returns_only)."""
                u = np.minimum(_um.unavailable_mw(umm_known, idx[hh], "FI"), 4400.0) / 1000
                du = np.minimum(u - u0, 0.0) if returns_only else u - u0
                return np.maximum(0.0, deficit_trail[p0 - 1] + du)

            rec["t"].append(hs); rec["o"].append(np.full(len(hs), p0))
            rec["lead"].append(hs - p0); rec["act"].append(fi[hs])
            rec["def"].append(deficit[hs])
            hour = idx.hour.values[hs]

            def wx(name, hh):
                """Weather at the forecast hours as known at the origin p0."""
                if iw is None:
                    return base_wx[name][hh]
                lead = np.clip(np.ceil((hh - p0) / 24.0).astype(int), 1, 7)
                v = iw[name][lead - 1, hh]
                miss = ~np.isfinite(v)
                if name == "rho":
                    wx_fallback["n"] += int(miss.sum())
                    wx_fallback["total"] += len(hh)
                return np.where(miss, base_wx[name][hh], v)

            def nw_at(hh):
                """Neighbour wind at hh as issued at p0 (analysis if no issued value)."""
                if not nw_base:
                    return {}
                if nw_iw is None:
                    return {a: nw_base[a][hh] for a in NW_AREAS}
                lead = np.clip(np.ceil((hh - p0) / 24.0).astype(int), 1, 7)
                out = {}
                for a in NW_AREAS:
                    v = nw_iw[a][lead - 1, hh]
                    out[a] = np.where(np.isfinite(v), v, nw_base[a][hh])
                return out

            def predict(f, k, hh):
                """Raw (floored, pre-corrector, pre-AR) forecast for hours hh."""
                comp, seas, cf = models[f]
                capw = FITS[f][2]
                rho_h, seff_h = wx("rho", hh), wx("seff", hh)
                if capw:
                    yw = rho_h * wcap[p0] - S["wind_cap"][hh]
                    ys = seff_h / 1000 * scap[p0] - S["solar_cap"][hh]
                else:
                    yw, ys = rho_h - S["wind"][hh], seff_h - S["solar"][hh]
                pub = hh - 168 <= p0 + PUBLISHED_AHEAD_H
                lagv = np.where(pub, np.nan_to_num((fi - seas)[hh - 168]), 0.0)
                nb_f, nn_cols_f, nn_q, nw_cols_f, rl_mode_f, cold_mode_f = NBF[f]
                src = np.minimum(day_ord[hh] - 1, day_ord[p0])   # latest published day
                known = {z: nn_day[z][np.maximum(src, 0)] for z in nn_day}
                if f in NEIGH_FC:
                    d0c = int(day_ord[p0])
                    for z in nf_at:
                        dd = day_ord[hh]
                        fc = np.array([nn_day[z][d] if d <= d0c else nf_at[z].get((d0c, int(d)), np.nan)
                                       for d in dd])
                        known[z] = np.where(np.isfinite(fc), fc, known[z])
                if nn_q > 0:   # ORACLE upper bound only: uses ACTUAL target-day prices
                    known = {z: known[z] + nn_q * (nn_day[z][day_ord[hh]] - known[z]) for z in known}
                calm_h = wx("calm", hh)
                Xb = np.column_stack([np.ones(len(hh)), lagv, is_wd[hh], yw, ys,
                                      wx("Yt", hh), Yz["se1"][hh], Yz["se3"][hh],
                                      Yz["ee"][hh], is_hol[hh]]
                                     + nn_cols_f(known, calm_h)
                                     + nw_cols_f(nw_at(hh), calm_h, hh))
                nucterm = FITS[f][1]
                d_in = {"O": np.clip(nref_v[p0] - nuc_level_v[hh], 0, None) / 1000,
                        "P": np.full(len(hh), deficit_trail[p0 - 1]),
                        "Z": np.zeros(len(hh)), "-": np.zeros(len(hh))}.get(k)                     if k not in ("Q", "R") else q_deficit(hh, returns_only=(k == "R"))
                pre = seas[hh] + Xb @ cf[:nb_f]
                mods = {"one": 1.0, "hdd": wx("hdd", hh), "calm": calm_h,
                        "gate": gate(pf.apply_floor(pre))}
                cols = nuc_columns(nucterm, d_in, mods)
                if rl_mode_f:
                    d_rl = d_in if k != "-" else np.full(len(hh), deficit_trail[p0 - 1])
                    rl_h = RLM["rl"](wx("hdd", hh), rho_h, np.full(len(hh), wcap[p0]),
                                     d_rl, np.full(len(hh), nref_v[p0]), hh)
                    cols = cols + rl_cols(rl_mode_f, rl_h)
                cols = cols + cold_cols(cold_mode_f, wx("T", hh), wx("Yt", hh))
                raw = pf.apply_floor(pre + (np.column_stack(cols) @ cf[nb_f:] if cols else 0.0))
                if f in LEVEL or f in BLEND:
                    s_h, dt_h = shape_part(ts[hh], comp)
                    codes = pd.factorize(day_code_all[hh])[0]
                    lvl = day_level(raw - s_h, codes)
                    if f in LEVEL:
                        beta, lbar = LV[f]
                        raw = pf.apply_floor(raw + level_columns(s_h, dt_h, lvl, lbar, LEVEL[f]) @ beta)
                    else:
                        prof, _ = LV[f]
                        _, hr_h = _intraday_index(ts[hh], comp["hourly"])
                        W = anchor_weights(lvl, BLEND[f])
                        raw = pf.apply_floor(raw - s_h + blend_shape(dt_h, hr_h, W, prof))
                return raw

            cache = {}
            for (f, k, a), v in zip(variants, vname):
                if (f, k) not in cache:
                    cache[(f, k)] = predict(f, k, hs)
                raw = cache[(f, k)]
                if a != "-":
                    lead = (hs - p0).astype(float)
                    eta = 0.0
                    if a == "ARp":
                        rec_p0 = last_raw[v].get(p0)
                        if rec_p0 is not None and np.isfinite(fi[p0]):
                            eta = fi[p0] - rec_p0
                        phi = PROD_PHI
                    else:
                        if base_ok[p0]:
                            eta = fi[p0] - predict(f, k, np.array([p0]))[0]
                        phi = phi_fit[f]
                    raw = pf.apply_floor(raw + phi ** lead * eta)
                    last_raw[v] = dict(zip(hs[(hs - p0) <= 24].tolist(),
                                           raw[(hs - p0) <= 24].tolist()))
                # causal bias-corrector update: the previous origin's 1-24 h
                # forecasts are realised by now
                if prev[v] is not None:
                    ph, pr = prev[v]
                    for hh, fr in zip(ph, pr):
                        if hh <= p0 and np.isfinite(fi[hh]):
                            corr[v].update(fr, fi[hh], int(idx.hour[hh]))
                cor = np.array([corr[v].correct(x, h) for x, h in zip(raw, hour)])
                lead24 = (hs - p0) <= 24
                prev[v] = (hs[lead24], raw[lead24])
                pred[v].append(cor); praw[v].append(raw)
        print(f"  {m0:%Y-%m}  origins {len(o_pos):2d}   "
              + "  ".join(f"{f}:{fitlog[f][-1]['iters']}" for f in FITS
                          if FITS[f][0] != "RAW"), flush=True)

    R = pd.DataFrame({k: np.concatenate(v) for k, v in rec.items()})
    for v in vname:
        R[v] = np.concatenate(pred[v])
        R[v + "#raw"] = np.concatenate(praw[v])
    R["ts"] = idx[R["t"].values]
    R["month"] = R["ts"].dt.strftime("%Y-%m")
    R["lead_day"] = (R["lead"] - 1) // 24 + 1
    mo = R["ts"].dt.month
    R["season"] = np.select([mo.isin([12, 1, 2]), mo.isin([3, 4, 5]),
                             mo.isin([6, 7, 8])], ["winter", "spring", "summer"],
                            "autumn")
    p90 = float(np.nanpercentile(fi[(idx >= P90_FROM) & (idx < EVAL_START)], 90))

    def metrics(col, mask=None):
        d = R if mask is None else R[mask]
        e = d[col] - d["act"]
        return {"mae": float(e.abs().mean()), "bias": float(e.mean()),
                "rmse": float(np.sqrt((e ** 2).mean())), "n": int(len(d))}

    out = {"protocol": {"train_from": str(TRAIN_FROM.date()),
                        "eval": [str(EVAL_START.date()), str(R["ts"].max())],
                        "origins": int(R["o"].nunique()), "scored_hours": int(len(R)),
                        "horizon_h": HORIZON, "p90_threshold": p90,
                        "outage_gw": OUTAGE_GW,
                        "data_store": args.data_store.name,
                        "issued_weather": args.issued_weather is not None,
                        "issued_weather_fallback_share": (wx_fallback["n"] / max(wx_fallback["total"], 1)),
                        "nuclear_measure": args.nuclear},
           "variants": {}, "dm_vs_RAW": {}, "segments": {}, "fits": {},
           "replication": {}}
    # Temperature bands at the scored hours. Without these the harness
    # cannot answer whether a weather term helps in the weather it was
    # built for -- the question Step 4's cold hinge needed settled.
    _Th = T[R["t"].values]
    TEMPB = {"gt+5": _Th > 5.0, "0..+5": (_Th > 0.0) & (_Th <= 5.0),
             "-2..0": (_Th > -2.0) & (_Th <= 0.0),
             "-5..-2": (_Th > -5.0) & (_Th <= -2.0), "le-5": _Th <= -5.0}

    base = "RAW"
    eb = (R[base] - R["act"]).abs().groupby(R["o"]).mean()
    for v in vname:
        m = metrics(v)
        m["mae_raw"] = metrics(v + "#raw")["mae"]
        m["bias_raw"] = metrics(v + "#raw")["bias"]
        m["vs_RAW_pct"] = 100 * (1 - m["mae"] / metrics(base)["mae"])
        m["p90_mae"] = metrics(v, R["act"] >= p90)["mae"]
        m["band_0_20_mae"] = metrics(v, (R["act"] >= 0) & (R["act"] < 20))["mae"]
        m["outage_mae"] = metrics(v, R["def"] >= OUTAGE_GW)["mae"]
        m["normal_mae"] = metrics(v, R["def"] < OUTAGE_GW)["mae"]
        m["outage_lt60_mae"] = metrics(v, (R["def"] >= OUTAGE_GW) & (R["act"] < 60))["mae"]
        m["outage_ge60_mae"] = metrics(v, (R["def"] >= OUTAGE_GW) & (R["act"] >= 60))["mae"]
        mb = (R[v] - R["act"]).groupby(R["month"]).mean()
        m["mean_abs_monthly_bias"] = float(mb.abs().mean())
        out["variants"][v] = m
        if v != base:
            ev = (R[v] - R["act"]).abs().groupby(R["o"]).mean()
            d_, t_, T_ = hac_t((eb - ev).values)
            out["dm_vs_RAW"][v] = {"d_mae": d_, "t": t_, "origins": T_}
        out["segments"][v] = {
            "season": {s: metrics(v, R["season"] == s)["mae"] for s in
                       ("winter", "spring", "summer", "autumn")},
            "lead_day": {int(k): float(g_) for k, g_ in
                         (R[v] - R["act"]).abs().groupby(R["lead_day"]).mean().items()},
            "month": {k: float(g_) for k, g_ in
                      (R[v] - R["act"]).abs().groupby(R["month"]).mean().items()},
            "temp": {nm: metrics(v, m_)["mae"] for nm, m_ in TEMPB.items()},
        }
    for f in FITS:
        out["fits"][f] = {
            "mean_iters": float(np.mean([r["iters"] for r in fitlog[f]])),
            "max_final_delta": float(np.max([r["delta"] for r in fitlog[f]])),
            "P_week_sd_last": fitlog[f][-1]["P_week_sd"],
            "coef_last": fitlog[f][-1]["coef"],
            "level_beta_path": [r["level_beta"] for r in fitlog[f]] if fitlog[f][-1]["level_beta"] else None,
            "blend_amplitude_last": fitlog[f][-1].get("blend_amplitude"),
            "ar_phi_last": fitlog[f][-1].get("ar_phi"),
            "coef_path": {c: [r["coef"].get(c, 0.0) for r in fitlog[f]]
                          for c in fitlog[f][-1]["coef"]
                          if c.startswith(("Y_wind", "Y_solar", "Y_temp",
                                           "deficit", "cold"))},
        }

    # replication of the annual curve on the last training set, disjoint years
    for f, (comp, cf, tr, Xf, nb_f) in last_fit.items():
        target, nucterm, capw, smooth = FITS[f]
        adj = np.zeros(n)
        if "W" in target:
            adj += cf[I_WIND] * Xf[:, I_WIND] + cf[I_SOLAR] * Xf[:, I_SOLAR] + cf[I_TEMP] * Yt
        if "N" in target:
            adj += Xf[:, nb_f:] @ cf[nb_f:]
        y = fi - adj
        A = tr & np.isin(yr, [2023, 2025])
        B = tr & np.isin(yr, [2024, 2026])
        a = annual_curve(fit_l1(y[A], ts[A], smooth, HOURLY.get(f, "utc")))
        b = annual_curve(fit_l1(y[B], ts[B], smooth, HOURLY.get(f, "utc")))
        out["replication"][f] = float(np.corrcoef(a, b)[0, 1])

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = ("" if args.nuclear == "sustained" else "_hourly_nuclear") + args.tag
    jpath = args.out / f"exp_weather_free_l1{suffix}.json"
    if args.dump:
        R.drop(columns=["ts"]).to_parquet(args.out / f"exp_weather_free_l1{suffix}_rows.parquet")
    jpath.write_text(json.dumps(out, indent=1))

    print(f"\nscored {len(R):,} hours over {R['o'].nunique()} origins, "
          f"p90 threshold {p90:.1f}  ({time.time() - t_start:.0f}s)\n")
    hdr = (f"{'variant':16s} {'MAE':>6s} {'raw':>6s} {'bias':>6s} {'p90+':>6s} "
           f"{'0-20':>6s} {'outage':>6s} {'normal':>6s} {'|mb|':>5s} {'vsRAW':>7s} {'DM t':>6s}")
    print(hdr)
    for v in vname:
        m = out["variants"][v]
        t_ = out["dm_vs_RAW"].get(v, {}).get("t", float("nan"))
        print(f"{v:16s} {m['mae']:6.2f} {m['mae_raw']:6.2f} {m['bias']:+6.2f} "
              f"{m['p90_mae']:6.2f} {m['band_0_20_mae']:6.2f} {m['outage_mae']:6.2f} "
              f"{m['normal_mae']:6.2f} {m['mean_abs_monthly_bias']:5.2f} "
              f"{m['vs_RAW_pct']:+6.2f}% {t_:+6.2f}")
    print("\nfits: iters / P_week sd / replication / wind solar temp nuc coefs (last month)")
    for f in FITS:
        z = out["fits"][f]; c = z["coef_last"]
        print(f"  {f:12s} {z['mean_iters']:4.1f} {z['P_week_sd_last']:6.2f} "
              f"{out['replication'][f]:6.3f}   {c['Y_wind']:8.3f} {c['Y_solar']:8.4f} "
              f"{c['Y_temp']:7.3f}  "
              + " ".join(f"{k}={v:.2f}" for k, v in c.items() if k.startswith("deficit")))
    print(f"\nwrote {jpath}")


if __name__ == "__main__":
    main()
