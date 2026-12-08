"""Does the nuclear gate fire on nuclear, or on expensive hours?

THE QUESTION. The nuclear term is `deficit_GW x coef x sigma((P_base -
mid)/width)`. A term shaped like that can earn its keep two ways: because
it tracks the fleet, or merely because a deficit happens to correlate
with expensive hours. Aggregate MAE cannot tell the two apart — both
look like an improvement.

The discriminator is to split the holdout by what the fleet was ACTUALLY
doing at each origin, and to re-score with the deficit suppressed:

  * a real mechanism helps when the fleet is short and is INERT when it
    is available
  * a correlated level offset helps in both states, because both contain
    expensive hours

MEASURED 2026-12-08 on the 2026-11-03..12-08 holdout (v2.20.0, 4,930 h).
The period is unusually good for this: the deficit was ~1.55 GW to
Nov 17, fell to ~0 over Nov 19-26 as the units returned, then a new
outage opened from Nov 27 — so both states occur inside one window with
high prices throughout.

  state                hours   nuc=0   nuc=real   > 200 only
  outage    >0.8 GW    3,570   36.38      32.15   149.3 -> 123.2
  available <0.3 GW      850   69.43      69.43   163.4 -> 165.2

The gate passes: +13 % overall and +18 % on extreme hours when the fleet
is short, and *byte-identical* MAE when it is available. So the nuclear
framing is mechanistic, not a repackaged price level.

TWO FURTHER READINGS, both of which this study exists to keep visible.

1. The weakness in the available state is NOT the gate. With the gate
   provably inert there, a generation that scores worse than an older
   one in that state is losing it somewhere else — the weather-free L1,
   the day-type profiles or the level blend. The split says which door
   to knock on.
2. The `nuc=const` arm feeds a deliberately WRONG deficit (the value at
   the window's start, carried forward). In the available state it
   scored 54.29 against 69.43 for the truth: a fabricated scarcity
   signal fitted those hours 22 % better. Prices were high while the
   fleet was fine — FI priced 60-126 EUR/MWh BELOW SE3 with congestion
   at 0.5 % — so the driver was regional, and no term in v2.20.0
   represents it. That arm is kept precisely because a wrong input
   beating the right one is worth a standing alarm.

WHY THIS IS A STANDING STUDY, not a one-off. The available state is
~17 % of hours, so a gate that began firing spuriously after a refit
would cost 1-2 % on aggregate MAE — invisible — while costing 10 %+ in
that regime, on exactly the well-supplied days a battery should be
charging. `tests/test_nuclear_state_split.py` asserts the two invariants
against this script's output.

Frozen artifacts, one pipeline, no refitting. Cold bias corrector and no
AR term, so this measures model structure rather than calibrator state.

Run:  python studies/exp_nuclear_state_split.py
      python studies/exp_nuclear_state_split.py --gen v2.21.0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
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

RESULTS = REPO / "studies" / "results"
STORE = REPO / "data_store"
NEIGHBOUR_AREAS = ("se_north", "se_south", "ee")


def load_pipeline(data_dir: Path, storage_dir: Path):
    """`pipeline.py` uses `from . import ...`, so import it as a package
    member — the same shim score_production_model.py uses."""
    pkg = "spp_nss"
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [str(CC)]
        sys.modules[pkg] = m
        for name in ("seasonal_decomposition", "solar_clear_sky",
                     "price_floor", "bias_corrector", "dtaci",
                     "hourly_calibration", "holidays", "pipeline"):
            s = importlib.util.spec_from_file_location(
                f"{pkg}.{name}", CC / f"{name}.py")
            mod = importlib.util.module_from_spec(s)
            sys.modules[f"{pkg}.{name}"] = mod
            s.loader.exec_module(mod)
    return sys.modules[f"{pkg}.pipeline"].Pipeline(
        data_dir=data_dir, storage_dir=storage_dir)


def build_frame() -> tuple[pd.DataFrame, dict]:
    """Store on a CONTIGUOUS hourly index, as exp_weather_free_l1 does.

    The contiguity matters: with no holes a positional shift is an hourly
    lag, and the capacity step series can be carried forward safely.
    """
    def hourly(name, cols=None):
        d = pd.read_parquet(STORE / f"{name}.parquet")
        d.index = pd.DatetimeIndex(d.index)
        d.index = (d.index.tz_localize("UTC") if d.index.tz is None
                   else d.index.tz_convert("UTC"))
        if cols:
            d = d[[c for c in cols if c in d.columns]]
        return d.resample("h").mean()

    p = hourly("fi_prices").rename(columns={"price_eur_mwh": "fi"})
    w = hourly("fi_weather").rename(columns={
        "wind_speed_weighted": "wind",
        "solar_irradiance_weighted": "solar",
        "temperature_weighted": "temp"})
    nb = hourly("fi_neighbor_prices", ["se1", "se3", "ee"])
    g = hourly("fi_grid_data", ["nuclear_mw", "wind_capacity_mw",
                                "solar_capacity_mw"])
    parts = [p, w, nb, g]
    nwf = STORE / "market_neighbour_weather.parquet"
    if nwf.exists():
        parts.append(hourly("market_neighbour_weather"))
    df = pd.concat(parts, axis=1, sort=True)
    df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="h",
                                  tz="UTC"))
    df[["wind_capacity_mw", "solar_capacity_mw"]] = df[
        ["wind_capacity_mw", "solar_capacity_mw"]].ffill()

    # The fleet's trailing-24 h maximum output, which is what
    # `Pipeline.nuclear_deficit_gw` expects. The store normalises
    # nuclear_mw by its configured max_value, so undo that first.
    mw = df["nuclear_mw"].astype(float)
    if np.nanmax(mw.values) <= 1.5:
        mw = mw * 4372.0
    df["nuclear_max24_mw"] = mw.rolling(24, min_periods=6).max()

    sys.path.insert(0, str(CC))
    from holidays import build_holiday_set            # noqa: E402
    loc = pd.DatetimeIndex(df.index).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    df["is_holiday"] = np.array(
        [1.0 if d.strftime("%Y-%m-%d") in hol else 0.0 for d in loc])

    snap = "unknown"
    mf = STORE / "manifest.json"
    if mf.exists():
        snap = json.loads(mf.read_text(encoding="utf-8")).get(
            "snapshot_id", "unknown")
    return df, {"snapshot": snap}


def neighbour_wind_inputs(df: pd.DataFrame, sl: np.ndarray):
    """`{area: {"wind", "temp"}}`; an absent area contributes zero, i.e.
    the seasonal-normal neighbour wind."""
    out = {}
    for a in NEIGHBOUR_AREAS:
        wc, tc = f"{a}_wind_speed_weighted", f"{a}_temperature_weighted"
        if wc in df.columns and tc in df.columns:
            out[a] = {"wind": df[wc].values[sl], "temp": df[tc].values[sl]}
    return out
OUT_JSON = RESULTS / "exp_nuclear_state_split.json"
HORIZON = 170
ORIGIN_HOUR = 6
LAG = 168
# State thresholds. The gap between them is deliberate: hours in
# 0.3-0.8 GW are neither clearly short nor clearly whole, and forcing
# them into one side would blunt both invariants.
SHORT_GW = 0.8
WHOLE_GW = 0.3
ARMS = ("nuc=real", "nuc=0", "nuc=const")
# Below this many ORIGINS a HAC t is not reported; see the note
# where it is used.
MIN_DM_ORIGINS = 8


def hac_t(x: np.ndarray, lag: int = 7) -> tuple[float, float, int]:
    """Mean and HAC t of a per-origin loss differential.

    Hourly price errors autocorrelate ~0.92 at lag 1 and consecutive
    170 h forecasts overlap by a week, so an iid test over the hours
    would call almost anything significant.
    """
    x = x[np.isfinite(x)]
    m, T = float(x.mean()), len(x)
    c = x - m
    s = float(c @ c / T)
    for l in range(1, lag + 1):
        s += 2.0 * (1.0 - l / (lag + 1.0)) * float(c[l:] @ c[:-l] / T)
    return m, m / np.sqrt(max(s, 1e-12) / T), T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="shipped",
                    help="artifact generation label to score")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="artifact dir; defaults to the shipped one")
    ap.add_argument("--start", default=None,
                    help="holdout start; defaults to the artifact's "
                         "train end + 1 day, so the window is clean")
    args = ap.parse_args()

    df, meta = build_frame()
    idx = df.index
    n = len(df)
    pos = {t: i for i, t in enumerate(idx)}
    print(f"  frame {idx[0].date()} .. {idx[-1].date()}  ({n:,} rows)  "
          f"snapshot {meta['snapshot']}")

    data_dir = args.data_dir or (REPO / "custom_components"
                                 / "spot_price_predictor" / "data")
    spike = json.loads((data_dir / "spike_model_default.json")
                       .read_text(encoding="utf-8"))
    if not spike.get("nuclear"):
        print(f"  {spike.get('version')} carries no `nuclear` block; "
              "there is nothing to split on.")
        raise SystemExit(3)
    train_end = pd.Timestamp(spike["train_window"][1])
    start = (pd.Timestamp(args.start, tz="UTC") if args.start
             else (train_end.normalize() + pd.Timedelta(days=1)))
    print(f"  artifact {spike['version']}  train_end "
          f"{train_end:%Y-%m-%d}  -> holdout from {start:%Y-%m-%d}")

    fi = df["fi"].values
    max24 = df["nuclear_max24_mw"]

    origins = [o.replace(hour=ORIGIN_HOUR)
               for o in pd.date_range(start, idx[-1], freq="D", tz="UTC")]
    origins = [o for o in origins if o in pos
               and pos[o] + 1 + HORIZON <= n
               and np.isfinite(fi[pos[o] + 1:pos[o] + 1 + HORIZON]).all()]
    if len(origins) < 10:
        print(f"  only {len(origins)} usable origins — too few to split. "
              "Refresh the store, or pass --start.")
        raise SystemExit(3)
    print(f"  {len(origins)} origins {origins[0]:%Y-%m-%d} .. "
          f"{origins[-1]:%Y-%m-%d}")

    # The deficit at each ORIGIN, recorded once. Keying this on the model
    # instead of the origin makes each arm select different rows and the
    # split becomes meaningless — the first version of this analysis did
    # exactly that.
    state: dict[int, float] = {}
    rows: list[pd.DataFrame] = []
    const_mw: float | None = None

    for arm in ARMS:
        store = RESULTS / f".state_{arm.replace('=', '')}"
        if store.exists():
            shutil.rmtree(store)
        store.mkdir(parents=True, exist_ok=True)
        pipe = load_pipeline(data_dir, store)
        for o in origins:
            i0 = pos[o]
            sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
            m24 = max24.iloc[i0]
            nd = None
            if arm == "nuc=real" and np.isfinite(m24):
                nd = pipe.nuclear_deficit_gw(float(m24),
                                             now=o.to_pydatetime())
                state[i0] = float(nd or 0.0)
            elif arm == "nuc=const":
                if const_mw is None:
                    const_mw = float(max24.iloc[pos[origins[0]]])
                nd = pipe.nuclear_deficit_gw(const_mw,
                                             now=o.to_pydatetime())
            out = pipe.compute_forecast(
                timestamps=pd.DatetimeIndex(idx[sl]).tz_localize(None)
                .values.astype("datetime64[ns]"),
                wind=df["wind"].values[sl], solar=df["solar"].values[sl],
                temp=df["temp"].values[sl],
                neighbour_prices_lag168={z: df[z].values[sl - LAG]
                                         for z in ("se1", "se3", "ee")},
                is_holiday=df["is_holiday"].values[sl],
                wind_capacity_mw=df["wind_capacity_mw"].values[sl],
                solar_capacity_mw=df["solar_capacity_mw"].values[sl],
                nuclear_deficit_gw=nd,
                neighbour_wind=neighbour_wind_inputs(df, sl),
                enable_fan_chart=False)
            rows.append(pd.DataFrame({
                "arm": arm, "key": i0 * 1000 + np.arange(1, len(sl) + 1),
                "t": idx[sl], "pred": out["mean_eur_mwh"], "act": fi[sl]}))
        shutil.rmtree(store, ignore_errors=True)
        print(f"  scored {arm}")

    r = pd.concat(rows, ignore_index=True)
    keep = set.intersection(*[set(g.key) for _, g in r.groupby("arm")])
    r = r[r.key.isin(keep)]
    r["err"] = r.pred - r.act
    r["deficit"] = (r.key // 1000).map(state)

    out: dict = {
        "artifact_version": spike.get("version"),
        "train_end": str(train_end),
        "holdout_start": str(start.date()),
        "origins": len(origins),
        "hours": len(keep),
        "generation": args.gen,
        "mean_deficit_gw": float(np.mean(list(state.values()))),
        "const_deficit_mw": const_mw,
        "thresholds": {"short_gw": SHORT_GW, "whole_gw": WHOLE_GW},
    }

    print("\n" + "=" * 84)
    print(f"NUCLEAR STATE SPLIT — {spike.get('version')}")
    print(f"{r.t.min():%Y-%m-%d} .. {r.t.max():%Y-%m-%d}   "
          f"{len(keep):,} identical hours per arm")
    print("=" * 84)
    print(f"\n  {'arm':11s} {'MAE':>7s} {'bias':>8s} {'RMSE':>7s}")
    for a in ARMS:
        g = r[r.arm == a]
        rec = {"mae": float(g.err.abs().mean()),
               "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean()))}
        out.setdefault("overall", {})[a] = rec
        print(f"  {a:11s} {rec['mae']:7.2f} {rec['bias']:+8.2f} "
              f"{rec['rmse']:7.2f}")

    print(f"\n  BY NUCLEAR STATE (deficit at the origin), MAE:")
    print(f"  {'state':22s} {'hours':>6s} " + "".join(f"{a:>11s}"
                                                      for a in ARMS)
          + f"  {'>200 real':>10s}")
    STATES = (("short >%.1f GW" % SHORT_GW, r.deficit > SHORT_GW),
              ("mid %.1f-%.1f GW" % (WHOLE_GW, SHORT_GW),
               (r.deficit >= WHOLE_GW) & (r.deficit <= SHORT_GW)),
              ("whole <%.1f GW" % WHOLE_GW, r.deficit < WHOLE_GW))
    for lbl, m in STATES:
        g = r[m]
        if g.empty or (g.arm == "nuc=real").sum() < 25:
            continue
        maes = {a: float(g[g.arm == a].err.abs().mean()) for a in ARMS}
        hi = g[g.act > 200.0]
        hm = {a: (float(hi[hi.arm == a].err.abs().mean())
                  if (hi.arm == a).sum() else None) for a in ARMS}
        out.setdefault("by_state", {})[lbl] = {
            "hours": int((g.arm == "nuc=real").sum()),
            "origins": int(g.loc[g.arm == "nuc=real", "key"].floordiv(1000)
                           .nunique()),
            "mae": maes, "mae_above_200": hm,
            "hours_above_200": int((hi.arm == "nuc=real").sum())}
        print(f"  {lbl:22s} {int((g.arm == 'nuc=real').sum()):6,d} "
              + "".join(f"{maes[a]:11.2f}" for a in ARMS)
              + (f"  {hm['nuc=real']:10.1f}"
                 if hm["nuc=real"] is not None else f"  {'-':>10s}"))

    print("\n  Diebold-Mariano vs nuc=0, within each state, HAC(7):")
    for lbl, m in STATES:
        g = r[m]
        if g.empty or (g.arm == "nuc=real").sum() < 25:
            continue
        w = g.pivot_table(index="key", columns="arm", values="err")
        orig = w.index.values // 1000
        for a in ("nuc=real", "nuc=const"):
            if a not in w or "nuc=0" not in w:
                continue
            d = np.abs(w["nuc=0"].values) - np.abs(w[a].values)
            gg = pd.Series(d, index=orig).groupby(level=0).mean().values
            mm, tt, T = hac_t(gg)
            # A 170 h horizon means one origin supplies ~170 of a state's
            # hours, so a state with many HOURS can still rest on a
            # handful of origins. A HAC t on 3-5 origins is noise dressed
            # as significance (an early run printed t +38.93 on T=5), so
            # it is withheld rather than reported.
            ok = T >= MIN_DM_ORIGINS
            shown = f"t {tt:+6.2f}" if ok else f"t  n/a (T<{MIN_DM_ORIGINS})"
            print(f"    {lbl:22s} {a:11s} d {mm:+8.3f}  {shown} (T {T})")
            out.setdefault("dm", {}).setdefault(lbl, {})[a] = {
                "d": float(mm), "t": (float(tt) if ok else None),
                "origins": int(T)}

    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str),
                        encoding="utf-8")
    print(f"\n  -> {OUT_JSON.relative_to(REPO)}")
    print("  invariants are asserted by tests/test_nuclear_state_split.py")


if __name__ == "__main__":
    main()
