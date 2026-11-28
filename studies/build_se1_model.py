"""Build the SE1 price model and the FI-SE1 gate artifact (v2.22.0).

    python studies/build_se1_model.py [--data-store data_store] [--out FILE]
           [--check-month 2026-10] [--gate-rows-se1 ROWS --gate-rows-fi ROWS]

1. SE1 ridge: trained on every 06 UTC origin from TRAIN_FROM with ANALYSIS
   weather (as in the study), target y - a, design from
   custom_components/spot_price_predictor/se1_term.py, so the integration
   builds exactly the trained features.
2. Gate: c = 15, k = 10 (chosen on the selection window,
   studies/results/step3_fi_se1_asym.md); b0, b1 by least squares on act - R
   over walk-forward rows: R = the recipe with L3 (harness rows), S1 = the
   walk-forward SE1 forecasts of the same feature set. Only hours unpublished
   at the origin, from 2024-07.
3. --check-month M: refit the ridge on hours before M and forecast M's
   origins with ISSUED weather; the forecasts must match the study's
   walk-forward rows (exp_neighbour_hourly_ablation_noNO4noRes_rows.parquet).

Every input is known at the origin; the Swedish nuclear schedule is the UMM as
known at each origin. The ENTSO-E key is not needed (data store only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "studies"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "custom_components" / "spot_price_predictor"))
import exp_weather_free_l1 as W  # noqa: E402
import diag_se_nuclear_outages as DG  # noqa: E402
import se1_term as T  # noqa: E402
from src import umm_history as UM  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

TRAIN_FROM = pd.Timestamp("2023-01-15", tz="UTC")
ALPHA = 10.0
H = W.HORIZON
PUB = W.PUBLISHED_AHEAD_H
GATE_C, GATE_K = 15.0, 10.0
GATE_FIT_FROM = pd.Timestamp("2024-07-01", tz="UTC")
BASE_AR = "WN+gate_cap_s9_dtl_b3_nwc|P+ARp"
OUT = REPO / "custom_components" / "spot_price_predictor" / "data" / "se1_model_default.json"
STUDY_ROWS = REPO / "studies" / "results" / "exp_neighbour_hourly_ablation_noNO4noRes_rows.parquet"
FI_ROWS = REPO / "studies" / "results" / "exp_weather_free_l1_nf_rows.parquet"


def utc(fr):
    fr.index = pd.DatetimeIndex(fr.index)
    return fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")


class Store:
    """Hourly frames from the data store and the per-origin input builder."""

    def __init__(self, st: Path):
        df = W.load_frame(st)
        self.idx = idx = df.index
        P = utc(pd.read_parquet(st / "market_prices.parquet")).resample("h").mean().reindex(idx)
        P["FI"] = df["fi"].values
        fw = utc(pd.read_parquet(st / "fi_weather.parquet")).resample("h").mean().reindex(idx)
        nw = utc(pd.read_parquet(st / "market_neighbour_weather.parquet")).resample("h").mean().reindex(idx)
        fiw = utc(pd.read_parquet(st / "fi_weather_issued.parquet")).reindex(idx)
        nwi = utc(pd.read_parquet(st / "market_neighbour_weather_issued.parquet")).reindex(idx)

        def col(a, kind, lead=None):
            c = ("wind_speed_weighted" if kind == "w" else "temperature_weighted") if a == "fi" else \
                (f"{a}_wind_speed_weighted" if kind == "w" else f"{a}_temperature_weighted")
            return c if lead is None else f"{c}_l{lead}"

        self.an, self.iss = {}, {}
        for a in T.AREAS:
            A, I = (fw, fiw) if a == "fi" else (nw, nwi)
            self.an[f"w_{a}"] = T.turbine(A[col(a, "w")].values, A[col(a, "t")].values)
            self.an[f"t_{a}"] = A[col(a, "t")].values
            WL = np.vstack([I[col(a, "w", L)].values for L in range(1, 8)])
            TL = np.vstack([I[col(a, "t", L)].values for L in range(1, 8)])
            self.iss[f"w_{a}"], self.iss[f"t_{a}"] = T.turbine(WL, TL), TL
        self.an["ghi"] = fw["solar_irradiance_weighted"].values / 1000
        self.iss["ghi"] = np.vstack([fiw[f"solar_irradiance_weighted_l{L}"].values for L in range(1, 8)]) / 1000

        loc = idx.tz_convert("Europe/Helsinki")
        self.dcode = dcode = pd.factorize(loc.strftime("%Y-%m-%d"))[0]
        self.first = np.r_[0, np.flatnonzero(np.diff(dcode)) + 1]
        hol = W.build_holiday_set(2021, 2028)
        is_hol = pd.Index(loc.strftime("%Y-%m-%d")).isin(list(hol))
        self.dtype = np.where(is_hol | (loc.weekday == 6), 2, np.where(loc.weekday == 5, 1, 0))
        self.lhour = loc.hour.values
        self.doy = loc.dayofyear.values

        def daymean(v):
            ok = np.isfinite(v)
            s = np.bincount(dcode[ok], weights=v[ok], minlength=dcode.max() + 1)
            c = np.bincount(dcode[ok], minlength=dcode.max() + 1)
            return np.where(c >= 20, s / np.maximum(c, 1), np.nan)

        zones = ("SE1",) + T.NEAR
        self.pz = {z: P[z].values for z in zones}
        self.dm = {z: daymean(self.pz[z]) for z in zones}
        self.p7 = {z: pd.Series(self.dm[z]).rolling(7, min_periods=5).mean().values for z in zones}
        self.dwx = {k: daymean(self.an[k]) for k in T.WX}
        umm = pd.read_parquet(st / "market_umm_nuclear.parquet")
        self.umm = umm[umm.area == "SE3"]
        self.snapshot = hashlib.sha256("|".join(
            f"{p.name}:{p.stat().st_size}" for p in sorted(st.glob("*.parquet"))).encode()).hexdigest()[:16]

    def origins(self, start=TRAIN_FROM):
        idx = self.idx
        o = np.flatnonzero((idx.hour == W.ORIGIN_HOUR) & (idx >= start))
        return o[o + H < len(idx)]

    def inputs(self, p0: int, issued: bool) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        """(design inputs, target y, hour indices, known-at-origin flags) for one origin."""
        idx, dcode, first = self.idx, self.dcode, self.first
        hs = np.arange(p0 + 1, p0 + 1 + H)
        lead = hs - p0
        ld = np.clip(np.ceil(lead / 24.0).astype(int), 1, 7)
        d0 = dcode[p0]
        src = np.minimum(dcode[hs] - 1, d0)
        pos_held = first[src] + np.minimum(hs - first[dcode[hs]], 23)
        pub = (hs - 168) <= p0 + PUB

        def at(k):
            if not issued:
                return self.an[k][hs]
            v = self.iss[k][ld - 1, hs]
            return np.where(np.isfinite(v), v, self.an[k][hs])

        if issued:
            h0 = np.flatnonzero(dcode == d0)
            ld0 = np.clip(np.ceil((h0 - p0) / 24.0).astype(int), 1, 7)
            wx0 = {k: float(np.mean(np.where((h0 > p0) & np.isfinite(self.iss[k][ld0 - 1, h0]),
                                             self.iss[k][ld0 - 1, h0], self.an[k][h0]))) for k in T.WX}
        else:
            wx0 = {k: self.dwx[k][d0] for k in T.WX}
        uo = DG.se_out_gw(UM.as_known_at(self.umm, idx[p0]), idx[np.arange(p0, p0 + H + 1)])
        pz, dm, p7 = self.pz["SE1"], self.dm["SE1"], self.p7["SE1"]
        a = dm[d0]
        inp = {"a": a, "lvl": p7[d0], "lead": lead, "lhour": self.lhour[hs], "dtype": self.dtype[hs],
               "doy": self.doy[hs], "held_dev": pz[pos_held] - dm[src],
               "lag": pz[np.maximum(hs - 168, 0)] - a, "pub": pub,
               "wx": {k: at(k) for k in T.WX}, "wx0": wx0, "u_h": uo[1:], "u0": uo[0],
               "ctx": [(self.dm[c][d0] - a, self.dm[c][d0] - self.p7[c][d0]) for c in T.NEAR],
               "ghi": at("ghi")}
        return inp, pz[hs], hs, hs <= p0 + PUB


def training_rows(S: Store, origins) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs, ts, hs_all = [], [], []
    for p0 in origins:
        inp, y, hs, _ = S.inputs(p0, issued=False)
        X = T.design(inp).astype(np.float32)          # the study stored training rows as float32
        Xs.append(X); ts.append(y - inp["a"]); hs_all.append(hs)
    X, tgt, hs = np.vstack(Xs), np.concatenate(ts), np.concatenate(hs_all)
    ok = np.isfinite(X).all(1) & np.isfinite(tgt)
    return X[ok], tgt[ok], hs[ok]


def check_month(S: Store, X, tgt, hs, month: str) -> dict:
    m0 = pd.Timestamp(month, tz="UTC")
    m1 = m0 + pd.offsets.MonthBegin(1)
    cut = S.idx.get_indexer([m0])[0]
    keep = hs < cut
    model = T.fit_ridge(X[keep].astype(np.float64), tgt[keep], ALPHA)
    E = pd.read_parquet(STUDY_ROWS)
    E = E[E.zone == "SE1"].set_index(["o", "t"])["m:+near+shape"]
    diffs = []
    for p0 in S.origins(m0):
        if S.idx[p0] >= m1:
            break
        inp, y, hs_o, known = S.inputs(p0, issued=True)
        f = T.predict(model, T.design(inp), inp["a"])
        ref = E.reindex(pd.MultiIndex.from_arrays([np.full(len(hs_o), p0), hs_o])).values
        ok = ~known & np.isfinite(ref)
        diffs.append(np.abs(f[ok] - ref[ok]))
    d = np.concatenate(diffs)
    return {"month": month, "hours": int(len(d)), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}


def fit_gate(S: Store, se1_rows: Path, fi_rows: Path) -> dict:
    A = pd.read_parquet(se1_rows)
    A = A[(A.zone == "SE1") & ~A.known.values][["o", "t", "m:+near+shape"]].rename(columns={"m:+near+shape": "S1"})
    R = pd.read_parquet(fi_rows)[["o", "t", "lead", "act", BASE_AR]]
    M = R.merge(A, on=["o", "t"])
    M = M[np.asarray(S.idx[M.t.values] >= GATE_FIT_FROM) & np.isfinite(M.act) & np.isfinite(M.S1)]
    Xg = T.gate_design(M[BASE_AR].values, M.S1.values, M.lead.values, GATE_C, GATE_K)
    b0, b1 = np.linalg.lstsq(Xg, (M.act - M[BASE_AR]).values, rcond=None)[0]
    ts = S.idx[M.t.values]
    return {"c": GATE_C, "k": GATE_K, "b0": float(b0), "b1": float(b1),
            "fit_rows": int(len(M)), "fit_window": [str(ts.min()), str(ts.max())],
            "base": "recipe with L3 after the per-hour bias corrector"}


def build(store: Path, gate: dict | None = None, check: str = "",
          gate_rows_se1: Path = STUDY_ROWS, gate_rows_fi: Path = FI_ROWS, log=print) -> dict:
    """Train the SE1 ridge and return the validated artifact.

    `gate` reuses a fitted gate (retrain.py keeps the shipped one); without it
    the gate is fitted on the walk-forward study rows."""
    S = Store(store)
    origins = S.origins()
    log(f"{len(origins)} training origins {S.idx[origins[0]]:%Y-%m-%d} .. {S.idx[origins[-1]]:%Y-%m-%d}")
    X, tgt, hs = training_rows(S, origins)
    log(f"training rows {len(X):,} x {X.shape[1]} features")
    names = T.feature_names()
    if len(names) != X.shape[1]:
        raise ValueError(f"{len(names)} feature names for {X.shape[1]} columns")
    chk = None
    if check:
        chk = check_month(S, X, tgt, hs, check)
        log(f"check {chk['month']}: {chk['hours']:,} hours, |builder - study| "
            f"max {chk['max_abs_diff']:.2e}, mean {chk['mean_abs_diff']:.2e}")
        if chk["max_abs_diff"] > 0.01:
            raise ValueError("builder does not reproduce the study rows")
    model = T.fit_ridge(X.astype(np.float64), tgt, ALPHA)
    if gate is None:
        gate = fit_gate(S, gate_rows_se1, gate_rows_fi)
    log(f"gate: c {gate['c']}, k {gate['k']}, b0 {gate['b0']:.4f}, b1 {gate['b1']:.4f}")
    art = {
        "spec_version": T.SPEC_VERSION,
        "layer": "se1_term",
        "near": list(T.NEAR),
        "areas": list(T.AREAS),
        "feature_names": names,
        "model": model,
        "gate": gate,
        "train_window": [str(S.idx[origins[0]]), str(S.idx[min(hs.max(), len(S.idx) - 1)])],
        "data_store_snapshot": S.snapshot,
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "check": chk,
        "notes": ("SE1 +near+shape ridge without NO4 and the reservoir; FI term gated by "
                  "logistic((c - (R - S1)) / k). studies/results/step3_fi_se1_asym.md, "
                  "step3_se1_live_features.md"),
    }
    T.validate(art)
    return art


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check-month", default="")
    ap.add_argument("--gate-rows-se1", type=Path, default=STUDY_ROWS)
    ap.add_argument("--gate-rows-fi", type=Path, default=FI_ROWS)
    ap.add_argument("--keep-gate", type=Path, default=None,
                    help="reuse the gate of this artifact instead of refitting it")
    args = ap.parse_args()
    gate = (json.loads(args.keep_gate.read_text(encoding="utf-8"))["gate"] if args.keep_gate else None)
    art = build(args.data_store, gate, args.check_month, args.gate_rows_se1, args.gate_rows_fi)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(art, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
