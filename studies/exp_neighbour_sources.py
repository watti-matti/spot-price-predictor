"""Step 5b: candidate data sources as INPUTS to the neighbour price models.

Step 5 (`exp_source_hedge.py`) tested each source as an additive correction
of the Finnish forecast and found none that adds information. A source can
still help structurally: inside the SE1 / SE3 / EE hourly price models, whose
SE1 forecast feeds the v2.22 FI-SE1 term. This study tests that.

Base: the shipped neighbour model, `+near+shape` with NO4 left out of the
connected zones and no reservoir terms (`exp_neighbour_hourly_ablation.py
--near-drop NO4 --no-reservoir`, the v2.22.0 configuration). Same protocol:
06 UTC origins, 170 h, target y - a (a = origin-day mean), ridge alpha 10 on
standardised inputs, monthly expanding refit, analysis weather in training
and weather as issued in scoring, scored on hours unpublished at the origin.

Each candidate adds one block of inputs (all known at the origin):
  load       A65 own zone and FI: day-ahead forecast for local dates <= D,
             else realised a week earlier; minus the trailing 28-day mean
  reservoir  A72 SE and NO filling, year-on-year (points <= o - 10 d)
  flows      A11 net import into FI from SE1, SE3, EE, NO4, last 24 h
             (to o - 3 h), and x slow decay
  tx         Nord Pool UMM transmission: unavailable import into / export
             out of FI at the target hour, as known at the origin
  wind_scale A75 SE wind per unit of the model's own wind proxy over the
             28 days to o - 3 h, x the proxy at the target hour (north,
             south): lets the wind term follow capacity growth
  nuclear    A75 SE3 nuclear output deficit against its 365-day max and its
             3-day change, and x slow decay (the base already has UMM)
  hydro      A75 SE1-SE3 + NO4 hydro: 7-day minus 28-day mean, 7-day minus
             a year earlier
  oil_shale  A75 EE oil shale: 24 h level, minus 28-day mean
  far_prices A44 origin-day mean (minus a) and 7-day change (x slow decay)
             of every modelled zone NOT in the connected set
  noise      control: two pure-noise columns (must fail)

Hedge criteria (fixed here before the first run; all must hold):
  C1  all-hours gain > 0 with DM t >= 2 (per-origin, HAC 7)
  C2  Romano-Wolf family-wise p <= 0.05 over every test in the family
  C3  beats all 8 placebos (the block taken from an origin k/9 of the span
      away, k = 1..8)
  C4  gain > 0 in both halves of the span and in >= 60 % of months
  C5  winter and top-10 % hours no worse than -1 %
  C6  out-of-sample gain >= 0.5 x in-sample gain (last fit)
  C7  survivors fitted together; each still t >= 2 without the others
Two families: the zone forecasts (candidates x SE1, SE3, EE), and the
Finnish forecast through the FI-SE1 term (candidates via SE1).

FI propagation: the shipped term, FI = R + (b0 + b1 l) s((15 - x)/10)(S1 - R),
x = R - S1, b refitted monthly by least squares from 2025-01 on the v2.21
recipe with L3 (`exp_weather_free_l1_nf_rows`), only S1 swapped.

Fitting: every variant is a column subset of one design, so the expanding
fits come from accumulated cross-product matrices (exactly the same ridge
as fitting each variant from scratch).

usage: python studies/exp_neighbour_sources.py [--zones SE1,SE3,EE]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "studies"))
sys.path.insert(0, str(REPO))
import exp_weather_free_l1 as W  # noqa: E402
import diag_se_nuclear_outages as DG  # noqa: E402
import exp_source_hedge as HS  # noqa: E402
from src import umm_history as UM  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CTX = ("FI", "SE1", "SE2", "SE3", "SE4", "EE", "LV", "LT", "PL", "DE_LU", "NO4", "DK1")
AREAS = ("fi", "se_north", "se_south", "ee")
NEAR = {"SE1": ("FI", "SE2", "SE3"),                       # NO4 dropped, as shipped
        "SE3": ("SE1", "SE2", "SE4", "FI", "DK1"),
        "EE": ("FI", "LV", "LT", "SE3", "SE4", "PL")}
LOAD_TZ = {"SE1": "Europe/Stockholm", "SE3": "Europe/Stockholm", "EE": "Europe/Tallinn",
           "FI": "Europe/Helsinki"}
TRAIN_FROM = pd.Timestamp("2023-01-15", tz="UTC")
EVAL_START = pd.Timestamp("2024-07-01", tz="UTC")
FI_FIT_FROM = pd.Timestamp("2025-01-01", tz="UTC")
ALPHA = 10.0
H = W.HORIZON
PUB = W.PUBLISHED_AHEAD_H
LAG = 3
N_PLACEBO = 8
CANDS = ("load", "reservoir", "flows", "tx", "wind_scale", "nuclear", "hydro",
         "oil_shale", "far_prices", "noise")
FI_BASE = "WN+gate_cap_s9_dtl_b3_nwc|P+ARp"


def utc(fr):
    fr.index = pd.DatetimeIndex(fr.index)
    return fr.tz_localize("UTC") if fr.index.tz is None else fr.tz_convert("UTC")


def turbine(w, t):
    return 1 / (1 + np.exp(-(w - 7.5) / 1.5)) * (101325 / (287.05 * (t + 273.15))) / 1.225


_ROLL = {}


def roll_at(v, window, pos):
    """Mean of v over `window` hours ending at position pos (inclusive)."""
    key = (id(v), window)
    if key not in _ROLL:
        _ROLL[key] = (v, pd.Series(v).rolling(window, min_periods=max(1, window * 2 // 3)).mean().values)
    s = _ROLL[key][1]
    return s[np.clip(pos, 0, len(s) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-store", type=Path, default=REPO / "data_store")
    ap.add_argument("--zones", default="SE1,SE3,EE")
    ap.add_argument("--out", type=Path, default=REPO / "studies" / "results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    zones = tuple(args.zones.split(","))
    st = args.data_store

    df = W.load_frame(st)
    idx = df.index
    n = len(idx)
    P = utc(pd.read_parquet(st / "market_prices.parquet")).resample("h").mean().reindex(idx)
    P["FI"] = df["fi"].values
    fw = utc(pd.read_parquet(st / "fi_weather.parquet")).resample("h").mean().reindex(idx)
    nw = utc(pd.read_parquet(st / "market_neighbour_weather.parquet")).resample("h").mean().reindex(idx)
    fiw = utc(pd.read_parquet(st / "fi_weather_issued.parquet")).reindex(idx)
    nwi = utc(pd.read_parquet(st / "market_neighbour_weather_issued.parquet")).reindex(idx)
    G = utc(pd.read_parquet(st / "market_generation.parquet")).resample("h").mean().reindex(idx)
    F = utc(pd.read_parquet(st / "market_flows.parquet")).resample("h").mean().reindex(idx)
    LDA = utc(pd.read_parquet(st / "market_load_da.parquet")).resample("h").mean().reindex(idx)
    LACT = utc(pd.read_parquet(st / "market_load_actual.parquet")).resample("h").mean().reindex(idx)
    RES = utc(pd.read_parquet(st / "market_reservoir.parquet"))
    TX = pd.read_parquet(st / "market_umm_transmission.parquet")
    TX = TX[(TX.from_area == "FI") | (TX.to_area == "FI")].copy()
    TX["area"] = TX["from_area"] + ">" + TX["to_area"]
    imp_d = [d for d in TX.area.unique() if d.endswith(">FI")]
    exp_d = [d for d in TX.area.unique() if d.startswith("FI>")]

    def col(a, kind, lead=None):
        c = ("wind_speed_weighted" if kind == "w" else "temperature_weighted") if a == "fi" else \
            (f"{a}_wind_speed_weighted" if kind == "w" else f"{a}_temperature_weighted")
        return c if lead is None else f"{c}_l{lead}"

    an, iss = {}, {}
    for a in AREAS:
        A, I = (fw, fiw) if a == "fi" else (nw, nwi)
        an[f"w_{a}"] = turbine(A[col(a, "w")].values, A[col(a, "t")].values)
        an[f"t_{a}"] = A[col(a, "t")].values
        WL = np.vstack([I[col(a, "w", L)].values for L in range(1, 8)])
        TL = np.vstack([I[col(a, "t", L)].values for L in range(1, 8)])
        iss[f"w_{a}"], iss[f"t_{a}"] = turbine(WL, TL), TL
    WX = list(an)
    an["ghi"] = fw["solar_irradiance_weighted"].values / 1000
    iss["ghi"] = np.vstack([fiw[f"solar_irradiance_weighted_l{L}"].values for L in range(1, 8)]) / 1000

    for c in ("SE1", "SE3", "EE", "FI"):                    # arrays reused by roll_at
        LACT[c] = LACT[c].astype(float)
    LACT_V = {c: LACT[c].values for c in LACT.columns}
    loc = idx.tz_convert("Europe/Helsinki")
    dcode = pd.factorize(loc.strftime("%Y-%m-%d"))[0]
    first = np.r_[0, np.flatnonzero(np.diff(dcode)) + 1]
    hol = W.build_holiday_set(2021, 2028)
    is_hol = pd.Index(loc.strftime("%Y-%m-%d")).isin(list(hol))
    dtype = np.where(is_hol | (loc.weekday == 6), 2, np.where(loc.weekday == 5, 1, 0))
    lhour = loc.hour.values
    th = 2 * np.pi * (loc.dayofyear.values - 1) / 365.25

    def daymean(v):
        ok = np.isfinite(v)
        s = np.bincount(dcode[ok], weights=v[ok], minlength=dcode.max() + 1)
        c = np.bincount(dcode[ok], minlength=dcode.max() + 1)
        return np.where(c >= 20, s / np.maximum(c, 1), np.nan)

    pz = {z: P[z].values for z in CTX}
    dm = {z: daymean(pz[z]) for z in CTX}
    p7 = {z: pd.Series(dm[z]).rolling(7, min_periods=5).mean().values for z in CTX}
    dwx = {k: daymean(an[k]) for k in WX}

    origins = np.flatnonzero((idx.hour == W.ORIGIN_HOUR) & (idx >= TRAIN_FROM))
    origins = origins[origins + H < n]
    umm = pd.read_parquet(st / "market_umm_nuclear.parquet")
    umm = umm[umm.area == "SE3"]
    print(f"{len(origins)} origins; schedules as known at each origin ...", flush=True)
    out_known, tx_known = {}, {}
    for p0 in origins:
        hrs = idx[np.arange(p0, p0 + H + 1)]
        out_known[p0] = DG.se_out_gw(UM.as_known_at(umm, idx[p0]), hrs)
        k = UM.as_known_at(TX, idx[p0])
        h1 = hrs[1:]
        tx_known[p0] = np.column_stack(
            [sum(UM.unavailable_mw(k, h1, d) for d in imp_d) / 1000.0,
             sum(UM.unavailable_mw(k, h1, d) for d in exp_d) / 1000.0])

    # ---- origin-known source series (positions on idx) --------------------
    gw = lambda c: G[c].values / 1000.0   # noqa: E731
    net = {z: (F.get(f"{z}>FI", pd.Series(0, index=idx)).values
               - F.get(f"FI>{z}", pd.Series(0, index=idx)).values) / 1000.0
           for z in ("SE1", "SE3", "EE", "NO4")}
    wind_n = gw("SE1_B19") + gw("SE2_B19")
    wind_s = gw("SE3_B19") + gw("SE4_B19")
    nuc = gw("SE3_B14")
    nuc_cap = (pd.Series(nuc, index=idx).resample("1D").mean().rolling(365, min_periods=60).max()
               .shift(1).reindex(idx, method="ffill").values)
    hyd_cols = [c for c in G.columns if c.endswith(("_B12", "_B11")) and G[c].notna().any()]
    hyd = G[hyd_cols].sum(axis=1, min_count=len(hyd_cols) - 1).values / 1000.0
    oil = gw("EE_B07")
    res_yoy = {}
    for name, zs in (("se", ("SE1", "SE2", "SE3", "SE4")), ("no", ("NO1", "NO2", "NO3", "NO4", "NO5"))):
        s = RES[[z for z in zs if z in RES]].sum(axis=1, min_count=1).dropna()
        res_yoy[name] = ((s - s.shift(52)) / 1e6).dropna()

    def src_block(z, p0, hs, wxh):
        """Every candidate block for zone z at origin p0 (dict of H x k)."""
        lead = hs - p0
        slow = np.exp(-lead / 120.0)
        q = p0 - LAG
        full = lambda v: np.full(H, v, dtype=float)  # noqa: E731
        out = {}
        # load
        cols = []
        for lz in (z, "FI"):
            tz = LOAD_TZ[lz]
            da_ok = (idx[hs].tz_convert(tz).date <= idx[p0].tz_convert(tz).date())
            kk = np.ceil((lead + 2) / 168.0).astype(int)
            known = np.where(da_ok & np.isfinite(LDA[lz].values[hs]), LDA[lz].values[hs],
                             LACT[lz].values[np.maximum(hs - 168 * kk, 0)])
            ref = roll_at(LACT_V[lz], 24 * 28, p0 - 2)
            cols.append((known - ref) / 1000.0)
        out["load"] = np.column_stack(cols)
        # reservoir
        t_known = idx[p0] - pd.Timedelta(days=10)
        rv = []
        for nm in ("se", "no"):
            s = res_yoy[nm]
            s = s[s.index <= t_known]
            rv.append(full(s.iloc[-1] if len(s) else np.nan))
        out["reservoir"] = np.column_stack(rv)
        # flows
        fl = [roll_at(net[c], 24, q) for c in ("SE1", "SE3", "EE", "NO4")]
        out["flows"] = np.column_stack([full(v) for v in fl] + [full(v) * slow for v in fl])
        out["tx"] = tx_known[p0]
        # wind capacity scale
        ws = []
        for gen, a in ((wind_n, "se_north"), (wind_s, "se_south")):
            num = roll_at(gen, 24 * 28, q)
            den = roll_at(an[f"w_{a}"], 24 * 28, q)
            ws.append((num / den) * wxh[f"w_{a}"])
        out["wind_scale"] = np.column_stack(ws)
        # nuclear output
        d_now = roll_at(nuc - nuc_cap, 24, q)
        d_bef = roll_at(nuc - nuc_cap, 24, q - 72)
        out["nuclear"] = np.column_stack([full(d_now), full(d_now - d_bef),
                                          full(d_now) * slow, full(d_now - d_bef) * slow])
        # hydro
        m7, m28 = roll_at(hyd, 24 * 7, q), roll_at(hyd, 24 * 28, q)
        m7y = roll_at(hyd, 24 * 7, q - 24 * 364)
        out["hydro"] = np.column_stack([full(m7 - m28), full(m7 - m7y)])
        # oil shale
        o24 = roll_at(oil, 24, q)
        out["oil_shale"] = np.column_stack([full(o24), full(o24 - roll_at(oil, 24 * 28, q))])
        # far prices
        d0 = dcode[p0]
        a = dm[z][d0]
        fp = []
        for c in CTX:
            if c == z or c in NEAR[z]:
                continue
            fp += [full(dm[c][d0] - a), full(dm[c][d0] - p7[c][d0]) * slow]
        out["far_prices"] = np.column_stack(fp)
        rng = np.random.default_rng(int(p0))
        out["noise"] = np.column_stack([full(rng.standard_normal()), rng.standard_normal(H)])
        return out

    def rows(z, p0, issued):
        hs = np.arange(p0 + 1, p0 + 1 + H)
        lead = hs - p0
        ld = np.clip(np.ceil(lead / 24.0).astype(int), 1, 7)
        d0 = dcode[p0]
        src = np.minimum(dcode[hs] - 1, d0)
        pos_held = first[src] + np.minimum(hs - first[dcode[hs]], 23)
        pub = (hs - 168) <= p0 + PUB

        def at(k):
            if not issued:
                return an[k][hs]
            v = iss[k][ld - 1, hs]
            return np.where(np.isfinite(v), v, an[k][hs])

        wxh = {k: at(k) for k in WX + ["ghi"]}
        if issued:
            h0 = np.flatnonzero(dcode == d0)
            ld0 = np.clip(np.ceil((h0 - p0) / 24.0).astype(int), 1, 7)
            wx0 = {k: float(np.mean(np.where((h0 > p0) & np.isfinite(iss[k][ld0 - 1, h0]),
                                             iss[k][ld0 - 1, h0], an[k][h0]))) for k in WX}
        else:
            wx0 = {k: dwx[k][d0] for k in WX}
        uo = out_known[p0]
        u_h, du = uo[1:], uo[1:] - uo[0]
        Hd = np.zeros((H, 72))
        Hd[np.arange(H), dtype[hs] * 24 + lhour[hs]] = 1.0
        H24 = np.eye(24)[lhour[hs]]
        cal = np.column_stack([Hd, np.cos(th[hs]), np.sin(th[hs]), np.cos(2 * th[hs]), np.sin(2 * th[hs])])
        LD = np.eye(7)[ld - 1]
        decay = np.exp(-lead / 48.0)
        slow = np.exp(-lead / 120.0)
        blk6 = np.eye(4)[lhour[hs] // 6]
        a = dm[z][d0]
        lvl = p7[z][d0]
        sc = lvl / 100.0
        held_dev = pz[z][pos_held] - dm[z][src]
        lag = np.where(pub, pz[z][np.maximum(hs - 168, 0)] - a, 0.0)
        dwx_ = [wxh[k] - wx0[k] for k in WX]
        base = np.column_stack(
            [LD * (lvl - a), held_dev, held_dev * decay, lag, pub.astype(float)]
            + [wxh[k] for k in WX] + dwx_ + [u_h, du]
            + [x * sc for x in dwx_] + [u_h * sc, du * sc] + [cal])
        ctx = []
        for c in NEAR[z]:
            d_c = dm[c][d0] - a
            ch7 = dm[c][d0] - p7[c][d0]
            ctx += [np.full(H, d_c), np.full(H, d_c) * slow, np.full(H, ch7) * slow]
        shape = np.column_stack([H24 * sc, wxh["ghi"], blk6 * wxh["ghi"][:, None], wxh["ghi"] * sc])
        X0 = np.column_stack([base, np.column_stack(ctx), shape])
        return X0, src_block(z, p0, hs, wxh), pz[z][hs], np.full(H, a), hs, hs <= p0 + PUB

    # ---- per zone: blocks, accumulated moments, monthly fits ---------------
    nO = len(origins)
    shifts = [int(round(k * nO / (N_PLACEBO + 1))) for k in range(1, N_PLACEBO + 1)]
    months = pd.date_range(EVAL_START, idx[origins[-1]], freq="MS")
    cuts = np.array([idx.get_indexer([m0])[0] for m0 in months])
    ev_o = origins[idx[origins] >= EVAL_START]
    out = {"protocol": {"eval_start": str(EVAL_START.date()), "alpha": ALPHA, "zones": zones,
                        "near": {z: NEAR[z] for z in zones}, "placebos": N_PLACEBO},
           "zones": {}, "fi": {}}
    se1_preds = None
    for z in zones:
        print(f"\n== {z}: building rows", flush=True)
        TRX, TRS = {}, {}
        for p0 in origins:
            X0, S, y, a, hs, _ = rows(z, p0, issued=False)
            TRX[p0] = (X0, y, a, hs)
            TRS[p0] = S
        k0 = TRX[origins[0]][0].shape[1]
        widths = {c: TRS[origins[0]][c].shape[1] for c in CANDS}
        # design: [X0 | cand blocks | placebo blocks (cand, k)]; column ranges
        rng_, pos = {}, k0
        for c in CANDS:
            rng_[c] = (pos, pos + widths[c])
            pos += widths[c]
        for c in CANDS:
            for k in range(N_PLACEBO):
                rng_[(c, k)] = (pos, pos + widths[c])
                pos += widths[c]
        ncol = pos
        oi = {p0: i for i, p0 in enumerate(origins)}

        def design(p0, X0, S):
            parts = [X0] + [S[c] for c in CANDS]
            for c in CANDS:
                for k in range(N_PLACEBO):
                    parts.append(TRS[origins[(oi[p0] + shifts[k]) % nO]][c])
            return np.column_stack(parts)

        # accumulated moments per month chunk: rows with hs < cut[m]
        nchunk = len(cuts)
        Gm = np.zeros((nchunk, ncol + 2, ncol + 2))           # [X | tgt | 1]
        for p0 in origins:
            X0, y, a, hs = TRX[p0]
            # the base rows are the shipped model's; a source missing early in
            # the history (year-on-year terms, 2023) enters as zero
            ok = np.isfinite(X0).all(1) & np.isfinite(y) & np.isfinite(a)
            D = np.nan_to_num(design(p0, X0, TRS[p0]))
            if not ok.any():
                continue
            M = np.column_stack([D[ok], (y - a)[ok], np.ones(ok.sum())])
            ch = np.searchsorted(cuts, hs[ok], side="right")      # first cut above hs
            for c_ in np.unique(ch):
                if c_ >= nchunk:
                    continue
                Mc = M[ch == c_]
                Gm[c_] += Mc.T @ Mc
        Gcum = np.cumsum(Gm, axis=0)                           # moments of rows hs < cut[m]
        print(f"   design {ncol} columns, moments accumulated", flush=True)

        def solve(Gc, cols):
            ix = np.r_[cols, ncol, ncol + 1]
            S_ = Gc[np.ix_(ix, ix)]
            nn = S_[-1, -1]
            sx = S_[:-2, -1]
            sy = S_[-2, -1]
            mu = sx / nn
            cov = S_[:-2, :-2] / nn - np.outer(mu, mu)
            sd = np.sqrt(np.clip(np.diag(cov), 0, None)) + 1e-9
            ZZ = nn * cov / np.outer(sd, sd)
            Zy = (S_[:-2, -2] - mu * sy) / sd
            b = np.linalg.solve(ZZ + ALPHA * np.eye(len(cols)), Zy)
            return sy / nn, mu, sd, b

        base_cols = np.arange(k0)
        variants = {"base": base_cols}
        for c in CANDS:
            variants[c] = np.r_[base_cols, np.arange(*rng_[c])]
            for k in range(N_PLACEBO):
                variants[f"{c}#p{k}"] = np.r_[base_cols, np.arange(*rng_[(c, k)])]

        recs = []
        last_fit = None
        for mi, m0 in enumerate(months):
            m1 = m0 + pd.offsets.MonthBegin(1)
            p0s = [p0 for p0 in ev_o if m0 <= idx[p0] < m1]
            if not p0s:
                continue
            fits = {v: solve(Gcum[mi], cols) for v, cols in variants.items()}
            last_fit = (mi, fits)
            for p0 in p0s:
                X0, S, y, a, hs, known = rows(z, p0, issued=True)
                De = np.nan_to_num(design(p0, X0, S))
                d = {"zone": z, "o": p0, "t": hs, "lead": hs - p0, "act": y, "known": known}
                for v, cols in variants.items():
                    b0, mu, sd, b = fits[v]
                    pr = a + b0 + ((De[:, cols] - mu) / sd) @ b
                    d[f"m:{v}"] = np.where(known & np.isfinite(y), y, pr)
                recs.append(pd.DataFrame(d))
            print(f"   {m0:%Y-%m}", flush=True)
        E = pd.concat(recs, ignore_index=True)
        E = E[np.isfinite(E.act) & ~E.known].reset_index(drop=True)

        # in-sample MAE of the last fit, on its training rows (unpublished
        # hours only, as scored)
        mi, fits = last_fit
        ins = {v: [0.0] for v in variants}
        for p0 in origins:
            X0, y, a, hs = TRX[p0]
            keep = (hs < cuts[mi]) & (hs > p0 + PUB) & np.isfinite(y) & np.isfinite(a)
            if not keep.any():
                continue
            D = np.nan_to_num(design(p0, X0, TRS[p0]))[keep]
            for v, cols in variants.items():
                b0, mu, sd, b = fits[v]
                ins[v][0] += float(np.abs(y[keep] - (a[keep] + b0 + ((D[:, cols] - mu) / sd) @ b)).sum())
        out["zones"][z] = {"_in_sample_abs": {v: s[0] for v, s in ins.items()}}
        out["zones"][z]["_E"] = E
        if z == "SE1":
            se1_preds = E
        del TRX, TRS, Gm, Gcum

    # ---- scoring ---------------------------------------------------------------
    def score_family(Ed: dict, mae_is: dict, label: str):
        """Ed: name -> frame with o, ts, act, base, cand, placebo cols; returns
        per-test results and Romano-Wolf p over the family."""
        resd, diffs = {}, {}
        for name, (D, isg) in Ed.items():
            ts = D["ts"]
            win = ts.dt.month.isin([11, 12, 1, 2]).values
            p90 = float(np.percentile(D["act"], 90))
            eo = np.sort(D["o"].unique())
            mid = eo[len(eo) // 2]
            segs = {"all": np.ones(len(D), bool), "winter": win, "top10": (D["act"] >= p90).values,
                    "half1": (D["o"] < mid).values, "half2": (D["o"] >= mid).values}
            eb = (D["base"] - D["act"]).abs()
            ec = (D["cand"] - D["act"]).abs()
            g = {s: float(100 * (1 - ec[m].sum() / eb[m].sum())) for s, m in segs.items()}
            dd = (eb - ec).groupby(D["o"]).sum()
            t = HS.sv.hac_t(dd.values)[1]
            mon = D["ts"].dt.tz_localize(None).dt.to_period("M")
            mg = (1 - ec.groupby(mon).sum() / eb.groupby(mon).sum())
            plac = [float(100 * (1 - (D[c] - D["act"]).abs().sum() / eb.sum()))
                    for c in D.columns if c.startswith("plac")]
            resd[name] = {"gain_pct": g, "dm_t": float(t), "is_gain_pct": isg,
                          "month_pos_share": float((mg > 0).mean()), "months": int(len(mg)),
                          "placebo_gain_pct": plac, "p90": p90}
            diffs[name] = dd
        Dd = pd.DataFrame(diffs).dropna()
        p_rw, _ = HS.romano_wolf(Dd)
        for name, r in resd.items():
            g = r["gain_pct"]
            crit = {"C1": g["all"] > 0 and r["dm_t"] >= 2,
                    "C2": p_rw[name] <= 0.05,
                    "C3": g["all"] > max(r["placebo_gain_pct"]),
                    "C4": g["half1"] > 0 and g["half2"] > 0 and r["month_pos_share"] >= 0.6,
                    "C5": g["winter"] >= -1 and g["top10"] >= -1,
                    "C6": r["is_gain_pct"] > 0 and g["all"] >= 0.5 * r["is_gain_pct"]}
            r["rw_p"] = p_rw[name]
            r["criteria"] = crit
            r["passes_c1_c6"] = all(crit.values())
            print(f"{label} {name:24s} all {g['all']:+6.2f} % t {r['dm_t']:+5.2f} | win {g['winter']:+6.2f} "
                  f"top {g['top10']:+6.2f} | halves {g['half1']:+5.2f}/{g['half2']:+5.2f} "
                  f"months+ {r['month_pos_share']:4.0%} | IS {r['is_gain_pct']:+5.2f} | "
                  f"plac max {max(r['placebo_gain_pct']):+5.2f} | RW p {p_rw[name]:.2f} | "
                  f"{''.join('1' if v else '.' for v in crit.values())}", flush=True)
        return resd

    print("\n== zone forecasts (vs the shipped neighbour model)", flush=True)
    fam = {}
    for z in zones:
        E = out["zones"][z]["_E"]
        ins = out["zones"][z].pop("_in_sample_abs")
        E["ts"] = idx[E["t"].values]
        out["zones"][z]["base_mae"] = float((E["m:base"] - E["act"]).abs().mean())
        for c in CANDS:
            D = pd.DataFrame({"o": E["o"], "ts": E["ts"], "act": E["act"],
                              "base": E["m:base"], "cand": E[f"m:{c}"]})
            for k in range(N_PLACEBO):
                D[f"plac{k}"] = E[f"m:{c}#p{k}"].values
            fam[f"{z}:{c}"] = (D, float(100 * (1 - ins[c] / ins["base"])))
    out["zone_tests"] = score_family(fam, None, "zone")

    # ---- FI through the shipped FI-SE1 term ----------------------------------
    if se1_preds is not None:
        print("\n== Finland through the FI-SE1 term (gate 15 / 10)", flush=True)
        R = pd.read_parquet(REPO / "studies/results/exp_weather_free_l1_nf_rows.parquet",
                            columns=["o", "t", "lead", "act", FI_BASE])
        # those rows index the frame of the store they were built on: align by price
        fi = df["fi"]
        sub = R.iloc[::97]
        off = None
        for k in range(-24 * 400, 24 * 30):
            tt = sub["t"].values + k
            ok = (tt >= 0) & (tt < n)
            if ok.sum() < 0.9 * len(sub):
                continue
            if np.nanmean(np.abs(fi.values[tt[ok]] - sub["act"].values[ok])) < 1e-6:
                off = k
                break
        assert off is not None, "FI recipe rows do not align with the store"
        R["o"] = R["o"] + off
        R["t"] = R["t"] + off
        S1 = se1_preds
        cols = [c for c in S1.columns if c.startswith("m:")]
        M = R.merge(S1[["o", "t"] + cols], on=["o", "t"]).reset_index(drop=True)
        M["ts"] = idx[M["t"].values]
        l = (M["lead"] / 168.0).values
        base = M[FI_BASE].values
        fmonths = pd.date_range(FI_FIT_FROM, M["ts"].max(), freq="MS")
        splits = []
        for m0 in fmonths:
            m1 = m0 + pd.offsets.MonthBegin(1)
            tr = np.asarray(M["ts"] < m0)
            ev = np.asarray((M["ts"] >= m0) & (M["ts"] < m1) & (idx[M["o"].values] >= m0))
            if ev.any():
                splits.append((tr, ev))

        def term(s1):
            d = s1 - base
            gt = 1.0 / (1.0 + np.exp(-np.clip((15 - (-d)) / 10.0, -50, 50)))
            X = np.column_stack([d * gt, d * gt * l])
            pred = np.full(len(M), np.nan)
            tgt = M["act"].values - base
            for tr, ev in splits:
                b = np.linalg.lstsq(X[tr], tgt[tr], rcond=None)[0]
                pred[ev] = base[ev] + X[ev] @ b
            tr_last = splits[-1][0]
            b = np.linalg.lstsq(X[tr_last], tgt[tr_last], rcond=None)[0]
            is_abs = float(np.abs(tgt[tr_last] - X[tr_last] @ b).sum())
            return pred, is_abs

        FI = {}
        for c in ["base"] + list(CANDS) + [f"{c}#p{k}" for c in CANDS for k in range(N_PLACEBO)]:
            FI[c] = term(M[f"m:{c}"].values)
        evm = np.isfinite(FI["base"][0])
        fam = {}
        for c in CANDS:
            D = pd.DataFrame({"o": M["o"][evm], "ts": M["ts"][evm], "act": M["act"][evm],
                              "base": FI["base"][0][evm], "cand": FI[c][0][evm]})
            for k in range(N_PLACEBO):
                D[f"plac{k}"] = FI[f"{c}#p{k}"][0][evm]
            fam[f"FI:{c}"] = (D.reset_index(drop=True), float(100 * (1 - FI[c][1] / FI["base"][1])))
        out["fi"] = {"base_mae_term_on": float(np.abs(FI["base"][0][evm] - M["act"].values[evm]).mean()),
                     "recipe_mae_term_off": float(np.abs(base[evm] - M["act"].values[evm]).mean()),
                     "origins": int(M["o"][evm].nunique()),
                     "eval": [str(M["ts"][evm].min()), str(M["ts"][evm].max())]}
        print(f"   FI MAE: recipe {out['fi']['recipe_mae_term_off']:.2f}, with the term "
              f"{out['fi']['base_mae_term_on']:.2f}", flush=True)
        out["fi_tests"] = score_family(fam, None, "FI  ")

    # ---- C7 note and summary ---------------------------------------------------
    for fam_name in ("zone_tests", "fi_tests"):
        surv = [k for k, r in out.get(fam_name, {}).items() if r["passes_c1_c6"]]
        out[f"{fam_name}_survivors_c1_c6"] = surv
        print(f"{fam_name}: survivors of C1-C6: {surv}", flush=True)
    out["c7_note"] = ("C7 (joint leave-one-out) is run only when two or more sources of one "
                      "family survive C1-C6.")
    for z in zones:
        out["zones"][z].pop("_E", None)
    out["new_information_fi"] = out.get("fi_tests_survivors_c1_c6", [])
    jp = args.out / f"exp_neighbour_sources{args.tag}.json"
    jp.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {jp}")


if __name__ == "__main__":
    main()
