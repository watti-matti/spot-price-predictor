"""Are Swedish prices badly forecast during Swedish nuclear outages, and
does that carry into the Finnish forecast?

Hypothesis (the user's): SPP's neighbour prices are simplified (the SE1 /
SE3 / EE terms are last week's deseasonalised price), so they are poor when
the Swedish supply changes. Better neighbour prices would improve FI.

Swedish nuclear (all in SE3) from the Nord Pool UMM messages, mapped to the
six reactors (Forsmark 1-3, Ringhals 3-4, Oskarshamn 3); generator-level
messages (G31/G32 ...) are summed within the reactor, unit-level ones take
the max, capped at the reactor's capacity.
  realised  every message as finally published (OUTCOME-defined, labelled)
  known     messages as known at the forecast origin (origin-known sections)

Neighbour price "forecasts" for each target hour, from each 06 UTC origin:
  lag168   price a week earlier (what SPP's L2 neighbour terms carry)
  held     same local hour of the latest published day
  model    SE1 / EE day-level forecast (exp_neighbour_price_model.py) +
           the held hourly shape
FI: the v2.21 recipe forecast from the harness rows, and the mixture bound
with ACTUAL neighbour prices (exp_price_mixture_bound.py; ORACLE).

Run: python studies/diag_se_nuclear_outages.py COUPLING_PROBS_PARQUET
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "studies"))
sys.path.insert(0, str(REPO))
import exp_weather_free_l1 as W  # noqa: E402
from src import umm_history as UM  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REACTOR_MW = {"F1": 1120, "F2": 1121, "F3": 1172, "R3": 1074, "R4": 1134, "O3": 1400}
GENERATOR = {"g31": "R3", "g32": "R3", "g41": "R4", "g42": "R4", "forsmarkblock1g11": "F1"}
UNIT = {"forsmarkblock1": "F1", "forsmarkblock2": "F2", "forsmarkblock3": "F3",
        "ringhalsblock3": "R3", "ringhalsblock4": "R4", "ringhals4": "R4",
        "oskarshamn3": "O3", "g3": "O3"}
RROWS = REPO / "studies" / "results" / "exp_weather_free_l1_nf_rows.parquet"
NFROWS = REPO / "studies" / "results" / "exp_neighbour_price_model_from2023_rows.parquet"
BASE = "WN+gate_cap_s9_dtl_b3_nwc|P"


def se_out_gw(msgs: pd.DataFrame, hours: pd.DatetimeIndex) -> np.ndarray:
    """Unavailable Swedish nuclear (GW) at each hour from the given messages."""
    m = msgs[msgs["area"] == "SE3"].copy()
    key = m["unit"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    out = np.zeros(len(hours))
    for r, cap in REACTOR_MW.items():
        unit_names = [k for k, v in UNIT.items() if v == r]
        gen_names = [k for k, v in GENERATOR.items() if v == r]
        uv = UM.unavailable_mw(m[key.isin(unit_names)].assign(unit=r), hours, "SE3")
        gv = np.zeros(len(hours))
        for g in gen_names:
            gv += UM.unavailable_mw(m[key == g].assign(unit=g), hours, "SE3")
        out += np.minimum(np.maximum(uv, gv), cap)
    return out / 1000


def main() -> None:
    probs_path = Path(sys.argv[1])
    st = REPO / "data_store"
    df = W.load_frame(st)
    idx = df.index
    P = pd.read_parquet(st / "market_prices.parquet")
    P.index = pd.DatetimeIndex(P.index)
    P = (P.tz_localize("UTC") if P.index.tz is None else P.tz_convert("UTC")).resample("h").mean().reindex(idx)
    umm = pd.read_parquet(st / "market_umm_nuclear.parquet")
    keys = set(umm[umm.area == "SE3"]["unit"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True))
    unmapped = keys - set(UNIT) - set(GENERATOR)
    if unmapped:
        raise SystemExit(f"unmapped SE3 units: {unmapped}")
    final = UM.as_known_at(umm, idx[-1])
    out_real = se_out_gw(final, idx)
    print(f"SE nuclear out (realised): mean {out_real.mean():.2f} GW, "
          f"share of hours >= 1 GW {np.mean(out_real >= 1):.0%}, >= 2 GW {np.mean(out_real >= 2):.0%}")
    yr = pd.Series(out_real, index=idx).resample("QS").mean()
    print("quarterly mean GW: " + "  ".join(f"{t:%Y-Q}{(t.month - 1) // 3 + 1} {v:.1f}" for t, v in yr.items()))

    R = pd.read_parquet(RROWS)[["o", "t", "lead", "act", BASE]]
    C = pd.read_parquet(probs_path)
    t, o = R["t"].values, R["o"].values
    loc = idx.tz_convert("Europe/Helsinki")
    dcode = pd.factorize(loc.strftime("%Y-%m-%d"))[0]
    dstr = pd.Index(pd.unique(loc.strftime("%Y-%m-%d")))
    first = np.r_[0, np.flatnonzero(np.diff(dcode)) + 1]
    src = np.minimum(dcode[t] - 1, dcode[o])
    pos_held = first[src] + np.minimum(t - first[dcode[t]], 23)
    published = (t - 168) <= o + W.PUBLISHED_AHEAD_H

    def daymean(v):
        ok = np.isfinite(v)
        s = np.bincount(dcode[ok], weights=v[ok], minlength=dcode.max() + 1)
        c = np.bincount(dcode[ok], minlength=dcode.max() + 1)
        return np.where(c >= 20, s / np.maximum(c, 1), np.nan)

    NF = pd.read_parquet(NFROWS)
    fc = {}
    for Z in ("SE1", "EE"):
        m = NF[NF.zone == Z]
        fc[Z] = dict(zip(zip(dstr.get_indexer(m.d0_date), dstr.get_indexer(m.D_date)), m.lvl))

    F = {}
    for Z in ("SE1", "SE3", "EE"):
        v = P[Z].values
        held = v[pos_held]
        F[(Z, "lag168")] = np.where(published, v[t - 168], held)
        F[(Z, "held")] = held
        if Z in fc:
            dm = daymean(v)
            lv = np.array([dm[d] if d <= do else fc[Z].get((do, d), np.nan)
                           for d, do in zip(dcode[t], dcode[o])])
            F[(Z, "model")] = np.where(np.isfinite(lv), held - dm[src] + lv, held)
    act = {Z: P[Z].values[t] for Z in ("SE1", "SE3", "EE")}

    # sections
    sec = {}
    out_t = out_real[t]
    out_o = out_real[o]
    sec["SE out < 1 GW (realised)"] = out_t < 1
    sec["SE out 1-2 GW (realised)"] = (out_t >= 1) & (out_t < 2)
    sec["SE out >= 2 GW (realised)"] = out_t >= 2
    sec["outage started after origin (realised, >= +1 GW)"] = (out_t - out_o) >= 1
    sec["outage ended after origin (realised, <= -1 GW)"] = (out_t - out_o) <= -1
    # origin-known: the schedule as known at the origin announces a change
    k_change = np.full(len(R), np.nan)
    for oo in np.unique(o):
        sel = o == oo
        kn = UM.as_known_at(umm, idx[oo])
        hh = idx[np.r_[oo, t[sel]]]
        u = se_out_gw(kn, hh)
        k_change[sel] = u[1:] - u[0]
    sec["known at origin: outage starts (>= +1 GW)"] = k_change >= 1
    sec["known at origin: outage ends (<= -1 GW)"] = k_change <= -1
    sec["known at origin: no change"] = np.abs(k_change) < 1

    # FI: recipe, and the mixture with ACTUAL neighbours (ORACLE bound)
    M = R.merge(C, on=["o", "t"], how="left")
    pi = M[["p_full_SE1", "p_full_EE", "p_full_OWN"]].values
    has_pi = np.isfinite(pi).all(1)
    fi_mix_oracle = pi[:, 0] * act["SE1"] + pi[:, 1] * act["EE"] + pi[:, 2] * R[BASE].values
    fi_mix_model = pi[:, 0] * F[("SE1", "model")] + pi[:, 1] * F[("EE", "model")] + pi[:, 2] * R[BASE].values
    fi_err = np.abs(R[BASE].values - R["act"].values)

    res = {"sections": {}}
    print("\nMAE (EUR/MWh) per section. Neighbour columns: forecast error of that zone's price;"
          "\nFI columns on the hours that have coupling probabilities (2025-07 ..).")
    hdr = (f"{'section':50s} {'hours':>7s} {'SE3 act':>7s} | {'SE3 lag168':>10s} {'SE3 held':>8s} | "
           f"{'SE1 lag168':>10s} {'SE1 held':>8s} {'SE1 model':>9s} | {'EE lag168':>9s} {'EE model':>8s} | "
           f"{'FI recipe':>9s} {'FI mix(model)':>13s} {'FI mix(ORACLE)':>14s}")
    print(hdr)
    for name, msk in sec.items():
        msk = msk & np.isfinite(act["SE3"])
        if msk.sum() < 200:
            continue
        e = {k: float(np.nanmean(np.abs(v[msk] - act[k[0]][msk]))) for k, v in F.items()}
        mp = msk & has_pi
        row = {"hours": int(msk.sum()), "se3_mean": float(np.nanmean(act["SE3"][msk])),
               **{f"{k[0]}_{k[1]}": v for k, v in e.items()},
               "fi_hours": int(mp.sum()),
               "fi_recipe": float(np.mean(fi_err[mp])) if mp.any() else None,
               "fi_mix_model": float(np.mean(np.abs(fi_mix_model[mp] - R["act"].values[mp]))) if mp.any() else None,
               "fi_mix_oracle": float(np.mean(np.abs(fi_mix_oracle[mp] - R["act"].values[mp]))) if mp.any() else None}
        res["sections"][name] = row
        fr = (f"{row['fi_recipe']:9.1f} {row['fi_mix_model']:13.1f} {row['fi_mix_oracle']:14.1f}"
              if mp.sum() >= 200 else f"{'(few)':>9s}")
        print(f"{name:50s} {row['hours']:7d} {row['se3_mean']:7.1f} | {e[('SE3', 'lag168')]:10.1f} "
              f"{e[('SE3', 'held')]:8.1f} | {e[('SE1', 'lag168')]:10.1f} {e[('SE1', 'held')]:8.1f} "
              f"{e[('SE1', 'model')]:9.1f} | {e[('EE', 'lag168')]:9.1f} {e[('EE', 'model')]:8.1f} | {fr}")
    # does the FI error follow the neighbour error?
    ok = has_pi & np.isfinite(F[("SE1", "lag168")]) & np.isfinite(act["SE1"])
    e_fi = (R[BASE].values - R["act"].values)[ok]
    for Z in ("SE1", "SE3", "EE"):
        e_n = (F[(Z, "lag168")] - act[Z])[ok]
        res[f"corr_fi_err_vs_{Z}_lag168_err"] = float(np.corrcoef(e_fi, e_n)[0, 1])
    print("\ncorrelation of FI recipe error with the neighbour lag-168 error: "
          + ", ".join(f"{Z} {res[f'corr_fi_err_vs_{Z}_lag168_err']:+.2f}" for Z in ("SE1", "SE3", "EE")))
    p = REPO / "studies" / "results" / "diag_se_nuclear_outages.json"
    p.write_text(json.dumps(res, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
