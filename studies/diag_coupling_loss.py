"""Step 3: where does the FI coupling lose the neighbour-model gain?

Reads two exp_price_mixture_fit rows files (same rows, different neighbour
forecasts) and splits the FI error into the coupling-state part and the
neighbour-price part.

ORACLE (labelled, measurement only): the realised coupling state y of each hour
is used to pick which forecast Finland "should" have followed. Never a model
input.

  recipe          P_OWN, the v2.21 recipe
  state-oracle    P_y: P_SE1 if FI = SE1, P_EE if FI = EE, else the recipe
  mix_fit         the fitted mixture (honest)
and, by realised state, the error of each candidate forecast.

Run: python studies/diag_coupling_loss.py ROWS_A ROWS_B [labels]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
BASE = "WN+gate_cap_s9_dtl_b3_nwc|P"
P90 = 123.5
STATES = ("SE1", "EE", "OWN")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def summarise(S: pd.DataFrame) -> dict:
    y = S.act.values
    P = np.column_stack([S.P_SE1, S.P_EE, S[BASE]])
    oracle = P[np.arange(len(S)), S.y.values.astype(int)]
    win = np.isin(pd.DatetimeIndex(S.ts).month, [11, 12, 1, 2])
    segs = {"all": np.ones(len(S), bool), "winter": win, "top-10 %": y >= P90}
    out = {"segments": {}, "by_state": {}}
    for s, m in segs.items():
        out["segments"][s] = {a: float(np.abs(v - y)[m].mean()) for a, v in
                              (("recipe", S[BASE].values), ("state_oracle", oracle),
                               ("mix_fit", S.mix_fit.values))}
    for k, st in enumerate(STATES):
        m = S.y.values == k
        out["by_state"][st] = {"share": float(m.mean()),
                               "P_SE1": float(np.abs(S.P_SE1.values - y)[m].mean()),
                               "P_EE": float(np.abs(S.P_EE.values - y)[m].mean()),
                               "recipe": float(np.abs(S[BASE].values - y)[m].mean()),
                               "mix_fit": float(np.abs(S.mix_fit.values - y)[m].mean()),
                               "pi_true_mean": float(S[f"pi_{st}"].values[m].mean())
                               if f"pi_{st}" in S else None}
    return out


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:3]]
    labels = sys.argv[3:5] if len(sys.argv) > 4 else [p.stem for p in paths]
    res = {}
    for p, lab in zip(paths, labels):
        S = pd.read_parquet(p)
        if "ts" not in S:
            sys.path.insert(0, str(REPO / "studies"))
            import exp_weather_free_l1 as W
            S["ts"] = W.load_frame(REPO / "data_store").index[S.t.values]
        res[lab] = summarise(S)
    print(f"{'':28s}" + "".join(f"{l:>26s}" for l in labels))
    for s in ("all", "winter", "top-10 %"):
        for a in ("recipe", "state_oracle", "mix_fit"):
            print(f"{s + ' / ' + a:28s}" + "".join(f"{res[l]['segments'][s][a]:26.2f}" for l in labels))
    print("\nMAE by realised coupling state (ORACLE label)")
    for st in STATES:
        for a in ("share", "P_SE1", "P_EE", "recipe", "mix_fit"):
            print(f"{st + ' / ' + a:28s}" + "".join(f"{res[l]['by_state'][st][a]:26.3f}" for l in labels))
    out = REPO / "studies/results/diag_coupling_loss.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
