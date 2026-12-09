"""Window and threshold for the hourly fan drift monitor (v2.22.3).

Since v2.22.3 RefitMonitor watches the MEASURED share of hours inside the
0.9 fan band instead of the adaptive level 1 - effective_alpha. This
simulation picks the outcome window for that share and checks that the
monitor's 5 pp / 336 h rule still behaves on it.

Synthetic, not the live store: errors are AR(1) with phi = 0.92 (the
measured lag-1 autocorrelation of hourly errors) and Student-t(4)
innovations, with a +-40 % intraday scale cycle, run through the real
DtACI (0.9 target, 720-score window) for two years per run.
  calm  : 8 runs, stationary
  shift : 3 runs, error scale x3 for days 300-330
  creep : 3 runs, error scale grows 1x -> 3x over the second year
Each run records every warm hit/miss; the share is then taken over
W in {168, 336, 720, 1440} hours (reported once 168 outcomes exist) and
fed to the monitor rule. The adaptive level is fed to the same rule for
comparison.

    python studies/fan_drift_monitor_sim.py      (~20 s on 7 cores)

Writes studies/results/fan_drift_monitor_sim.json.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "custom_components" / "spot_price_predictor"))
import dtaci as D  # noqa: E402

HOURS = 24 * 365 * 2
WINDOWS = (168, 336, 720, 1440)
OUT = REPO / "studies" / "results" / "fan_drift_monitor_sim.json"


def _run(args):
    seed, scenario = args
    rng = np.random.default_rng(seed)
    e = np.zeros(HOURS)
    eps = rng.standard_t(4, HOURS)
    for t in range(1, HOURS):
        e[t] = 0.92 * e[t - 1] + eps[t]
    t_idx = np.arange(HOURS)
    scale = 10 * (1 + 0.4 * np.sin(2 * np.pi * (t_idx % 24) / 24))
    if scenario == "shift":
        scale = scale * np.where((t_idx >= 300 * 24) & (t_idx < 330 * 24),
                                 3.0, 1.0)
    if scenario == "creep":
        half = HOURS // 2
        scale = scale * np.where(t_idx > half,
                                 1 + 2 * (t_idx - half) / half, 1.0)
    inst = D.DtACI(target_coverage=0.9, window=720, min_warmup=24,
                   realised_window=10 ** 7)
    level = np.empty(HOURS)
    for t in range(HOURS):
        inst.update(50.0, 50.0 + scale[t] * e[t])
        level[t] = inst.effective_coverage
    return scenario, np.array(inst.hits), level


def _rolling_share(h, w, min_n=168):
    c = np.concatenate([[0.0], np.cumsum(h)])
    t = np.arange(len(h))
    n = np.minimum(t + 1, w)
    share = (c[t + 1] - c[t + 1 - n]) / n
    share[n < min(min_n, w)] = np.nan
    return share


def _monitor(x, drift=0.05, pers=336, clear=None):
    """RefitMonitor.observe rule; `clear` < drift adds a hysteresis band."""
    clear = drift if clear is None else clear
    cons, flag, alarms, flagged = 0, False, 0, 0
    for v in x:
        if np.isnan(v):
            continue
        d = abs(v - 0.9)
        if d > drift:
            cons += 1
            if cons >= pers and not flag:
                flag, alarms = True, alarms + 1
        elif d <= clear:
            cons, flag = 0, False
        flagged += flag
    return alarms, flagged


def main() -> None:
    jobs = ([(s, "calm") for s in range(8)]
            + [(100 + s, "shift") for s in range(3)]
            + [(200 + s, "creep") for s in range(3)])
    with Pool(7) as p:
        res = p.map(_run, jobs)
    out = {}
    for scen in ("calm", "shift", "creep"):
        rs = [(h, lv) for s, h, lv in res if s == scen]
        o = {"runs": len(rs), "years_per_run": HOURS / 8760,
             "overall_realised": float(np.mean([h.mean() for h, _ in rs]))}
        a = [_monitor(lv) for _, lv in rs]
        o["adaptive_level"] = {
            "sd": float(np.mean([lv.std() for _, lv in rs])),
            "alarms": [x[0] for x in a]}
        for w in WINDOWS:
            sh = [_rolling_share(h, w) for h, _ in rs]
            a = [_monitor(s) for s in sh]
            b = [_monitor(s, clear=0.025) for s in sh]
            o[f"W{w}"] = {
                "sd": float(np.mean([np.nanstd(s) for s in sh])),
                "share_hours_beyond_5pp": float(np.mean(
                    [np.nanmean(np.abs(s - 0.9) > 0.05) for s in sh])),
                "min_share": float(np.mean([np.nanmin(s) for s in sh])),
                "alarms": [x[0] for x in a],
                "alarms_with_hysteresis": [x[0] for x in b],
                "flagged_hours": [x[1] for x in a]}
        out[scen] = o
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for scen, o in out.items():
        print(scen, json.dumps({k: (v["alarms"] if isinstance(v, dict) else v)
                                for k, v in o.items()}))


if __name__ == "__main__":
    main()
