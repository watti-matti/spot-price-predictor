"""The hedged source-value study (studies/exp_source_hedge.py).

1. The Romano-Wolf step-down controls the family-wise error: a real effect
   is found, pure-noise columns are not.
2. Study-backed (skips without the JSON): the pure-noise control never
   passes the hedge criteria, and the 2026-12-09 finding holds - no
   candidate source adds new information to the current model.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "studies" / "results"


def _study():
    spec = importlib.util.spec_from_file_location("hedge", REPO / "studies" / "exp_source_hedge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_romano_wolf_finds_real_effect_and_rejects_noise():
    hs = _study()
    rng = np.random.default_rng(0)
    n = 400
    cols = {f"noise{j}": rng.standard_normal(n) for j in range(10)}
    cols["real"] = rng.standard_normal(n) + 0.4
    p, _ = hs.romano_wolf(pd.DataFrame(cols), draws=500)
    assert p["real"] <= 0.05
    assert min(p[f"noise{j}"] for j in range(10)) > 0.05


def test_romano_wolf_p_values_are_monotone_in_t():
    hs = _study()
    rng = np.random.default_rng(1)
    D = pd.DataFrame({f"c{j}": rng.standard_normal(300) + 0.05 * j for j in range(6)})
    p, t = hs.romano_wolf(D, draws=300)
    order = sorted(t, key=t.get, reverse=True)
    assert all(p[a] <= p[b] for a, b in zip(order, order[1:]))


@pytest.mark.parametrize("name", ["exp_source_hedge_on", "exp_source_hedge_off",
                                  "exp_source_hedge_off_longtrain", "exp_source_hedge_off_longeval"])
def test_noise_control_fails_and_no_source_passes(name):
    path = RES / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path.name} absent (run studies/exp_source_hedge.py)")
    r = json.loads(path.read_text())
    for form in ("linear", "smooth"):
        assert not r["candidates"]["control_noise"][form]["passes_c1_c6"]
    assert r["new_information"] == []


def test_no_source_helps_as_a_neighbour_model_input():
    """Step 5b: sources as inputs to the SE1 / SE3 / EE models, and through
    the FI-SE1 term to Finland. Noise never passes; no source passes."""
    path = RES / "exp_neighbour_sources.json"
    if not path.exists():
        pytest.skip("exp_neighbour_sources.json absent (run studies/exp_neighbour_sources.py)")
    r = json.loads(path.read_text())
    for fam in ("zone_tests", "fi_tests"):
        for name, t in r[fam].items():
            if name.endswith(":noise"):
                assert not t["passes_c1_c6"]
        assert r[f"{fam}_survivors_c1_c6"] == []
    # the term with the shipped SE1 model still beats the recipe alone
    assert r["fi"]["base_mae_term_on"] < r["fi"]["recipe_mae_term_off"]
