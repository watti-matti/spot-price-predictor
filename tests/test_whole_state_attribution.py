"""The blend and the day-type profiles must keep earning their place.

`studies/exp_whole_state_attribution.py` asked which of v2.20.0's three
changes lost the whole-fleet state, and cleared two of them: suppressing
`intraday_blend` or flattening `P_hour_dt` makes that state WORSE, not
better. The cause was the weather-free handover, and v2.21.0's
neighbour-wind features closed it.

These tests pin the cleared verdict, because it is the kind of thing a
refit can quietly invert. The shape machinery is fitted on the price
level and on day type; if a later refit left the blend firing against
the regime it was meant to help, aggregate MAE would barely move while
the model would be actively worse on the expensive, cold days a battery
most needs right.

The tests read the study's JSON and SKIP when it is absent: the study
needs a populated data store and takes minutes. Regenerate with

    python studies/exp_whole_state_attribution.py

What is NOT asserted: anything from Part C. Its cold hours are a single
five-day weather event, so the cold knot is a direction to fit on the
full history, not a property the model should satisfy. It is left to
`studies/results/whole_state_attribution.md`.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULT = REPO / "studies" / "results" / "exp_whole_state_attribution.json"

# Minimum hours before a state's numbers are worth asserting on.
MIN_HOURS = 200
# An ablation may land this far ahead of the shipped model before it
# counts as evidence the component is hurting. Both ablations are
# strictly worse everywhere today (the closest is -0.61 %), so this is
# slack for refit noise, not a tolerance the current model needs.
ABLATION_SLACK_PCT = 1.0


def _result() -> dict:
    if not RESULT.exists():
        pytest.skip("run studies/exp_whole_state_attribution.py first")
    return json.loads(RESULT.read_text(encoding="utf-8"))


def test_study_output_is_well_formed():
    res = _result()
    assert res.get("hours", 0) > 0
    assert res.get("origins", 0) >= 10
    assert res.get("baseline_ref")
    for arm in ("baseline", "shipped", "no-blend", "flat-dt"):
        assert arm in (res["by_state"].get("all") or {}), f"missing {arm}"


@pytest.mark.parametrize("ablation", ["no-blend", "flat-dt"])
@pytest.mark.parametrize("state", ["whole", "short", "all"])
def test_the_shape_machinery_is_not_hurting(state, ablation):
    """Removing a shape component must not improve the forecast.

    `vs_ship_pct` is positive when the ablation BEATS the shipped model,
    so a positive value means the component is costing us accuracy in
    that regime.
    """
    res = _result()
    st = (res.get("by_state") or {}).get(state)
    if st is None or st.get("hours", 0) < MIN_HOURS:
        pytest.skip(f"no sufficiently populated {state} state")
    gain = st[ablation]["vs_ship_pct"]
    assert gain <= ABLATION_SLACK_PCT, (
        f"removing {ablation} improves the {state} state by {gain:+.2f} % "
        f"(MAE {st[ablation]['mae']:.2f} against {st['shipped']['mae']:.2f}). "
        f"That component is no longer earning its place there — see "
        f"studies/results/whole_state_attribution.md, which cleared both "
        f"of exactly this charge."
    )


def test_the_whole_fleet_state_has_not_regressed_against_the_baseline():
    """The whole state is where the nuclear gate is inert, so nothing
    masks a structural loss. v2.20.0 was 11.1 % behind the old baseline
    here and v2.21.0's neighbour wind brought it to +0.4 %; this pins
    that it does not slide back."""
    res = _result()
    st = (res.get("by_state") or {}).get("whole")
    if st is None or st.get("hours", 0) < MIN_HOURS:
        pytest.skip("no sufficiently populated whole-fleet state")
    pct = st["shipped"]["vs_base_pct"]
    assert pct > -5.0, (
        f"the shipped model is {-pct:.1f} % behind the {res['baseline_ref']} "
        f"baseline with the fleet whole (MAE {st['shipped']['mae']:.2f} "
        f"against {st['baseline']['mae']:.2f}). The gate is inert in this "
        f"state, so this is a structural loss, not a calibration one — "
        f"check the weather-free handover in Part B before shipping."
    )
