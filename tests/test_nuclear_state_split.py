"""The nuclear gate must fire on nuclear, not on expensive hours.

`studies/exp_nuclear_state_split.py` scores the shipped model three ways
on one holdout — the measured deficit, no deficit, and a deliberately
wrong constant deficit — and splits the result by what the fleet was
actually doing at each origin. These tests assert the two invariants
that distinguish a working mechanism from a fitted correlation:

  inert when whole  with the fleet available the gate must change
                    nothing, so suppressing the deficit must not change
                    the error
  helps when short  with the fleet short it must beat the suppressed arm

AGGREGATE MAE CANNOT SEE EITHER FAILURE, which is why these are tests
rather than a line in a report. The "whole" state is ~17 % of hours, so
a gate that began firing spuriously after a refit would cost 1-2 % on
the aggregate — lost in the noise — while costing 10 %+ in that regime,
on exactly the well-supplied days when a battery should be charging.

The tests read the study's JSON and SKIP when it is absent: the study
needs a populated data store and takes minutes, so it is not run as part
of the suite. Regenerate with

    python studies/exp_nuclear_state_split.py --gen <label> [--data-dir D]

A note on what is NOT asserted. The study also reports a `nuc=const`
arm, and on the 2026-11 holdout that wrong input scored BETTER than the
truth in the whole state (54.29 against 69.43). That is a real finding
about a missing regional-scarcity term, not a property the model should
satisfy, so it is left to the report.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULT = REPO / "studies" / "results" / "exp_nuclear_state_split.json"

# The gate's contribution is `deficit x coef x sigma(...)`, so in the
# whole state (deficit < 0.3 GW) it cannot exceed a few EUR/MWh. Anything
# above this tolerance means it is firing when it should not.
INERT_TOL_EUR = 0.25
# Minimum hours before a state's numbers are worth asserting on.
MIN_HOURS = 200


def _result() -> dict:
    if not RESULT.exists():
        pytest.skip("run studies/exp_nuclear_state_split.py first")
    return json.loads(RESULT.read_text(encoding="utf-8"))


def _state(res: dict, prefix: str) -> dict | None:
    for name, rec in (res.get("by_state") or {}).items():
        if name.startswith(prefix):
            return rec
    return None


def test_study_output_is_well_formed():
    res = _result()
    assert res.get("artifact_version"), "no artifact version recorded"
    assert res.get("hours", 0) > 0
    for arm in ("nuc=real", "nuc=0", "nuc=const"):
        assert arm in (res.get("overall") or {}), f"missing arm {arm}"


def test_gate_is_inert_when_the_fleet_is_whole():
    """Fleet available -> suppressing the deficit must change nothing.

    If this fails the term is contributing where it has no signal, which
    means it is acting as a price-level offset. That is the failure mode
    a flat per-GW nuclear term already showed: outages are scheduled into
    cheap periods, so a deficit correlates with price in ways that have
    nothing to do with scarcity.
    """
    res = _result()
    st = _state(res, "whole")
    if st is None or st.get("hours", 0) < MIN_HOURS:
        pytest.skip("no sufficiently populated whole-fleet state")
    real, zero = st["mae"]["nuc=real"], st["mae"]["nuc=0"]
    assert abs(real - zero) <= INERT_TOL_EUR, (
        f"the gate is NOT inert with the fleet whole: MAE {real:.3f} with "
        f"the measured deficit against {zero:.3f} with it suppressed "
        f"({abs(real - zero):.3f} > {INERT_TOL_EUR} EUR/MWh). The term is "
        f"firing where it has no signal, so it is behaving as a price "
        f"level rather than as nuclear availability."
    )


def test_gate_helps_when_the_fleet_is_short():
    """Fleet short -> the measured deficit must beat the suppressed arm.

    If this fails the term has stopped paying for the complexity and the
    calibrator reset it costs on every refit.
    """
    res = _result()
    st = _state(res, "short")
    if st is None or st.get("hours", 0) < MIN_HOURS:
        pytest.skip("no sufficiently populated short-fleet state")
    real, zero = st["mae"]["nuc=real"], st["mae"]["nuc=0"]
    assert real < zero, (
        f"the gate does not help with the fleet short: MAE {real:.3f} "
        f"with the measured deficit against {zero:.3f} with it "
        f"suppressed. The term is not earning its place."
    )


def test_the_gain_when_short_is_concentrated_in_expensive_hours():
    """The term exists for scarcity pricing, so its gain should show in
    the hours above 200 EUR/MWh and not only in the bulk."""
    res = _result()
    st = _state(res, "short")
    if st is None or st.get("hours_above_200", 0) < 50:
        pytest.skip("too few expensive hours in the short-fleet state")
    hi = st.get("mae_above_200") or {}
    real, zero = hi.get("nuc=real"), hi.get("nuc=0")
    if real is None or zero is None:
        pytest.skip("no >200 EUR/MWh breakdown recorded")
    assert real < zero, (
        f"with the fleet short, the term does not improve hours above "
        f"200 EUR/MWh: {real:.1f} against {zero:.1f}. A scarcity term "
        f"that helps only the bulk is not doing its job."
    )


def test_a_reported_t_statistic_rests_on_enough_origins():
    """A 170 h horizon means one origin supplies ~170 of a state's hours,
    so a state can hold many hours and few origins. The study withholds
    the t where origins are too few; this pins that it keeps doing so —
    an early run printed t +38.93 on five origins."""
    res = _result()
    for state, arms in (res.get("dm") or {}).items():
        for arm, rec in arms.items():
            if rec.get("t") is not None:
                assert rec.get("origins", 0) >= 8, (
                    f"{state}/{arm} reports t={rec['t']} on only "
                    f"{rec.get('origins')} origins"
                )
