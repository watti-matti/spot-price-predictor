"""v2.22.0 SE1 term: coordinator wiring.

coordinator.py needs a running Home Assistant to import, so the wiring is
checked at the source level (as tests/test_known_window.py does), and the
logic it calls is tested directly: known_prices.shown_forecast, se1_term,
se1_shadow, pipeline.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"
COORD = (CC / "coordinator.py").read_text(encoding="utf-8")

_spec = importlib.util.spec_from_file_location("_kp_se1", CC / "known_prices.py")
kp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kp)

CURRENT = {"spot_eur_mwh": 60.0, "P5_eur_mwh": 20.0, "se1_eur_mwh": 70.0, "se1_weight": 0.5,
           "fi_with_se1_eur_mwh": 65.0, "fi_without_se1_eur_mwh": 60.0}


# ── published hours show the SE1 fields only as issued ────────────────

def test_published_hour_with_issued_entry_shows_the_issued_se1_values():
    kept = {"spot_eur_mwh": 50.0, "P5_eur_mwh": 10.0, "se1_eur_mwh": 40.0, "se1_weight": 0.7,
            "fi_with_se1_eur_mwh": 43.0, "fi_without_se1_eur_mwh": 50.0, "issued_at": "t"}
    fc, issued = kp.shown_forecast(CURRENT, kept)
    assert issued and fc["spot_eur_mwh"] == 50.0 and fc["se1_eur_mwh"] == 40.0
    assert fc["fi_with_se1_eur_mwh"] == 43.0 and "issued_at" not in fc


def test_published_hour_issued_before_the_term_shows_no_se1_values():
    kept = {"spot_eur_mwh": 50.0, "P5_eur_mwh": 10.0, "issued_at": "t"}     # v2.21 entry
    fc, issued = kp.shown_forecast(CURRENT, kept)
    assert issued and fc["spot_eur_mwh"] == 50.0
    assert not set(kp.SE1_FIELDS) & set(fc)


def test_published_hour_without_issued_entry_is_recomputed_without_se1():
    fc, issued = kp.shown_forecast(CURRENT, None)
    assert not issued and fc["spot_eur_mwh"] == 60.0
    assert not set(kp.SE1_FIELDS) & set(fc)


# ── source guards ───────────────────────────────────────────────────

def test_term_is_fed_to_the_pipeline_and_falls_back_to_off():
    assert "se1_eur_mwh=se1_fc, lead_h=se1_lead," in COORD
    assert 'if self._pipeline.se1_mode != "off":' in COORD
    assert 'return None, None, reason' in COORD                       # missing input: term off
    assert '_LOGGER.warning("SE1 term inputs unavailable: %s", err)' in COORD


def test_se2_does_not_reach_the_old_neighbour_inputs():
    assert 'neighbor = {k: v for k, v in nb_all.items() if k != "se2"}' in COORD


def test_rows_use_shown_forecast_and_write_se1_fields():
    assert "fc, was_issued = _kp.shown_forecast(current, kept)" in COORD
    assert "current.update({k: float(out[k][i]) for k in _kp.SE1_FIELDS})" in COORD
    assert "for k in _kp.SE1_FIELDS:" in COORD


def test_shadow_score_records_without_and_with_the_term():
    assert 'out["fi_without_se1_eur_mwh"], out["fi_with_se1_eur_mwh"], published)' in COORD
    assert "self._se1_shadow.reconcile(published)" in COORD
    assert '"pipeline_se1_score": (self._se1_shadow.summary()' in COORD


def test_pipeline_gets_the_configured_mode():
    assert "se1_mode=self.se1_mode)" in COORD
    assert "self.se1_mode = entry.data.get(CONF_SE1_TERM, DEFAULT_SE1_TERM)" in COORD


def test_the_term_is_on_unless_another_value_was_saved():
    import ast
    from types import SimpleNamespace
    const = {n.targets[0].id: n.value.value
             for n in ast.parse((CC / "const.py").read_text(encoding="utf-8")).body
             if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
    line = next(ln.split("=", 1)[1].strip() for ln in COORD.splitlines()
                if ln.strip().startswith("self.se1_mode ="))

    def mode(data):
        return eval(line, {**const, "entry": SimpleNamespace(data=data)})
    assert mode({}) == "on"
    for saved in ("off", "shadow", "on"):
        assert mode({"se1_term": saved}) == saved
