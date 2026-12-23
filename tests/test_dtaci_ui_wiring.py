"""Wiring tests for the DtACI UI integration (Phase B v2 deployment).

These tests don't spin up a real Home Assistant — they exercise the
integration helpers and bundle reconciliation flow with synthetic data
to confirm:

* `dtaci_integration.attach_dk_intervals` produces the four band fields
  on a forecast entry once the bundle is warmed up.
* The bundle's `diagnostics()` output has the structure the Lovelace
  card consumes (zones[fi].per_k.cheap[k] / per_k.peak[k] with the
  expected scalar keys).
* Reconciliation flow: feeding (forecast, actual) D(i) pairs increases
  `n_updates` and eventually warms each instance.
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
import tempfile
from pathlib import Path

import pytest


_PKG = Path(__file__).parent.parent / "custom_components" / "spot_price_predictor"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_load("custom_components.spot_price_predictor.bias_corrector",
      _PKG / "bias_corrector.py")
_load("custom_components.spot_price_predictor.dtaci",
      _PKG / "dtaci.py")
calibration_store = _load(
    "custom_components.spot_price_predictor.calibration_store",
    _PKG / "calibration_store.py")
dk_dtaci = _load("custom_components.spot_price_predictor.dk_dtaci",
                 _PKG / "dk_dtaci.py")
integration = _load(
    "custom_components.spot_price_predictor.dtaci_integration",
    _PKG / "dtaci_integration.py",
)
DkDtACIBundle = dk_dtaci.DkDtACIBundle


def _synth_dk(rng: random.Random, base: float = 0.10):
    """Synthetic (cheap[24], peak[24]) for one day in EUR/kWh range."""
    prices = sorted([rng.gauss(base, 0.04) for _ in range(24)])
    cheap = []; peak = []
    sum_lo = sum_hi = 0.0
    desc = list(reversed(prices))
    for k in range(24):
        sum_lo += prices[k]; sum_hi += desc[k]
        cheap.append(sum_lo / (k + 1))
        peak.append(sum_hi / (k + 1))
    return cheap, peak


# ── attach_dk_intervals shape ─────────────────────────────────────


def test_attach_dk_intervals_writes_four_fields_when_warm():
    rng = random.Random(20260428)
    bundle = DkDtACIBundle(min_warmup=10, bias_warmup_steps=5)
    # Warm up
    for _ in range(40):
        a_c, a_p = _synth_dk(rng)
        f_c = [v + rng.gauss(0, 0.005) for v in a_c]
        f_p = [v + rng.gauss(0, 0.008) for v in a_p]
        bundle.update(f_c, f_p, a_c, a_p)
    f_c, f_p = _synth_dk(rng)
    daily = [{
        "date": "2026-04-29", "source": "forecast",
        "dk_cheap_eur_kwh": f_c, "dk_peak_eur_kwh": f_p,
    }]
    integration.attach_dk_intervals(bundle, daily)
    d = daily[0]
    for key in ("dk_cheap_lower_eur_kwh", "dk_cheap_upper_eur_kwh",
                 "dk_peak_lower_eur_kwh", "dk_peak_upper_eur_kwh"):
        assert key in d, f"missing band field {key}"
        assert len(d[key]) == 24
    # Lower < forecast < upper at every k
    for k in range(24):
        assert d["dk_cheap_lower_eur_kwh"][k] <= f_c[k] + 1e-9
        assert d["dk_cheap_upper_eur_kwh"][k] >= f_c[k] - 1e-9


def _biased_bundle(bias: float, days: int = 40) -> DkDtACIBundle:
    """A warm bundle whose forecasts read `bias` low every day."""
    rng = random.Random(11)
    bundle = DkDtACIBundle(min_warmup=10, bias_warmup_steps=5)
    for _ in range(days):
        a_c, a_p = _synth_dk(rng)
        f_c = [v - bias + rng.gauss(0, 0.002) for v in a_c]
        f_p = [v - bias + rng.gauss(0, 0.002) for v in a_p]
        bundle.update(f_c, f_p, a_c, a_p)
    return bundle


def test_attach_dk_intervals_publishes_the_bias_corrected_point():
    """The learned bias must reach consumers. Up to v2.22.6 the corrected
    point was computed and then dropped, so a model reading 2 c/kWh low
    every day was published 2 c/kWh low forever."""
    bias = 0.02
    bundle = _biased_bundle(bias)
    f_c, f_p = _synth_dk(random.Random(5))
    daily = [{"date": "2026-04-29", "source": "forecast",
              "dk_cheap_eur_kwh": list(f_c), "dk_peak_eur_kwh": list(f_p)}]

    integration.attach_dk_intervals(bundle, daily)
    d = daily[0]

    for direction, raw in (("cheap", f_c), ("peak", f_p)):
        corrected = d[f"dk_{direction}_corrected_eur_kwh"]
        assert len(corrected) == 24
        for k in range(24):
            learned = bundle.instances[
                f"{direction}_{k + 1}"].bias_corrector.bias_estimate
            # The shift is exactly what the instance learned...
            assert corrected[k] - raw[k] == pytest.approx(learned, abs=2e-4)
            # ...and, with the CMA -> EMA warm-up, is the full bias. (Up
            # to v2.22.6 a zero-start EMA held ~73 % of it at 40 days.)
            assert learned == pytest.approx(bias, abs=0.002)


def test_attach_dk_intervals_leaves_the_raw_forecast_untouched():
    """The raw arrays are what `_dtaci_record_forecasts` stores and the
    bias EMA learns from; overwriting them would stack corrections."""
    bundle = _biased_bundle(0.02)
    f_c, f_p = _synth_dk(random.Random(5))
    daily = [{"date": "2026-04-29", "source": "forecast",
              "dk_cheap_eur_kwh": list(f_c), "dk_peak_eur_kwh": list(f_p)}]

    integration.attach_dk_intervals(bundle, daily)

    assert daily[0]["dk_cheap_eur_kwh"] == f_c
    assert daily[0]["dk_peak_eur_kwh"] == f_p


def test_bands_are_centred_on_the_corrected_point():
    bundle = _biased_bundle(0.02)
    f_c, f_p = _synth_dk(random.Random(5))
    daily = [{"date": "2026-04-29", "source": "forecast",
              "dk_cheap_eur_kwh": f_c, "dk_peak_eur_kwh": f_p}]

    integration.attach_dk_intervals(bundle, daily)
    d = daily[0]

    for direction in ("cheap", "peak"):
        lo = d[f"dk_{direction}_lower_eur_kwh"]
        pt = d[f"dk_{direction}_corrected_eur_kwh"]
        hi = d[f"dk_{direction}_upper_eur_kwh"]
        for k in range(24):
            assert lo[k] <= pt[k] <= hi[k]
            # symmetric to rounding
            assert (pt[k] - lo[k]) == pytest.approx(hi[k] - pt[k], abs=2e-4)


def test_pv_aware_dk_gets_the_same_per_k_correction():
    bundle = _biased_bundle(0.02)
    f_c, f_p = _synth_dk(random.Random(5))
    pv_c = [v - 0.03 for v in f_c]
    pv_p = [v - 0.01 for v in f_p]
    daily = [{"date": "2026-04-29", "source": "forecast",
              "dk_cheap_eur_kwh": f_c, "dk_peak_eur_kwh": f_p,
              "dk_cheap_pv_eur_kwh": list(pv_c),
              "dk_peak_pv_eur_kwh": list(pv_p)}]

    integration.attach_dk_intervals(bundle, daily)
    d = daily[0]

    for direction, raw, pv in (("cheap", f_c, pv_c), ("peak", f_p, pv_p)):
        corrected = d[f"dk_{direction}_corrected_eur_kwh"]
        pv_corr = d[f"dk_{direction}_pv_corrected_eur_kwh"]
        assert d[f"dk_{direction}_pv_eur_kwh"] == pv
        for k in range(24):
            assert pv_corr[k] == pytest.approx(
                pv[k] + (corrected[k] - raw[k]), abs=2e-4)


def test_pv_aware_day_statistics_get_the_whole_day_correction():
    bundle = _biased_bundle(0.02)
    f_c, f_p = _synth_dk(random.Random(5))
    published = {
        "pv_aware_mean_eur_kwh": 0.081,
        "pv_aware_p5_eur_kwh": 0.052,
        "pv_aware_p95_eur_kwh": 0.118,
        "pv_aware_cvar95_eur_kwh": 0.142,
    }
    daily = [{"date": "2026-04-29", "source": "forecast",
              "dk_cheap_eur_kwh": f_c, "dk_peak_eur_kwh": f_p, **published}]

    integration.attach_dk_intervals(bundle, daily)
    d = daily[0]

    shift = d["dk_cheap_corrected_eur_kwh"][23] - f_c[23]
    assert shift == pytest.approx(0.02, abs=0.002)
    for key, val in published.items():
        corrected = key.replace("_eur_kwh", "_corrected_eur_kwh")
        assert d[corrected] == pytest.approx(val + shift, abs=2e-4), key
        assert d[key] == val, f"{key} must stay as published"
    # a level shift: the p5-p95 fan keeps its width
    assert (d["pv_aware_p95_corrected_eur_kwh"]
            - d["pv_aware_p5_corrected_eur_kwh"]) == pytest.approx(
        0.118 - 0.052, abs=2e-4)


def test_no_pv_corrected_key_without_pv_arrays():
    bundle = _biased_bundle(0.02)
    f_c, f_p = _synth_dk(random.Random(5))
    daily = [{"date": "2026-04-29", "source": "forecast",
              "dk_cheap_eur_kwh": f_c, "dk_peak_eur_kwh": f_p}]
    integration.attach_dk_intervals(bundle, daily)
    assert "dk_cheap_pv_corrected_eur_kwh" not in daily[0]
    assert "dk_peak_pv_corrected_eur_kwh" not in daily[0]
    for stat in ("mean", "p5", "p95", "cvar95"):
        assert f"pv_aware_{stat}_corrected_eur_kwh" not in daily[0]


def test_cold_bundle_publishes_the_raw_forecast_as_corrected():
    """During bias warm-up `correct()` is the identity, so the corrected
    key equals the raw forecast — consumers can read it unconditionally."""
    bundle = DkDtACIBundle()
    f_c, f_p = _synth_dk(random.Random(5))
    daily = [{"date": "2026-04-29", "source": "forecast",
              "dk_cheap_eur_kwh": f_c, "dk_peak_eur_kwh": f_p}]
    integration.attach_dk_intervals(bundle, daily)
    assert daily[0]["dk_cheap_corrected_eur_kwh"] == [round(v, 4) for v in f_c]
    assert daily[0]["dk_peak_corrected_eur_kwh"] == [round(v, 4) for v in f_p]


def test_attach_dk_intervals_skips_entry_with_short_arrays():
    """Defensive: entries missing the new schema shouldn't crash."""
    bundle = DkDtACIBundle()
    daily = [
        {"date": "2026-04-29"},                              # no arrays
        {"date": "2026-04-30", "dk_cheap_eur_kwh": [0.1] * 5},  # too short
    ]
    integration.attach_dk_intervals(bundle, daily)
    for d in daily:
        assert "dk_cheap_lower_eur_kwh" not in d


# ── diagnostics() shape (consumed by Lovelace card) ──────────────


def test_diagnostics_shape_matches_card_consumer():
    """The Lovelace card reads:
        diag.zones.fi.per_k.<direction>.<k>.<param>
    where param ∈ {coverage, alpha_agg, bias_ema, dominant_gamma,
                   weight_entropy_bits, half_width, n_updates, bias_warm}.
    """
    bundle = DkDtACIBundle()
    diag = bundle.diagnostics()
    # Top level keys for the markdown header tiles
    for key in ("target_coverage", "n_warm_instances",
                "n_total_instances", "mean_coverage", "mean_width", "per_k"):
        assert key in diag, f"top-level missing {key}"
    # Per-k keys
    for direction in ("cheap", "peak"):
        for k in range(1, 25):
            d = diag["per_k"][direction][k]
            for key in ("coverage", "alpha_agg", "bias_ema",
                         "dominant_gamma", "weight_entropy_bits",
                         "half_width", "n_updates", "bias_warm"):
                assert key in d, f"per_k.{direction}[{k}] missing {key}"


def test_diagnostics_serialises_to_json():
    """The full diag dict goes through the HA state machine which JSON-
    serialises everything. No tuples, sets, datetimes etc."""
    rng = random.Random(0)
    bundle = DkDtACIBundle()
    for _ in range(20):
        a_c, a_p = _synth_dk(rng)
        bundle.update(a_c, a_p, a_c, a_p)
    diag = bundle.diagnostics()
    s = json.dumps(diag)  # must not raise
    assert "per_k" in s


# ── Persistence helpers ──────────────────────────────────────────


def test_load_or_create_bundle_round_trip(tmp_path: Path):
    state_path = tmp_path / "dtaci_dk_fi.json"
    bundle = integration.load_or_create_bundle(state_path)
    assert (bundle.n_total_instances if hasattr(bundle, "n_total_instances")
            else len(bundle.instances)) == 48
    # Run a few updates, save
    rng = random.Random(2)
    for _ in range(15):
        a_c, a_p = _synth_dk(rng)
        bundle.update(a_c, a_p, a_c, a_p)
    integration.save_bundle(state_path, bundle)
    assert state_path.exists()
    # Load and verify the n_updates persisted
    bundle2 = integration.load_or_create_bundle(state_path)
    sample = bundle2.instances["cheap_4"]
    assert sample.n_updates == 15


def test_atomic_write_does_not_corrupt_on_overwrite(tmp_path: Path):
    """save_bundle uses a temp file + os.replace, so even mid-write
    interruption can't leave a half-written JSON. Smoke test the
    round-trip."""
    p = tmp_path / "dtaci_dk_fi.json"
    bundle1 = DkDtACIBundle()
    integration.save_bundle(p, bundle1)
    # Overwrite with a different bundle
    bundle2 = DkDtACIBundle(target_coverage=0.95)
    integration.save_bundle(p, bundle2)
    # Read back: target_coverage must reflect the second write
    with open(p) as f:
        d = json.load(f)
    assert d["target_coverage"] == 0.95


# ── End-to-end: full reconciliation flow on a synthetic year ─────


def test_full_year_reconciliation_warms_bundle_and_produces_bands():
    """Walk forward 365 days of synthetic forecast/actual pairs.
    All 48 instances must warm up and produce non-trivial bands."""
    rng = random.Random(42)
    bundle = DkDtACIBundle(min_warmup=14, bias_warmup_steps=14)
    for day in range(365):
        a_c, a_p = _synth_dk(rng, base=0.10 + 0.01 * (day // 30))  # slow drift
        f_c = [v + rng.gauss(0, 0.003) for v in a_c]
        f_p = [v + rng.gauss(0, 0.005) for v in a_p]
        bundle.update(f_c, f_p, a_c, a_p)

    diag = bundle.diagnostics()
    assert diag["n_warm_instances"] == diag["n_total_instances"] == 48
    # All instances should have non-zero half-width once warm
    for direction in ("cheap", "peak"):
        for k in range(1, 25):
            r = diag["per_k"][direction][k]
            assert r["half_width"] > 0, (
                f"{direction}[{k}] half_width is zero after warmup"
            )
            assert 0.7 <= r["adaptive_level"] <= 1.0, (
                f"{direction}[{k}] adaptive level {r['adaptive_level']} "
                "outside plausible range"
            )
            # realised coverage is a measured share once 7 warm days exist
            assert r["coverage"] is None or 0.0 <= r["coverage"] <= 1.0


# ── Model-change invalidation of the D(k) bundles ────────────────
#
# Each of the 48 instances carries a bias EMA of *this* model's D(k)
# residual. v2.17.2 gave the hourly calibrators a fingerprint gate but
# left the bundles loading blindly, so a retrain's stale offsets survived
# every upgrade. These tests pin the bundle-side gate.


def _warm_bundle_state(state_dir: Path, bias: float = 0.02) -> Path:
    """A saved FI bundle carrying a warm, biased corrector."""
    state_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    bundle = DkDtACIBundle()
    for _ in range(40):
        a_c, a_p = _synth_dk(rng)
        f_c = [v - bias for v in a_c]      # forecast reads low every day
        f_p = [v - bias for v in a_p]
        bundle.update(f_c, f_p, a_c, a_p)
    path = state_dir / "dtaci_dk_fi.json"
    integration.save_bundle(path, bundle)
    assert bundle.instances["cheap_4"].bias_corrector.warm
    return path


def test_bundle_state_is_discarded_when_the_model_changes(tmp_path: Path):
    state_dir = tmp_path / "dtaci"
    path = _warm_bundle_state(state_dir)
    (state_dir / integration.FINGERPRINT_FILE).write_text(
        json.dumps({"model_fingerprint": "the-previous-model"}),
        encoding="utf-8",
    )

    stamp = integration.discard_bundles_if_model_changed(
        state_dir, "a-retrained-model")

    assert stamp is not None, "a cold start must be reported"
    assert not path.exists(), "stale per-model state survived a retrain"
    fresh = integration.load_or_create_bundle(path)
    assert fresh.instances["cheap_4"].n_updates == 0
    assert not fresh.instances["cheap_4"].bias_corrector.warm


def test_bundle_state_survives_when_the_model_is_unchanged(tmp_path: Path):
    """A restart, or a release that ships no new artifact, must NOT throw
    away weeks of accumulated calibration."""
    # Natural order: the gate runs on a fresh install and records the
    # fingerprint, THEN the bundle accumulates state under that model.
    state_dir = tmp_path / "dtaci"
    state_dir.mkdir(parents=True, exist_ok=True)
    integration.discard_bundles_if_model_changed(state_dir, "model-abc")
    path = _warm_bundle_state(state_dir)

    stamp = integration.discard_bundles_if_model_changed(state_dir, "model-abc")

    assert path.exists(), "restart discarded state despite an unchanged model"
    bundle = integration.load_or_create_bundle(path)
    assert bundle.instances["cheap_4"].n_updates == 40
    assert stamp is None


def test_pre_existing_bundle_state_without_fingerprint_is_discarded(
        tmp_path: Path):
    """Upgrading from a build that never wrote a fingerprint: the bundles
    were taught by an older model, so they must not be trusted."""
    state_dir = tmp_path / "dtaci"
    path = _warm_bundle_state(state_dir)
    assert not (state_dir / integration.FINGERPRINT_FILE).exists()

    stamp = integration.discard_bundles_if_model_changed(state_dir, "model-abc")

    assert stamp is not None
    assert not path.exists()


def test_fresh_install_is_not_reported_as_a_cold_start(tmp_path: Path):
    """No prior state at all is a normal first run, not an invalidation —
    the card must not tell a new user their model just changed."""
    state_dir = tmp_path / "dtaci"
    state_dir.mkdir(parents=True, exist_ok=True)

    assert integration.discard_bundles_if_model_changed(
        state_dir, "model-abc") is None
    # ...and the fingerprint is recorded, so the NEXT change is caught.
    path = _warm_bundle_state(state_dir)
    assert integration.discard_bundles_if_model_changed(
        state_dir, "model-xyz") is not None
    assert not path.exists()


def test_missing_state_dir_is_treated_as_a_fresh_install(tmp_path: Path):
    """The gate runs before the coordinator's mkdir in some call orders."""
    state_dir = tmp_path / "never-created"
    assert integration.discard_bundles_if_model_changed(
        state_dir, "model-abc") is None
    assert (state_dir / integration.FINGERPRINT_FILE).exists()


def test_unknown_model_never_discards(tmp_path: Path):
    """Pipeline init failed, so the fingerprint is unknown. Warm state is
    worth more than a reset fired on a guess."""
    state_dir = tmp_path / "dtaci"
    path = _warm_bundle_state(state_dir)

    assert integration.discard_bundles_if_model_changed(state_dir, None) is None

    assert path.exists()
    assert not (state_dir / integration.FINGERPRINT_FILE).exists()


def test_cold_start_timestamp_survives_a_restart(tmp_path: Path):
    """The UI must keep showing *when* the reset happened for as long as
    the bundles are re-warming, not just on the cycle that reset them."""
    state_dir = tmp_path / "dtaci"
    _warm_bundle_state(state_dir)
    (state_dir / integration.FINGERPRINT_FILE).write_text(
        json.dumps({"model_fingerprint": "old"}), encoding="utf-8")

    first = integration.discard_bundles_if_model_changed(state_dir, "new")
    later = integration.discard_bundles_if_model_changed(state_dir, "new")

    assert first is not None
    assert later == first


def test_corrupt_fingerprint_sidecar_forces_a_cold_start(tmp_path: Path):
    """An unreadable sidecar cannot vouch for the state beside it."""
    state_dir = tmp_path / "dtaci"
    path = _warm_bundle_state(state_dir)
    (state_dir / integration.FINGERPRINT_FILE).write_text(
        "{not json", encoding="utf-8")

    assert integration.discard_bundles_if_model_changed(
        state_dir, "model-abc") is not None
    assert not path.exists()


def test_warmup_status_counts_real_warm_statistics_and_predicts_coverage():
    """v2.22.10: after one scored day the half-widths are non-zero but no
    band is published, so the status must say 0/48 warm. The predicted
    coverage date must hold still and be the day coverage appears."""
    from datetime import date, timedelta
    rng = random.Random(7)
    bundle, day = DkDtACIBundle(), date(2026, 12, 13)

    def summary(last, nxt):
        return integration.warmup_summary({
            "last_scored_date": last and last.isoformat(),
            "next_update_date": nxt and nxt.isoformat(),
            "zones": {"fi": bundle.diagnostics()}})

    fresh = summary(None, None)
    assert fresh["min_n_updates"] == 0 and fresh["coverage_expected_date"] is None
    assert summary(None, day)["coverage_expected_date"] == "2026-12-24"
    for n in range(1, 13):
        f, a = _synth_dk(rng), _synth_dk(rng)
        bundle.update(f[0], f[1], a[0], a[1])
        today = day + timedelta(days=n - 1)
        s = summary(today, today + timedelta(days=1))
        published = bundle.predict_intervals(*f)["cheap"]
        has_band = published["upper"][0] > published["lower"][0]
        assert s["min_n_updates"] == n
        assert ("48/48 warm" in s["status"]) == has_band == (n >= 5), (n, s)
        measured = bundle.diagnostics()["mean_coverage"] is not None
        assert measured == (today >= date(2026, 12, 24))
        assert s["coverage_expected_date"] == (None if measured else "2026-12-24")
        # without a recorded forecast, count from the last scored day
        assert summary(today, None)["coverage_expected_date"] == s["coverage_expected_date"]
        if n == 1:
            assert s["status"] == ("cold start (0/48 warm; scored days still needed: "
                                   "4 for the first band, 6 for bias correction)")
    assert s["status"] == "ready (48/48 warm)"
    assert integration.warmup_summary({})["status"] == "no data"
    # A day that cannot be scored moves the date.
    late = DkDtACIBundle()
    assert integration.warmup_summary({
        "next_update_date": "2026-12-15",
        "zones": {"fi": late.diagnostics()}})["coverage_expected_date"] == "2026-12-26"


def test_sensor_uses_the_warmup_summary():
    src = (_PKG / "sensor.py").read_text(encoding="utf-8")
    assert "warmup_summary(diag)" in src
    assert "half_width" not in src
