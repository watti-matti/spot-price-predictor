"""Consolidated model-retraining orchestrator.

Single entry point that refits every artifact the prediction pipeline depends on:

  L1 seasonal      → data/seasonal_components_default.json  } one model, refitted
  L2+L3+L4 spike   → data/spike_model_default.json          } together (v2.20.0)
  L4 solar sub-model → data/solar_submodel_default.json   (optional)
  SE1 term (v2.22) → data/se1_model_default.json          (SE1 price ridge; the
                                                           FI-SE1 gate is kept)

The seasonal + spike model is trained by
`studies/build_weather_free_model.py` from the parquets in `data_store/`,
from TRAIN_FROM onward, and validated before it is installed. The solar
sub-model additionally needs a Fingrid API key to refresh the ENTSO-E-
equivalent dataset 248 (Finnish solar generation forecast). If no key
is available the solar refit is skipped and the existing artifact is
left in place.

Designed to be invoked from a Home Assistant service handler so the
operator can refresh the model on demand (e.g. when the RefitMonitor
flags drift, or quarterly as a hygiene task). Each layer's refit
returns metadata; the orchestrator atomically writes the new artifact
and the integration's Pipeline reloads on the next coordinator cycle.

This module deliberately does NOT depend on Home Assistant — it is
pure-python so it can be exercised standalone. Run it as a FILE, not
with ``-m``: ``python custom_components/spot_price_predictor/retrain.py``
(the ``-m`` form imports the package ``__init__``, which pulls in Home
Assistant and fails on a training PC). The ``scripts/retrain_model.*``
helpers wrap this.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

_LOGGER = logging.getLogger(__name__)

# Layers retrainable
ALL_LAYERS = ("seasonal", "spike", "solar", "se1")


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON to a temp file in the same directory, then rename.

    Atomic on POSIX; on Windows it's two ops but still safer than
    truncating the live file. Avoids leaving a partially-written
    artifact if anything crashes mid-write.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        # On Windows os.replace is atomic if the destination exists
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


def _ensure_repo_imports(repo_root: Path) -> None:
    """Add repo + studies + custom_components to sys.path so the
    layer-specific helpers can be imported without going through the
    package __init__ (which depends on Home Assistant)."""
    for p in (repo_root,
              repo_root / "studies",
              repo_root / "custom_components" / "spot_price_predictor"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


# ── Layer refitters ────────────────────────────────────────────────


#: Training window of the v2.20.0 model. Starts after the 2021-2022 energy
#: crisis: including it was measured worse in every evaluation year and
#: worse than the previous model (studies/results/exp_weather_free_l1.md).
TRAIN_FROM = "2023-01-01"


def _validate_model(seasonal: dict, spike: dict) -> None:
    """Refuse to install a model the runtime cannot serve correctly."""
    fi = (seasonal.get("components") or {}).get("fi") or {}
    if "P_hour_dt" not in fi or len(fi.get("P_week") or []) != 53:
        raise ValueError("seasonal artifact lacks the v2.20 FI components")
    feats = spike.get("ridge_features") or []
    coef = spike.get("ridge_coef") or []
    if len(coef) != len(feats) + 1:
        raise ValueError(f"ridge_coef has {len(coef)} entries for {len(feats)} features")
    if not all(isinstance(c, (int, float)) and c == c for c in coef):
        raise ValueError("non-finite ridge coefficient")
    for name in ("Y_wind_gw", "Y_solar_gw"):
        if name not in feats:
            raise ValueError(f"{name} missing from the trained feature set")
        if coef[feats.index(name) + 1] > 0.0:
            raise ValueError(f"{name} coefficient is positive")
    cap = spike.get("capacity_reference") or {}
    if min(float(cap.get("wind_mw") or 0), float(cap.get("solar_mw") or 0)) <= 0:
        raise ValueError("capacity_reference missing")
    for block in ("nuclear", "intraday_blend"):
        if not spike.get(block):
            raise ValueError(f"{block} block missing")
    # v2.21.0 neighbour wind: every area needs its sites, its seasonal
    # components and non-positive coefficients
    nw = spike.get("neighbour_wind")
    nw_feats = [f for f in feats if f.startswith("Y_nw_")]
    if nw_feats and not nw:
        raise ValueError("neighbour-wind features without a neighbour_wind block")
    if nw:
        phys = spike.get("physics_seasonal") or {}
        for area, sites in (nw.get("areas") or {}).items():
            if not sites:
                raise ValueError(f"neighbour_wind area {area} has no sites")
            if f"nw_{area}" not in phys:
                raise ValueError(f"physics_seasonal lacks nw_{area}")
            for name in (f"Y_nw_{area}", f"Y_nw_{area}_calm"):
                if name not in feats:
                    raise ValueError(f"{name} missing from the trained feature set")
        for name in nw_feats:
            if coef[feats.index(name) + 1] > 0.0:
                raise ValueError(f"{name} coefficient is positive")


def retrain_model(repo_root: Path, data_dir: Path,
                  data_store: Path | None = None) -> dict:
    """Refit the whole v2.20.0 model (L1 seasonal + L2/L3/L4 spike) in one
    pass and install BOTH artifacts, validated, each written atomically.

    The two artifacts are one model: the FI seasonal part is backfitted
    jointly with the L2 weather and nuclear terms, so refitting one
    without the other would pair components that were never fitted
    together. Producer: studies/build_weather_free_model.py.
    """
    _ensure_repo_imports(repo_root)
    import build_weather_free_model as bwf

    store = Path(data_store) if data_store else repo_root / "data_store"
    _LOGGER.info("retrain: fitting the v2.20.0 model from %s (from %s)", store, TRAIN_FROM)
    # v2.21.0: neighbour wind, when the store holds its weather. Without
    # it the model is trained as v2.20 (no neighbour_wind block).
    nw = store / "market_neighbour_weather.parquet"
    if not nw.exists():
        _LOGGER.warning("retrain: %s missing; training WITHOUT neighbour wind "
                        "(run `python src/data_store.py update` first)", nw)
    seasonal, spike, meta = bwf.build(store, TRAIN_FROM, None,
                                      neighbour_wind=nw if nw.exists() else None,
                                      log=_LOGGER.info)
    _validate_model(seasonal, spike)
    _atomic_write_json(data_dir / "seasonal_components_default.json", seasonal)
    _atomic_write_json(data_dir / "spike_model_default.json", spike)
    return {
        "layer": "model",
        "artifacts": [str(data_dir / "seasonal_components_default.json"),
                      str(data_dir / "spike_model_default.json")],
        "version": spike.get("version"),
        "train_window": meta.get("train_window"),
        "ar1_phi": meta.get("ar1_phi"),
        "in_sample_mae": meta.get("in_sample_mae"),
        "ridge_feature_count": len(spike.get("ridge_features", [])),
    }


def retrain_seasonal(repo_root: Path, data_dir: Path) -> dict:
    """Kept for callers of the old API: L1 cannot be refitted alone any
    more, so this refits and installs the whole model."""
    return {**retrain_model(repo_root, data_dir), "layer": "seasonal"}


def retrain_spike_model(repo_root: Path, data_dir: Path) -> dict:
    """Kept for callers of the old API: refits and installs the whole model.

    It used to run the v2.5.13 trainer, which wrote a five-feature artifact
    (no neighbour prices, no holiday flag) over the shipped model."""
    return {**retrain_model(repo_root, data_dir), "layer": "spike"}


def retrain_solar_submodel(
    repo_root: Path, data_dir: Path,
    fingrid_api_key: str | None = None,
) -> dict:
    """Refit the v2.5.3 clear-sky × cloudiness solar sub-model.

    Requires Fingrid API key (dataset 248 = FI solar generation).
    If `fingrid_api_key` is None, looks for `FINGRID_API_KEY` env var
    or skips the refit and returns a skip marker.
    """
    if not fingrid_api_key:
        fingrid_api_key = os.environ.get("FINGRID_API_KEY", "").strip()
    if not fingrid_api_key:
        _LOGGER.warning("retrain solar: no Fingrid API key — skipping")
        return {
            "layer": "solar",
            "skipped": True,
            "reason": "no FINGRID_API_KEY provided",
        }

    _ensure_repo_imports(repo_root)
    import solar_clear_sky_submodel as scsm

    _LOGGER.info("retrain solar: refitting clear-sky × cloudiness sub-model")
    os.environ["FINGRID_API_KEY"] = fingrid_api_key
    old_cwd = os.getcwd()
    os.chdir(repo_root)
    try:
        scsm.main()
    finally:
        os.chdir(old_cwd)

    artifact = data_dir / "solar_submodel_default.json"
    if not artifact.exists():
        raise FileNotFoundError(f"solar artifact missing after refit: {artifact}")
    meta = json.loads(artifact.read_text(encoding="utf-8"))
    return {
        "layer": "solar",
        "artifact": str(artifact),
        "version": meta.get("version", "?"),
        "clear_sky_model": meta.get("clear_sky_model"),
        "modulator_form": meta.get("modulator_form"),
        "capacity_ref_mw": meta.get("capacity_ref_mw"),
        "test_metrics": meta.get("test_metrics", {}),
    }


def retrain_se1(repo_root: Path, data_dir: Path,
                data_store: Path | None = None) -> dict:
    """Refit the v2.22.0 SE1 price model from the data store.

    The ridge is refitted on every 06 UTC origin from 2023-01-15; the FI-SE1
    gate (c, k, b0, b1) is KEPT from the installed artifact. Refitting the
    gate needs walk-forward SE1 and FI rows from the studies: run
    `python studies/build_se1_model.py` after the study scripts (see
    docs/PLAN_SE1_TERM.md). Producer: studies/build_se1_model.py.
    """
    _ensure_repo_imports(repo_root)
    import build_se1_model as bsm
    import se1_term

    store = Path(data_store) if data_store else repo_root / "data_store"
    path = data_dir / "se1_model_default.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it with studies/build_se1_model.py")
    gate = json.loads(path.read_text(encoding="utf-8"))["gate"]
    art = bsm.build(store, gate=gate, log=_LOGGER.info)
    se1_term.validate(art)
    _atomic_write_json(path, art)
    return {"layer": "se1", "artifact": str(path), "train_window": art["train_window"],
            "feature_count": len(art["feature_names"]), "gate": gate}


#: Shown when the service is called on an installation without the trainer.
NOT_AVAILABLE = (
    "Retraining needs the full project (training scripts and price history), "
    "which the HACS package does not contain. Update Spot Price Predictor in "
    "HACS instead: releases carry refreshed models. To train your own, clone "
    "https://github.com/watti-matti/spot-price-predictor on a computer and "
    "run scripts/retrain_model."
)


def training_code_available(repo_root: Path | None = None) -> bool:
    """True in a full checkout, False in a HACS installation."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    return (root / "studies" / "build_weather_free_model.py").is_file()


# ── Orchestrator ───────────────────────────────────────────────────


def retrain_all(
    repo_root: Path | None = None,
    data_dir: Path | None = None,
    layers: Iterable[str] | None = None,
    fingrid_api_key: str | None = None,
) -> dict:
    """Refit one or more model artifacts.

    Args:
        repo_root: project root containing `studies/` and `output/`.
            Defaults to two levels up from this module.
        data_dir: directory where artifact JSON files live. Defaults
            to `custom_components/spot_price_predictor/data/`.
        layers: subset of `("seasonal", "spike", "solar", "se1")` to refit.
            Defaults to all four.
        fingrid_api_key: needed for the solar layer only. Falls back
            to `FINGRID_API_KEY` env var.

    Returns:
        Aggregate result dict with `started_at`, `completed_at`, and
        per-layer metadata.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent / "data"
    layers = list(layers) if layers else list(ALL_LAYERS)

    started = datetime.now(timezone.utc).isoformat()
    results: dict[str, Any] = {}

    model_result: dict | None = None      # seasonal + spike are one model
    for layer in layers:
        try:
            if layer in ("seasonal", "spike"):
                if model_result is None:
                    model_result = retrain_model(repo_root, data_dir)
                results[layer] = {**model_result, "layer": layer}
            elif layer == "se1":
                results[layer] = retrain_se1(repo_root, data_dir)
            elif layer == "solar":
                results[layer] = retrain_solar_submodel(
                    repo_root, data_dir, fingrid_api_key)
            else:
                results[layer] = {"layer": layer, "error":
                                   f"unknown layer name: {layer!r}"}
        except Exception as e:
            _LOGGER.exception("retrain %s failed", layer)
            results[layer] = {"layer": layer, "error": str(e)}

    completed = datetime.now(timezone.utc).isoformat()
    return {
        "started_at":    started,
        "completed_at":  completed,
        "layers":        layers,
        "results":       results,
        "ok":            all(
            "error" not in r and not r.get("skipped", False)
            for r in results.values()
        ),
    }


# ── CLI entrypoint ────────────────────────────────────────────────


def _main() -> int:
    import argparse
    parser = argparse.ArgumentParser(
        description="Retrain the prediction-pipeline model artifacts.")
    parser.add_argument("--layers", nargs="+", choices=list(ALL_LAYERS),
                        default=list(ALL_LAYERS),
                        help="Subset of layers to retrain.")
    parser.add_argument("--fingrid-key", default=None,
                        help="Fingrid API key (for solar layer).")
    args = parser.parse_args()

    result = retrain_all(layers=args.layers,
                          fingrid_api_key=args.fingrid_key)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
