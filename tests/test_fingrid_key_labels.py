"""The Fingrid key is optional but RECOMMENDED, and the UI must say so.

Without a key the coordinator treats the nuclear fleet as fully
available, so the gated nuclear term never fires; on the 2026-11
holdout that term cut MAE by 11.6 % while the fleet was short
(studies/results/exp_nuclear_state_split.json). The key also feeds
Fingrid's day-ahead consumption, wind and solar forecasts.

These checks keep the labels from drifting back to "optional", and
keep strings.json and translations/en.json in step.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "custom_components" / "spot_price_predictor"
RECOMMENDED = {"strings.json": "recommended",
               "translations/en.json": "recommended",
               "translations/fi.json": "suosit"}   # suositeltu / suositellaan


def _load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,word", sorted(RECOMMENDED.items()))
def test_fingrid_key_is_labelled_recommended_in_setup_and_options(name, word):
    d = _load(name)
    setup = d["config"]["step"]["optional_apis"]
    options = d["options"]["step"]["init"]
    assert word in setup["data"]["fingrid_api_key"].lower()
    assert word in options["data"]["fingrid_api_key"].lower()
    assert word in setup["description"].lower()


@pytest.mark.parametrize("name", sorted(RECOMMENDED))
def test_fingrid_key_is_not_called_merely_optional(name):
    d = _load(name)
    label = d["config"]["step"]["optional_apis"]["data"]["fingrid_api_key"].lower()
    assert "optional" not in label and "valinnainen" not in label


def test_strings_json_matches_english_translation():
    assert _load("strings.json") == _load("translations/en.json")
