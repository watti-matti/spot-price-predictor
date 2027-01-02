"""The ids the dashboards use are the ids the integration asks for.

Home Assistant builds the id of a sensor that names none from the
device's area, device and sensor names, so a sensor added by an update
became `sensor.<area>_spot_price_predictor_…` for anyone whose device is in
an area, and the dashboard cards that depend on it picked the wrong chart.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SOURCE = (ROOT / "custom_components/spot_price_predictor/sensor.py").read_text(encoding="utf-8")
CLASSES = re.split(r"(?m)^(?=class )", SOURCE)[1:]
SENSORS = [c for c in CLASSES if "_attr_unique_id" in c]


def _sensor_id(source: str) -> str:
    found = re.findall(r'self\.entity_id = f?"([^"]+)"', source)
    assert len(found) == 1, source.splitlines()[0]
    return found[0].replace("{ENTITY_ID_PREFIX}", "sensor.spot_price_predictor_")


def test_every_sensor_names_its_own_id():
    assert len(SENSORS) == SOURCE.count("_attr_has_entity_name = True") == 8
    for source in SENSORS:
        key = re.search(r'_attr_unique_id = f"\{entry\.entry_id\}_(\w+)"', source).group(1)
        assert _sensor_id(source).endswith(key)
    assert 'ENTITY_ID_PREFIX = "sensor.spot_price_predictor_"' in SOURCE


@pytest.mark.parametrize("name", ["spp_dashboard.yaml", "spp_dashboard_fi.yaml"])
def test_dashboards_use_only_ids_the_integration_sets(name):
    text = (ROOT / "docs/yaml_examples" / name).read_text(encoding="utf-8")
    used = set(re.findall(r"(?m)^\s*(?:- )?entity: (\S+)", text))
    assert used and used <= {_sensor_id(s) for s in SENSORS}
