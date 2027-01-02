"""SPP's own dashboard and its language setting, with a stand-in for Home
Assistant. `tests_ha/` does the same in a real one; it runs only in CI."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "custom_components" / "spot_price_predictor"
EXAMPLES = REPO / "docs" / "yaml_examples"


@pytest.fixture
def spp(monkeypatch):
    """dashboard.py, and a Home Assistant that records its pages."""
    panels = {}

    class Page:
        def __init__(self, hass, url_path, config):
            self.config = config

        async def async_load(self, force):
            assert Path(self.config["filename"]).is_file()

    def register(hass, component, *, frontend_url_path, update, **rest):
        assert update == (frontend_url_path in panels), "Home Assistant raises for this"
        panels[frontend_url_path] = rest

    parts = {
        "homeassistant": {}, "homeassistant.components": {},
        "homeassistant.const": {"Platform": SimpleNamespace(SENSOR="sensor")},
        "homeassistant.components.frontend": {
            "async_register_built_in_panel": register,
            "async_remove_panel": lambda hass, path: panels.pop(path),
        },
        "homeassistant.components.lovelace": {},
        "homeassistant.components.lovelace.dashboard": {"LovelaceYAML": Page},
    }
    for name, content in parts.items():
        stub = ModuleType(name)
        stub.__dict__.update(content)
        monkeypatch.setitem(sys.modules, name, stub)
    sys.modules["homeassistant.components"].frontend = sys.modules["homeassistant.components.frontend"]

    package = ModuleType("spp_under_test")
    package.__path__ = [str(CC)]
    monkeypatch.setitem(sys.modules, "spp_under_test", package)
    for name in ("const", "dashboard"):
        full = f"spp_under_test.{name}"
        spec = importlib.util.spec_from_file_location(full, CC / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full, module)
        spec.loader.exec_module(module)

    fired = []
    pages = {}
    hass = SimpleNamespace(
        data={"lovelace": SimpleNamespace(dashboards=pages)},
        bus=SimpleNamespace(async_fire=lambda *event: fired.append(event)),
    )

    def choose(language):
        data = {} if language is None else {"language": language}
        asyncio.run(module.async_update_dashboard(hass, SimpleNamespace(data=data)))
        page = pages.get("spp-home")
        return Path(page.config["filename"]).name if hasattr(page, "config") else page

    return SimpleNamespace(module=module, hass=hass, panels=panels, pages=pages, fired=fired, choose=choose)


def test_the_page_follows_the_setting(spp):
    assert spp.choose("fi") == "fi.yaml" and "spp-home" in spp.panels
    assert not spp.fired
    assert spp.choose("en") == "en.yaml"
    assert len(spp.fired) == 1, "open pages are told to refresh"
    assert spp.choose("none") is None and not spp.panels
    assert spp.choose("fi") == "fi.yaml", "and it can come back"


def test_an_older_install_gets_no_page_until_it_chooses_one(spp):
    assert spp.choose(None) is None and not spp.panels


def test_someone_elses_page_is_left_alone(spp):
    spp.pages["spp-home"] = "mine"
    assert spp.choose("fi") == "mine" and not spp.panels
    assert spp.choose("none") == "mine"


def test_a_dashboard_problem_does_not_stop_the_forecast(spp):
    spp.hass.data = {}
    assert spp.choose("fi") is None
    spp.hass.data = None
    spp.choose("fi")


def test_the_page_is_the_published_example():
    """Written by scripts/build_dashboard_fi.py."""
    for shipped, example in (("en", "spp_dashboard"), ("fi", "spp_dashboard_fi")):
        a = (CC / "dashboards" / f"{shipped}.yaml").read_text(encoding="utf-8")
        assert a == (EXAMPLES / f"{example}.yaml").read_text(encoding="utf-8"), (
            "run: python scripts/build_dashboard_fi.py")


def test_the_setting_can_be_read_in_either_language():
    for name in ("strings", "translations/en", "translations/fi"):
        d = json.loads((CC / f"{name}.json").read_text(encoding="utf-8"))
        for step in (d["config"]["step"]["user"], d["options"]["step"]["init"]):
            assert next(iter(step["data"])) == "language", "asked first"
            assert "kieli" in step["data"]["language"] and "language" in step["data"]["language"]
            assert "/spp-home" in step["description"] and "apexcharts-card" in step["description"]


def test_setup_offers_finnish_or_english_and_options_change_nothing_unasked():
    flow = (CC / "config_flow.py").read_text(encoding="utf-8")
    setup, options = flow.split("class SpotPriceOptionsFlow")
    assert 'CONF_LANGUAGE, default="fi" if finnish else "en"' in setup
    assert re.search(r"CONF_LANGUAGE,\s+default=current\.get\(CONF_LANGUAGE, NO_DASHBOARD\)", options)
