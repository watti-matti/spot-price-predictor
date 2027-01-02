"""Setup, the language setting and /spp-home in a real Home Assistant whose
own language is English. The forecast is left out: it needs the network."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from homeassistant import config_entries
from homeassistant.config_entries import ConfigEntryState
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

DOMAIN = "spot_price_predictor"
SPP = f"custom_components.{DOMAIN}"


@pytest.fixture(autouse=True)
def _no_network():
    with (
        patch(f"{SPP}.SpotPriceCoordinator.async_config_entry_first_refresh", AsyncMock()),
        patch(f"{SPP}.PLATFORMS", []),
    ):
        yield


@pytest.fixture
async def ask(hass, hass_ws_client):
    """Asks the way the browser does."""
    assert await async_setup_component(hass, "frontend", {})
    await hass.async_block_till_done()
    client = await hass_ws_client(hass)

    async def _ask(**msg):
        await client.send_json_auto_id(msg)
        reply = await client.receive_json()
        assert reply["success"], reply
        return reply["result"]

    return _ask


async def _first_view(ask) -> str:
    page = await ask(type="lovelace/config", url_path="spp-home")
    assert len(page["views"]) == 4
    return page["views"][0]["title"]


async def _choose(hass, entry, language: str) -> None:
    flow = hass.config_entries.options
    r = await flow.async_init(entry.entry_id)
    assert r["type"] is FlowResultType.FORM, r
    r = await flow.async_configure(r["flow_id"], {"language": language, "operator": "elenia"})
    assert r["type"] is FlowResultType.CREATE_ENTRY, r
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED


async def test_a_new_user_chooses_finnish_in_setup(hass, ask) -> None:
    hass.config.language = "en"
    flow = hass.config_entries.flow
    r = await flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    for step, answer in (
        ("user", {"language": "fi", "region": "finland"}),
        ("operator", {"operator": "elenia"}),
        ("optional_apis", {}),
        ("pv_system", {}),
    ):
        assert r["type"] is FlowResultType.FORM and r["step_id"] == step, r
        r = await flow.async_configure(r["flow_id"], answer)
    assert r["type"] is FlowResultType.CREATE_ENTRY, r
    await hass.async_block_till_done()

    panel = (await ask(type="get_panels"))["spp-home"]
    assert panel["title"] == "Spot Price Predictor" and panel["require_admin"] is False
    assert await _first_view(ask) == "Ennuste"
    assert hass.config.language == "en"

    (entry,) = hass.config_entries.async_entries(DOMAIN)
    await _choose(hass, entry, "en")
    assert await _first_view(ask) == "Forecast"
    await _choose(hass, entry, "none")
    assert "spp-home" not in await ask(type="get_panels")
    await _choose(hass, entry, "fi")
    assert await _first_view(ask) == "Ennuste"

    assert await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert "spp-home" not in await ask(type="get_panels")


async def test_an_older_install_chooses_it_in_the_options(hass, ask) -> None:
    entry = MockConfigEntry(domain=DOMAIN, data={"region": "finland", "operator": "elenia"})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert "spp-home" not in await ask(type="get_panels")
    await _choose(hass, entry, "fi")
    assert await _first_view(ask) == "Ennuste"
