"""SPP's own dashboard, ``/spp-home``, in the language chosen in SPP.

The language is SPP's own setting, apart from Home Assistant's. Setup asks for
it. An install from before the setting has none, and gets no dashboard until
one is chosen, because it may already have a pasted one.

Home Assistant reads the page straight from ``dashboards/<language>.yaml`` in
this folder, so an update of SPP updates the page too, and the page cannot be
edited in Home Assistant. Who wants to edit it pastes the same file from
``docs/yaml_examples`` into a dashboard of their own.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .const import CONF_LANGUAGE, LANGUAGES

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)

URL_PATH = "spp-home"
TITLE = "Spot Price Predictor"
ICON = "mdi:chart-line"

#: In ``hass.data`` while the page at URL_PATH is one that SPP made.
OWN = "spot_price_predictor_dashboard"


def dashboard_file(language: str) -> Path:
    return Path(__file__).parent / "dashboards" / f"{language}.yaml"


def _dashboards(hass: HomeAssistant) -> dict[str, Any] | None:
    """Home Assistant's dashboards; the holder was a dict before 2025."""
    lovelace = hass.data.get("lovelace")
    if isinstance(lovelace, dict):
        return lovelace.get("dashboards")
    return getattr(lovelace, "dashboards", None)


async def async_update_dashboard(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Show, change or remove the page to match the setting.

    Never raises: a dashboard problem must not stop the forecast.
    """
    try:
        language = entry.data.get(CONF_LANGUAGE)
        if language in LANGUAGES:
            await _async_show(hass, language)
        else:
            remove_dashboard(hass)
    except Exception:  # noqa: BLE001
        _LOGGER.exception("Could not set up the dashboard at /%s", URL_PATH)


async def _async_show(hass: HomeAssistant, language: str) -> None:
    dashboards = _dashboards(hass)
    if dashboards is None:
        _LOGGER.warning(
            "Home Assistant's dashboards are not loaded, so /%s was not created",
            URL_PATH,
        )
        return
    own = bool(hass.data.get(OWN))
    if URL_PATH in dashboards and not own:
        _LOGGER.warning(
            "There is already another dashboard at /%s, so SPP did not create "
            "its own", URL_PATH,
        )
        return

    from homeassistant.components import frontend
    from homeassistant.components.lovelace.dashboard import LovelaceYAML

    page = LovelaceYAML(
        hass,
        URL_PATH,
        {
            "mode": "yaml",
            "title": TITLE,
            "icon": ICON,
            "show_in_sidebar": True,
            "require_admin": False,
            # Absolute, so it does not depend on the config folder.
            "filename": str(dashboard_file(language)),
        },
    )
    await page.async_load(True)  # a bad file fails here, not when opened
    dashboards[URL_PATH] = page
    frontend.async_register_built_in_panel(
        hass,
        "lovelace",
        sidebar_title=TITLE,
        sidebar_icon=ICON,
        frontend_url_path=URL_PATH,
        config={"mode": "yaml"},
        require_admin=False,
        update=own,
    )
    hass.data[OWN] = True
    if own:
        # Offers a refresh on pages that are open in the old language.
        hass.bus.async_fire("lovelace_updated", {"url_path": URL_PATH, "mode": "yaml"})


def remove_dashboard(hass: HomeAssistant) -> None:
    """Take the page away, if SPP made it."""
    if not hass.data.pop(OWN, None):
        return
    from homeassistant.components import frontend

    (_dashboards(hass) or {}).pop(URL_PATH, None)
    frontend.async_remove_panel(hass, URL_PATH)
