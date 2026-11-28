"""v2.22.0 SE1 term: live fetches (SE2 prices, SE3 nuclear outages)."""
from __future__ import annotations

import asyncio

from .test_openmeteo_time_alignment import api_client_mod  # noqa: F401


def _session(payload_for):
    class Resp:
        def __init__(self, url):
            self.url = url
            self.status = 200

        def raise_for_status(self):
            return None

        async def json(self):
            return payload_for(self.url)

    class Ctx:
        def __init__(self, url):
            self.url = url

        async def __aenter__(self):
            return Resp(self.url)

        async def __aexit__(self, *a):
            return False

    class Session:
        urls: list = []

        def get(self, url, params=None, **kw):
            self.urls.append(url)
            return Ctx(url)

    return Session()


def test_parse_umm_by_area(api_client_mod):  # noqa: F811
    data = {"items": [
        {"eventStatus": 1, "productionUnits": [
            {"areaName": "SE3", "fuelType": 14, "name": "Oskarshamn 3", "installedCapacity": 1400,
             "timePeriods": [{"eventStart": "2026-01-10T00:00:00Z", "eventStop": "2026-01-12T00:00:00Z",
                              "unavailableCapacity": 1400, "availableCapacity": 0}]},
            {"areaName": "FI", "fuelType": 14, "name": "Olkiluoto 3", "installedCapacity": 1600,
             "timePeriods": [{"eventStart": "2026-01-10T00:00:00Z", "eventStop": "2026-01-11T00:00:00Z",
                              "unavailableCapacity": 1600, "availableCapacity": 0}]},
            {"areaName": "SE3", "fuelType": 20, "name": "Hydro", "timePeriods": [{}]}]},
        {"eventStatus": 3, "productionUnits": [
            {"areaName": "SE3", "fuelType": 14, "name": "Forsmark Block1", "timePeriods": [{}]}]}]}
    out = api_client_mod.parse_umm_nuclear(data, ("FI", "SE3"))
    assert [e["plant"] for e in out["SE3"]] == ["Oskarshamn 3"]      # other fuel and cancelled dropped
    assert [e["plant"] for e in out["FI"]] == ["Olkiluoto 3"]
    assert out["SE3"][0]["area"] == "SE3"


def test_fi_schedule_unchanged_by_the_area_split(api_client_mod):  # noqa: F811
    data = {"items": [{"eventStatus": 1, "productionUnits": [
        {"areaName": "SE3", "fuelType": 14, "name": "Ringhals 4", "timePeriods": [
            {"eventStart": "2026-01-10T00:00:00Z", "eventStop": "2026-01-11T00:00:00Z",
             "unavailableCapacity": 1134}]},
        {"areaName": "FI", "fuelType": 14, "name": "Loviisa 1", "timePeriods": [
            {"eventStart": "2026-01-10T00:00:00Z", "eventStop": "2026-01-11T00:00:00Z",
             "unavailableCapacity": 507}]}]}]}
    s = _session(lambda url: data)
    fi = asyncio.run(api_client_mod.SpotPriceApiClient(s).fetch_nuclear_outage_schedule())
    assert [e["plant"] for e in fi] == ["Loviisa 1"]


def test_neighbour_prices_fetch_se2_on_request(api_client_mod):  # noqa: F811
    def payload(url):
        if "elering" in url:
            return {"data": {"ee": []}}
        return [{"time_start": "2026-01-10T00:00:00+01:00", "EUR_per_kWh": 0.05}]
    s = _session(payload)
    out = asyncio.run(api_client_mod.SpotPriceApiClient(s).fetch_neighbor_prices(("SE1", "SE2", "SE3")))
    assert set(out) == {"ee", "se1", "se2", "se3"}
    assert out["se2"][0]["price_eur_mwh"] == 50.0
    assert any("_SE2.json" in u for u in s.urls)
    default = asyncio.run(api_client_mod.SpotPriceApiClient(_session(payload)).fetch_neighbor_prices())
    assert set(default) == {"ee", "se1", "se3"}
