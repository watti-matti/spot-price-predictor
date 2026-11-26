"""Wind sites in the coupled neighbour areas (v2.21.0 neighbour wind).

One list for the data store, the study fetch and the trainer. The trainer
copies it into the model artifact's `neighbour_wind` block, and the
integration fetches exactly those sites live, so training and inference
always use the same sites.

Areas and site weights (approximate wind clusters; area weights follow the
ENTSO-E A68 2026 installed wind, SE1 2.3 / SE2 6.3 / SE3 3.5 / SE4 2.1 GW):
  se_north  SE1 + SE2      se_south  SE3 + SE4      ee  Estonia
"""
from __future__ import annotations


def site(name: str, lat: float, lon: float, w: float) -> dict:
    return {"name": name, "lat": lat, "lon": lon, "wind_weight": w,
            "solar_weight": w, "temp_weight": w}


AREAS: dict[str, list[dict]] = {
    "se_north": [site("SE1 Markbygden / Pitea", 65.45, 20.75, 0.18),
                 site("SE1 Norrbotten inland", 66.10, 21.60, 0.09),
                 site("SE2 Vasterbotten inland", 64.55, 18.60, 0.30),
                 site("SE2 Jamtland", 63.20, 14.90, 0.25),
                 site("SE2 Vasternorrland", 62.80, 17.20, 0.18)],
    "se_south": [site("SE3 Vanern", 58.90, 13.30, 0.22),
                 site("SE3 Dalarna", 60.60, 15.00, 0.16),
                 site("SE3 Ostergotland", 58.40, 15.60, 0.12),
                 site("SE3 Gotland", 57.50, 18.50, 0.12),
                 site("SE4 Skane", 55.80, 13.50, 0.20),
                 site("SE4 Kalmar", 56.70, 16.20, 0.10),
                 site("SE4 Blekinge", 56.20, 15.20, 0.08)],
    "ee": [site("EE Paldiski", 59.30, 24.00, 0.35),
           site("EE Laane", 58.90, 23.60, 0.35),
           site("EE Hiiumaa / Parnu", 58.60, 23.30, 0.30)],
}


def fetch_analysis(config: dict, start: str, end: str, cache_dir=None):
    """Analysis weather (historical-forecast API) per area: columns
    `<area>_wind_speed_weighted`, `<area>_temperature_weighted`."""
    import copy

    import pandas as pd

    from src.data_sources import fetch_weather

    frames = []
    for area, locs in AREAS.items():
        c = copy.deepcopy(config)
        c["weather_source"]["locations"] = locs
        w = fetch_weather(c, start, end, cache_dir=cache_dir)
        w = w[[k for k in w.columns if k.startswith(("wind_speed", "temperature"))]]
        frames.append(w.add_prefix(f"{area}_"))
    return pd.concat(frames, axis=1)
