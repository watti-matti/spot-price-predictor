"""Issued weather (Open-Meteo previous runs, leads 1-7 days) at wind sites in
the coupled areas, for the Step-1 added-value test.

Areas and site weights (approximate wind clusters; area weights follow the
ENTSO-E A68 2026 installed wind, SE1 2.3 / SE2 6.3 / SE3 3.5 / SE4 2.1 GW):
  se_north  SE1 + SE2      se_south  SE3 + SE4      ee  Estonia

usage: python studies/fetch_neighbour_weather.py [--out data_store] [--cache DIR]
       python studies/fetch_neighbour_weather.py --analysis --start 2022-12-01
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.data_sources import fetch_weather, fetch_weather_issued   # noqa: E402


def site(name, lat, lon, w):
    return {"name": name, "lat": lat, "lon": lon, "wind_weight": w,
            "solar_weight": w, "temp_weight": w}


AREAS = {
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "data_store")
    ap.add_argument("--cache", type=Path, default=REPO / "data_store" / "wx_cache")
    ap.add_argument("--start", default="2024-03-07")
    ap.add_argument("--end", default=pd.Timestamp.utcnow().strftime("%Y-%m-%d"))
    ap.add_argument("--analysis", action="store_true",
                    help="analysis weather (historical-forecast API) for TRAINING, "
                         "written to market_neighbour_weather.parquet")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / "config" / "regions" / "finland.yaml").read_text(encoding="utf-8"))
    frames = []
    for area, locs in AREAS.items():
        c = copy.deepcopy(cfg)
        c["weather_source"]["locations"] = locs
        w = (fetch_weather(c, args.start, args.end, cache_dir=args.cache) if args.analysis
             else fetch_weather_issued(c, args.start, args.end, cache_dir=args.cache))
        w = w[[k for k in w.columns if k.startswith(("wind_speed", "temperature"))]]
        frames.append(w.add_prefix(f"{area}_"))
        print(f"{area}: {len(w):,} h", flush=True)
    out = pd.concat(frames, axis=1)
    name = "market_neighbour_weather" + ("" if args.analysis else "_issued")
    out.to_parquet(args.out / f"{name}.parquet")
    print(f"wrote {out.shape}")


if __name__ == "__main__":
    main()
