"""Issued weather (Open-Meteo previous runs, leads 1-7 days) at wind sites in
the coupled areas, for the Step-1 added-value test.

Sites: src/neighbour_sites.py.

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


from src.neighbour_sites import AREAS   # noqa: E402  (one site list)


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
