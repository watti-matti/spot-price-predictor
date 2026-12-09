"""Download the candidate Step-1 sources for the added-value tests.

  ENTSO-E A44  day-ahead prices for the zones around FI
  ENTSO-E A65  load: day-ahead forecast (A01) and realised (A16)
  ENTSO-E A72  hydro reservoir filling (SE, NO zones)
  Nord Pool UMM nuclear unavailability, every message version (keyless)
  Nord Pool UMM transmission unavailability, every message version (keyless)
  ENTSO-E A11  realised physical flows on the Finnish borders
  ENTSO-E A75  realised generation per type (SE wind/nuclear/hydro, NO4, EE)

The ENTSO-E key is read from a local env file into this process only and
is never printed. Output: <out>/market_*.parquet (gitignored data_store).

usage: python studies/fetch_market_history.py --key-file <.env> [--out data_store]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src import entsoe_client as ec   # noqa: E402
from src import umm_history as um     # noqa: E402

PRICE_ZONES = ("SE1", "SE2", "SE3", "SE4", "EE", "LV", "LT", "DE_LU", "PL", "NO4", "DK1")
LOAD_ZONES = ("FI", "SE1", "SE2", "SE3", "SE4", "EE")
FLOW_BORDERS = (("SE1", "FI"), ("NO4", "FI"), ("FI", "EE"), ("SE3", "FI"))
GENERATION = (("SE1", "B19"), ("SE1", "B12"), ("SE1", "B11"),
              ("SE2", "B19"), ("SE2", "B12"), ("SE2", "B11"),
              ("SE3", "B19"), ("SE3", "B14"), ("SE3", "B12"), ("SE3", "B11"),
              ("SE4", "B19"), ("NO4", "B12"), ("NO4", "B19"),
              ("EE", "B07"), ("EE", "B19"))
RESERVOIR_ZONES = ("SE1", "SE2", "SE3", "SE4", "NO1", "NO2", "NO3", "NO4", "NO5", "FI")


def read_key(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(?:export\s+)?ENTSO_E_API_KEY\s*=\s*(.*)\s*$", line)
        if m:
            os.environ["ENTSO_E_API_KEY"] = m.group(1).strip().strip('"').strip("'")
            return
    raise SystemExit("ENTSO_E_API_KEY not found in key file")


def save(frame: dict, out: Path, name: str) -> None:
    df = pd.DataFrame(frame)
    df.to_parquet(out / f"market_{name}.parquet")
    print(f"  {name}: {df.shape[0]:,} rows, {df.index.min()} .. {df.index.max()}, "
          f"coverage {df.notna().mean().round(3).to_dict()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "data_store")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--only", default="prices,load,reservoir,umm")
    args = ap.parse_args()
    only = set(args.only.split(","))
    read_key(args.key_file)
    args.out.mkdir(parents=True, exist_ok=True)
    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end = (datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc) if args.end
           else datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0))
    clients = []

    def grab(label, fn):
        cl = ec.EntsoeClient(timeout=180)
        clients.append(cl)
        try:
            s = fn(cl)
            print(f"    {label}: {len(s):,} points", flush=True)
            return s
        except ec.EntsoeError as e:               # message never holds the key
            print(f"    {label}: FAILED ({e})", flush=True)
            return pd.Series(dtype=float)

    def many(zones, fn):
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {z: ex.submit(grab, z, lambda cl, z=z: fn(cl, z)) for z in zones}
        return {z: f.result() for z, f in futs.items()}

    if "prices" in only:
        print("A44 day-ahead prices", flush=True)
        save(many(PRICE_ZONES, lambda cl, z: cl.day_ahead_prices(z, start, end)),
             args.out, "prices")
    if "load" in only:
        for proc, name in (("A01", "load_da"), ("A16", "load_actual")):
            print(f"A65 load {proc}", flush=True)
            save(many(LOAD_ZONES, lambda cl, z, proc=proc: cl.load(z, start, end, proc)),
                 args.out, name)
    if "reservoir" in only:
        print("A72 reservoirs", flush=True)
        save(many(RESERVOIR_ZONES, lambda cl, z: cl.reservoir(z, start, end)),
             args.out, "reservoir")
    if "umm" in only:
        print("UMM nuclear messages", flush=True)
        m = um.fetch_messages(start - pd.Timedelta(days=120), end)
        m.to_parquet(args.out / "market_umm_nuclear.parquet")
        print(f"  umm: {len(m):,} rows, {m['message_id'].nunique():,} messages, "
              f"areas {sorted(m['area'].dropna().unique())}", flush=True)
    if "umm_tx" in only:
        print("UMM transmission messages", flush=True)
        m = um.fetch_transmission(start - pd.Timedelta(days=120), end)
        m.to_parquet(args.out / "market_umm_transmission.parquet")
        print(f"  umm_tx: {len(m):,} rows, {m['message_id'].nunique():,} messages", flush=True)
    if "flows" in only:
        print("A11 physical flows", flush=True)
        pairs = [(a, b) for a, b in FLOW_BORDERS] + [(b, a) for a, b in FLOW_BORDERS]
        save(many([f"{a}>{b}" for a, b in pairs],
                  lambda cl, ab: cl.physical_flows(*ab.split(">"), start, end)),
             args.out, "flows")
    if "generation" in only:
        print("A75 realised generation per type", flush=True)
        save(many([f"{z}_{p}" for z, p in GENERATION],
                  lambda cl, zp: cl.actual_generation(*zp.split("_"), start, end)),
             args.out, "generation")
    print(f"ENTSO-E requests: {sum(c.requests_made for c in clients)}")


if __name__ == "__main__":
    main()
