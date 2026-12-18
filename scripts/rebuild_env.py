"""Rebuild occurrence env columns with THE shared lookup rule.

Training prep, evaluation and the app must use identical environmental
matching (Astra P0, 2026-12-19): nearest monthly 2-degree cell WITH SST
within 500 km, chlorophyll from that same cell if present. This script
rewrites data/occurrences.csv sst/chl/grid_lat/grid_lon in place using
model.niche.OceanGrid, and normalises month from date where month was
blank but a date exists. Idempotent.

Usage: python3 scripts/rebuild_env.py
"""
from __future__ import annotations

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from niche import OceanGrid, parse_month_from_date  # noqa: E402


def main() -> None:
    grid = OceanGrid.from_csv(os.path.join(ROOT, "data", "ocean_grid.csv"))
    path = os.path.join(ROOT, "data", "occurrences.csv")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        rows = list(reader)
    n_month_fixed = n_sst = n_chl = n_changed = 0
    for r in rows:
        if not r["month"] and r.get("date"):
            m = parse_month_from_date(r["date"])
            if m:
                r["month"] = str(m)
                n_month_fixed += 1
        old = (r["sst"], r["chl"], r["grid_lat"], r["grid_lon"])
        if r["month"]:
            e = grid.lookup(float(r["lat"]), float(r["lon"]), int(r["month"]))
        else:
            e = {"sst": None, "chl": None, "cell_lat": None, "cell_lon": None,
                 "usable": False}
        if e["usable"]:
            r["sst"] = e["sst"]; n_sst += 1
            r["chl"] = e["chl"] if e["chl"] is not None else ""
            n_chl += e["chl"] is not None
            r["grid_lat"], r["grid_lon"] = e["cell_lat"], e["cell_lon"]
        else:
            r["sst"] = r["chl"] = r["grid_lat"] = r["grid_lon"] = ""
        if tuple(str(x) for x in old) != tuple(str(r[k]) for k in
                                               ("sst", "chl", "grid_lat", "grid_lon")):
            n_changed += 1
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows; month normalised from date: {n_month_fixed}; "
          f"SST matched {n_sst}, chl matched {n_chl}, env changed {n_changed}")


if __name__ == "__main__":
    main()
