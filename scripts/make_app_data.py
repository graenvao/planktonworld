"""Build the slim deploy bundle under data/app/ from the full CSVs.

The app only needs taxon/lat/lon/month/sst/chl for occurrences and
month/lat/lon/sst/chl for the ocean grid. Full provenance columns stay in
data/occurrences.csv + data/README.md. Keeps the Streamlit deploy small
and fast to load. Usage: python3 scripts/make_app_data.py
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    out = os.path.join(ROOT, "data", "app")
    os.makedirs(out, exist_ok=True)
    occ = pd.read_csv(os.path.join(ROOT, "data", "occurrences.csv"),
                      usecols=["taxon", "lat", "lon", "month", "date",
                               "sst", "chl"])
    # Normalise month from date (blank month + explicit date must not be
    # silently dropped from the deployment fit), and keep full coordinate
    # precision so the slim fit retains exactly the same records.
    import sys
    sys.path.insert(0, os.path.join(ROOT, "model"))
    from niche import parse_month_from_date
    occ["month"] = occ["month"].fillna(
        occ["date"].map(parse_month_from_date).astype(float))
    occ = occ.drop(columns=["date"])
    occ.to_csv(os.path.join(out, "occurrences_slim.csv"), index=False)

    grid = pd.read_csv(os.path.join(ROOT, "data", "ocean_grid.csv"),
                       usecols=["month", "lat", "lon", "sst_mean_c",
                                "chl_median_mg_m3"])
    grid = grid.rename(columns={"sst_mean_c": "sst",
                                "chl_median_mg_m3": "chl"})
    # No rounding: app lookup must return identical values to training.
    grid.to_csv(os.path.join(out, "ocean_grid_slim.csv"), index=False)
    for f in ("occurrences_slim.csv", "ocean_grid_slim.csv"):
        p = os.path.join(out, f)
        print(f, os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
