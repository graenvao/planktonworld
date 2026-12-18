#!/usr/bin/env python3
"""PlanktonWorld data layer: real open data only, no synthetic records.

Fetches, sequentially (OBIS asks clients not to parallelize downloads):

1. OBIS occurrences (https://api.obis.org/v3/occurrence) for 12 plankton
   genera. Sampling is stratified by 6 latitude bands x cap-per-band so the
   sample is not purely the northern-hemisphere / coastal sampling bias of
   OBIS. This is a capped presence-only sample, NOT a census and NOT
   abundance. OBIS enriches records with sst/sss (Bio-ORACLE based),
   bathymetry (EMODnet/GEBCO) and shoredistance (OpenStreetMap); those are
   kept as *_obis columns. NOTE: passing OBIS `fields=` drops the enriched
   environmental fields, so we fetch full records and subset locally.

2. Ocean monthly climatology grid (2 deg x 2 deg, 2013-2022 mean/median of
   monthly values) from NOAA CoastWatch ERDDAP:
   - SST: nceiErsstv5_LonPM180 (NOAA ERSSTv5, monthly, native 2 deg)
   - Chlorophyll-a: erdMH1chlamday_R2022SQ (NASA Aqua MODIS, monthly
     composite, native 4 km) point-subsampled every 48th pixel (~2 deg).
     Point subsampling is not area averaging; per-cell n_years is reported
     and the median across years is used (chl is roughly log-normal and
     coastal pixels are extreme).
   This is a 10-year monthly climatology, not a WMO 30-year normal and not
   current conditions.

3. Occurrences are joined to the grid by nearest 2 deg cell + month to add
   `sst` / `chl` columns in the same units/source a map click will query,
   so model training env and query env match. Records with no month or no
   ocean grid cell (inland/freshwater/land cell) keep blank sst/chl.

Outputs (data/): occurrences.csv, ocean_grid.csv, fetch_summary.json,
README.md (regenerated with the run's counts).

Usage: python3 scripts/fetch_data.py [--skip-occurrences] [--skip-ocean]
       [--cap-per-band 500] [--years 2013 2022]
Stdlib only.
"""
import argparse
import csv
import io
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
UA = {"User-Agent": "PlanktonWorld-data/0.1 (open-data research prototype)"}

TAXA = ["Skeletonema", "Chaetoceros", "Dinophysis", "Thalassiosira",
        "Pseudosolenia", "Cerataulina", "Oocystis", "Mesodinium",
        "Aphanizomenon", "Pyramimonas", "Heterocapsa", "Eutreptiella"]
LAT_BANDS = [(-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 90)]

OBIS = "https://api.obis.org/v3/occurrence"
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
SST_DS = "nceiErsstv5_LonPM180"          # var: sst, degree_C, 2 deg monthly
CHL_DS = "erdMH1chlamday_R2022SQ"        # var: chlor_a, mg m-3, 4 km monthly


def fetch(url, timeout=180, retries=3):
    """GET with retry/backoff. Returns bytes. Raises after retries."""
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            wait = 5 * (attempt + 1)
            print(f"  retry {attempt + 1}/{retries} after {e!r}; sleep {wait}s",
                  file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed after {retries} tries: {url}") from last


# ---------------------------------------------------------------- OBIS ----
def obis_query(params):
    url = OBIS + "?" + urllib.parse.urlencode(params)
    return json.loads(fetch(url, timeout=120))


def fetch_occurrences(cap_per_band):
    rows, seen, per_taxon = [], set(), {}
    for taxon in TAXA:
        total = obis_query({"scientificname": taxon, "size": 1})["total"]
        kept, band_totals = 0, {}
        for lo, hi in LAT_BANDS:
            wkt = (f"POLYGON((-180 {lo},180 {lo},180 {hi},"
                   f"-180 {hi},-180 {lo}))")
            d = obis_query({"scientificname": taxon, "size": cap_per_band,
                            "geometry": wkt})
            band_totals[f"{lo}..{hi}"] = d["total"]
            for r in d["results"]:
                lat, lon = r.get("decimalLatitude"), r.get("decimalLongitude")
                if lat is None or lon is None:
                    continue
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    continue
                if r.get("absence") is True or r.get("dropped") is True:
                    continue
                key = r.get("id") or "|".join(
                    str(r.get(k)) for k in
                    ("occurrenceID", "decimalLatitude", "decimalLongitude",
                     "eventDate", "scientificName"))
                if key in seen:
                    continue
                seen.add(key)
                date = str(r.get("eventDate") or "")
                m = re.match(r"(\d{4})-(\d{2})", date)
                # source dates include ranges ("2007-2015") and malformed
                # values ("2012-30-01"): only accept a real month 1-12
                month = int(m.group(2)) if m and 1 <= int(m.group(2)) <= 12 else ""
                year = r.get("date_year") or (int(m.group(1)) if m else "")
                try:
                    year = int(year)
                except (TypeError, ValueError):
                    year = ""
                rows.append({
                    "taxon": taxon,
                    "lat": lat, "lon": lon,
                    "month": month,
                    "date": date, "year": year,
                    "sst": "", "chl": "",  # filled from ocean grid below
                    "grid_lat": "", "grid_lon": "",
                    "scientific_name": r.get("scientificName") or "",
                    "genus": r.get("genus") or "",
                    "species": r.get("species") or "",
                    "aphia_id": r.get("aphiaID") or "",
                    "depth_m": r.get("depth", ""),
                    "sst_obis_biooracle": r.get("sst", ""),
                    "sss_obis_biooracle": r.get("sss", ""),
                    "bathymetry_m": r.get("bathymetry", ""),
                    "shore_distance_m": r.get("shoredistance", ""),
                    "basis_of_record": r.get("basisOfRecord") or "",
                    "marine": r.get("marine", ""),
                    "country_code": r.get("countryCode") or "",
                    "dataset_id": r.get("dataset_id") or "",
                    "license": r.get("license") or "",
                    "occurrence_id": r.get("id") or "",
                    "lat_band": f"{lo}..{hi}",
                })
                kept += 1
            time.sleep(0.3)  # polite, sequential per OBIS guidance
        per_taxon[taxon] = {"obis_total_available": total,
                            "band_totals": band_totals, "kept": kept}
        print(f"{taxon}: kept {kept} of {total} available in OBIS")
    return rows, per_taxon


# -------------------------------------------------------------- ERDDAP ----
def erddap_month(dataset, var, month, y0, y1, extra_dims, lat_c, lon_c):
    """One griddap CSV request: same calendar month, y0..y1, stride 12 in
    time. Returns {(lat, lon): [values]} with lat/lon snapped to the 2 deg
    grid (nearest even degree)."""
    day = "16" if dataset == CHL_DS else "15"
    t = f"[({y0}-{month:02d}-{day}T00:00:00Z):12:({y1}-{month:02d}-{day}T00:00:00Z)]"
    url = (f"{ERDDAP}/{dataset}.csv?{var}"
           + urllib.parse.quote(t + extra_dims + lat_c + lon_c, safe=""))
    text = fetch(url, timeout=300).decode("utf-8", "replace")
    cells = defaultdict(list)
    reader = csv.DictReader(io.StringIO(text))
    for i, row in enumerate(reader):
        if i == 0:
            continue  # units row
        # sanity: every returned timestamp must be the requested month
        if int(row["time"][5:7]) != month:
            raise RuntimeError(f"{dataset} returned time {row['time']} "
                               f"for month {month}")
        try:
            v = float(row[var])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        lat = round(float(row["latitude"]) / 2) * 2
        lon = round(float(row["longitude"]) / 2) * 2
        if lon == 180:
            lon = -180
        cells[(lat, lon)].append(v)
    return cells


def fetch_ocean_grid(y0, y1):
    grid = {}  # (month, lat, lon) -> dict
    for month in range(1, 13):
        print(f"ocean grid month {month:02d}: SST ({SST_DS}) ...")
        sst = erddap_month(SST_DS, "sst", month, y0, y1, "[(0.0)]",
                           "[(-88.0):1:(88.0)]", "[(-180.0):1:(178.0)]")
        print(f"ocean grid month {month:02d}: chlorophyll ({CHL_DS}) ...")
        chl = erddap_month(CHL_DS, "chlor_a", month, y0, y1, "",
                           "[(88.0):48:(-88.0)]", "[(-180.0):48:(178.0)]")
        for (lat, lon) in set(sst) | set(chl):
            s, c = sst.get((lat, lon), []), chl.get((lat, lon), [])
            grid[(month, lat, lon)] = {
                "month": month, "lat": lat, "lon": lon,
                "sst_mean_c": round(statistics.fmean(s), 3) if s else "",
                "sst_n_years": len(s),
                "chl_median_mg_m3": round(statistics.median(c), 4) if c else "",
                "chl_mean_mg_m3": round(statistics.fmean(c), 4) if c else "",
                "chl_n_years": len(c),
            }
        print(f"  month {month:02d}: {len(sst)} SST cells, {len(chl)} chl cells")
    return grid


def join_env(rows, grid):
    """Nearest 2 deg cell + month -> sst/chl on each occurrence.

    Coastal records often fall in a 2 deg cell ERSST treats as land, so if
    the exact cell has no SST we search the surrounding ring of cells
    (Chebyshev distance 1, i.e. centre within ~2-4 deg) and use the first
    cell with SST, preferring one that also has chlorophyll. The cell used
    is recorded in grid_lat/grid_lon so the approximation is auditable.
    """
    n_sst = n_chl = 0
    for r in rows:
        r["sst"] = r["chl"] = r["grid_lat"] = r["grid_lon"] = ""
        if r["month"] in ("", None):
            continue
        month = int(r["month"])
        lat = max(-88, min(88, round(float(r["lat"]) / 2) * 2))
        lon = round(float(r["lon"]) / 2) * 2
        if lon == 180:
            lon = -180
        candidates = []
        for dla in (0, -2, 2):
            for dlo in (0, -2, 2):
                cla = max(-88, min(88, lat + dla))
                clo = ((lon + dlo + 180) % 360) - 180
                cell = grid.get((month, cla, clo))
                if cell and cell["sst_mean_c"] != "":
                    ring = 0 if (dla == 0 and dlo == 0) else 1
                    candidates.append(
                        (ring, cell["chl_median_mg_m3"] == "", cell))
        if not candidates:
            continue
        cell = sorted(candidates, key=lambda c: (c[0], c[1]))[0][2]
        r["sst"] = cell["sst_mean_c"]; n_sst += 1
        r["grid_lat"], r["grid_lon"] = cell["lat"], cell["lon"]
        if cell["chl_median_mg_m3"] != "":
            r["chl"] = cell["chl_median_mg_m3"]; n_chl += 1
    return n_sst, n_chl


# -------------------------------------------------------------- output ----
def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}: {len(rows)} rows, {os.path.getsize(path)} bytes")


def coverage(rows):
    def rng(key):
        vals = []
        for r in rows:
            try:
                vals.append(float(r[key]))
            except (TypeError, ValueError):
                pass
        return [min(vals), max(vals)] if vals else None
    return {
        "n": len(rows),
        "lat_range": rng("lat"), "lon_range": rng("lon"),
        "year_range": rng("year"),
        "pct_with_month": round(100 * sum(r["month"] != "" for r in rows)
                                / max(len(rows), 1), 1),
        "pct_with_grid_sst": round(100 * sum(r["sst"] != "" for r in rows)
                                   / max(len(rows), 1), 1),
        "pct_with_grid_chl": round(100 * sum(r["chl"] != "" for r in rows)
                                   / max(len(rows), 1), 1),
        "pct_with_obis_sst": round(
            100 * sum(r["sst_obis_biooracle"] != "" for r in rows)
            / max(len(rows), 1), 1),
        "pct_marine_flag_true": round(
            100 * sum(str(r["marine"]) == "True" for r in rows)
            / max(len(rows), 1), 1),
        "unique_datasets": len({r["dataset_id"] for r in rows if r["dataset_id"]}),
        "unique_scientific_names": len({r["scientific_name"] for r in rows}),
        "licenses": dict(Counter(r["license"] or "(not stated per record)"
                                 for r in rows)),
        "basis_of_record": dict(Counter(r["basis_of_record"] for r in rows)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-per-band", type=int, default=500)
    ap.add_argument("--years", nargs=2, type=int, default=[2013, 2022],
                    metavar=("Y0", "Y1"))
    ap.add_argument("--skip-occurrences", action="store_true")
    ap.add_argument("--skip-ocean", action="store_true")
    ap.add_argument("--rejoin-only", action="store_true",
                    help="re-join existing occurrences.csv to existing "
                         "ocean_grid.csv (no network)")
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    y0, y1 = args.years
    summary = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(),
               "cap_per_lat_band": args.cap_per_band,
               "lat_bands": LAT_BANDS, "climatology_years": [y0, y1]}

    if args.rejoin_only:
        with open(os.path.join(DATA, "fetch_summary.json")) as f:
            summary = json.load(f)
        grid = {}
        with open(os.path.join(DATA, "ocean_grid.csv")) as f:
            for r in csv.DictReader(f):
                grid[(int(r["month"]), int(r["lat"]), int(r["lon"]))] = {
                    "month": int(r["month"]), "lat": int(r["lat"]),
                    "lon": int(r["lon"]),
                    "sst_mean_c": float(r["sst_mean_c"])
                    if r["sst_mean_c"] != "" else "",
                    "chl_median_mg_m3": float(r["chl_median_mg_m3"])
                    if r["chl_median_mg_m3"] != "" else ""}
        with open(os.path.join(DATA, "occurrences.csv")) as f:
            rows = list(csv.DictReader(f))
        for r in rows:  # normalise month/year from the raw date string
            m = re.match(r"(\d{4})-(\d{2})", r["date"] or "")
            r["month"] = int(m.group(2)) if m and 1 <= int(m.group(2)) <= 12 else ""
            try:
                r["year"] = int(float(r["year"]))
            except (TypeError, ValueError):
                r["year"] = ""
        n_sst, n_chl = join_env(rows, grid)
        print(f"rejoin: sst on {n_sst}/{len(rows)}, chl on {n_chl}/{len(rows)}")
        fields = list(rows[0].keys())
        for extra in ("grid_lon", "grid_lat"):  # canonical position after chl
            if extra in fields:
                fields.remove(extra)
            fields.insert(fields.index("chl") + 1, extra)
        write_csv(os.path.join(DATA, "occurrences.csv"), rows, fields)
        summary["occurrences_coverage"] = coverage(rows)
        summary["occurrences_by_taxon_coverage"] = {
            t: coverage([r for r in rows if r["taxon"] == t]) for t in TAXA}
        with open(os.path.join(DATA, "fetch_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        write_readme(summary)
        return

    grid = {}
    if not args.skip_ocean:
        grid = fetch_ocean_grid(y0, y1)
        grows = [grid[k] for k in sorted(grid)]
        write_csv(os.path.join(DATA, "ocean_grid.csv"), grows,
                  ["month", "lat", "lon", "sst_mean_c", "sst_n_years",
                   "chl_median_mg_m3", "chl_mean_mg_m3", "chl_n_years"])
        summary["ocean_grid"] = {
            "rows": len(grows),
            "cells_per_month": {str(m): sum(1 for r in grows
                                            if r["month"] == m)
                                for m in range(1, 13)},
            "sst_cells": sum(r["sst_mean_c"] != "" for r in grows),
            "chl_cells": sum(r["chl_median_mg_m3"] != "" for r in grows),
        }

    if not args.skip_occurrences:
        rows, per_taxon = fetch_occurrences(args.cap_per_band)
        if grid:
            n_sst, n_chl = join_env(rows, grid)
            print(f"grid join: sst on {n_sst}/{len(rows)}, "
                  f"chl on {n_chl}/{len(rows)} occurrences")
        fields = list(rows[0].keys())
        write_csv(os.path.join(DATA, "occurrences.csv"), rows, fields)
        summary["occurrences_per_taxon"] = per_taxon
        summary["occurrences_coverage"] = coverage(rows)
        summary["occurrences_by_taxon_coverage"] = {
            t: coverage([r for r in rows if r["taxon"] == t]) for t in TAXA}

    with open(os.path.join(DATA, "fetch_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    write_readme(summary)
    print("done:", json.dumps({k: summary[k] for k in summary
                               if k in ("ocean_grid",)}, indent=1))


def write_readme(s):
    per = s.get("occurrences_per_taxon", {})
    cov = s.get("occurrences_coverage", {})
    grid = s.get("ocean_grid", {})
    y0, y1 = s["climatology_years"]
    taxon_lines = "\n".join(
        f"| {t} | {per[t]['obis_total_available']:,} | {per[t]['kept']:,} |"
        for t in TAXA if t in per)
    readme = f"""# PlanktonWorld data

Real open data only. No synthetic, interpolated-as-observed, or invented
records. Fetched {s['fetched_at_utc']} by `../scripts/fetch_data.py`
(stdlib only, sequential requests). Machine-readable run record:
`fetch_summary.json`.

## What this is / is not

Presence-only occurrence records + a monthly ocean climatology grid, for an
honest niche/occurrence model: "which taxa have historically been recorded
near here, in this month, under conditions like these?" It is **not**
satellite species identification, not current presence, not abundance, and
not a probability of presence. OBIS sampling is heavily biased toward
coasts, the northern hemisphere, and monitoring stations; absence of a
record means nobody recorded it there, not that it is absent.

## Files

- `occurrences.csv` — capped OBIS sample (see sampling below). First
  columns match the model contract: `taxon` (queried genus), `lat`, `lon`,
  `month`, `date`, `sst`, `chl`. `sst`/`chl` are the {y0}-{y1} monthly
  climatology values of the nearest 2 deg ocean-grid cell for the record's
  month (blank if no month or no ocean cell; coastal records may\n  use a neighbouring ring cell when their own 2 deg cell is land in\n  ERSST — the cell actually used is in `grid_lat`/`grid_lon`) — the same source a map click
  queries, so training and query env match. OBIS's own enriched fields are
  kept separately: `sst_obis_biooracle`, `sss_obis_biooracle`,
  `bathymetry_m`, `shore_distance_m`. Also: `scientific_name`, `genus`,
  `species`, `aphia_id` (WoRMS), `depth_m`, `basis_of_record`, `marine`
  (WoRMS environment flag), `country_code`, `dataset_id`, `license`,
  `occurrence_id`, `lat_band`.
- `ocean_grid.csv` — long format: one row per (month, 2 deg cell) that has
  SST and/or chlorophyll. `sst_mean_c` (mean of monthly values {y0}-{y1}),
  `chl_median_mg_m3` / `chl_mean_mg_m3`, with `*_n_years` = number of
  yearly monthly values that went into each cell.
- `fetch_summary.json` — counts, coverage, licenses, parameters of the run.

## Sources, endpoints, licenses

### Occurrences: OBIS
- Endpoint: `GET https://api.obis.org/v3/occurrence?scientificname=<genus>&size=<cap>&geometry=<WKT polygon>`
  (verified working at fetch time; full records fetched because OBIS
  `fields=` drops the enriched environmental fields).
- Sampling: 12 genera x 6 latitude bands
  (-90..-60, -60..-30, -30..0, 0..30, 30..60, 60..90), cap
  {s['cap_per_lat_band']} records per band (max {6 * s['cap_per_lat_band']:,}
  per genus), deduplicated by OBIS record id, records flagged
  absence/dropped or without valid coordinates excluded. Stratifying by
  latitude band deliberately over-samples tropics/Southern Ocean relative
  to raw OBIS volume; within a band, records are in OBIS's default order
  (not random, not abundance-weighted). Do not treat counts as abundance
  or compare raw counts between taxa/bands as if effort were equal.
- OBIS enriched fields: `sst`/`sss` are Bio-ORACLE based, `bathymetry`
  EMODnet/GEBCO based, `shoredistance` OpenStreetMap based (negative =
  inland), per https://www.obis.org/data/access/ . These are climatology /
  lookup values at the record location, not measurements taken with the
  sample.
- License: OBIS source datasets are CC0, CC BY, or CC BY-NC; the per-record
  `license` column carries what OBIS returned (often blank per record —
  see `fetch_summary.json`). Attribution: Ocean Biodiversity Information
  System (OBIS), https://obis.org , plus the original datasets
  (`dataset_id`). Respect CC BY-NC terms for any commercial use; check
  dataset-level licenses before redistributing subsets commercially.

| genus (query) | OBIS records available | kept in occurrences.csv |
|---|---:|---:|
{taxon_lines}

Coverage of kept sample: {cov.get('n', '?')} records, lat {cov.get('lat_range')},
lon {cov.get('lon_range')}, years {cov.get('year_range')},
{cov.get('pct_with_month')}% with month, {cov.get('pct_with_grid_sst')}% joined
to grid SST, {cov.get('pct_with_grid_chl')}% joined to grid chlorophyll,
{cov.get('pct_with_obis_sst')}% with OBIS Bio-ORACLE SST,
{cov.get('pct_marine_flag_true')}% flagged marine (WoRMS),
{cov.get('unique_datasets')} source datasets,
{cov.get('unique_scientific_names')} distinct scientific names.
Some genera (e.g. Oocystis, Aphanizomenon) also occur in fresh/brackish
water; such records are kept and flagged (`marine`, negative
`shore_distance_m`), not silently deleted — filter downstream if the
product is ocean-only.

### Ocean grid: NOAA CoastWatch ERDDAP
- SST: `nceiErsstv5_LonPM180` — NOAA ERSSTv5, monthly, native 2 deg,
  variable `sst` (degree_C). License per dataset metadata: "No constraints
  on data access or use" (free redistribution, no warranty).
- Chlorophyll-a: `erdMH1chlamday_R2022SQ` — NASA Aqua MODIS L3SMI monthly
  composite, native 4 km, variable `chlor_a` (mg m-3), point-subsampled
  every 48th pixel (~2 deg) to match the SST grid. Point subsampling is
  **not** area averaging: a coastal/bloom pixel can dominate a cell, which
  is why the median across years is the headline value and `chl_n_years`
  is reported (cloud/ice/land -> missing years). License: NASA Earth
  Science Data Information Policy,
  https://science.nasa.gov/earth-science/earth-science-data/data-information-policy/
  (free use/redistribution with attribution to NASA MODIS; no warranty).
- Endpoint pattern:
  `GET https://coastwatch.pfeg.noaa.gov/erddap/griddap/<dataset>.csv?<var>[(<y0>-MM-..):12:(<y1>-MM-..)]...`
  (time stride 12 = same calendar month each year; script asserts every
  returned timestamp is the requested month).
- Period: {y0}-{y1} for both variables (consistent recent-decade monthly
  climatology). This is **not** a WMO 30-year climate normal, not current
  conditions, and not a forecast. Copernicus Marine was not used (its
  full products need an account); World Ocean Atlas was not needed once
  ERSSTv5 + MODIS verified on ERDDAP.
- Grid: {grid.get('rows', '?')} (month, cell) rows;
  {grid.get('sst_cells', '?')} with SST, {grid.get('chl_cells', '?')} with
  chlorophyll. Land cells are absent (no row) rather than zero-filled.

## Reproduce

```bash
python3 scripts/fetch_data.py                 # everything (~10-20 min, sequential)
python3 scripts/fetch_data.py --skip-ocean    # occurrences only (sst/chl left blank)
python3 scripts/fetch_data.py --cap-per-band 250 --years 2013 2022
```

Counts will drift as OBIS/ERDDAP ingest new data; `fetch_summary.json`
records what a given run actually got.
"""
    with open(os.path.join(DATA, "README.md"), "w") as f:
        f.write(readme)
    print("wrote data/README.md")


if __name__ == "__main__":
    main()
