# PlanktonWorld data

Real open data only. No synthetic, interpolated-as-observed, or invented
records. Fetched 2026-12-18T21:45:37.808661+00:00 by `../scripts/fetch_data.py`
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
  `month`, `date`, `sst`, `chl`. `sst`/`chl` are the 2013-2022 monthly
  climatology values of the nearest 2 deg ocean-grid cell for the record's
  month (blank if no month or no ocean cell; coastal records may
  use a neighbouring ring cell when their own 2 deg cell is land in
  ERSST — the cell actually used is in `grid_lat`/`grid_lon`) — the same source a map click
  queries, so training and query env match. OBIS's own enriched fields are
  kept separately: `sst_obis_biooracle`, `sss_obis_biooracle`,
  `bathymetry_m`, `shore_distance_m`. Also: `scientific_name`, `genus`,
  `species`, `aphia_id` (WoRMS), `depth_m`, `basis_of_record`, `marine`
  (WoRMS environment flag), `country_code`, `dataset_id`, `license`,
  `occurrence_id`, `lat_band`.
- `ocean_grid.csv` — long format: one row per (month, 2 deg cell) that has
  SST and/or chlorophyll. `sst_mean_c` (mean of monthly values 2013-2022),
  `chl_median_mg_m3` / `chl_mean_mg_m3`, with `*_n_years` = number of
  yearly monthly values that went into each cell.
- `fetch_summary.json` — counts, coverage, licenses, parameters of the run.

Per-dataset attribution (433 datasets: title, publisher, citation,
dataset-level license): [`ATTRIBUTION.md`](ATTRIBUTION.md) /
[`ATTRIBUTION.csv`](ATTRIBUTION.csv), built by
`scripts/build_attribution.py` from the OBIS dataset API.

## Sources, endpoints, licenses

### Occurrences: OBIS
- Endpoint: `GET https://api.obis.org/v3/occurrence?scientificname=<genus>&size=<cap>&geometry=<WKT polygon>`
  (verified working at fetch time; full records fetched because OBIS
  `fields=` drops the enriched environmental fields).
- Sampling: 12 genera x 6 latitude bands
  (-90..-60, -60..-30, -30..0, 0..30, 30..60, 60..90), cap
  500 records per band (max 3,000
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
| Skeletonema | 222,853 | 2,617 |
| Chaetoceros | 1,043,024 | 2,996 |
| Dinophysis | 226,690 | 2,733 |
| Thalassiosira | 440,435 | 3,000 |
| Pseudosolenia | 17,203 | 2,024 |
| Cerataulina | 75,846 | 2,286 |
| Oocystis | 36,245 | 1,256 |
| Mesodinium | 191,644 | 2,745 |
| Aphanizomenon | 30,434 | 1,013 |
| Pyramimonas | 132,292 | 2,919 |
| Heterocapsa | 107,666 | 2,780 |
| Eutreptiella | 79,281 | 2,545 |

Coverage of kept sample: 28914 records, lat [-81.9953, 88.7450027466],
lon [-179.87067, 180.0], years [1878.0, 2025.0],
95.3% with month, 95.3% joined
to grid SST, 70.7% joined to grid chlorophyll,
97.0% with OBIS Bio-ORACLE SST,
96.2% flagged marine (WoRMS),
433 source datasets,
256 distinct scientific names.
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
- Period: 2013-2022 for both variables (consistent recent-decade monthly
  climatology). This is **not** a WMO 30-year climate normal, not current
  conditions, and not a forecast. Copernicus Marine was not used (its
  full products need an account); World Ocean Atlas was not needed once
  ERSSTv5 + MODIS verified on ERDDAP.
- Grid: 132821 (month, cell) rows;
  131856 with SST, 99508 with
  chlorophyll. Land cells are absent (no row) rather than zero-filled.

## Reproduce

```bash
python3 scripts/fetch_data.py                 # everything (~10-20 min, sequential)
python3 scripts/fetch_data.py --skip-ocean    # occurrences only (sst/chl left blank)
python3 scripts/fetch_data.py --cap-per-band 250 --years 2013 2022
```

Counts will drift as OBIS/ERDDAP ingest new data; `fetch_summary.json`
records what a given run actually got.
