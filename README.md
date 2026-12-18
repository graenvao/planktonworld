# PlanktonWorld

**Which plankton genera have historically been recorded near a point in the
ocean, in this month, under conditions like these?**

Click anywhere on the world ocean, pick a month, and PlanktonWorld ranks 12
plankton genera by relative environmental-niche suitability, with the local
climatology SST/chlorophyll, nearest-record distance, seasonal signal, and an
explicit uncertainty for every genus.

> **Honest by design.** This is a genus-level niche model on
> **presence-only** occurrence records. It is **not** real-time
> identification, not a bloom forecast, and its percentages are **ranking
> shares, not probabilities of presence**. Absence of records usually means
> nobody sampled there.

## Data

- **28,914 OBIS occurrence records** across 12 genera (*Skeletonema,
  Chaetoceros, Dinophysis, Thalassiosira, Pseudosolenia, Cerataulina,
  Oocystis, Mesodinium, Aphanizomenon, Pyramimonas, Heterocapsa,
  Eutreptiella*), capped at 500 records per genus per latitude band so
  well-sampled northern coasts don't drown the tropics and Southern Ocean.
  Counts are therefore **not abundance** and not comparable between genera.
- **Ocean grid:** monthly 2° climatology, 2013–2022 — SST from NOAA ERSSTv5
  and chlorophyll-a from NASA Aqua MODIS, both via CoastWatch ERDDAP.
  Climatology, not current conditions.
- Full provenance, licenses, and reproduction steps: [`data/README.md`](data/README.md).
  The app loads a slim bundle in `data/app/` (~4 MB) built by
  `scripts/make_app_data.py`; the full CSVs with per-record dataset/license
  columns stay in `data/`.

## Method

Per genus, four log-ratio components are combined
(`1.0·spatial + 0.7·season + 0.8·environment + 0.5·prior`):

1. **Spatial KDE ratio** — Gaussian kernel density on the sphere divided by
   the pooled all-genera density, which acts as a sampling-effort proxy (the
   standard presence-only background correction). Shrunk toward zero far
   from any sampling, where the ratio is noise.
2. **Seasonal ratio** — smoothed month distribution vs. uniform.
3. **Environmental niche** — diagonal Gaussian on (SST, log₁₀ chlorophyll),
   log-likelihood ratio vs. the pooled environment distribution.
4. **Weak prevalence prior.**

Records are spatially thinned (one per 0.5° cell per genus-month;
28,914 → 13,983) so one cruise station doesn't count hundreds of times.
Ranking shares are a softmax over genera with a temperature calibrated on
held-out data (T = 2.0). Detail: [`model/README.md`](model/README.md).

## Evaluation (presence-only ranking — not accuracy)

Spatial-block cross-validation: whole 10° blocks held out together, 5 folds,
10,000 dated records ranked. At a held-out record's own location/month, how
high does its true genus rank among the 12?

| metric | model | random |
|---|---:|---:|
| top-1 | 0.136 | 0.083 |
| top-5 | **0.595** | 0.417 |
| top-10 | 0.977 | 0.833 |
| MRR | 0.341 | — |
| mean rank | 4.94 / 12 | 6.50 |

Top-5/MRR clearly beat random; top-1 is weak, and we say so. These genera
are broadly distributed, OBIS sampling is biased and band-capped, and the
genus recorded at a point is only one of several plausibly present there.
There are no absence records, so no accuracy/AUC claim is possible.
Per-genus results, calibration, and the full honest reading:
[`results/metrics.md`](results/metrics.md) · [`results/metrics.json`](results/metrics.json).

Sanity check: in the Baltic in July, *Aphanizomenon* (the classic Baltic
summer cyanobacterium) ranks first with low uncertainty and a record 8 km
away; in the South Pacific gyre the same model reports high uncertainty and
near-flat shares. That contrast is the product.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (13 model + 2 app smoke/env-lookup):

```bash
python -m unittest discover -s model/tests
python -m unittest discover -s tests
```

Reproduce evaluation / slim data:

```bash
python scripts/run_evaluation.py   # writes results/metrics.{json,md}
python scripts/make_app_data.py    # writes data/app/*.csv
python scripts/fetch_data.py       # re-fetch OBIS + ERDDAP (slow, optional)
```

CLI prediction without the UI:

```bash
python model/cli.py predict --data data/occurrences.csv \
  --lat 58.5 --lon 20 --month 7 --sst 17.8 --chl 7.1
```

## Limitations

- Presence-only + sampling bias: background correction and thinning mitigate,
  not eliminate. Far from sampled ocean the ranking collapses toward
  seasonal + prior and uncertainty rises — by design.
- Genus-level lumping hides species ecology; some genera also occur in
  fresh/brackish water.
- SST/chlorophyll are monthly climatology at the nearest 2° cell, not
  measurements taken with the sample; depth of record is unmodelled.
- Static niche: no currents, advection, interannual variability, or
  phenology shifts.

## Attribution

Occurrences: Ocean Biodiversity Information System (OBIS), https://obis.org,
and the original datasets listed per record in `data/occurrences.csv`
(CC0 / CC BY / CC BY-NC — check before commercial reuse).
SST: NOAA ERSSTv5. Chlorophyll-a: NASA Aqua MODIS.
