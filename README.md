# PlanktonWorld

**Which of 12 plankton genera best match this location, month and
environmental climatology in our historical dataset?**

Click anywhere on the world ocean, pick a month, and PlanktonWorld ranks 12
plankton genera by relative environmental-niche suitability, with the local
climatology SST/chlorophyll, nearest-record distance, seasonal signal, and
explicit data support for every genus.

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
   the pooled all-genera observation density, a reference that moderates
   spatial scores where sampling is sparse (at a fixed point the pooled
   denominator is shared by all genera, so it does not correct the relative
   ranking for sampling effort). Taxon and pooled KDEs share
   one 350 km bandwidth: different bandwidths add a constant
   log((h_pool/h_taxon)²) offset to every genus, which previously (75 km
   per-genus floor vs 400 km pooled) saturated the spatial component and made
   it identical for all genera at several presets. 350 km (~3°) is broader
   than the 2° env grid and 0.5° thinning cell, narrower than the 10° CV
   blocks. Shrunk toward zero far from any sampling, where the ratio is noise.
2. **Seasonal ratio** — smoothed month distribution vs. uniform.
3. **Environmental niche** — diagonal Gaussian on (SST, log₁₀ chlorophyll),
   log-likelihood ratio vs. the pooled environment distribution.
4. **Weak retained-record-frequency prior** (not ecological prevalence).

Records are spatially thinned (one per 0.5° cell per genus-month;
28,914 → 13,983) so one cruise station doesn't count hundreds of times.
Ranking shares are a softmax over genera with a development-selected
temperature (T = 2.0, chosen by minimising spatial out-of-fold log loss on
development data; calibration is not independently validated, and rank
metrics don't depend on T). Environmental matching uses ONE shared rule
in training prep, evaluation and the app: nearest monthly cell with SST
within 500 km, chlorophyll from that same cell.
Detail: [`model/README.md`](model/README.md).

## Evaluation (presence-only ranking — not accuracy)

Spatial-block cross-validation: whole 10° blocks held out together, 5 folds,
test pool thinned to one record per genus/0.5°-cell/month (13,070 thinned
dated records), training records within 200 km of any held-out test-pool
record excluded, and the 10,000 ranked-record cap allocated to folds in
proportion to pool size (record-weighted). At a held-out record's own
location/month, how high does its true genus rank among the 12?

| metric | model | prior-only | season-only | random |
|---|---:|---:|---:|---:|
| top-1 | 0.155 | 0.126 | 0.092 | 0.083 |
| top-5 | **0.634** | 0.538 | 0.441 | 0.417 |
| top-10 | 0.973 | 0.923 | 0.865 | 0.833 |
| MRR | 0.364 | 0.319 | 0.273 | 0.259 |
| mean rank | 4.66 / 12 | 5.47 | 6.21 | 6.50 |

Top-5/MRR beat the prior-only, season-only, and random baselines on the same
ranked records; top-1 is weak, and we say so. Component ablation on
identical queries: spatial-only MRR 0.361, environment-only 0.318,
geography+season+prior 0.365, full model 0.364 — i.e. the environmental
niche component adds essentially nothing beyond geography+season+prior at
this coarse 2° climatology resolution (ΔMRR −0.0009), and we report that
rather than claiming demonstrated environmental predictive value. These genera
are broadly distributed, OBIS sampling is biased and band-capped, and the
genus recorded at a point is only one of several plausibly present there.
There are no absence records, so no accuracy/AUC claim is possible.
Per-genus results, calibration, and the full honest reading:
[`results/metrics.md`](results/metrics.md) · [`results/metrics.json`](results/metrics.json).

Sanity check: in the Baltic in July, *Aphanizomenon* (the classic Baltic
summer cyanobacterium) ranks first (share 0.240) with **strong** data
support (54 records within 500 km in July, nearest 8 km). In the South
Pacific gyre every genus reads **unsupported** (zero pooled records within
500 km; nearest records ~545 km away) even though shares still rank — the
app shows that contrast instead of a fake confidence number.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (31 model + 2 app smoke/env-lookup):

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

- Presence-only + sampling bias: thinning/shrinkage mitigate, not
  eliminate. Far from sampled ocean the ranking collapses toward seasonal
  + prior and data support reads `unsupported` — by design.
- Genus-level lumping hides species ecology; some genera also occur in
  fresh/brackish water.
- SST/chlorophyll are monthly climatology at the nearest 2° cell, not
  measurements taken with the sample; depth of record is unmodelled.
- Static niche: no currents, advection, interannual variability, or
  phenology shifts.

## License & attribution

Code is MIT-licensed ([`LICENSE`](LICENSE)) — **code only; the data is not
MIT-licensed.** See [`NOTICE`](NOTICE): occurrence records include CC BY-NC
records (513) and 26,187 records with a blank per-record license string, so
treat the data as non-commercial unless you verify dataset-level licenses.
Occurrences: Ocean Biodiversity Information System (OBIS), https://obis.org,
and the 433 original datasets in [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)
(titles, publishers, citations, dataset-level licenses).
SST: NOAA ERSSTv5. Chlorophyll-a: NASA Aqua MODIS.
