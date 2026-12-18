# PlanktonWorld — real-data evaluation

Generated 2026-12-18T22:58:53+00:00 by `scripts/run_evaluation.py` on 28,914 OBIS records (12 genera, latitude-band capped; 13,983 after 0.5° spatial thinning).

## Method

Spatial-block cross-validation: whole 10° lat/lon blocks held out together, 5 folds. The test pool is thinned to one record per taxon/0.5°-cell/month (same thinning as training; 13,070 thinned dated records), training records within 200 km of any record in the held-out fold's thinned test pool are excluded (buffer against checkerboard edge leakage), and the ranked-record cap (10,000) is allocated to folds in proportion to their thinned pool sizes, so headline metrics are record-weighted (10,000 ranked). Random CV would leak through neighbouring records from the same cruises/stations. At each held-out record's location and month (with its climatology SST/chlorophyll), the model ranks all 12 genera; the metric is the rank of the genus actually recorded there. Taxon and pooled spatial KDEs share one 350 km bandwidth (different bandwidths add a constant log-ratio offset that saturates the spatial component). Prior-only and season-only baselines rank by that single component on exactly the same ranked records/folds.

## Results (presence-only ranking — not accuracy)

| metric | model | prior-only | season-only | random |
|---|---:|---:|---:|---:|
| top-1 hit rate | 0.155 | 0.126 | 0.092 | 0.083 |
| top-5 hit rate | 0.634 | 0.538 | 0.441 | 0.417 |
| top-10 hit rate | 0.973 | 0.923 | 0.865 | 0.833 |
| MRR | 0.364 | 0.319 | 0.273 | 0.259 |
| mean rank (of 12) | 4.66 | 5.47 | 6.22 | 6.50 |
| mean percentile | 0.667 | — | — | 0.500 |
| NLL of ranking share (T=1) | 2.417 | — | — | 2.485 |

Per fold (thinned pool → ranked; train dropped by 200 km buffer): fold 0 pool 2,387 → ranked 1,826, buffer-dropped 4,284, top-5 0.553, MRR 0.328; fold 1 pool 1,974 → ranked 1,510, buffer-dropped 1,361, top-5 0.667, MRR 0.390; fold 2 pool 4,500 → ranked 3,443, buffer-dropped 2,946, top-5 0.616, MRR 0.354; fold 3 pool 2,110 → ranked 1,615, buffer-dropped 3,038, top-5 0.654, MRR 0.365; fold 4 pool 2,099 → ranked 1,606, buffer-dropped 4,141, top-5 0.715, MRR 0.403.

### Per genus

| genus | n ranked | top-1 | top-5 | MRR | mean rank |
|---|---:|---:|---:|---:|---:|
| Aphanizomenon | 360 | 0.472 | 0.889 | 0.672 | 2.52 |
| Cerataulina | 946 | 0.204 | 0.819 | 0.444 | 3.68 |
| Chaetoceros | 1260 | 0.228 | 0.536 | 0.407 | 4.84 |
| Dinophysis | 1198 | 0.189 | 0.626 | 0.398 | 4.60 |
| Eutreptiella | 802 | 0.090 | 0.698 | 0.310 | 4.71 |
| Heterocapsa | 780 | 0.072 | 0.514 | 0.274 | 5.35 |
| Mesodinium | 743 | 0.040 | 0.595 | 0.260 | 5.20 |
| Oocystis | 408 | 0.270 | 0.863 | 0.565 | 2.94 |
| Pseudosolenia | 574 | 0.345 | 0.629 | 0.488 | 4.89 |
| Pyramimonas | 811 | 0.042 | 0.544 | 0.238 | 5.38 |
| Skeletonema | 990 | 0.040 | 0.560 | 0.249 | 5.16 |
| Thalassiosira | 1128 | 0.122 | 0.628 | 0.342 | 4.71 |

### Component ablation (identical ranked queries)

| configuration | top-1 | top-5 | MRR |
|---|---:|---:|---:|
| spatial only | 0.154 | 0.632 | 0.361 |
| environment only | 0.118 | 0.548 | 0.318 |
| geography + season + prior | 0.158 | 0.635 | 0.365 |
| full, no prior (prior ablation) | 0.147 | 0.631 | 0.359 |
| full production model | 0.155 | 0.634 | 0.364 |

Environmental component's added value: ΔMRR full vs geography+season+prior = -0.0009. Unique cell-month aggregation (one record per 0.5° cell-month, n=5,515): top-5 0.667, MRR 0.394.

Buffer sensitivity (smaller cap, same protocol): 0 km buffer top-5 0.651 / MRR 0.375 (n=3,000); 100 km buffer top-5 0.637 / MRR 0.367 (n=3,000); 250 km buffer top-5 0.625 / MRR 0.359 (n=3,000).

## Temperature (development-selected, not independently validated)

Temperature selected by minimising spatial out-of-fold log loss on development data; calibration performance is not independently validated. Rank metrics are invariant to T > 0.

Selected softmax temperature **T = 2.0** (grid search minimising out-of-fold NLL of the true genus; NLL by T: 0.25: 4.5881, 0.4: 3.3455, 0.6: 2.7593, 0.8: 2.5218, 1.0: 2.4089, 1.4: 2.3211, 2.0: 2.2973, 3.0: 2.3142, 5.0: 2.357). T > 1 means the raw ranking shares were overconfident; the app uses this development-selected temperature. Selection is on out-of-fold predictions from the same CV used for reporting (nested subset of the ranked records) — not a disjoint calibration set — so NLL at the chosen T is mildly optimistic; top-k/MRR do not depend on T. This calibrates the *ranking share* only — it is still not a probability of presence.

## Honest reading

Presence-only ranking: at a held-out record's own location/month (whole 10-degree blocks held out, test thinned to one record per taxon/0.5-degree-cell/month, train records within 200 km of the held-out pool excluded, record-weighted reporting), how high does its true genus rank among the 12? Model top-5 0.634 / MRR 0.364 vs prior-only top-5 0.538 / MRR 0.319, season-only top-5 0.441 / MRR 0.273, random top-5 0.417 / MRR 0.259. Top-1 is weak: these genera are broadly distributed, OBIS sampling is biased and band-capped, and a genus recorded at a point is only one of several plausibly present there. These numbers are NOT accuracy and NOT probability of presence.

- No absence records exist in this dataset (`absence_auc` is null), so no AUC/accuracy claim is possible.
- The sample is capped per latitude band (max 500/band/genus), so record counts are not abundance and not comparable between genera.
- SST/chlorophyll are 2013–2022 monthly climatology values at the nearest 2° ocean cell, not measurements taken with the sample.
- Genus-level lumping hides species-level ecology; several of these genera also occur in fresh/brackish water.
