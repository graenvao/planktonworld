# PlanktonWorld — real-data evaluation

Generated 2026-12-18T22:04:25+00:00 by `scripts/run_evaluation.py` on 28,914 OBIS records (12 genera, latitude-band capped; 13,983 after 0.5° spatial thinning).

## Method

Spatial-block cross-validation: whole 10° lat/lon blocks held out together, 5 folds, up to 2,000 dated test records per fold (10,000 ranked). Random CV would leak through neighbouring records from the same cruises/stations. At each held-out record's location and month (with its climatology SST/chlorophyll), the model ranks all 12 genera; the metric is the rank of the genus actually recorded there.

## Results (presence-only ranking — not accuracy)

| metric | model | random baseline |
|---|---:|---:|
| top-1 hit rate | 0.136 | 0.083 |
| top-5 hit rate | 0.595 | 0.417 |
| top-10 hit rate | 0.977 | 0.833 |
| MRR | 0.341 | — |
| mean rank (of 12) | 4.94 | 6.50 |
| mean percentile | 0.642 | 0.500 |
| NLL of ranking share (T=1) | 2.400 | 2.485 |

Per fold: fold 0 top-5 0.620, MRR 0.344; fold 1 top-5 0.626, MRR 0.349; fold 2 top-5 0.545, MRR 0.323; fold 3 top-5 0.597, MRR 0.325; fold 4 top-5 0.585, MRR 0.365.

### Per genus

| genus | n ranked | top-1 | top-5 | MRR | mean rank |
|---|---:|---:|---:|---:|---:|
| Aphanizomenon | 340 | 0.709 | 0.909 | 0.806 | 2.04 |
| Cerataulina | 801 | 0.277 | 0.799 | 0.500 | 3.51 |
| Chaetoceros | 1014 | 0.227 | 0.736 | 0.432 | 4.07 |
| Dinophysis | 915 | 0.208 | 0.750 | 0.433 | 3.84 |
| Eutreptiella | 881 | 0.049 | 0.543 | 0.259 | 5.71 |
| Heterocapsa | 988 | 0.026 | 0.324 | 0.191 | 6.58 |
| Mesodinium | 1026 | 0.048 | 0.386 | 0.226 | 6.41 |
| Oocystis | 444 | 0.104 | 0.797 | 0.445 | 3.75 |
| Pseudosolenia | 654 | 0.283 | 0.668 | 0.462 | 4.52 |
| Pyramimonas | 1063 | 0.020 | 0.447 | 0.216 | 5.75 |
| Skeletonema | 925 | 0.024 | 0.438 | 0.225 | 5.60 |
| Thalassiosira | 949 | 0.085 | 0.737 | 0.335 | 4.46 |

## Temperature calibration

Best softmax temperature **T = 2.0** (grid search minimising held-out NLL of the true genus; NLL by T: 0.25: 4.3896, 0.4: 3.258, 0.6: 2.7214, 0.8: 2.5028, 1.0: 2.3983, 1.4: 2.3169, 2.0: 2.2958, 3.0: 2.3142, 5.0: 2.358). T > 1 means the raw ranking shares were overconfident; the app uses the calibrated temperature. This calibrates the *ranking share* only — it is still not a probability of presence.

## Honest reading

Presence-only ranking: at a held-out record's own location/month (whole 10-degree blocks held out), how high does its true genus rank among the 12? Top-5 and MRR beat the random baseline, but top-1 is weak: these genera are broadly distributed, OBIS sampling is biased and band-capped, and a genus recorded at a point is only one of several plausibly present there. These numbers are NOT accuracy and NOT probability of presence.

- No absence records exist in this dataset (`absence_auc` is null), so no AUC/accuracy claim is possible.
- The sample is capped per latitude band (max 500/band/genus), so record counts are not abundance and not comparable between genera.
- SST/chlorophyll are 2013–2022 monthly climatology values at the nearest 2° ocean cell, not measurements taken with the sample.
- Genus-level lumping hides species-level ecology; several of these genera also occur in fresh/brackish water.
