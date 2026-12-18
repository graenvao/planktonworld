# PlanktonWorld — occurrence niche model

**Question it answers:** given latitude, longitude, month (and optionally
SST / chlorophyll), which plankton taxa best match this location, month and environmental
climatology in the historical dataset, and how much local data supports it?

**What it is not:** it does not predict that a taxon *is present now*, its
abundance/biomass, or a bloom. Occurrence data (OBIS/GBIF-style) is
presence-only and sampling-biased; an absolute "probability of presence"
from it would be fabricated. Scores here are **relative suitability vs.
the pooled observation density**, with data support reported separately.

Status: integrated with the real OBIS sample (28,914 records, 12 genera)
and the Streamlit app (`../app.py`). Real-data spatial-block CV (thinned
test, 200 km train buffer, record-weighted): top-5 0.634 vs prior-only
0.538 / season-only 0.441 / random 0.417, top-1 0.155, MRR 0.364 vs
random 0.259, development-selected temperature T=2.0 — presence-only ranking
metrics, not accuracy.
Full results: `../results/metrics.md`. The synthetic numbers below are
machinery checks only.

## Method

Per taxon, four log-ratio components are combined
(`log_score = 1.0·spatial + 0.7·season + 0.8·env + 0.5·prior`):

1. **Spatial KDE ratio.** Gaussian kernel density on the sphere
   (haversine distances; ONE shared 350 km bandwidth for every taxon KDE
   and the pooled KDE — different bandwidths add a constant
   log((h_pool/h_taxon)²) offset; the old 75 km per-taxon floor vs 400 km
   pooled added +3.35 and saturated the ±3 clip, making the spatial
   component identical for all genera at several presets).
   Divided by the pooled all-taxa KDE: a pooled observation-density
   reference that moderates spatial scores in sparsely sampled locations.
   Honest caveat: at a fixed query point the pooled denominator is shared
   by all taxa, so it does NOT correct the relative ranking for sampling
   effort the way a presence-background model would (it acts via clipping
   and shrinkage only). The log-ratio is shrunk toward 0 where pooled
   local density is low: far from any sampling, the ratio is noise, and
   the model says so via data support instead of pretending.
2. **Seasonal ratio.** Smoothed month distribution (α=1);
   `log(p_month / (1/12))`, shrunk by `n/(n+24)`. Output includes peak
   month and the query month's share / ratio vs. uniform.
3. **Environmental niche (optional).** Diagonal Gaussian on
   (SST, log₁₀ chlorophyll) with variance floors (1.5 °C / 0.35 dex),
   log-likelihood ratio vs. the pooled env distribution, shrunk
   per-variable by `n_var/(n_var+20)` (sparse chlorophyll stays weak even
   when SST is abundant; a missing variable contributes exactly zero). Used only when the variable exists in both
   training data and the query; `components.env_used` states what fired.
4. **Weak retained-record-frequency prior.** `0.5·log(smoothed share of
   retained records)` so common taxa aren't invisible. NOT ecological
   prevalence: counts are latitude-band-capped and thinned.

Pre-processing: records are **spatially thinned** (one per 0.5° cell per
taxon-month) so a single cruise station with 500 records doesn't count
500×; per-taxon cap 5,000 and background cap 30,000 (deterministic)
keep prediction O(n) and fast. Taxa with <5 records are excluded and
reported, not silently modelled.

Outputs per taxon: `score` = sigmoid(log_score) ∈ [0,1] (relative, **not**
P(presence)); `relative_share` = softmax over taxa (sums to 1, ranking
share; temperature-calibratable, below); `nearest_occurrence_km`;
`n_records`, `n_within_500km`, `n_within_500km_selected_month`;
seasonal signal; component breakdown; `data_support` {level
strong/moderate/sparse/unsupported, nearest record km, selected-month
records within 500 km, pooled records within 500 km, env grid-cell
distance} — a display heuristic, NOT calibrated uncertainty (zero pooled
records within 500 km is always `unsupported`). Query-level `local_sampling`
reports records within 500 km (all taxa) and effective local effort.

### Why not logistic regression / MaxEnt / random forest?
Those need background/pseudo-absence points and environmental rasters
sampled at every background point. With point occurrences + optional
point SST/chl, the KDE-ratio + Gaussian-niche model uses exactly the
data available, is transparent (every score decomposes into named
components), and degrades gracefully when env data is missing. If/when
gridded SST/chl climatologies arrive, a presence-background logistic
(MaxNet-style) on env features + the spatial ratio as a feature is the
natural v2 — the evaluation harness below already supports comparing it.

## Evaluation

**Spatial-block cross-validation** (`evaluate.py`): whole 10° lat/lon
blocks are held out together (5 folds, deterministic block hash). The
test pool is thinned globally to one record per taxon/0.5°-cell/month
(same thinning as training), training records within 200 km of any
held-out test-pool record are excluded (checkerboard edge-leakage
buffer), and any ranked-record cap is allocated proportional to fold
pool sizes (record-weighted reporting). Random CV would leak —
neighbouring records share cruises/stations. Metrics are presence-only
ranking metrics: rank of the true taxon at its own location/month →
top-1/5/10 hit rate, MRR, mean percentile, NLL of `relative_share`,
vs. prior-only, season-only, and random baselines on the same ranked
records. If genuine absence rows exist (`presence=0`), per-taxon AUC is
also computed (in-sample, labelled as such). `calibrate_temperature`
grid-searches the softmax temperature minimising out-of-fold NLL on a
nested subset of the same CV's ranked records — development-selected
temperature, chosen on out-of-fold development data, not independently
validated calibration and not a disjoint calibration
set, so NLL at the chosen T is mildly optimistic; rank metrics are
T-invariant. This calibrates the *ranking share*, not a presence
probability.

### Synthetic sanity check (machinery only — invented niches, biased sampling)
3,200 synthetic records, 4 taxa (`examples/make_synthetic.py`):
spatial-block CV (thinned test, 200 km buffer) top-1 0.904 (random
0.25), MRR 0.949, mean NLL 0.281 (random 1.386); best temperature 0.6
(NLL 0.248). This verifies the
pipeline recovers known niches under sampling bias. **It is not evidence
about real plankton.**

## Data contract (`../data/occurrences.csv`)

Required: taxon, lat, lon. Optional: month or date, SST, chlorophyll,
presence (0 = true absence, evaluation only). Column aliases accepted:
`taxon|scientific_name|scientificName|species|class|label`,
`lat|latitude|decimalLatitude`, `lon|lng|longitude|decimalLongitude`,
`month`, `date|eventDate`, `sst|sea_surface_temperature|temperature`,
`chl|chlorophyll|chlorophyll_a`, `presence|present|occurrence_status`.
Bad-coordinate rows are dropped and counted in `load_stats`.
`taxa_seed.json` holds the PlanktonTriage taxa lists (8 known + 4
withheld; 165 SMHI and 50 SYKE class names) as a UI/seed fallback —
the model itself learns its taxa from the CSV.

## Usage

```bash
cd ~/workspace/planktonworld/model
python3 examples/make_synthetic.py /tmp/synth.csv          # demo data
python3 cli.py predict  --data /tmp/synth.csv --lat 58 --lon 20 --month 7 --sst 19 --chl 3
python3 cli.py evaluate --data ../data/occurrences.csv --calibrate
python3 -m unittest discover -s tests -v                   # 31 tests
```

Python API: `from niche import NicheModel; m = NicheModel.from_csv(path);
m.predict(lat, lon, month, sst=None, chl=None, top_k=10)` → JSON-ready dict.
Only dependency: numpy.

## Limitations (say these out loud in any UI/post)

- **Presence-only + sampling bias.** Thinning and shrinkage mitigate,
  not eliminate; the pooled denominator does not correct relative ranking
  for effort. Unsampled ocean (much of the Southern Ocean / open Pacific)
  returns `unsupported` data support by design — that is honesty, not a
  bug, and the UI shows it.
- **No absences → no probability, no accuracy.** Ranking metrics only.
- **Taxonomy is whatever the CSV says.** Lumped classes (e.g.
  `Dinophyceae_smaller_than_30`, `Skeletonema_spp`) model the lump, not a
  species. Mixed ranks in one ranking should be labelled as such.
- **Depth/season mismatch.** Surface SST/chl vs. records from depth, and
  month-of-record vs. climatology, are unmodelled; restrict training to
  upper-layer records if depth is available upstream.
- **Static niche.** No interannual variability, currents/advection, or
  phenology shifts; month is a coarse seasonal signal, not a forecast.
- **Env niche is diagonal Gaussian** — no SST×chl interaction, unimodal
  only. Fine for a prototype; a v2 could use 2-D KDE per taxon.
- Bandwidth (shared 350 km)/shrinkage/weights are principled defaults,
  not tuned on real data. Tune only via the spatial-block CV, and report
  the CV numbers with block size, fold count, thinning, and buffer
  attached.
