# Gemini critique — PlanktonWorld

- Date: 2026-12-19
- Source: Gemini via `custom.gemini` connector (`gemini-3.5-flash-lite` helper)
- Prompt scope: scientific validity of click-map plankton niche prediction from OBIS occurrences + SST/chlorophyll, top pitfalls, wow demo features, honest claim wording, name/tagline options.
- Note: the helper truncated long replies, so this is assembled verbatim from three calls (main critique, claims, names). No build was done.

## 1. Scientific Validity

**Defensibility as a Demo:** Yes, this is entirely defensible as a portfolio or hackathon demo. It mirrors standard Species Distribution Modeling (SDM) workflows (e.g., MaxNet, Random Forest) used in marine macroecology.

**What it is estimating:**
* Environmental niche suitability (the statistical probability that a given location's physical/chemical conditions match where a taxon has been recorded historically).
* Macro-scale biogeographic patterns (e.g., polar vs. tropical assemblages).

**What it is NOT estimating:**
* Real-time biological reality. It does not predict actual biomass, real-time blooms, or metabolic activity today. It predicts *habitat potential* based on climatological averages.

---

## 2. Top Pitfalls & Cheap Mitigations

Ranked from least to most likely to make a marine ecologist roll their eyes:

1. **Sampling Bias in OBIS (Severity: High)**
   * *Problem:* OBIS data clusters heavily near marine stations, shipping lanes, and wealthy nations. You are predicting sampling effort, not biology.
   * *Mitigation:* Apply a spatial thinning filter to occurrence records or include "distance to nearest major research station/coastline" as a background feature.
2. **Presence-Only Pseudo-Absence Trap (Severity: High)**
   * *Problem:* Treating non-recorded cells as true absences leads to massive false negatives for rare taxa.
   * *Mitigation:* Use background pseudo-absence points sampled randomly across the ocean, weighted by environmental distance, and use presence-background models (like MaxEnt/MaxNet).
3. **Depth & Seasonality Mismatch (Severity: Medium)**
   * *Problem:* Surface SST and Chl-a are matched against plankton hauled from 200m depth, or summer data is mixed with winter.
   * *Mitigation:* Restrict the training dataset strictly to upper-layer casts (0–10 meters) and aggregate environmental layers into seasonal climatologies rather than raw monthly grids.
4. **Taxonomic Lumping (Severity: Medium)**
   * *Problem:* Grouping broad phyla (e.g., "Diatoms") hides massive ecological variation between species.
   * *Mitigation:* Explicitly label the output as "Functional Group / Genus-level Niche Suitability," not species-level ecology.
5. **Spatial Autocorrelation Leakage (Severity: Low for demo, High for rigor)**
   * *Problem:* Random train/test splits leak neighboring pixels, making validation accuracy artificially high (AUC > 0.95).
   * *Mitigation:* Use spatial block cross-validation (e.g., block out entire ocean basins for testing).

---

## 3. "Wow" Demo Features (60-Second Impact)

1. **The "Time Machine" Slider:** Drag a year or month slider to watch the predicted niche suitability map shift dynamically with historical SST/Chl-a anomalies (e.g., El Niño years).
2. **Instant "Ecological Twin" Finder:** Clicking a point instantly highlights 3 other geographically distant ocean coordinates with matching predicted plankton communities.
3. **Radar Chart Fingerprint:** Clicking a spot pops up a clean multivariate radar chart showing *why* it scored high (e.g., optimal temperature, high nitrate proxy, moderate salinity).
4. **Confidence Uncertainty Mask:** Toggle a "Model Confidence" overlay that dims areas with high prediction uncertainty (low OBIS data density), proving the model knows what it doesn't know.
5. **Taxa "Drift" Dropdown:** Switch taxa instantly and watch the heatmap morph in real-time from cold-water copepods to warm-water dinoflagellates.

---

### 4. Honest Claim Wording

**Safe Claims:**
1. "PlanktonWorld visualizes environmental niche associations of marine plankton species using historical OBIS occurrence records combined with global SST and chlorophyll data."
2. "The platform highlights potential thermal and trophic ranges for selected plankton taxa based on overlapping spatial-environmental observations."
3. "Users can interactively explore where environmental conditions match historical occurrence envelopes for specific marine microorganisms."

**Claims to Avoid:**
1. "PlanktonWorld predicts real-time plankton blooms and shifts in marine ecosystems."
2. "The tool maps the exact current distribution of all global plankton species."
3. "Our model definitively proves direct causation between specific environmental variables and plankton presence."

---

### 5. Name/Tagline Options

PlanktonMap: Where SST meets species distribution.
NicheScope: Visualizing marine biodiversity baselines.
Planktr: Interactive OBIS environmental matching.
DriftCheck: Mapping plankton niche suitability.
TaxaGrid: Exploring regional plankton habitats.

*Drop PlanktonWorld; it sounds like an overclaimed theme park rather than a scientific niche demo.*
