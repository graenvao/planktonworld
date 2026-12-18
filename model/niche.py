"""PlanktonWorld occurrence niche model (presence-only, honest by design).

Input: lat, lon, month (+ optional SST degC, chlorophyll mg/m3).
Output: ranked taxa with a relative score, data support, nearest-occurrence
distance and seasonal signal.

Method (per taxon, ratios are vs. the pooled all-taxa observation density.
Note: at a fixed query point the pooled denominator is shared by all taxa,
so it does NOT correct the relative ranking for sampling effort the way a
presence-background model would; it moderates spatial scores (via clipping
and shrinkage) in sparsely sampled locations):
  1. Spatial: Gaussian KDE on the sphere (haversine) with ONE shared
     bandwidth (default 350 km) for every taxon KDE and the pooled
     background KDE. log(kde_taxon / kde_pooled), shrunk toward 0 where
     pooled local density is low (far from any sampling, ratio is noise).
     A shared bandwidth is essential: with different bandwidths the
     density normalisation alone adds a constant log((h_pool/h_taxon)^2)
     offset to every taxon (the old per-taxon 75 km floor vs 400 km pooled
     added +3.35, saturating the +/-3 clip and making the spatial
     component identical for all genera at many presets). 350 km
     (~3 degrees) is broader than the 2-degree env grid and 0.5-degree
     thinning cell, narrower than the 10-degree CV blocks, and matches
     the broad ranges of these genera.
  2. Seasonal: smoothed month distribution; log(p_month / (1/12)),
     shrunk by sample size.
  3. Environment (only if SST/chl present in training AND query):
     diagonal Gaussian niche on (SST, log10 chl); log-likelihood ratio
     vs. pooled env distribution, shrunk by n_env.
  4. Weak retained-record-frequency prior: 0.5 * log(smoothed share of
     retained records). NOT ecological prevalence (counts are capped/thinned).
Combined log-score -> sigmoid `score` and softmax `relative_share`
(temperature-scalable; see evaluate.calibrate_temperature).

IMPORTANT: scores are RELATIVE suitability / ranking shares, not
probabilities of presence. Presence-only data (e.g. OBIS/GBIF) has no
true absences and strong sampling bias, so an absolute probability
would be fabricated. Data support (nearest record, selected-month records
within 500 km, pooled records within 500 km) is reported separately; it is
a display heuristic, not calibrated uncertainty.

Environmental matching: ONE shared rule (lookup_environment / OceanGrid)
is used for training-data preparation, evaluation and the app: the nearest
monthly 2-degree grid cell WITH an SST value, within 500 km; chlorophyll
comes from that same cell if present, else missing. No neighbour-ring or
chlorophyll-preferring search anywhere.
"""
from __future__ import annotations

import csv
import math
import re
import os
from dataclasses import dataclass, field
from datetime import date

import numpy as np

EARTH_R_KM = 6371.0088

# Flexible column aliases so OBIS / GBIF / hand-made CSVs all load.
ALIASES = {
    "taxon": ["taxon", "scientific_name", "scientificname", "species", "class", "label", "name"],
    "lat": ["lat", "latitude", "decimallatitude", "decimal_latitude"],
    "lon": ["lon", "lng", "longitude", "decimallongitude", "decimal_longitude"],
    "month": ["month"],
    "date": ["date", "eventdate", "event_date", "observed_on"],
    "sst": ["sst", "sea_surface_temperature", "temperature", "temp_c", "sst_c"],
    "chl": ["chl", "chlorophyll", "chlorophyll_a", "chl_mg_m3", "chlorophyll_mg_m3"],
    "presence": ["presence", "present", "occurrence_status"],
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance (degrees in, km out)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(np.asarray(lat2, float) - lat1)
    dl = np.radians((np.asarray(lon2, float) - lon1 + 180.0) % 360.0 - 180.0)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


MAX_ENV_CELL_KM = 500.0


class OceanGrid:
    """Monthly ocean climatology grid + THE shared environmental lookup.

    Rule (training prep, evaluation and app all use exactly this): nearest
    cell for the month that has an SST value, within MAX_ENV_CELL_KM;
    chlorophyll from that same cell if present else None. Deterministic
    tie-break: distance, then cell lat, then cell lon.
    Rows are dicts with month/lat/lon and sst|sst_mean_c, chl|chl_median_mg_m3.
    """

    def __init__(self, rows):
        self._by_month = {}
        for r in rows:
            m = int(float(r["month"]))
            sst = _f(r.get("sst", r.get("sst_mean_c")))
            chl = _f(r.get("chl", r.get("chl_median_mg_m3")))
            self._by_month.setdefault(m, []).append(
                (float(r["lat"]), float(r["lon"]), sst, chl))
        for m, cells in self._by_month.items():
            cells.sort()  # deterministic tie-break base order
            arr = np.array([[c[0], c[1]] for c in cells], float)
            self._by_month[m] = {
                "lat": arr[:, 0], "lon": arr[:, 1],
                "sst": np.array([c[2] if c[2] is not None else np.nan
                                 for c in cells], float),
                "chl": np.array([c[3] if c[3] is not None else np.nan
                                 for c in cells], float),
            }

    @classmethod
    def from_csv(cls, path):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            return cls(list(csv.DictReader(fh)))

    def lookup(self, lat, lon, month):
        month = int(month)
        g = self._by_month.get(month)
        if g is None:
            return {"sst": None, "chl": None, "cell_lat": None,
                    "cell_lon": None, "cell_dist_km": None, "usable": False}
        d = haversine_km(lat, lon, g["lat"], g["lon"])
        d = np.where(np.isfinite(g["sst"]), d, np.inf)  # SST required
        i = int(np.argmin(d))
        dist = float(d[i])
        usable = dist <= MAX_ENV_CELL_KM
        return {
            "sst": float(g["sst"][i]) if usable else None,
            "chl": (float(g["chl"][i])
                    if usable and np.isfinite(g["chl"][i]) else None),
            "cell_lat": float(g["lat"][i]), "cell_lon": float(g["lon"][i]),
            "cell_dist_km": round(dist, 1), "usable": usable,
        }


def lookup_environment(lat, lon, month, grid):
    """Shared env lookup; grid is an OceanGrid or an iterable of row dicts."""
    if not isinstance(grid, OceanGrid):
        grid = OceanGrid(grid)
    return grid.lookup(lat, lon, month)


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def parse_month_from_date(s):
    """Month from varied date strings: ISO (2024-04-15, 1997-4-15,
    1989-3-15 0:00:00), US M/D/Y (5/16/2016). Year-only or ambiguous
    ranges (2013, 2001/2002) return None -- never guess."""
    if not s:
        return None
    s = str(s).strip()
    m = re.match(r"^(\d{4})[-/](\d{1,2})(?:[-/ ]|$)", s)
    if m and 1 <= int(m.group(2)) <= 12:
        return int(m.group(2))
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
    if m and 1 <= int(m.group(1)) <= 12:
        return int(m.group(1))
    try:
        return date.fromisoformat(s[:10]).month
    except ValueError:
        return None


def load_occurrences(path):
    """Load occurrences.csv -> list of dicts. Rows with bad coords are dropped
    and counted in the returned stats. Absence rows (presence=0) are kept
    separately for evaluation; they never train the KDE."""
    rows, stats = [], {"dropped_bad_coords": 0, "absences": 0, "total": 0}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{path}: empty / no header")
        col = {}
        lower = {c.strip().lower(): c for c in reader.fieldnames}
        for key, names in ALIASES.items():
            col[key] = next((lower[n] for n in names if n in lower), None)
        if not (col["taxon"] and col["lat"] and col["lon"]):
            raise ValueError(
                f"{path}: need taxon + lat + lon columns "
                f"(aliases {ALIASES['taxon']}/{ALIASES['lat']}/{ALIASES['lon']}); "
                f"got {reader.fieldnames}")
        for raw in reader:
            stats["total"] += 1
            taxon = (raw.get(col["taxon"]) or "").strip()
            lat, lon = _f(raw.get(col["lat"])), _f(raw.get(col["lon"]))
            if not taxon or lat is None or lon is None or not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
                stats["dropped_bad_coords"] += 1
                continue
            month = None
            if col["month"]:
                m = _f(raw.get(col["month"]))
                month = int(m) if m and 1 <= m <= 12 else None
            if month is None and col["date"] and raw.get(col["date"]):
                month = parse_month_from_date(raw[col["date"]])
            presence = 1
            if col["presence"] and str(raw.get(col["presence"], "")).strip() in ("0", "0.0", "absent", "False"):
                presence = 0
                stats["absences"] += 1
            chl = _f(raw.get(col["chl"])) if col["chl"] else None
            rows.append({
                "taxon": taxon, "lat": lat, "lon": lon, "month": month,
                "sst": _f(raw.get(col["sst"])) if col["sst"] else None,
                "chl": chl if (chl is not None and chl > 0) else None,
                "presence": presence,
            })
    return rows, stats


@dataclass
class TaxonProfile:
    taxon: str
    lat: np.ndarray
    lon: np.ndarray
    months: np.ndarray          # 1-12, may contain 0 = unknown
    env: np.ndarray             # (n,2) SST, log10 chl; NaN where missing
    bandwidth_km: float
    month_counts: np.ndarray = field(default=None)
    env_mean: np.ndarray = field(default=None)
    env_sd: np.ndarray = field(default=None)
    n_env: int = 0
    n_env_by_var: tuple = (0, 0)  # (n_sst, n_chl) for per-variable shrinkage


class NicheModel:
    def __init__(self, thin_cell_deg=0.5, max_per_taxon=5000,
                 bandwidth_km=350.0, pooled_bandwidth_km=None, temperature=1.0,
                 w_spatial=1.0, w_season=0.7, w_env=0.8, w_prior=0.5,
                 min_records=5, seed=0):
        self.thin_cell_deg = thin_cell_deg
        self.max_per_taxon = max_per_taxon
        # One shared bandwidth for taxon + pooled KDEs (see module docstring).
        # pooled_bandwidth_km is a deprecated alias: if given, it sets the
        # shared bandwidth for both, never a different pooled-only value.
        self.bandwidth_km = float(pooled_bandwidth_km if pooled_bandwidth_km is not None
                                  else bandwidth_km)
        self.pooled_bandwidth_km = self.bandwidth_km
        self.temperature = temperature
        self.w = (w_spatial, w_season, w_env, w_prior)
        self.min_records = min_records
        self.seed = seed
        self.profiles: dict[str, TaxonProfile] = {}
        self.excluded_taxa: dict[str, int] = {}
        self.n_records = 0

    # ---------- fitting ----------
    def fit(self, rows):
        # Reset ALL fitted state: refitting must equal a fresh fit.
        self.profiles = {}
        self.excluded_taxa = {}
        self.n_records = 0
        pres = [r for r in rows if r.get("presence", 1) == 1]
        if not pres:
            raise ValueError("no presence records to fit")
        by_taxon: dict[str, list] = {}
        for r in pres:
            by_taxon.setdefault(r["taxon"], []).append(r)
        rng = np.random.default_rng(self.seed)
        pooled_lat, pooled_lon, pooled_env = [], [], []
        for taxon, recs in sorted(by_taxon.items()):
            if len(recs) < self.min_records:
                self.excluded_taxa[taxon] = len(recs)
                continue
            # Deterministic representative selection: sort first so thinning
            # (first-per-cell wins) is invariant to input row order.
            recs = sorted(recs, key=lambda r: (r["lat"], r["lon"],
                                               r["month"] or 0,
                                               r["sst"] if r["sst"] is not None else 1e9,
                                               r["chl"] if r["chl"] is not None else 1e9))
            recs = self._thin(recs)
            if len(recs) > self.max_per_taxon:  # deterministic cap, keeps KDE O(n) sane
                idx = rng.choice(len(recs), self.max_per_taxon, replace=False)
                recs = [recs[i] for i in sorted(idx)]
            lat = np.array([r["lat"] for r in recs]); lon = np.array([r["lon"] for r in recs])
            months = np.array([r["month"] or 0 for r in recs], dtype=int)
            env = np.array([[r["sst"] if r["sst"] is not None else np.nan,
                             math.log10(r["chl"]) if r["chl"] else np.nan] for r in recs], float)
            prof = TaxonProfile(taxon, lat, lon, months, env, self.bandwidth_km)
            prof.month_counts = np.bincount(months[months > 0], minlength=13)[1:13].astype(float)
            prof.env_mean, prof.env_sd, prof.n_env, prof.n_env_by_var = \
                self._env_stats(env)
            self.profiles[taxon] = prof
            pooled_lat.append(lat); pooled_lon.append(lon); pooled_env.append(env)
            self.n_records += len(recs)
        if not self.profiles:
            raise ValueError(f"no taxon has >= {self.min_records} records")
        self._pool_lat = np.concatenate(pooled_lat); self._pool_lon = np.concatenate(pooled_lon)
        if len(self._pool_lat) > 30000:  # background cap
            idx = rng.choice(len(self._pool_lat), 30000, replace=False)
            self._pool_lat, self._pool_lon = self._pool_lat[idx], self._pool_lon[idx]
        pool_env = np.vstack(pooled_env)
        self._pool_env_mean, self._pool_env_sd, _, _ = self._env_stats(pool_env)
        return self

    @classmethod
    def from_csv(cls, path, **kw):
        rows, stats = load_occurrences(path)
        model = cls(**kw).fit(rows)
        model.load_stats = stats
        return model

    def _thin(self, recs):
        """One record per (grid cell, month) per taxon: damps sampling clusters
        (a single cruise station with 500 records != 500x the niche)."""
        if not self.thin_cell_deg:
            return recs
        seen, out = set(), []
        for r in recs:
            key = (round(r["lat"] / self.thin_cell_deg), round(r["lon"] / self.thin_cell_deg), r["month"])
            if key not in seen:
                seen.add(key); out.append(r)
        return out

    @staticmethod
    def _env_stats(env):
        """Per-variable stats: n_sst and n_chl tracked separately so sparse
        chlorophyll is not propped up by abundant SST (shrinkage is
        per-variable in predict)."""
        mean = np.full(2, np.nan); sd = np.full(2, np.nan); ns = [0, 0]
        for j in range(2):
            v = env[:, j][np.isfinite(env[:, j])]
            ns[j] = len(v)
            if len(v) >= 5:
                mean[j] = v.mean()
                sd[j] = max(v.std(), 1.5 if j == 0 else 0.35)  # variance floors (SST C / log10 chl)
        return mean, sd, min(ns), tuple(ns)

    # ---------- prediction ----------
    def predict(self, lat, lon, month, sst=None, chl=None, top_k=10,
                env_cell_dist_km=None):
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("lat/lon out of range")
        if not (1 <= int(month) <= 12):
            raise ValueError("month must be 1-12")
        month = int(month)
        q_env = np.array([sst if sst is not None else np.nan,
                          math.log10(chl) if chl and chl > 0 else np.nan], float)
        # pooled background density at query
        d_pool = haversine_km(lat, lon, self._pool_lat, self._pool_lon)
        k_pool = np.exp(-0.5 * (d_pool / self.pooled_bandwidth_km) ** 2)
        # density (per km^2, up to a constant): mean kernel / bandwidth^2.
        # Taxon and pooled KDEs share the bandwidth, so the normalisation
        # cancels in the ratio and adds no constant offset.
        kde_pool = float(k_pool.mean()) / self.pooled_bandwidth_km**2 + 1e-18
        local_ess = float(k_pool.sum())          # effective local sampling effort
        shrink_spatial = local_ess / (local_ess + 5.0)
        n_within_500 = int((d_pool <= 500).sum())
        total = sum(len(p.lat) for p in self.profiles.values())
        w_sp, w_se, w_env, w_pr = self.w
        out = []
        for prof in self.profiles.values():
            d = haversine_km(lat, lon, prof.lat, prof.lon)
            kde = float(np.exp(-0.5 * (d / prof.bandwidth_km) ** 2).mean()) / prof.bandwidth_km**2 + 1e-18
            log_spatial = shrink_spatial * float(np.clip(math.log(kde / kde_pool), -3, 3))
            # season
            mc = prof.month_counts; n_m = mc.sum()
            p_month = (mc[month - 1] + 1.0) / (n_m + 12.0) if n_m else 1 / 12
            shrink_season = n_m / (n_m + 24.0) if n_m else 0.0
            log_season = shrink_season * float(np.clip(math.log(p_month * 12), -2, 2))
            peak_month = int(np.argmax(mc) + 1) if n_m else None
            # environment: per-variable shrinkage (sparse chl stays weak
            # even when SST is abundant; missing var contributes exactly 0)
            log_env, env_used = 0.0, []
            for j, name in enumerate(("sst", "chl")):
                if np.isfinite(q_env[j]) and np.isfinite(prof.env_mean[j]) and np.isfinite(self._pool_env_mean[j]):
                    ll_t = -0.5 * ((q_env[j] - prof.env_mean[j]) / prof.env_sd[j]) ** 2 - math.log(prof.env_sd[j])
                    ll_p = -0.5 * ((q_env[j] - self._pool_env_mean[j]) / self._pool_env_sd[j]) ** 2 - math.log(self._pool_env_sd[j])
                    n_j = prof.n_env_by_var[j]
                    shrink_j = n_j / (n_j + 20.0)
                    log_env += shrink_j * float(np.clip(ll_t - ll_p, -3, 3))
                    env_used.append(name)
            log_env = float(np.clip(log_env, -3, 3))
            prior = math.log((len(prof.lat) + 10.0) / (total + 10.0 * len(self.profiles)))
            log_score = w_sp * log_spatial + w_se * log_season + w_env * log_env + w_pr * prior
            nearest = float(d.min())
            n_month_500 = int(((d <= 500) & (prof.months == month)).sum())
            data_support = self._data_support(
                nearest, n_month_500, n_within_500, env_cell_dist_km)
            out.append({
                "taxon": prof.taxon,
                "log_score": log_score,  # full precision; round only for display
                "score": round(1.0 / (1.0 + math.exp(-log_score)), 4),  # relative, NOT P(presence)
                "nearest_occurrence_km": round(nearest, 1),
                "n_records": int(len(prof.lat)),
                "n_within_500km": int((d <= 500).sum()),
                "n_within_500km_selected_month": n_month_500,
                "seasonal": {"peak_month": peak_month,
                             "query_month_share": round(float(p_month), 4),
                             "seasonal_ratio_vs_uniform": round(float(p_month * 12), 3)},
                "components": {"spatial_log_ratio": log_spatial,
                               "season_log_ratio": log_season,
                               "env_log_ratio": log_env,
                               "env_used": env_used,
                               "prior_log_ratio": prior,
                               "bandwidth_km": prof.bandwidth_km},
                "data_support": data_support,
            })
        # softmax relative share (ranking share; temperature-calibratable)
        ls = np.array([o["log_score"] for o in out]) / max(self.temperature, 1e-6)
        share = np.exp(ls - ls.max()); share /= share.sum()
        for o, s in zip(out, share):
            o["relative_share"] = float(s)
        # Sort on full-precision scores; taxon name breaks exact ties
        # deterministically (never profile insertion order).
        out.sort(key=lambda o: (-o["log_score"], o["taxon"]))
        return {
            "query": {"lat": lat, "lon": lon, "month": month, "sst": sst, "chl": chl},
            "local_sampling": {"records_within_500km_all_taxa": n_within_500,
                               "effective_local_effort": round(local_ess, 2),
                               "spatial_shrinkage": round(shrink_spatial, 3)},
            "caveat": ("Scores are relative suitability vs. sampled background, "
                       "not probability of presence (presence-only data)."),
            "results": out[:top_k] if top_k else out,
        }

    @staticmethod
    def _data_support(nearest_km, n_genus_month_500, n_pooled_500,
                      env_cell_dist_km=None):
        """Data support display heuristic -- NOT calibrated uncertainty.

        Levels: unsupported (no pooled records within 500 km: ranking is
        seasonal/prior/env extrapolation), sparse (no records of this genus
        within 500 km in the selected month, or nearest record >1000 km),
        strong (nearest <=250 km, >=5 selected-month records within 500 km,
        >=20 pooled), else moderate.
        """
        if n_pooled_500 == 0:
            level = "unsupported"
        elif n_genus_month_500 == 0 or nearest_km > 1000:
            level = "sparse"
        elif nearest_km <= 250 and n_genus_month_500 >= 5 and n_pooled_500 >= 20:
            level = "strong"
        else:
            level = "moderate"
        return {
            "level": level,
            "nearest_record_km": round(float(nearest_km), 1),
            "genus_records_within_500km_selected_month": int(n_genus_month_500),
            "pooled_records_within_500km": int(n_pooled_500),
            "env_grid_cell_distance_km": (round(float(env_cell_dist_km), 1)
                                          if env_cell_dist_km is not None
                                          else None),
            "note": "display heuristic, not calibrated uncertainty",
        }
