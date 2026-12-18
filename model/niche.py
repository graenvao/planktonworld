"""PlanktonWorld occurrence niche model (presence-only, honest by design).

Input: lat, lon, month (+ optional SST degC, chlorophyll mg/m3).
Output: ranked taxa with a relative score, uncertainty, nearest-occurrence
distance and seasonal signal.

Method (per taxon, all ratios are vs. the pooled all-taxa background, which
acts as a sampling-effort proxy -- the standard presence-only correction):
  1. Spatial: Gaussian KDE on the sphere (haversine), per-taxon bandwidth
     from median nearest-neighbour distance (clipped 75-750 km).
     log(kde_taxon / kde_pooled), shrunk toward 0 where pooled local
     density is low (far from any sampling, the ratio is noise).
  2. Seasonal: smoothed month distribution; log(p_month / (1/12)),
     shrunk by sample size.
  3. Environment (only if SST/chl present in training AND query):
     diagonal Gaussian niche on (SST, log10 chl); log-likelihood ratio
     vs. pooled env distribution, shrunk by n_env.
  4. Weak prevalence prior: 0.5 * log(smoothed share of records).
Combined log-score -> sigmoid `score` and softmax `relative_share`
(temperature-scalable; see evaluate.calibrate_temperature).

IMPORTANT: scores are RELATIVE suitability / ranking shares, not
probabilities of presence. Presence-only data (e.g. OBIS/GBIF) has no
true absences and strong sampling bias, so an absolute probability
would be fabricated. Uncertainty is reported separately and explicitly.
"""
from __future__ import annotations

import csv
import math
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


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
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
                s = str(raw[col["date"]]).strip()[:10]
                try:
                    month = date.fromisoformat(s).month
                except ValueError:
                    parts = s.replace("/", "-").split("-")
                    if len(parts) >= 2:
                        m = _f(parts[1])
                        month = int(m) if m and 1 <= m <= 12 else None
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


class NicheModel:
    def __init__(self, thin_cell_deg=0.5, max_per_taxon=5000,
                 pooled_bandwidth_km=400.0, temperature=1.0,
                 w_spatial=1.0, w_season=0.7, w_env=0.8, w_prior=0.5,
                 min_records=5, seed=0):
        self.thin_cell_deg = thin_cell_deg
        self.max_per_taxon = max_per_taxon
        self.pooled_bandwidth_km = pooled_bandwidth_km
        self.temperature = temperature
        self.w = (w_spatial, w_season, w_env, w_prior)
        self.min_records = min_records
        self.seed = seed
        self.profiles: dict[str, TaxonProfile] = {}
        self.excluded_taxa: dict[str, int] = {}
        self.n_records = 0

    # ---------- fitting ----------
    def fit(self, rows):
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
            recs = self._thin(recs)
            if len(recs) > self.max_per_taxon:  # deterministic cap, keeps KDE O(n) sane
                idx = rng.choice(len(recs), self.max_per_taxon, replace=False)
                recs = [recs[i] for i in sorted(idx)]
            lat = np.array([r["lat"] for r in recs]); lon = np.array([r["lon"] for r in recs])
            months = np.array([r["month"] or 0 for r in recs], dtype=int)
            env = np.array([[r["sst"] if r["sst"] is not None else np.nan,
                             math.log10(r["chl"]) if r["chl"] else np.nan] for r in recs], float)
            prof = TaxonProfile(taxon, lat, lon, months, env, self._bandwidth(lat, lon, rng))
            prof.month_counts = np.bincount(months[months > 0], minlength=13)[1:13].astype(float)
            prof.env_mean, prof.env_sd, prof.n_env = self._env_stats(env)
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
        self._pool_env_mean, self._pool_env_sd, _ = self._env_stats(pool_env)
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
    def _bandwidth(lat, lon, rng):
        n = len(lat)
        if n < 3:
            return 500.0
        idx = rng.choice(n, min(n, 300), replace=False)
        d = haversine_km(lat[idx][:, None], lon[idx][:, None], lat[None, :], lon[None, :])
        np.fill_diagonal(d, np.inf) if d.shape[0] == d.shape[1] else None
        nn = np.min(np.where(d > 0, d, np.inf), axis=1)
        med = float(np.median(nn[np.isfinite(nn)])) if np.any(np.isfinite(nn)) else 300.0
        return float(np.clip(2.0 * med, 75.0, 750.0))

    @staticmethod
    def _env_stats(env):
        mean = np.full(2, np.nan); sd = np.full(2, np.nan); n = 0
        for j in range(2):
            v = env[:, j][np.isfinite(env[:, j])]
            if len(v) >= 5:
                mean[j] = v.mean()
                sd[j] = max(v.std(), 1.5 if j == 0 else 0.35)  # variance floors (SST C / log10 chl)
                n = max(n, len(v))
        return mean, sd, n

    # ---------- prediction ----------
    def predict(self, lat, lon, month, sst=None, chl=None, top_k=10):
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
        # density (per km^2, up to a constant): mean kernel / bandwidth^2,
        # so KDEs with different bandwidths are comparable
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
            # environment
            log_env, env_used, env_z = 0.0, [], None
            ll_taxon = ll_pool = 0.0
            for j, name in enumerate(("sst", "chl")):
                if np.isfinite(q_env[j]) and np.isfinite(prof.env_mean[j]) and np.isfinite(self._pool_env_mean[j]):
                    ll_taxon += -0.5 * ((q_env[j] - prof.env_mean[j]) / prof.env_sd[j]) ** 2 - math.log(prof.env_sd[j])
                    ll_pool += -0.5 * ((q_env[j] - self._pool_env_mean[j]) / self._pool_env_sd[j]) ** 2 - math.log(self._pool_env_sd[j])
                    env_used.append(name)
                    z = abs(q_env[j] - prof.env_mean[j]) / prof.env_sd[j]
                    env_z = z if env_z is None else max(env_z, z)
            if env_used:
                shrink_env = prof.n_env / (prof.n_env + 20.0)
                log_env = shrink_env * float(np.clip(ll_taxon - ll_pool, -3, 3))
            prior = math.log((len(prof.lat) + 10.0) / (total + 10.0 * len(self.profiles)))
            log_score = w_sp * log_spatial + w_se * log_season + w_env * log_env + w_pr * prior
            nearest = float(d.min())
            uncertainty = self._uncertainty(len(prof.lat), nearest, n_within_500,
                                            bool(env_used), env_z, shrink_spatial)
            out.append({
                "taxon": prof.taxon,
                "log_score": round(log_score, 4),
                "score": round(1.0 / (1.0 + math.exp(-log_score)), 4),  # relative, NOT P(presence)
                "nearest_occurrence_km": round(nearest, 1),
                "n_records": int(len(prof.lat)),
                "n_within_500km": int((d <= 500).sum()),
                "seasonal": {"peak_month": peak_month,
                             "query_month_share": round(float(p_month), 4),
                             "seasonal_ratio_vs_uniform": round(float(p_month * 12), 3)},
                "components": {"spatial_log_ratio": round(log_spatial, 3),
                               "season_log_ratio": round(log_season, 3),
                               "env_log_ratio": round(log_env, 3),
                               "env_used": env_used,
                               "bandwidth_km": round(prof.bandwidth_km, 1)},
                "uncertainty": uncertainty,
            })
        # softmax relative share (ranking share; temperature-calibratable)
        ls = np.array([o["log_score"] for o in out]) / max(self.temperature, 1e-6)
        share = np.exp(ls - ls.max()); share /= share.sum()
        for o, s in zip(out, share):
            o["relative_share"] = round(float(s), 6)
        out.sort(key=lambda o: -o["log_score"])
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
    def _uncertainty(n, nearest_km, n_within_500, env_used, env_z, shrink_spatial):
        """0 (well-supported) .. 1 (guesswork), from data support only."""
        u = 0.0
        u += 0.25 * (1.0 - min(n, 200) / 200.0)                    # few records
        u += 0.35 * min(nearest_km, 2000.0) / 2000.0               # far from any record
        u += 0.20 * (1.0 - min(n_within_500, 100) / 100.0)         # unsampled area
        u += 0.10 * (1.0 - shrink_spatial)
        if not env_used:
            u += 0.05
        elif env_z is not None and env_z > 2:                      # env extrapolation
            u += 0.05 * min((env_z - 2) / 2, 1.0)
        u = float(np.clip(u, 0, 1))
        return {"value": round(u, 3),
                "level": "low" if u < 0.33 else "medium" if u < 0.66 else "high"}
