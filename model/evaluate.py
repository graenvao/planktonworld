"""Spatial-block cross-validation for the niche model.

Random CV would leak: nearby records share sampling cruises, so a model
can 'predict' a held-out record just by memorising its neighbours.
Instead, whole lat/lon blocks (default 10 deg) are held out together,
with three further guards against inflated ranking metrics:

1. Thinned test set. Test records are deduplicated to one per
   (taxon, 0.5-degree cell, month) -- the same thinning applied to
   training -- so a single cruise station cannot count dozens of times
   in the metric.
2. Train buffer. Training records within `buffer_km` (default 200 km)
   of ANY record in the held-out fold's thinned test pool are excluded,
   so checkerboard-adjacent blocks cannot leak across block edges
   (previously ~27% of test records had a train record within 100 km).
3. Record-weighted reporting. If a cap on ranked records is needed, it
   is allocated to folds in proportion to their thinned pool sizes
   (not an equal cap per fold, which reweighted small folds up to
   ~2.3x). Headline metrics are plain means over ranked records, i.e.
   each thinned test record counts equally.

Baselines (prior-only, season-only, random) are computed on exactly the
same ranked records and folds, so the model's margin over trivial
rankings is visible. Metrics are presence-only ranking metrics (true
taxon rank among all taxa at its own location/month): top-k hit rate,
MRR, mean percentile, and NLL of the softmax relative_share. If absence
rows exist, per-taxon AUC of `score` is also reported. No metric here is
an accuracy / probability-of-presence claim.

Temperature calibration note: `calibrate_temperature` fits T on
out-of-fold predictions from this same CV (a nested subset of the
ranked records, same folds/buffer/thinning). It is NOT a disjoint
calibration set, so NLL at the chosen T is mildly optimistic as a
held-out estimate. Rank metrics (top-k, MRR) are invariant to T > 0 and
unaffected.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from niche import NicheModel, haversine_km

DEFAULT_BUFFER_KM = 200.0
DEFAULT_THIN_CELL_DEG = 0.5


def block_fold(lat, lon, block_deg=10.0, folds=5):
    """Deterministic fold from block coordinates (checker-ish hash).

    Longitude is normalised to [-180, 180) first, so +180 and -180 (the
    same meridian) always land in the same block/fold."""
    lon = ((lon + 180.0) % 360.0) - 180.0
    lat = max(-90.0, min(90.0 - 1e-9, lat))
    bi = int(math.floor((lat + 90.0) / block_deg))
    bj = int(math.floor((lon + 180.0) / block_deg))
    return (bi * 31 + bj * 17) % folds


def thin_key(r, cell_deg=DEFAULT_THIN_CELL_DEG):
    """Same cell key as NicheModel._thin, plus taxon (test pools mix taxa)."""
    return (r["taxon"], round(r["lat"] / cell_deg), round(r["lon"] / cell_deg),
            r["month"])


def thin_records(recs, cell_deg=DEFAULT_THIN_CELL_DEG):
    """One record per (taxon, grid cell, month); first occurrence kept."""
    seen, out = set(), []
    for r in recs:
        key = thin_key(r, cell_deg)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def apply_buffer(train, test_pool, buffer_km=DEFAULT_BUFFER_KM):
    """Drop train records within buffer_km of any test-pool record.

    Exact haversine, chunked over train records so memory stays bounded
    (chunk x test_pool distance matrix). Returns (kept, n_dropped).
    """
    if not buffer_km or not test_pool or not train:
        return list(train), 0
    t_lat = np.array([r["lat"] for r in test_pool])
    t_lon = np.array([r["lon"] for r in test_pool])
    kept = []
    chunk = 512
    for i in range(0, len(train), chunk):
        part = train[i:i + chunk]
        d = haversine_km(np.array([r["lat"] for r in part])[:, None],
                         np.array([r["lon"] for r in part])[:, None],
                         t_lat[None, :], t_lon[None, :])
        ok = d.min(axis=1) >= buffer_km
        kept.extend(r for r, k in zip(part, ok) if k)
    return kept, len(train) - len(kept)


def proportional_caps(pool_sizes, total_cap):
    """Split total_cap across folds proportional to pool size.

    Largest-remainder rounding; no fold exceeds its pool. If the pools
    fit under the cap, caps equal pool sizes (rank everything).
    """
    total = sum(pool_sizes)
    if total <= total_cap:
        return list(pool_sizes)
    raw = [total_cap * n / total for n in pool_sizes]
    caps = [min(int(math.floor(x)), n) for x, n in zip(raw, pool_sizes)]
    # hand out the remainder by largest fractional part
    order = sorted(range(len(pool_sizes)),
                   key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    left = total_cap - sum(caps)
    i = 0
    while left > 0 and any(caps[j] < pool_sizes[j] for j in order):
        j = order[i % len(order)]
        if caps[j] < pool_sizes[j]:
            caps[j] += 1
            left -= 1
        i += 1
    return caps


def _stable_order(recs, seed):
    """Deterministic pseudo-random order keyed on the thinning key, so a
    smaller cap selects a nested subset of a larger cap's records."""
    def key(r):
        h = hashlib.md5(f"{seed}|{thin_key(r)}".encode()).hexdigest()
        return h
    return sorted(recs, key=key)


def _prepare_folds(rows, folds, block_deg, total_cap, seed, buffer_km,
                   thin_cell_deg):
    """Yield per-fold dicts: thinned test pool, capped ranked subset,
    buffered train set. Shared by CV reporting and calibration so both
    see identical folds (calibration uses a smaller nested cap)."""
    pres = [r for r in rows if r.get("presence", 1) == 1 and r["month"]]
    if len(pres) < 50:
        raise ValueError(
            f"spatial-block CV needs >=50 dated presence records, got {len(pres)}")
    # Thin GLOBALLY before splitting: per-fold thinning would let the same
    # taxon/cell/month appear in two folds when a 0.5-degree cell straddles
    # a block boundary, duplicating it in the ranked test set.
    pres_thinned = thin_records(pres, thin_cell_deg)
    pools, trains_raw = [], []
    for f in range(folds):
        pool = [r for r in pres_thinned
                if block_fold(r["lat"], r["lon"], block_deg, folds) == f]
        # regression guard: thinning must leave no duplicate keys
        keys = [thin_key(r, thin_cell_deg) for r in pool]
        assert len(set(keys)) == len(keys), "duplicate taxon/cell/month in test pool"
        pools.append(pool)
        trains_raw.append(
            [r for r in pres if block_fold(r["lat"], r["lon"], block_deg, folds) != f])
    caps = proportional_caps([len(p) for p in pools], total_cap)
    out = []
    for f in range(folds):
        test = _stable_order(pools[f], seed)[:caps[f]]
        train, n_dropped = apply_buffer(trains_raw[f], pools[f], buffer_km)
        out.append({"fold": f, "pool": pools[f], "test": test,
                    "train": train, "n_train_raw": len(trains_raw[f]),
                    "n_train_dropped_buffer": n_dropped})
    return out


def _rank_of(order, taxon):
    return order.index(taxon) + 1


def _summarise(ranks):
    ranks = np.asarray(ranks, float)
    return {"n_ranked": int(len(ranks)), "top1": _rate(ranks, 1),
            "top5": _rate(ranks, 5), "top10": _rate(ranks, 10),
            "mrr": _mrr(ranks),
            "mean_rank": round(float(ranks.mean()), 2) if len(ranks) else None}


def spatial_block_cv(rows, folds=5, block_deg=10.0, max_test_per_fold=2000,
                     seed=0, buffer_km=DEFAULT_BUFFER_KM,
                     thin_cell_deg=DEFAULT_THIN_CELL_DEG, **model_kw):
    """max_test_per_fold is now an average budget: the total cap
    (folds * max_test_per_fold) is allocated proportional to thinned
    fold pool sizes for record-weighted reporting."""
    total_cap = folds * max_test_per_fold
    fold_data = _prepare_folds(rows, folds, block_deg, total_cap, seed,
                               buffer_km, thin_cell_deg)
    ranks, nlls, n_taxa_list = [], [], []
    prior_ranks, season_ranks = [], []
    ablation_ranks = {k: [] for k in (
        "spatial_only", "env_only", "geography_season_prior",
        "full_no_prior", "full")}
    unique_cell_ranks, seen_cells = [], set()
    ranked_keys = []
    per_taxon_ranks: dict[str, list] = {}
    per_fold = []
    for fd in fold_data:
        test, train = fd["test"], fd["train"]
        if not test or not train:
            per_fold.append({"fold": fd["fold"], "n_test_pool": len(fd["pool"]),
                             "n_test": len(test), "skipped": True})
            continue
        model = NicheModel(seed=seed, **model_kw).fit(train)
        f_ranks = []
        for r in test:
            if r["taxon"] not in model.profiles:
                continue  # taxon absent from train folds: cannot rank
            res = model.predict(r["lat"], r["lon"], r["month"], r["sst"],
                                r["chl"], top_k=0)["results"]
            order = [x["taxon"] for x in res]
            rank = _rank_of(order, r["taxon"])
            share = next(x["relative_share"] for x in res
                         if x["taxon"] == r["taxon"])
            # Baselines from the same prediction's components:
            # prior-only = rank by retained-record-frequency prior alone;
            # season-only = rank by seasonal component alone.
            # alphabetical tie-break: never inherit the model's own order
            prior_order = [x["taxon"] for x in sorted(
                res, key=lambda x: (-x["components"]["prior_log_ratio"], x["taxon"]))]
            season_order = [x["taxon"] for x in sorted(
                res, key=lambda x: (-x["components"]["season_log_ratio"], x["taxon"]))]
            prior_ranks.append(_rank_of(prior_order, r["taxon"]))
            season_ranks.append(_rank_of(season_order, r["taxon"]))
            # Component ablation on identical queries, from the same
            # prediction's unweighted components and the model's weights.
            w_sp, w_se, w_env, w_pr = model.w
            comp = {x["taxon"]: x["components"] for x in res}
            def _ablation_rank(score_fn):
                order_a = sorted(comp, key=lambda t: (-score_fn(comp[t]), t))
                return _rank_of(order_a, r["taxon"])
            ablation_ranks["spatial_only"].append(_ablation_rank(
                lambda c: w_sp * c["spatial_log_ratio"]))
            ablation_ranks["env_only"].append(_ablation_rank(
                lambda c: w_env * c["env_log_ratio"]))
            ablation_ranks["geography_season_prior"].append(_ablation_rank(
                lambda c: w_sp * c["spatial_log_ratio"]
                + w_se * c["season_log_ratio"] + w_pr * c["prior_log_ratio"]))
            ablation_ranks["full_no_prior"].append(_ablation_rank(
                lambda c: w_sp * c["spatial_log_ratio"]
                + w_se * c["season_log_ratio"] + w_env * c["env_log_ratio"]))
            ablation_ranks["full"].append(rank)
            ranked_keys.append(thin_key(r, thin_cell_deg))
            cell_key = (round(r["lat"] / thin_cell_deg),
                        round(r["lon"] / thin_cell_deg), r["month"])
            if cell_key not in seen_cells:
                seen_cells.add(cell_key)
                unique_cell_ranks.append(rank)
            ranks.append(rank); f_ranks.append(rank)
            per_taxon_ranks.setdefault(r["taxon"], []).append(rank)
            nlls.append(-math.log(max(share, 1e-12)))
            n_taxa_list.append(len(order))
        per_fold.append({
            "fold": fd["fold"], "n_test_pool_thinned": len(fd["pool"]),
            "n_test": len(test), "n_ranked": len(f_ranks),
            "n_train_raw": fd["n_train_raw"],
            "n_train_dropped_buffer": fd["n_train_dropped_buffer"],
            "n_train_after_buffer": len(train),
            "top5": _rate(f_ranks, 5), "mrr": _mrr(f_ranks)})
    if not ranks:
        raise ValueError("no test records could be ranked (taxa missing from train folds?)")
    ranks = np.array(ranks, float); n_taxa = float(np.mean(n_taxa_list))
    n = int(round(n_taxa))
    random_baseline = {
        "top1": round(1 / n, 4), "top5": round(min(5, n) / n, 4),
        "top10": round(min(10, n) / n, 4),
        # E[1/rank] for a uniform random permutation
        "mrr": round(sum(1.0 / k for k in range(1, n + 1)) / n, 4),
        "mean_rank": round((n + 1) / 2, 2),
        "mean_nll": round(math.log(n_taxa), 4),
    }
    return {
        "method": (f"spatial-block CV, {block_deg}deg blocks, {folds} folds, "
                   f"test thinned to one per taxon/{thin_cell_deg}deg-cell/month, "
                   f"train records within {buffer_km:g}km of any thinned test-pool "
                   f"record excluded, ranked-record cap allocated proportional "
                   f"to fold pool sizes (record-weighted)"),
        "buffer_km": buffer_km, "thin_cell_deg": thin_cell_deg,
        "n_test_pool_thinned": int(sum(len(fd["pool"]) for fd in fold_data)),
        "n_ranked": int(len(ranks)), "mean_n_taxa": round(n_taxa, 1),
        "top1": _rate(ranks, 1), "top5": _rate(ranks, 5),
        "top10": _rate(ranks, 10), "mrr": _mrr(ranks),
        "mean_rank": round(float(ranks.mean()), 2),
        "mean_percentile": round(float((1 - (ranks - 1) / max(n_taxa - 1, 1)).mean()), 4),
        "mean_nll_relative_share": round(float(np.mean(nlls)), 4),
        "baselines": {
            "prior_only": _summarise(prior_ranks),
            "season_only": _summarise(season_ranks),
            "random": random_baseline,
        },
        # Identical-query component ablation: does each component earn its
        # place? Key comparison: full vs geography+season+prior isolates
        # the environmental niche's added value.
        "ablations": {k: _summarise(v) for k, v in ablation_ranks.items()},
        "ablation_delta_mrr_full_vs_geography_season_prior": round(
            _mrr(ablation_ranks["full"])
            - _mrr(ablation_ranks["geography_season_prior"]), 4),
        # One ranked record per unique 0.5-degree cell-month (any genus):
        # guards against monitored stations voting repeatedly.
        "unique_cell_month": _summarise(unique_cell_ranks),
        "ranked_membership_sha256": hashlib.sha256(
            "\n".join(sorted(str(k) for k in ranked_keys)).encode()
        ).hexdigest(),
        # kept for backward compatibility
        "random_baseline": {"top5": random_baseline["top5"],
                            "mrr": random_baseline["mrr"],
                            "mean_nll": random_baseline["mean_nll"]},
        "per_fold": per_fold,
        "per_taxon": {t: {"n_ranked": len(v), "top1": _rate(v, 1),
                          "top5": _rate(v, 5), "mrr": _mrr(v),
                          "mean_rank": round(float(np.mean(v)), 2)}
                      for t, v in sorted(per_taxon_ranks.items())},
        "note": "Presence-only ranking metrics; not presence probability or accuracy.",
    }


def _rate(ranks, k):
    return round(float(np.mean(np.asarray(ranks) <= k)), 4) if len(ranks) else None


def _mrr(ranks):
    return round(float(np.mean(1.0 / np.asarray(ranks, float))), 4) if len(ranks) else None


def calibrate_temperature(rows, folds=5, block_deg=10.0, seed=0,
                          buffer_km=DEFAULT_BUFFER_KM,
                          thin_cell_deg=DEFAULT_THIN_CELL_DEG,
                          max_total=5000, **model_kw):
    """Fit softmax temperature on spatial-block CV log-scores (grid search,
    minimising NLL of the true taxon). Development-selected temperature:
    chosen on out-of-fold development predictions, NOT independently
    validated calibration. Calibrates the *ranking share* only.

    Uses the same thinned/buffered folds as spatial_block_cv with a
    smaller nested cap, i.e. calibrated on out-of-fold predictions from
    the same CV -- overlapping the reporting set, not disjoint. NLL at
    the chosen T is therefore mildly optimistic; rank metrics do not
    depend on T. Returns (best_T, {T: nll})."""
    fold_data = _prepare_folds(rows, folds, block_deg, max_total, seed,
                               buffer_km, thin_cell_deg)
    cases = []  # (log_scores array, true index)
    for fd in fold_data:
        if not fd["test"] or not fd["train"]:
            continue
        model = NicheModel(seed=seed, **model_kw).fit(fd["train"])
        taxa = sorted(model.profiles)
        for r in fd["test"]:
            if r["taxon"] not in model.profiles:
                continue
            res = {x["taxon"]: x["log_score"] for x in
                   model.predict(r["lat"], r["lon"], r["month"], r["sst"],
                                 r["chl"], top_k=0)["results"]}
            cases.append((np.array([res[t] for t in taxa]), taxa.index(r["taxon"])))
    if not cases:
        raise ValueError("no calibratable cases")
    grid = [0.25, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0, 5.0]
    nll_by_t = {}
    for T in grid:
        tot = 0.0
        for ls, i in cases:
            z = ls / T; z = z - z.max()
            tot += -(z[i] - math.log(np.exp(z).sum()))
        nll_by_t[T] = round(tot / len(cases), 4)
    best = min(nll_by_t, key=nll_by_t.get)
    return best, nll_by_t


def absence_auc(rows, seed=0, **model_kw):
    """Only meaningful if real absence rows exist. Per-taxon AUC of score."""
    pres = [r for r in rows if r.get("presence", 1) == 1]
    absn = [r for r in rows if r.get("presence", 1) == 0 and r["month"]]
    if not absn:
        return None
    model = NicheModel(seed=seed, **model_kw).fit(pres)
    by_taxon: dict[str, dict[str, list]] = {}
    for r, label in [(r, 1) for r in pres if r["month"]] + [(r, 0) for r in absn]:
        if r["taxon"] not in model.profiles:
            continue
        res = model.predict(r["lat"], r["lon"], r["month"], r["sst"], r["chl"], top_k=0)["results"]
        s = next(x["score"] for x in res if x["taxon"] == r["taxon"])
        by_taxon.setdefault(r["taxon"], {1: [], 0: []})[label].append(s)
    out = {}
    for taxon, d in by_taxon.items():
        if d[1] and d[0]:
            wins = sum((a > b) + 0.5 * (a == b) for a in d[1] for b in d[0])
            out[taxon] = {"auc_in_sample": round(wins / (len(d[1]) * len(d[0])), 4),
                          "n_presence": len(d[1]), "n_absence": len(d[0])}
    return out or None
