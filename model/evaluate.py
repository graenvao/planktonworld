"""Spatial-block cross-validation for the niche model.

Random CV would leak: nearby records share sampling cruises, so a model
can 'predict' a held-out record just by memorising its neighbours.
Instead, whole lat/lon blocks (default 10 deg) are held out together.
Metrics are presence-only ranking metrics (true taxon rank among all
taxa at its own location/month): top-k hit rate, MRR, mean percentile,
and NLL of the softmax relative_share. If absence rows exist, per-taxon
AUC of `score` is also reported. No metric here is an accuracy /
probability-of-presence claim.
"""
from __future__ import annotations

import math

import numpy as np

from niche import NicheModel


def block_fold(lat, lon, block_deg=10.0, folds=5):
    """Deterministic fold from block coordinates (checker-ish hash)."""
    bi = int(math.floor((lat + 90.0) / block_deg))
    bj = int(math.floor((lon + 180.0) / block_deg))
    return (bi * 31 + bj * 17) % folds


def spatial_block_cv(rows, folds=5, block_deg=10.0, max_test_per_fold=2000,
                     seed=0, **model_kw):
    pres = [r for r in rows if r.get("presence", 1) == 1 and r["month"]]
    if len(pres) < 50:
        raise ValueError(f"spatial-block CV needs >=50 dated presence records, got {len(pres)}")
    rng = np.random.default_rng(seed)
    ranks, nlls, n_taxa_list = [], [], []
    per_taxon_ranks: dict[str, list] = {}
    per_fold = []
    for f in range(folds):
        test = [r for r in pres if block_fold(r["lat"], r["lon"], block_deg, folds) == f]
        train = [r for r in pres if block_fold(r["lat"], r["lon"], block_deg, folds) != f]
        if not test or not train:
            per_fold.append({"fold": f, "n_test": len(test), "skipped": True})
            continue
        if len(test) > max_test_per_fold:
            test = [test[i] for i in sorted(rng.choice(len(test), max_test_per_fold, replace=False))]
        model = NicheModel(seed=seed, **model_kw).fit(train)
        f_ranks = []
        for r in test:
            if r["taxon"] not in model.profiles:
                continue  # taxon absent from train folds: cannot rank, counted below
            res = model.predict(r["lat"], r["lon"], r["month"], r["sst"], r["chl"], top_k=0)["results"]
            order = [x["taxon"] for x in res]
            rank = order.index(r["taxon"]) + 1
            share = next(x["relative_share"] for x in res if x["taxon"] == r["taxon"])
            ranks.append(rank); f_ranks.append(rank)
            per_taxon_ranks.setdefault(r["taxon"], []).append(rank)
            nlls.append(-math.log(max(share, 1e-12)))
            n_taxa_list.append(len(order))
        per_fold.append({"fold": f, "n_test": len(test), "n_ranked": len(f_ranks),
                         "top5": _rate(f_ranks, 5), "mrr": _mrr(f_ranks)})
    if not ranks:
        raise ValueError("no test records could be ranked (taxa missing from train folds?)")
    ranks = np.array(ranks, float); n_taxa = float(np.mean(n_taxa_list))
    return {
        "method": f"spatial-block CV, {block_deg}deg blocks, {folds} folds",
        "n_ranked": int(len(ranks)), "mean_n_taxa": round(n_taxa, 1),
        "top1": _rate(ranks, 1), "top5": _rate(ranks, 5), "top10": _rate(ranks, 10),
        "mrr": _mrr(ranks),
        "mean_rank": round(float(ranks.mean()), 2),
        "mean_percentile": round(float((1 - (ranks - 1) / max(n_taxa - 1, 1)).mean()), 4),
        "mean_nll_relative_share": round(float(np.mean(nlls)), 4),
        "random_baseline": {"top5": round(min(5, n_taxa) / n_taxa, 4),
                            "mean_nll": round(math.log(n_taxa), 4)},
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


def calibrate_temperature(rows, folds=5, block_deg=10.0, seed=0, **model_kw):
    """Fit softmax temperature on spatial-block CV log-scores (grid search,
    minimising NLL of the true taxon). Calibrates the *ranking share* only.
    Returns (best_T, {T: nll})."""
    pres = [r for r in rows if r.get("presence", 1) == 1 and r["month"]]
    cases = []  # (log_scores array, true index)
    rng = np.random.default_rng(seed)
    for f in range(folds):
        test = [r for r in pres if block_fold(r["lat"], r["lon"], block_deg, folds) == f]
        train = [r for r in pres if block_fold(r["lat"], r["lon"], block_deg, folds) != f]
        if not test or not train:
            continue
        if len(test) > 1000:
            test = [test[i] for i in sorted(rng.choice(len(test), 1000, replace=False))]
        model = NicheModel(seed=seed, **model_kw).fit(train)
        taxa = sorted(model.profiles)
        for r in test:
            if r["taxon"] not in model.profiles:
                continue
            res = {x["taxon"]: x["log_score"] for x in
                   model.predict(r["lat"], r["lon"], r["month"], r["sst"], r["chl"], top_k=0)["results"]}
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
