"""Run spatial-block CV + temperature calibration on the real OBIS sample.

Writes results/metrics.json and results/metrics.md. Presence-only ranking
metrics only: there are no true absences, so nothing here is an accuracy
or a probability of presence.

Usage: python3 scripts/run_evaluation.py
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from niche import NicheModel, OceanGrid, load_occurrences  # noqa: E402
from evaluate import spatial_block_cv, calibrate_temperature, absence_auc  # noqa: E402

PRESETS = {
    "Dalian (Yellow Sea)": (38.9, 121.6),
    "Jakarta (Java Sea)": (-6.1, 106.9),
    "Baltic Sea": (58.5, 20.0),
    "South Pacific gyre": (-25.0, -140.0),
}


def honest_reading(cv: dict) -> str:
    b = cv["baselines"]
    return (
        "Presence-only ranking: at a held-out record's own location/month "
        "(whole 10-degree blocks held out, test thinned to one record per "
        "taxon/0.5-degree-cell/month, train records within 200 km of the "
        "held-out pool excluded, record-weighted reporting), how high does "
        f"its true genus rank among the 12? Model top-5 {cv['top5']:.3f} / "
        f"MRR {cv['mrr']:.3f} vs prior-only top-5 {b['prior_only']['top5']:.3f} / "
        f"MRR {b['prior_only']['mrr']:.3f}, season-only top-5 "
        f"{b['season_only']['top5']:.3f} / MRR {b['season_only']['mrr']:.3f}, "
        f"random top-5 {b['random']['top5']:.3f} / MRR {b['random']['mrr']:.3f}. "
        "Top-1 is weak: these genera are broadly distributed, OBIS sampling "
        "is biased and band-capped, and a genus recorded at a point is only "
        "one of several plausibly present there. These numbers are NOT "
        "accuracy and NOT probability of presence.")


def main() -> None:
    rows, stats = load_occurrences(os.path.join(ROOT, "data", "occurrences.csv"))
    cv = spatial_block_cv(rows, folds=5, block_deg=10.0)
    # Buffer sensitivity on a smaller identical-protocol cap.
    buffer_sensitivity = {}
    for buf in (0.0, 100.0, 250.0):
        b = spatial_block_cv(rows, folds=5, block_deg=10.0,
                             max_test_per_fold=600, buffer_km=buf)
        buffer_sensitivity[str(int(buf))] = {
            "n_ranked": b["n_ranked"], "top5": b["top5"], "mrr": b["mrr"]}
    best_t, nll_by_t = calibrate_temperature(rows, folds=5, block_deg=10.0)
    model = NicheModel(temperature=best_t).fit(rows)
    grid = OceanGrid.from_csv(os.path.join(ROOT, "data", "ocean_grid.csv"))
    presets = {}
    for name, (lat, lon) in PRESETS.items():
        for month in (1, 7):
            env = grid.lookup(lat, lon, month)
            res = model.predict(lat, lon, month, env["sst"], env["chl"],
                                top_k=0, env_cell_dist_km=env["cell_dist_km"])
            all_res = res["results"]
            presets[f"{name} month={month}"] = {
                "env": env,
                "top3": [
                    {"taxon": r["taxon"], "relative_share": r["relative_share"],
                     "nearest_occurrence_km": r["nearest_occurrence_km"],
                     "spatial_log_ratio": r["components"]["spatial_log_ratio"],
                     "data_support": r["data_support"]}
                    for r in all_res[:3]],
                "spatial_log_ratio_by_taxon": {
                    r["taxon"]: r["components"]["spatial_log_ratio"]
                    for r in all_res},
                "n_distinct_spatial_components": len(
                    {r["components"]["spatial_log_ratio"] for r in all_res}),
                "relative_share_range": [all_res[-1]["relative_share"],
                                         all_res[0]["relative_share"]],
                "data_support_levels": sorted(
                    {r["data_support"]["level"] for r in all_res}),
            }
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "source": "OBIS occurrence sample, 12 genera, latitude-band capped "
                      "(see data/README.md); ocean env from NOAA ERSSTv5 + "
                      "NASA MODIS chlorophyll 2013-2022 monthly climatology",
            "n_records": stats["total"],
            "dropped_bad_coords": stats["dropped_bad_coords"],
            "absences": stats["absences"],
            "records_per_taxon": dict(sorted(Counter(r["taxon"] for r in rows).items())),
            "n_after_spatial_thinning": model.n_records,
            "thinned_per_taxon": {t: int(len(p.lat))
                                  for t, p in sorted(model.profiles.items())},
        },
        "spatial_block_cv": cv,
        "buffer_sensitivity_km": buffer_sensitivity,
        "fingerprint": {
            "occurrences_csv_sha256": hashlib.sha256(open(
                os.path.join(ROOT, "data", "occurrences.csv"), "rb").read()
            ).hexdigest(),
            "ocean_grid_csv_sha256": hashlib.sha256(open(
                os.path.join(ROOT, "data", "ocean_grid.csv"), "rb").read()
            ).hexdigest(),
            "model_config": {"bandwidth_km": model.bandwidth_km,
                             "weights_spatial_season_env_prior": list(model.w),
                             "thin_cell_deg": model.thin_cell_deg,
                             "temperature": best_t},
            "python": platform.python_version(),
        },
        "temperature_calibration": {
            "best_temperature": best_t,
            "nll_by_temperature": {str(k): v for k, v in nll_by_t.items()},
            "note": "Development-selected temperature: chosen on "
                    "out-of-fold predictions from the same "
                    "spatial-block CV used for reporting (nested subset of "
                    "the ranked records, same folds/thinning/buffer); NOT a "
                    "disjoint calibration set, so NLL at the chosen T is "
                    "mildly optimistic as a held-out estimate. Rank metrics "
                    "(top-k, MRR) are invariant to T and unaffected. "
                    "Calibrates the softmax ranking share only; not a "
                    "presence probability.",
        },
        "absence_auc": absence_auc(rows),
        "preset_sanity_checks": presets,
        "honest_reading": honest_reading(cv),
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "metrics.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    with open(os.path.join(ROOT, "results", "metrics.md"), "w") as fh:
        fh.write(render_md(out))
    print(json.dumps({"cv": {k: cv[k] for k in
                             ("n_ranked", "top1", "top5", "top10", "mrr",
                              "mean_rank", "mean_nll_relative_share")},
                      "best_temperature": best_t}, indent=2))


def render_md(o: dict) -> str:
    cv, d = o["spatial_block_cv"], o["dataset"]
    rb = cv["random_baseline"]
    bl = cv["baselines"]
    lines = [
        "# PlanktonWorld — real-data evaluation",
        "",
        f"Generated {o['generated_utc']} by `scripts/run_evaluation.py` on "
        f"{d['n_records']:,} OBIS records (12 genera, latitude-band capped; "
        f"{d['n_after_spatial_thinning']:,} after 0.5° spatial thinning).",
        "",
        "## Method",
        "",
        "Spatial-block cross-validation: whole 10° lat/lon blocks held out "
        "together, 5 folds. The test pool is thinned to one record per "
        "taxon/0.5°-cell/month (same thinning as training; "
        f"{cv['n_test_pool_thinned']:,} thinned dated records), training "
        "records within 200 km of any record in the held-out fold's thinned "
        "test pool are excluded (buffer against checkerboard edge leakage), "
        "and the ranked-record cap (10,000) is allocated to folds in "
        "proportion to their thinned pool sizes, so headline metrics are "
        f"record-weighted ({cv['n_ranked']:,} ranked). Random CV would leak "
        "through neighbouring records from the same cruises/stations. At "
        "each held-out record's location and month (with its climatology "
        "SST/chlorophyll), the model ranks all 12 genera; the metric is the "
        "rank of the genus actually recorded there. Taxon and pooled spatial "
        "KDEs share one 350 km bandwidth (different bandwidths add a "
        "constant log-ratio offset that saturates the spatial component). "
        "Prior-only and season-only baselines rank by that single component "
        "on exactly the same ranked records/folds.",
        "",
        "## Results (presence-only ranking — not accuracy)",
        "",
        "| metric | model | prior-only | season-only | random |",
        "|---|---:|---:|---:|---:|",
        f"| top-1 hit rate | {cv['top1']:.3f} | {bl['prior_only']['top1']:.3f} "
        f"| {bl['season_only']['top1']:.3f} | {bl['random']['top1']:.3f} |",
        f"| top-5 hit rate | {cv['top5']:.3f} | {bl['prior_only']['top5']:.3f} "
        f"| {bl['season_only']['top5']:.3f} | {bl['random']['top5']:.3f} |",
        f"| top-10 hit rate | {cv['top10']:.3f} | {bl['prior_only']['top10']:.3f} "
        f"| {bl['season_only']['top10']:.3f} | {bl['random']['top10']:.3f} |",
        f"| MRR | {cv['mrr']:.3f} | {bl['prior_only']['mrr']:.3f} "
        f"| {bl['season_only']['mrr']:.3f} | {bl['random']['mrr']:.3f} |",
        f"| mean rank (of 12) | {cv['mean_rank']:.2f} "
        f"| {bl['prior_only']['mean_rank']:.2f} "
        f"| {bl['season_only']['mean_rank']:.2f} | 6.50 |",
        f"| mean percentile | {cv['mean_percentile']:.3f} | — | — | 0.500 |",
        f"| NLL of ranking share (T=1) | {cv['mean_nll_relative_share']:.3f} "
        f"| — | — | {rb['mean_nll']:.3f} |",
        "",
        "Per fold (thinned pool → ranked; train dropped by 200 km buffer): "
        + "; ".join(
            f"fold {f['fold']} pool {f['n_test_pool_thinned']:,} → ranked "
            f"{f['n_ranked']:,}, buffer-dropped {f['n_train_dropped_buffer']:,}, "
            f"top-5 {f['top5']:.3f}, MRR {f['mrr']:.3f}"
            for f in cv["per_fold"]) + ".",
        "",
        "### Per genus",
        "",
        "| genus | n ranked | top-1 | top-5 | MRR | mean rank |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t, v in cv["per_taxon"].items():
        lines.append(f"| {t} | {v['n_ranked']} | {v['top1']:.3f} | "
                     f"{v['top5']:.3f} | {v['mrr']:.3f} | {v['mean_rank']:.2f} |")
    ab = cv["ablations"]
    lines += [
        "",
        "### Component ablation (identical ranked queries)",
        "",
        "| configuration | top-1 | top-5 | MRR |",
        "|---|---:|---:|---:|",
    ]
    for name, label in [
            ("spatial_only", "spatial only"), ("env_only", "environment only"),
            ("geography_season_prior", "geography + season + prior"),
            ("full_no_prior", "full, no prior (prior ablation)"),
            ("full", "full production model")]:
        a = ab[name]
        lines.append(f"| {label} | {a['top1']:.3f} | {a['top5']:.3f} | "
                     f"{a['mrr']:.3f} |")
    uq = cv["unique_cell_month"]
    bs = o["buffer_sensitivity_km"]
    lines += [
        "",
        f"Environmental component's added value: ΔMRR full vs "
        f"geography+season+prior = "
        f"{cv['ablation_delta_mrr_full_vs_geography_season_prior']:+.4f}. "
        f"Unique cell-month aggregation (one record per 0.5° cell-month, "
        f"n={uq['n_ranked']:,}): top-5 {uq['top5']:.3f}, MRR {uq['mrr']:.3f}.",
        "",
        "Buffer sensitivity (smaller cap, same protocol): " + "; ".join(
            f"{k} km buffer top-5 {v['top5']:.3f} / MRR {v['mrr']:.3f} "
            f"(n={v['n_ranked']:,})" for k, v in bs.items()) + ".",
    ]
    tc = o["temperature_calibration"]
    lines += [
        "",
        "## Temperature (development-selected, not independently validated)",
        "",
        "Temperature selected by minimising spatial out-of-fold log loss on "
        "development data; calibration performance is not independently "
        "validated. Rank metrics are invariant to T > 0.",
        "",
        f"Selected softmax temperature **T = {tc['best_temperature']}** "
        "(grid search minimising out-of-fold NLL of the true genus; "
        "NLL by T: " + ", ".join(f"{k}: {v}" for k, v in
                                 tc["nll_by_temperature"].items()) + "). "
        "T > 1 means the raw ranking shares were overconfident; the app "
        "uses this development-selected temperature. Selection is on out-of-fold "
        "predictions from the same CV used for reporting (nested subset of "
        "the ranked records) — not a disjoint calibration set — so NLL at "
        "the chosen T is mildly optimistic; top-k/MRR do not depend on T. "
        "This calibrates the *ranking share* only — it is still not a "
        "probability of presence.",
        "",
        "## Honest reading",
        "",
        o["honest_reading"],
        "",
        "- No absence records exist in this dataset (`absence_auc` is null), "
        "so no AUC/accuracy claim is possible.",
        "- The sample is capped per latitude band (max 500/band/genus), so "
        "record counts are not abundance and not comparable between genera.",
        "- SST/chlorophyll are 2013–2022 monthly climatology values at the "
        "nearest 2° ocean cell, not measurements taken with the sample.",
        "- Genus-level lumping hides species-level ecology; several of these "
        "genera also occur in fresh/brackish water.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
