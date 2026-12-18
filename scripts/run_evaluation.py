"""Run spatial-block CV + temperature calibration on the real OBIS sample.

Writes results/metrics.json and results/metrics.md. Presence-only ranking
metrics only: there are no true absences, so nothing here is an accuracy
or a probability of presence.

Usage: python3 scripts/run_evaluation.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from niche import NicheModel, load_occurrences  # noqa: E402
from evaluate import spatial_block_cv, calibrate_temperature, absence_auc  # noqa: E402

PRESETS = {
    "Dalian (Yellow Sea)": (38.9, 121.6),
    "Jakarta (Java Sea)": (-6.1, 106.9),
    "Baltic Sea": (58.5, 20.0),
    "South Pacific gyre": (-25.0, -140.0),
}


def main() -> None:
    rows, stats = load_occurrences(os.path.join(ROOT, "data", "occurrences.csv"))
    cv = spatial_block_cv(rows, folds=5, block_deg=10.0)
    best_t, nll_by_t = calibrate_temperature(rows, folds=5, block_deg=10.0)
    model = NicheModel(temperature=best_t).fit(rows)
    presets = {}
    for name, (lat, lon) in PRESETS.items():
        for month in (1, 7):
            res = model.predict(lat, lon, month, top_k=3)
            presets[f"{name} month={month} (no env input)"] = [
                {"taxon": r["taxon"], "relative_share": r["relative_share"],
                 "nearest_occurrence_km": r["nearest_occurrence_km"],
                 "uncertainty": r["uncertainty"]}
                for r in res["results"]]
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
        "temperature_calibration": {
            "best_temperature": best_t,
            "nll_by_temperature": {str(k): v for k, v in nll_by_t.items()},
            "note": "Calibrates the softmax ranking share only; "
                    "not a presence probability.",
        },
        "absence_auc": absence_auc(rows),
        "preset_sanity_checks": presets,
        "honest_reading": (
            "Presence-only ranking: at a held-out record's own location/month "
            "(whole 10-degree blocks held out), how high does its true genus "
            "rank among the 12? Top-5 and MRR beat the random baseline, but "
            "top-1 is weak: these genera are broadly distributed, OBIS "
            "sampling is biased and band-capped, and a genus recorded at a "
            "point is only one of several plausibly present there. These "
            "numbers are NOT accuracy and NOT probability of presence."),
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
        "together, 5 folds, up to 2,000 dated test records per fold "
        f"({cv['n_ranked']:,} ranked). Random CV would leak through "
        "neighbouring records from the same cruises/stations. At each "
        "held-out record's location and month (with its climatology "
        "SST/chlorophyll), the model ranks all 12 genera; the metric is the "
        "rank of the genus actually recorded there.",
        "",
        "## Results (presence-only ranking — not accuracy)",
        "",
        "| metric | model | random baseline |",
        "|---|---:|---:|",
        f"| top-1 hit rate | {cv['top1']:.3f} | {1/12:.3f} |",
        f"| top-5 hit rate | {cv['top5']:.3f} | {rb['top5']:.3f} |",
        f"| top-10 hit rate | {cv['top10']:.3f} | {10/12:.3f} |",
        f"| MRR | {cv['mrr']:.3f} | — |",
        f"| mean rank (of 12) | {cv['mean_rank']:.2f} | 6.50 |",
        f"| mean percentile | {cv['mean_percentile']:.3f} | 0.500 |",
        f"| NLL of ranking share (T=1) | {cv['mean_nll_relative_share']:.3f} "
        f"| {rb['mean_nll']:.3f} |",
        "",
        "Per fold: " + "; ".join(
            f"fold {f['fold']} top-5 {f['top5']:.3f}, MRR {f['mrr']:.3f}"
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
    tc = o["temperature_calibration"]
    lines += [
        "",
        "## Temperature calibration",
        "",
        f"Best softmax temperature **T = {tc['best_temperature']}** "
        "(grid search minimising held-out NLL of the true genus; "
        "NLL by T: " + ", ".join(f"{k}: {v}" for k, v in
                                 tc["nll_by_temperature"].items()) + "). "
        "T > 1 means the raw ranking shares were overconfident; the app "
        "uses the calibrated temperature. This calibrates the *ranking "
        "share* only — it is still not a probability of presence.",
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
