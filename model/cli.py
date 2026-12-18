"""CLI:  python3 cli.py predict  --data ../data/occurrences.csv --lat 38.9 --lon 121.6 --month 7 [--sst 24 --chl 1.2 --top-k 10]
        python3 cli.py evaluate --data ../data/occurrences.csv [--folds 5 --block-deg 10 --calibrate]
Output is JSON on stdout."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from niche import NicheModel, load_occurrences  # noqa: E402
from evaluate import spatial_block_cv, calibrate_temperature, absence_auc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data", "occurrences.csv"))
        if name == "predict":
            p.add_argument("--lat", type=float, required=True)
            p.add_argument("--lon", type=float, required=True)
            p.add_argument("--month", type=int, required=True)
            p.add_argument("--sst", type=float)
            p.add_argument("--chl", type=float)
            p.add_argument("--top-k", type=int, default=10)
            p.add_argument("--temperature", type=float, default=1.0)
        else:
            p.add_argument("--folds", type=int, default=5)
            p.add_argument("--block-deg", type=float, default=10.0)
            p.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.data):
        sys.exit(f"data file not found: {a.data} (awaiting data/occurrences.csv; "
                 f"try examples/make_synthetic.py for a demo dataset)")
    if a.cmd == "predict":
        model = NicheModel.from_csv(a.data, temperature=a.temperature)
        out = model.predict(a.lat, a.lon, a.month, a.sst, a.chl, top_k=a.top_k)
        out["model"] = {"n_taxa": len(model.profiles), "n_records_after_thinning": model.n_records,
                        "excluded_taxa_too_few_records": model.excluded_taxa,
                        "load_stats": model.load_stats}
    else:
        rows, stats = load_occurrences(a.data)
        out = {"load_stats": stats,
               "spatial_block_cv": spatial_block_cv(rows, folds=a.folds, block_deg=a.block_deg),
               "absence_auc": absence_auc(rows)}
        if a.calibrate:
            best, by_t = calibrate_temperature(rows, folds=a.folds, block_deg=a.block_deg)
            out["temperature_calibration"] = {"best_temperature": best, "nll_by_temperature": by_t}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
