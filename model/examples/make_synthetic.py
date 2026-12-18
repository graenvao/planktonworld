"""Generate a SYNTHETIC occurrences.csv with known niches, for demo/tests
only -- never present its metrics as real-world performance.
Taxa are named after PlanktonTriage classes but distributions are invented:
  Skeletonema_marinoi   temperate coastal, spring peak, cool SST
  Aphanizomenon_flosaquae Baltic-ish, summer peak, warm SST
  Mesodinium_rubrum     widespread temperate, weak seasonality
  Pyramimonas_sp        high-latitude, summer
Sampling is deliberately biased toward coasts/ports (extra cluster near
Dalian) to exercise the background correction."""
import csv
import os
import sys

import numpy as np

NICHES = [
    # taxon, lat, lon, lat_sd, lon_sd, peak_month, sst_mean, chl_median, n
    ("Skeletonema_marinoi", 45, 125, 7, 14, 4, 12, 2.0, 900),
    ("Aphanizomenon_flosaquae", 58, 20, 4, 7, 7, 19, 3.0, 700),
    ("Mesodinium_rubrum", 42, -10, 10, 30, 6, 16, 1.0, 1100),
    ("Pyramimonas_sp", 68, 40, 5, 35, 7, 6, 0.6, 500),
]


def make(path, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for taxon, la, lo, sla, slo, peak, sst_m, chl_m, n in NICHES:
        for _ in range(n):
            # 25% of records come from a biased sampling hotspot near Dalian
            if rng.random() < 0.25:
                lat, lon = rng.normal(38.9, 1.5), rng.normal(121.6, 2.0)
            else:
                lat, lon = rng.normal(la, sla), rng.normal(lo, slo)
            month = (int(round(rng.normal(peak, 1.6))) - 1) % 12 + 1
            rows.append({
                "taxon": taxon, "lat": round(float(np.clip(lat, -85, 85)), 4),
                "lon": round(float((lon + 180) % 360 - 180), 4), "month": month,
                "sst": round(float(rng.normal(sst_m, 3)), 2),
                "chl": round(float(np.exp(rng.normal(np.log(chl_m), 0.6))), 3),
            })
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_occurrences.csv"
    print(f"wrote {make(out)} SYNTHETIC rows to {out}")
