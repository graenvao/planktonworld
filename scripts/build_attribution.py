"""Build data/ATTRIBUTION.csv + data/ATTRIBUTION.md for the OBIS sample.

One row per source dataset_id in data/occurrences.csv, enriched from the
OBIS dataset API (title, publisher institutes, citation, intellectual
rights/license, source URL). Records whose dataset metadata cannot be
fetched are kept with blank fields and counted as unresolved -- never
silently dropped. Usage: python3 scripts/build_attribution.py
"""
from __future__ import annotations

import csv
import json
import os
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fetch_meta(dataset_id: str) -> dict:
    url = f"https://api.obis.org/v3/dataset/{dataset_id}"
    try:
        with urllib.request.urlopen(url, timeout=30) as fh:
            data = json.load(fh)
        res = (data.get("results") or [{}])[0]
        institutes = "; ".join(i.get("name", "") for i in res.get("institutes") or [])
        return {
            "title": res.get("title") or "",
            "publisher": institutes,
            "citation": (res.get("citation") or "").replace("\n", " ").strip(),
            "dataset_license": (res.get("intellectualrights") or "")
                               .replace("\n", " ").strip(),
            "source_url": res.get("url") or f"https://obis.org/dataset/{dataset_id}",
            "doi": res.get("citation_id") or "",
        }
    except Exception as exc:  # keep row, mark unresolved
        return {"title": "", "publisher": "", "citation": "",
                "dataset_license": "", "doi": "",
                "source_url": f"https://obis.org/dataset/{dataset_id}",
                "_error": str(exc)}


def main() -> None:
    with open(os.path.join(ROOT, "data", "occurrences.csv"),
              newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    by_ds: dict[str, list] = defaultdict(list)
    for r in rows:
        by_ds[r["dataset_id"]].append(r)
    ids = sorted(by_ds)
    with ThreadPoolExecutor(max_workers=12) as ex:
        metas = list(ex.map(fetch_meta, ids))
    today = date.today().isoformat()
    out_rows, unresolved = [], 0
    for ds, meta in zip(ids, metas):
        recs = by_ds[ds]
        licenses = Counter(r["license"] or "(blank per record)" for r in recs)
        if not meta["title"] or not meta["dataset_license"]:
            unresolved += 1
        out_rows.append({
            "dataset_id": ds,
            "title": meta["title"],
            "publisher": meta["publisher"],
            "citation": meta["citation"],
            "doi_or_citation_id": meta["doi"],
            "source_url": meta["source_url"],
            "obis_dataset_page": f"https://obis.org/dataset/{ds}",
            "dataset_license": meta["dataset_license"],
            "record_licenses_observed": "; ".join(
                f"{k} x{v}" for k, v in licenses.most_common()),
            "n_records_included": len(recs),
            "genera_included": "; ".join(sorted({r["taxon"] for r in recs})),
            "access_date": today,
        })
    out_rows.sort(key=lambda r: -r["n_records_included"])
    fields = list(out_rows[0])
    with open(os.path.join(ROOT, "data", "ATTRIBUTION.csv"), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    lic_counter = Counter()
    for r in out_rows:
        lic_counter[r["dataset_license"] or "(unresolved)"] += r["n_records_included"]
    lines = [
        "# PlanktonWorld — dataset attribution",
        "",
        f"Generated {today} by `scripts/build_attribution.py` from "
        f"`data/occurrences.csv` ({len(rows):,} records, {len(ids)} source "
        "datasets) enriched via the OBIS dataset API "
        "(https://api.obis.org/v3/dataset/{id}). Full table: "
        "[`ATTRIBUTION.csv`](ATTRIBUTION.csv) — one row per dataset with "
        "title, publisher, recommended citation, source URL, dataset-level "
        "license, per-record licenses observed, and records included.",
        "",
        "Cite OBIS **and** the original datasets (per OBIS citation "
        "guidance). The code's MIT license does not cover this data; see "
        "[`../NOTICE`](../NOTICE).",
        "",
        f"- Datasets with unresolved title/license metadata: {unresolved} "
        f"of {len(ids)} (kept in the table, not dropped).",
        "- Records by dataset-level license (as returned by OBIS):",
        "",
    ]
    for lic, n in lic_counter.most_common():
        lines.append(f"  - {n:,} records — {lic}")
    lines += ["", "## Largest source datasets", "",
              "| records | dataset | license (dataset-level) |",
              "|---:|---|---|"]
    for r in out_rows[:25]:
        title = (r["title"] or r["dataset_id"]).replace("|", "/")
        lic = (r["dataset_license"] or "(unresolved)").replace("|", "/")
        lines.append(f"| {r['n_records_included']:,} | [{title}]"
                     f"({r['obis_dataset_page']}) | {lic} |")
    lines.append("")
    with open(os.path.join(ROOT, "data", "ATTRIBUTION.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"{len(ids)} datasets, {len(rows)} records, unresolved {unresolved}")


if __name__ == "__main__":
    main()
