"""Synthetic unit tests (stdlib unittest; no pytest needed).
Run:  cd ~/workspace/planktonworld/model && python3 -m unittest discover -s tests -v
All data here is invented with known niches; passing tests verify the
machinery, not real-world ecological performance."""
import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))

from niche import (NicheModel, OceanGrid, load_occurrences,  # noqa: E402
                   haversine_km, lookup_environment, parse_month_from_date)
from evaluate import (spatial_block_cv, calibrate_temperature, block_fold,  # noqa: E402
                      thin_records, thin_key, apply_buffer, proportional_caps)
from make_synthetic import make  # noqa: E402


class SyntheticBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.path = os.path.join(cls.tmp, "synthetic_occurrences.csv")
        make(cls.path)
        cls.rows, cls.stats = load_occurrences(cls.path)
        cls.model = NicheModel().fit(cls.rows)


class TestLoading(SyntheticBase):
    def test_loads_all_rows(self):
        self.assertEqual(self.stats["dropped_bad_coords"], 0)
        self.assertEqual(len(self.rows), 3200)
        self.assertEqual(set(self.model.profiles),
                         {"Skeletonema_marinoi", "Aphanizomenon_flosaquae",
                          "Mesodinium_rubrum", "Pyramimonas_sp"})

    def test_obis_style_aliases_and_bad_rows(self):
        p = os.path.join(self.tmp, "obis.csv")
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["scientificName", "decimalLatitude", "decimalLongitude", "eventDate"])
            w.writerow(["Skeletonema marinoi", 38.9, 121.6, "2024-04-15"])
            w.writerow(["Bad row", 999, 0, "2024-04-15"])
        rows, stats = load_occurrences(p)
        self.assertEqual((len(rows), stats["dropped_bad_coords"], rows[0]["month"]), (1, 1, 4))

    def test_missing_columns_raise(self):
        p = os.path.join(self.tmp, "bad.csv")
        open(p, "w").write("a,b\n1,2\n")
        with self.assertRaises(ValueError):
            load_occurrences(p)


class TestPredict(SyntheticBase):
    def test_baltic_summer_ranks_aphanizomenon_first(self):
        out = self.model.predict(58, 20, 7, sst=19, chl=3.0)
        self.assertEqual(out["results"][0]["taxon"], "Aphanizomenon_flosaquae")
        self.assertEqual(out["results"][0]["seasonal"]["peak_month"], 7)

    def test_seasonality_moves_score(self):
        summer = {r["taxon"]: r for r in self.model.predict(58, 20, 7, top_k=0)["results"]}
        winter = {r["taxon"]: r for r in self.model.predict(58, 20, 1, top_k=0)["results"]}
        a = "Aphanizomenon_flosaquae"
        self.assertGreater(summer[a]["score"], winter[a]["score"])
        self.assertGreater(summer[a]["seasonal"]["seasonal_ratio_vs_uniform"], 1)
        self.assertLess(winter[a]["seasonal"]["seasonal_ratio_vs_uniform"], 1)

    def test_env_moves_score_and_is_optional(self):
        warm = {r["taxon"]: r for r in self.model.predict(58, 20, 7, sst=19, chl=3, top_k=0)["results"]}
        cold = {r["taxon"]: r for r in self.model.predict(58, 20, 7, sst=2, chl=3, top_k=0)["results"]}
        none = {r["taxon"]: r for r in self.model.predict(58, 20, 7, top_k=0)["results"]}
        a = "Aphanizomenon_flosaquae"
        self.assertGreater(warm[a]["score"], cold[a]["score"])
        self.assertEqual(none[a]["components"]["env_used"], [])
        self.assertEqual(warm[a]["components"]["env_used"], ["sst", "chl"])

    def test_output_contract(self):
        out = self.model.predict(38.9, 121.6, 4, top_k=0)
        self.assertAlmostEqual(sum(r["relative_share"] for r in out["results"]), 1.0, places=4)
        for r in out["results"]:
            self.assertTrue(0 <= r["score"] <= 1)
            self.assertGreaterEqual(r["nearest_occurrence_km"], 0)
            self.assertIn(r["data_support"]["level"],
                          ("strong", "moderate", "sparse", "unsupported"))
            self.assertNotIn("value", r["data_support"])  # no fake decimal
        self.assertIn("not probability", out["caveat"])

    def test_far_unsampled_ocean_is_unsupported(self):
        # South Pacific gyre: no synthetic records anywhere near. Zero
        # pooled records within 500 km can NEVER display strong/moderate.
        out = self.model.predict(-35, -120, 7, top_k=0)
        self.assertEqual(out["local_sampling"]["records_within_500km_all_taxa"], 0)
        for r in out["results"]:
            self.assertEqual(r["data_support"]["level"], "unsupported")
            self.assertGreater(r["nearest_occurrence_km"], 2000)

    def test_invalid_query_raises(self):
        with self.assertRaises(ValueError):
            self.model.predict(91, 0, 7)
        with self.assertRaises(ValueError):
            self.model.predict(0, 0, 13)


class TestGeoAndEval(SyntheticBase):
    def test_haversine_known_distance(self):
        # Dalian -> Beijing approx 460 km
        self.assertAlmostEqual(float(haversine_km(38.9, 121.6, 39.9, 116.4)), 460, delta=25)
        # antimeridian crossing is short, not ~40000 km
        self.assertLess(float(haversine_km(60, 179, 60, -179)), 150)

    def test_block_fold_deterministic_and_spatial(self):
        self.assertEqual(block_fold(58, 20), block_fold(59, 21))       # same 10deg block
        folds = {block_fold(lat, lon) for lat in range(-80, 81, 10) for lon in range(-180, 181, 10)}
        self.assertEqual(folds, {0, 1, 2, 3, 4})

    def test_spatial_block_cv_beats_random_on_synthetic(self):
        cv = spatial_block_cv(self.rows, folds=5, block_deg=10)
        self.assertGreater(cv["top1"], 0.35)          # random top1 = 0.25 with 4 taxa
        self.assertGreater(cv["mrr"], 0.5)
        self.assertLess(cv["mean_nll_relative_share"], cv["random_baseline"]["mean_nll"])

    def test_temperature_calibration_runs(self):
        best, by_t = calibrate_temperature(self.rows, folds=5)
        self.assertIn(best, by_t)
        self.assertLessEqual(by_t[best], by_t[1.0] + 1e-9)


class TestP0Regressions(SyntheticBase):
    """Regressions for the 2026-12-19 adversarial review (FIX FIRST)."""

    def test_shared_bandwidth_taxon_and_pooled(self):
        # Different taxon/pooled bandwidths add a constant
        # log((h_pool/h_taxon)^2) offset saturating the spatial clip.
        self.assertEqual(self.model.bandwidth_km, self.model.pooled_bandwidth_km)
        for prof in self.model.profiles.values():
            self.assertEqual(prof.bandwidth_km, self.model.bandwidth_km)

    def test_thin_records_removes_duplicate_taxon_cell_month(self):
        recs = [
            {"taxon": "A", "lat": 10.01, "lon": 20.01, "month": 7},
            {"taxon": "A", "lat": 10.02, "lon": 20.02, "month": 7},   # dup cell
            {"taxon": "A", "lat": 10.01, "lon": 20.01, "month": 8},   # diff month
            {"taxon": "B", "lat": 10.01, "lon": 20.01, "month": 7},   # diff taxon
            {"taxon": "A", "lat": 30.0, "lon": 20.01, "month": 7},    # diff cell
        ]
        out = thin_records(recs)
        self.assertEqual(len(out), 4)
        keys = [thin_key(r) for r in out]
        self.assertEqual(len(set(keys)), len(keys))

    def test_buffer_excludes_train_within_200km_of_test(self):
        test_pool = [{"taxon": "A", "lat": 0.0, "lon": 0.0, "month": 7}]
        train = [
            {"taxon": "A", "lat": 0.5, "lon": 0.0, "month": 7},    # ~56 km
            {"taxon": "A", "lat": 1.7, "lon": 0.0, "month": 7},    # ~189 km
            {"taxon": "A", "lat": 2.0, "lon": 0.0, "month": 7},    # ~222 km
            {"taxon": "A", "lat": 40.0, "lon": 40.0, "month": 7},  # far
        ]
        kept, dropped = apply_buffer(train, test_pool, buffer_km=200.0)
        self.assertEqual(dropped, 2)
        for r in kept:
            d = float(haversine_km(r["lat"], r["lon"], 0.0, 0.0))
            self.assertGreaterEqual(d, 200.0)

    def test_proportional_caps_record_weighted(self):
        caps = proportional_caps([100, 900], 500)
        self.assertEqual(sum(caps), 500)
        self.assertEqual(caps, [50, 450])          # not equal 250/250
        self.assertEqual(proportional_caps([10, 20], 500), [10, 20])

    def test_cv_reports_baselines_and_random_mrr(self):
        cv = spatial_block_cv(self.rows, folds=5, block_deg=10)
        for name in ("prior_only", "season_only", "random"):
            self.assertIn(name, cv["baselines"])
            self.assertIn("mrr", cv["baselines"][name])
        # 4 synthetic taxa: E[1/rank] = (1 + 1/2 + 1/3 + 1/4) / 4
        self.assertAlmostEqual(cv["baselines"]["random"]["mrr"],
                               (1 + 0.5 + 1 / 3 + 0.25) / 4, places=4)
        self.assertEqual(cv["baselines"]["prior_only"]["n_ranked"], cv["n_ranked"])
        self.assertEqual(cv["buffer_km"], 200.0)
        self.assertLessEqual(cv["n_ranked"], cv["n_test_pool_thinned"])


class TestAstraRegressions(SyntheticBase):
    """Regressions for GPT Astra review 2026-12-19 (HOLD verdict)."""

    def test_antimeridian_same_fold(self):
        self.assertEqual(block_fold(60, 180), block_fold(60, -180))
        self.assertEqual(block_fold(-30, 540), block_fold(-30, 180))

    def test_refit_resets_state(self):
        m = NicheModel().fit(self.rows)
        subset = [r for r in self.rows if r["taxon"] != "Pyramimonas_sp"]
        m.fit(subset)
        fresh = NicheModel().fit(subset)
        self.assertEqual(set(m.profiles), set(fresh.profiles))
        self.assertEqual(m.n_records, fresh.n_records)
        a = m.predict(58, 20, 7, top_k=0)["results"]
        b = fresh.predict(58, 20, 7, top_k=0)["results"]
        self.assertEqual([x["taxon"] for x in a], [x["taxon"] for x in b])

    def test_shuffle_invariant_fit(self):
        import random
        rows = list(self.rows)
        random.Random(7).shuffle(rows)
        m2 = NicheModel().fit(rows)
        self.assertEqual(self.model.n_records, m2.n_records)
        for taxon, prof in self.model.profiles.items():
            self.assertEqual(len(prof.lat), len(m2.profiles[taxon].lat))
        a = self.model.predict(38.9, 121.6, 7, top_k=0)["results"]
        b = m2.predict(38.9, 121.6, 7, top_k=0)["results"]
        self.assertEqual([x["taxon"] for x in a], [x["taxon"] for x in b])
        for x, y in zip(a, b):
            self.assertAlmostEqual(x["log_score"], y["log_score"], places=9)

    def test_shared_env_lookup_rule(self):
        grid_rows = [
            {"month": 7, "lat": 40, "lon": 122, "sst": "", "chl": 9.9},
            {"month": 7, "lat": 38, "lon": 122, "sst": 23.0, "chl": ""},
            {"month": 7, "lat": 36, "lon": 122, "sst": 24.0, "chl": 1.0},
            {"month": 1, "lat": 38, "lon": 122, "sst": 3.0, "chl": 0.5},
        ]
        e = lookup_environment(39.9, 122, 7, grid_rows)
        # nearest SST-bearing cell wins; chl from SAME cell (missing here),
        # never borrowed from a farther chlorophyll-bearing cell.
        self.assertEqual((e["cell_lat"], e["sst"], e["chl"]), (38.0, 23.0, None))
        far = lookup_environment(0, 0, 7, grid_rows)
        self.assertFalse(far["usable"])
        self.assertIsNone(far["sst"])

    def test_parse_month_from_date(self):
        self.assertEqual(parse_month_from_date("2024-04-15"), 4)
        self.assertEqual(parse_month_from_date("1997-4-15"), 4)
        self.assertEqual(parse_month_from_date("5/16/2016"), 5)
        self.assertIsNone(parse_month_from_date("2013"))
        self.assertIsNone(parse_month_from_date("2001/2002"))

    def test_sparse_chl_shrinkage_per_variable(self):
        # Genus with abundant SST but almost no chl: chl evidence must stay
        # strongly downweighted (per-variable n, not max(n_sst, n_chl)).
        prof = next(iter(self.model.profiles.values()))
        self.assertEqual(len(prof.n_env_by_var), 2)
        self.assertLessEqual(prof.n_env, max(prof.n_env_by_var))

    def test_cv_ablations_and_unique_cell(self):
        cv = spatial_block_cv(self.rows, folds=5, block_deg=10)
        for name in ("spatial_only", "env_only", "geography_season_prior",
                     "full_no_prior", "full"):
            self.assertEqual(cv["ablations"][name]["n_ranked"], cv["n_ranked"])
        self.assertAlmostEqual(cv["ablations"]["full"]["mrr"], cv["mrr"],
                               places=4)
        self.assertLessEqual(cv["unique_cell_month"]["n_ranked"],
                             cv["n_ranked"])
        self.assertEqual(len(cv["ranked_membership_sha256"]), 64)

    def test_selected_month_local_evidence(self):
        out = self.model.predict(58, 20, 1, top_k=0)["results"]
        for r in out:
            self.assertIn("n_within_500km_selected_month", r)
            self.assertEqual(
                r["data_support"]["genus_records_within_500km_selected_month"],
                r["n_within_500km_selected_month"])


REAL_DATA = os.path.join(os.path.dirname(__file__), "..", "..",
                         "data", "occurrences.csv")


@unittest.skipUnless(os.path.exists(REAL_DATA), "real occurrences.csv absent")
class TestRealDataPresets(unittest.TestCase):
    """Preset regressions on the shipped OBIS sample: the spatial
    component must not be identical for all genera (old 75 km floor bug)."""

    @classmethod
    def setUpClass(cls):
        cls.model = NicheModel.from_csv(REAL_DATA)

    def test_spatial_components_not_all_identical_at_presets(self):
        for lat, lon in [(38.9, 121.6), (-6.1, 106.9)]:  # Dalian, Jakarta
            res = self.model.predict(lat, lon, 7, top_k=0)["results"]
            spatial = [r["components"]["spatial_log_ratio"] for r in res]
            self.assertGreater(len(set(spatial)), 1,
                               f"spatial identical at {(lat, lon)}: {spatial}")

    def test_stored_env_matches_shared_lookup(self):
        # Zero unexplained mismatches: stored training env == app lookup.
        import csv as _csv
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        grid = OceanGrid.from_csv(os.path.join(root, "data", "ocean_grid.csv"))
        with open(os.path.join(root, "data", "occurrences.csv"),
                  newline="", encoding="utf-8-sig") as fh:
            rows = [r for r in _csv.DictReader(fh) if r["month"]]
        for r in rows[::37]:  # deterministic stride sample; full check in rebuild
            e = grid.lookup(float(r["lat"]), float(r["lon"]), int(r["month"]))
            if e["usable"]:
                self.assertEqual(float(r["grid_lat"]), e["cell_lat"])
                self.assertEqual(float(r["grid_lon"]), e["cell_lon"])
                self.assertAlmostEqual(float(r["sst"]), e["sst"], places=9)
            else:
                self.assertEqual(r["sst"], "")

    def test_attribution_covers_all_datasets(self):
        import csv as _csv
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        with open(os.path.join(root, "data", "occurrences.csv"),
                  newline="", encoding="utf-8-sig") as fh:
            occ_ids = {r["dataset_id"] for r in _csv.DictReader(fh)}
        with open(os.path.join(root, "data", "ATTRIBUTION.csv"),
                  newline="", encoding="utf-8-sig") as fh:
            attr = list(_csv.DictReader(fh))
        self.assertTrue(occ_ids <= {r["dataset_id"] for r in attr})
        self.assertEqual(sum(int(r["n_records_included"]) for r in attr),
                         28914)

    def test_gyre_unsupported_baltic_strong(self):
        gyre = self.model.predict(-25, -140, 7, top_k=0)["results"]
        self.assertTrue(all(r["data_support"]["level"] == "unsupported"
                            for r in gyre))

    def test_baltic_july_aphanizomenon_first(self):
        res = self.model.predict(58.5, 20.0, 7, top_k=0)["results"]
        self.assertEqual(res[0]["taxon"], "Aphanizomenon")
        self.assertEqual(res[0]["data_support"]["level"], "strong")


if __name__ == "__main__":
    unittest.main()
