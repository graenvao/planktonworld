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

from niche import NicheModel, load_occurrences, haversine_km  # noqa: E402
from evaluate import spatial_block_cv, calibrate_temperature, block_fold  # noqa: E402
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
            self.assertIn(r["uncertainty"]["level"], ("low", "medium", "high"))
        self.assertIn("not probability", out["caveat"])

    def test_far_unsampled_ocean_is_high_uncertainty(self):
        # South Pacific gyre: no synthetic records anywhere near.
        out = self.model.predict(-35, -120, 7, top_k=0)
        self.assertEqual(out["local_sampling"]["records_within_500km_all_taxa"], 0)
        for r in out["results"]:
            self.assertEqual(r["uncertainty"]["level"], "high")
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


if __name__ == "__main__":
    unittest.main()
