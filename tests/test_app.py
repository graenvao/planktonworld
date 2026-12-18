"""App smoke tests (Streamlit AppTest) + env-lookup unit tests."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import streamlit  # noqa: F401
    from streamlit.testing.v1 import AppTest
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False


@unittest.skipUnless(HAS_STREAMLIT, "streamlit not installed")
class TestAppSmoke(unittest.TestCase):
    def test_app_runs_and_shows_honest_caveat(self):
        at = AppTest.from_file(os.path.join(ROOT, "app.py"),
                               default_timeout=120).run()
        self.assertEqual(list(at.exception), [])
        text = "\n".join(m.value for m in at.markdown)
        self.assertIn("PLANKTON", text)
        self.assertIn("presence-only", text)
        self.assertIn("not probabilities of presence", text)
        self.assertIn("ranking share", text)

    def test_env_lookup_presets(self):
        import app
        _, grid = app.load_data()
        dalian_jul = app.lookup_env(grid, 38.9, 121.6, 7)
        self.assertTrue(dalian_jul["usable"])
        self.assertGreater(dalian_jul["sst"], 15)   # Yellow Sea summer
        dalian_jan = app.lookup_env(grid, 38.9, 121.6, 1)
        self.assertLess(dalian_jan["sst"], dalian_jul["sst"])
        pacific = app.lookup_env(grid, -25.0, -140.0, 7)
        self.assertLess(pacific["chl"], 0.2)        # oligotrophic gyre
        sahara = app.lookup_env(grid, 23.0, 10.0, 7)
        self.assertFalse(sahara["usable"])          # inland: no local cell
        self.assertIsNone(sahara["sst"])


if __name__ == "__main__":
    unittest.main()
