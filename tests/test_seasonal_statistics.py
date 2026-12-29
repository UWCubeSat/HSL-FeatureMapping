import unittest
from importlib.util import find_spec
from unittest.mock import patch

import pandas as pd

from experimentation import analysis_tools as analysis


class SeasonalStatisticsTests(unittest.TestCase):
    def test_legacy_results_recover_local_seasons(self):
        results = pd.DataFrame([{"query_id": "north"}, {"query_id": "south"}])
        queries = [{"query_id": "north", "season": "dec-feb", "center_lat": 45},
                   {"query_id": "south", "season": "dec-feb", "center_lat": -45}]
        with patch.object(analysis, "read_query_index", return_value=queries):
            updated = analysis.with_seasons(results, "mini")
        self.assertEqual(updated.season_name.tolist(), ["winter", "summer"])
        self.assertNotIn("season_name", results)

    def test_missing_query_metadata_is_reported(self):
        with patch.object(analysis, "read_query_index", return_value=[]), self.assertRaises(ValueError):
            analysis.with_seasons(pd.DataFrame([{"query_id": "missing"}]), "mini")

    @unittest.skipUnless(find_spec("matplotlib"), "Notebook plotting dependencies are not installed")
    def test_category_chart_keeps_backends_and_sample_counts(self):
        rows = pd.DataFrame([
            {"backend": backend, "lens": "FOUND", "lighting": "day", "class": "land",
             "season_name": season, "outcome": outcome, "seconds": 1}
            for backend in ("sift", "splg")
            for season, outcome in (("summer", "correct fix"), ("winter", "no fix"))
        ])
        import matplotlib.pyplot as plt
        with patch.object(plt, "show"):
            summary = analysis.plot_category_success(rows)
        self.assertEqual(len(summary), 4)
        self.assertEqual(set(summary.season_name), {"summer", "winter"})
        self.assertTrue(summary.n.eq(1).all())
        plt.close("all")
