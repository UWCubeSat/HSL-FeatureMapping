import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import dataset as d
import earth_engine_api as api


class PlanningWorkflowTests(unittest.TestCase):
    def test_tile_gap_filling_excludes_unneeded_frames(self):
        config = {"region": None, "n_ocean_tiles": 1}
        layouts = (np.array([0., 10.]), np.array([0., 10.]))
        containment = [
            (np.array([0]), np.array([0])),
            (np.array([0]), np.array([0])),
            (np.array([0, 1]), np.array([0, 2])),
        ]
        def fractions(lat, lon, gsd):
            return np.where(np.asarray(lat) == 10, 0., 1.)
        with patch.dict(d.MODES, {"test": config}), patch.object(d, "frame_layout", return_value=layouts), \
             patch.object(d, "frames_containing", side_effect=containment), \
             patch.object(d, "footprint_land_fraction", side_effect=fractions):
            tiles, report = d.build_tiles("FOUND", np.array([0., 20.]), np.array([0., 20.]))
        self.assertEqual(report["gap_fill_frames"], 1)
        self.assertEqual(report["uncovered_points"], 0)
        self.assertEqual(set(tiles["class"]), {"land"})

    def test_land_fraction_and_layout_use_small_samples(self):
        fractions = d.footprint_land_fraction([47, -40], [-120, 0], 100, nx=3, ny=3, chunk=1)
        self.assertEqual(fractions.shape, (2,))
        self.assertTrue(np.all((fractions >= 0) & (fractions <= 1)))
        lat, lon = d.frame_layout(100000)
        self.assertEqual(len(lat), len(lon))
        self.assertTrue(np.all(np.abs(lat) <= 90))
        lat, lon = d.land_points("mini", spacing_km=1000)
        self.assertTrue(d.in_region(lat, lon, d.MODES["mini"]["region"]).all())

    def test_reference_plan_pairs_day_and_night(self):
        rows = [{"lens": "FOUND", "frame_id": f"{cls}{i}", "class": cls,
                 "center_lat": 40 + i, "center_lon": -120 + i, "land_frac": .5}
                for cls in ("land", "coast") for i in range(3)]
        with patch.object(d, "MIN_REFERENCE_PER_CLASS", 2), \
             patch.object(d, "build_tiles", return_value=(pd.DataFrame(rows), {})), \
             patch.object(d, "frames_containing", return_value=(np.array([0]), np.array([0]))):
            plan, report = d.reference_plan("FOUND", np.array([40]), np.array([-120]), "mini")
        self.assertTrue(plan.frame_id.is_unique)
        self.assertEqual(len(plan[plan.lighting == "night"]), 8)
        self.assertEqual(set(plan.season), {"jun-aug", "dec-feb"})
        self.assertEqual(report["uncovered_points"], 0)

    def test_reference_plan_rejects_insufficient_samples(self):
        rows = pd.DataFrame([{"frame_id": "one", "class": "land", "center_lat": 45, "center_lon": -120}])
        with patch.object(d, "build_tiles", return_value=(rows, {})), \
             patch.object(d, "random_points", return_value=(np.array([]), np.array([]))), \
             patch.object(d, "footprint_land_fraction", return_value=np.array([])), \
             self.assertRaises(RuntimeError):
            d.reference_plan("FOUND", np.array([]), np.array([]), "mini")

    def test_query_sampling_and_no_eligible_locations(self):
        config = {"region": None, "n_queries": {"land": 1}}
        with patch.dict(d.MODES, {"test": config}), patch.object(d, "LIGHTING", {"day": (10, 90)}), \
             patch.object(d, "random_points", return_value=(np.array([45]), np.array([-120]))), \
             patch.object(d, "footprint_land_fraction", return_value=np.array([1.])), \
             patch.object(d, "pick_capture_time", return_value=(__import__("datetime").datetime(2024, 6, 1), 45, 90)):
            rows = d.sample_queries("FOUND", np.random.default_rng(1), "test")
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["season_name"] for row in rows}, set(d.SEASON_NAMES))
        self.assertEqual(len({row["query_id"] for row in rows}), 4)
        self.assertEqual(rows[0]["class"], "land")
        with patch.dict(d.MODES, {"test": config}), patch.object(d, "LIGHTING", {"day": (10, 90)}), \
             patch.object(d, "footprint_land_fraction", return_value=np.array([0.])), patch("builtins.print"):
            self.assertEqual(d.sample_queries("FOUND", np.random.default_rng(1), "test"), [])

    def test_download_queries_reuses_saved_frames_and_reports_failure(self):
        row = {"query_id": "q", "lens": "FOUND", "season_name": "winter"}
        with tempfile.TemporaryDirectory() as directory, patch.object(api, "initialize"), \
             patch.object(d, "REF_LENSES", ("FOUND",)), patch.object(d, "sample_queries", return_value=[row]), \
             patch.object(api, "_download_missing", return_value=([], [])), \
             patch.object(api, "read_meta", return_value=row):
            self.assertEqual(api.download_queries("mini", data_dir=Path(directory)), 1)
            self.assertTrue((Path(directory) / "queries" / "index.csv").is_file())
            with patch.object(api, "_download_missing", return_value=([row], [{"error": "failed"}])), \
                 self.assertRaises(RuntimeError):
                api.download_queries("mini", data_dir=Path(directory))

    def test_local_seasons_and_saved_queries(self):
        self.assertEqual(d.season_window("summer", 45), "jun-aug")
        self.assertEqual(d.season_window("summer", -45), "dec-feb")
        self.assertEqual(d.season_window("fall", -45), "mar-may")
        for latitude in (-45, 45):
            for season in d.SEASON_NAMES:
                self.assertEqual(d.season_name(d.season_window(season, latitude), latitude), season)
        saved = [{"query_id": season, "lens": "FOUND", "class": "land", "lighting": "day",
                  "center_lat": 45, "season": d.season_window(season, 45)}
                 for season in d.SEASON_NAMES]
        with patch.dict(d.MODES, {"test": {"region": None, "n_queries": {"land": 1}}}), \
             patch.object(d, "LIGHTING", {"day": (10, 90)}), \
             patch.object(d, "random_points", side_effect=AssertionError("unexpected resampling")):
            rows = d.sample_queries("FOUND", np.random.default_rng(0), "test", existing=saved)
        self.assertEqual({row["query_id"] for row in rows}, set(d.SEASON_NAMES))
