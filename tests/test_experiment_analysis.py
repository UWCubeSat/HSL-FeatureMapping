import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experimentation import analysis_tools as analysis
from experimentation import success_experiments as success
from geometry import GroundLocation
from position import PositionResult


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(analysis.__file__).parent
        cls.path_patch = patch.object(sys, "path", [str(folder), *sys.path])
        cls.path_patch.start()
        cls.addClassCleanup(cls.path_patch.stop)
        cls.cache = importlib.import_module("camera_cache")
        cls.tools = importlib.import_module("dataset_tools")
        cls.variants = importlib.import_module("reference_variants")
        cls.cloud = importlib.import_module("cloud_tools")
        cls.observation = importlib.import_module("experimentation.observation_tools")

    def test_statistics_and_transformations(self):
        self.assertTrue(np.isnan(analysis.wilson_interval(0, 0)[0]))
        low, high = analysis.wilson_interval(5, 10)
        self.assertLess(low, .5)
        self.assertGreater(high, .5)
        self.assertTrue(analysis.summarize(pd.DataFrame(), ["backend"]).empty)
        frame = pd.DataFrame([{"backend": "sift", "outcome": outcome, "seconds": 2}
                              for outcome in ("correct fix", "WRONG fix", "no fix")])
        summary = analysis.summarize(frame, ["backend"]).iloc[0]
        self.assertEqual((summary["correct"], summary["wrong"], summary["no_fix"]), (1, 1, 1))
        image = np.full((8, 8, 3), 64, np.uint8)
        for method in ("original", "gamma", "clahe"):
            self.assertEqual(analysis.night_transform(image, method).shape, image.shape)
        with self.assertRaises(ValueError):
            analysis.night_transform(image, "invalid")

    def test_paired_comparison(self):
        frame = pd.DataFrame([{"query_id": q, "backend": backend, "outcome": outcome}
                              for q, backend, outcome in [
                                  ("a", "sift", "correct fix"), ("a", "splg", "no fix"),
                                  ("b", "sift", "correct fix"), ("b", "splg", "correct fix")]])
        result = analysis.paired_comparison(frame)
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["sift_only_correct"], 1)
        self.assertEqual(result["splg_only_correct"], 0)

    def test_success_labels_model_and_translation(self):
        row = {"query_id": "a", "lens": "FOUND", "lighting": "day", "class": "land",
               "center_lat": 47, "center_lon": -120}
        no_fix = PositionResult(None, 0, 0, (), 0, "no_fix")
        correct = PositionResult(GroundLocation(47, -120), 40, 0, ("r",), 1, "identified")
        wrong = PositionResult(GroundLocation(0, 0), 40, 0, ("r",), 1, "identified")
        self.assertEqual(success.label_position_result(row, no_fix), "no fix")
        self.assertEqual(success.label_position_result(row, correct), "correct fix")
        self.assertEqual(success.label_position_result(row, wrong), "WRONG fix")
        model = success.build_success_model({("sift", "a"): "correct fix"}, [row])
        self.assertEqual(model["groups"][0]["alpha"], 2)
        image = np.ones((10, 10, 3), np.uint8)
        mask = np.full((10, 10), 255, np.uint8)
        moved, valid = success._translated_query(image, mask, 10, 10, 0)
        self.assertEqual(moved.shape, image.shape)
        self.assertTrue(np.isin(valid, [0, 255]).all())
        with self.assertRaises(ValueError):
            success.evaluate_random_attitude_caps("mini", Path("unused"), caps_deg=[])

    def test_cache_files_and_signatures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data.json"
            before = self.cache.signature([path])
            self.assertIsNone(self.cache.read_json(path))
            self.assertEqual(self.cache.storage_bytes(path), 0)
            self.cache.write_json(path, {"value": 1})
            self.assertEqual(self.cache.read_json(path), {"value": 1})
            self.assertNotEqual(before, self.cache.signature([path]))
            self.assertEqual(self.cache.storage_bytes(root), path.stat().st_size)
            self.assertEqual(self.cache.storage_bytes(path), path.stat().st_size)

    def test_measured_stages_restores_functions_on_exception(self):
        import feature_mapping
        original = feature_mapping.extract_sift
        with self.assertRaises(RuntimeError):
            with analysis.measured_stages(10) as timings:
                feature_mapping.extract_sift(np.zeros((20, 20, 3), np.uint8))
                raise RuntimeError("stop")
        self.assertIn("extract_seconds", timings)
        self.assertIs(feature_mapping.extract_sift, original)

    def test_evaluation_without_external_models(self):
        row = {"query_id": "a", "lens": "FOUND", "lighting": "night", "class": "land"}
        meta = {"center_lat": 47, "center_lon": -120, "season": "dec-feb"}
        image = np.zeros((8, 8, 3), np.uint8)
        result = PositionResult(None, 0, 0, (), 0, "no_fix")
        with patch.object(analysis, "fetch_test_query", return_value=(image, image[:, :, 0], meta)), \
             patch.object(analysis, "identify_position", return_value=result):
            frame = analysis.evaluate("mini", Path("unused"), rows=[row], night_methods=("original", "gamma"))
        self.assertEqual(len(frame), 4)
        self.assertTrue(frame.outcome.eq("no fix").all())
        self.assertTrue(frame.season_name.eq("winter").all())

    def test_empty_cloud_and_observation_results(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.cloud, "__file__", str(Path(directory) / "cloud_tools.py")), \
                 patch.object(self.cloud.api, "initialize"):
                self.assertTrue(self.cloud.acquire_cloud_cases("mini", []).empty)
        self.assertTrue(self.cloud.evaluate_cloud_cases(pd.DataFrame(), "mini", Path("unused")).empty)
        self.assertTrue(self.observation.cue_trials("mini", []).empty)
