import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import dataset


class ExperimentCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "experimentation"
        cls.path_patch = patch.object(sys, "path", [str(folder), *sys.path])
        cls.path_patch.start()
        cls.addClassCleanup(cls.path_patch.stop)
        cls.cache = importlib.import_module("camera_cache")
        cls.tools = importlib.import_module("dataset_tools")
        cls.variants = importlib.import_module("reference_variants")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "results"
        self.output.mkdir()
        self.queries = self.root / "queries"
        self.queries.mkdir()
        (self.queries / "index.csv").write_text("query_id,lens\nq,FOUND\n", encoding="utf-8")
        self.paths = patch.dict(dataset.DATASET_PATHS, {
            "mini": (self.root, self.root / "archive.zip", self.queries, self.root / "features")})
        self.paths.start()
        self.addCleanup(self.paths.stop)

    def test_comparison_reuses_cache_and_invalidates_on_input_change(self):
        with patch.object(self.cache, "folder_for", return_value=self.output), \
             patch.object(self.cache, "_evaluate_query", return_value=[{"query_id": "q", "backend": "sift"}]) as evaluate:
            first = self.cache.compare_cached("mini", "separate", self.root / "features")
            second = self.cache.compare_cached("mini", "separate", self.root / "features")
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(evaluate.call_count, 1)
            (self.queries / "index.csv").write_text("query_id,lens\nq,FOUND\nr,LOST\n", encoding="utf-8")
            self.cache.compare_cached("mini", "separate", self.root / "features")
            self.assertEqual(evaluate.call_count, 3)

    def test_fetch_history_from_log_and_archive(self):
        self.assertTrue(self.cache.fetch_history("mini").empty)
        log = self.root / "reference" / "download_runs.jsonl"
        log.parent.mkdir()
        log.write_text('{"completed": 2, "seconds": 60}\n', encoding="utf-8")
        self.assertEqual(self.cache.fetch_history("mini").iloc[0]["frames_per_hour"], 120)

    def test_region_points_cache(self):
        points = (np.array([45.]), np.array([-120.]))
        with patch.object(self.tools, "folder_for", return_value=self.output), \
             patch.object(dataset, "land_points", return_value=points) as compute:
            first = self.tools.region_points("mini")
            second = self.tools.region_points("mini")
        np.testing.assert_array_equal(first[0], second[0])
        compute.assert_called_once()

    def test_variant_reuse_and_incomplete_product(self):
        product = self.root / "product"
        with patch.object(self.variants, "product_location", return_value=(product, "key")):
            product.mkdir()
            with self.assertRaises(RuntimeError):
                self.variants.build_variant("mini", "shared")
            (product / "READY").write_text("ready", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                self.variants.build_variant("mini", "shared")
            (product / "product_manifest.json").write_text('{"key": "key"}', encoding="utf-8")
            self.assertEqual(self.variants.build_variant("mini", "shared"), product)
            self.assertTrue((product / "product_manifest.json").is_file())
        with self.assertRaises(ValueError):
            self.variants.build_variant("mini", "unknown")
