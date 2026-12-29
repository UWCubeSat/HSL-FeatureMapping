import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experimentation import cloud_tools as cloud


class CloudCacheTests(unittest.TestCase):
    def test_catalog_search_caches_empty_results(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch.object(cloud, "_search_scenes", return_value=[]) as search:
                args = (folder, 47, -120, "2024-03-01", "2024-06-01", 30)
                self.assertEqual(cloud._cached_search(*args), [])
                self.assertEqual(cloud._cached_search(*args), [])
                search.assert_called_once()

    def test_eligible_case_is_saved_and_reused(self):
        item = {"id": "scene", "properties": {"view:sun_elevation": 40},
                "assets": {name: {"href": name} for name in ("scl", "red", "green", "blue")}}
        meta = {"lens": "FOUND", "lighting": "day", "class": "land", "season": "mar-may",
                "center_lat": 47, "center_lon": -120, "gsd_m": 10}
        scl = np.full((10, 10), 4, np.uint8)
        scl[:2] = 8

        def render(meta, item, bytes_per_px, fetcher):
            if bytes_per_px == 1:
                return None, {"SCL": scl}
            return None, {name: np.full((10, 10), 100, np.uint8)
                          for name in ("vis-red", "vis-green", "vis-blue")}

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(cloud, "__file__", str(Path(directory) / "cloud_tools.py")), \
                 patch.object(cloud, "fetch_test_query", return_value=(None, None, meta)), \
                 patch.object(cloud, "_search_scenes", return_value=[item]) as search, \
                 patch.object(cloud, "render_camera", side_effect=render) as render_mock:
                rows = [{"query_id": "query", "lens": "FOUND"}]
                first = cloud.acquire_cloud_cases("mini", rows, per_bin=2)
                second = cloud.acquire_cloud_cases("mini", rows, per_bin=2)
                self.assertEqual(len(first), 1)
                self.assertEqual(len(second), 1)
                self.assertTrue((Path(directory) / "cloud_cases/mini/query_scene.json").is_file())
                search.assert_called_once()
                self.assertEqual(render_mock.call_count, 2)

    def test_legacy_solar_angle(self):
        self.assertEqual(cloud._sun_elevation({"s2:mean_solar_zenith": 65}), 25)
        self.assertIsNone(cloud._sun_elevation({}))
