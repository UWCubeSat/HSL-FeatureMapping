import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd

import earth_engine_api as api


class AcquisitionTests(unittest.TestCase):
    def test_download_query_lighting_modes(self):
        image = np.full((4, 4, 3), 100, np.uint8)
        mask = np.full((4, 4), 255, np.uint8)
        rendered = {"vis-red": image[:, :, 0], "vis-green": image[:, :, 1],
                    "vis-blue": image[:, :, 2], "valid": mask, "shade": mask,
                    "rad": np.ones((4, 4))}
        raw = np.zeros((4, 4), dtype=[("SCL", "u1"), ("valid", "u1")])
        for lighting in ("day", "sunset", "night"):
            query = {"query_id": "q", "lens": "FOUND", "season": "jun-aug",
                     "center_lat": 45, "center_lon": -120, "gsd_m": 100,
                     "lighting": lighting, "sun_elev": 2, "sun_az": 90}
            with self.subTest(lighting=lighting), \
                 patch.object(api, "ee", MagicMock()), \
                 patch.object(api, "frame_image", return_value=MagicMock()), \
                 patch.object(api, "night_image", return_value="night"), \
                 patch.object(api, "hillshade", return_value="shade"), \
                 patch.object(api, "render_camera", return_value=(raw, rendered)), \
                 patch.object(api, "land_cover", return_value="tree cover"), \
                 patch.object(api, "save_frame") as save:
                api.download_query(query, "unused")
            args = save.call_args.args
            self.assertEqual(args[1], "q")
            self.assertEqual(args[2].shape, image.shape)
            self.assertEqual(args[4]["land_cover"], "tree cover")
            self.assertEqual("exposure_gain" in args[4], lighting == "sunset")

    def test_retry_and_failure_classification(self):
        with patch.object(api.time, "sleep") as sleep:
            operation = Mock(side_effect=[RuntimeError("503 unavailable"), 42])
            self.assertEqual(api.ee_call(operation), 42)
            sleep.assert_called_once()
            with self.assertRaises(api.EarthEngineRateLimitError):
                api.ee_call(Mock(side_effect=RuntimeError("429 too many requests")), retries=2)
            with self.assertRaisesRegex(ValueError, "invalid"):
                api.ee_call(Mock(side_effect=ValueError("invalid")))
        self.assertFalse(api._rate_limited("invalid"))

    def test_fetch_retry_splits_and_exhausts(self):
        class EEError(Exception):
            pass

        grid = {"width": 4, "height": 4}
        with patch.object(api, "ee", SimpleNamespace(EEException=EEError)), \
             patch.object(api, "fetch", side_effect=[EEError("memory"), "pixels"]) as fetch:
            self.assertEqual(api.fetch_retry("image", grid), "pixels")
            self.assertEqual([call.args[2] for call in fetch.call_args_list], [1, 2])
        with patch.object(api, "ee", SimpleNamespace(EEException=EEError)), \
             patch.object(api, "fetch", side_effect=EEError("memory")), self.assertRaises(RuntimeError):
            api.fetch_retry("image", grid)
        with patch.object(api, "ee", SimpleNamespace(EEException=EEError)), \
             patch.object(api, "fetch", side_effect=EEError("bad request")), self.assertRaises(EEError):
            api.fetch_retry("image", grid)

    def test_frame_completion_stats_and_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(api.read_meta(root, "FOUND", "r"))
            self.assertFalse(api.frame_complete(root, "FOUND", "r"))
            rgb = np.zeros((4, 4, 3), np.uint8)
            api.save_frame(root / "FOUND", "r", rgb, np.ones((4, 4)), {"frame_id": "r"})
            self.assertTrue(api.frame_complete(root, "FOUND", "r"))
            (root / "FOUND" / "r_valid.png").write_bytes(b"")
            self.assertFalse(api.frame_complete(root, "FOUND", "r"))
            api.write_index(root, pd.DataFrame([{"frame_id": "r", "transform": [1]}]))
            self.assertNotIn("transform", pd.read_csv(root / "index.csv").columns)
        array = np.zeros((2, 2), dtype=[("SCL", "u1"), ("valid", "u1"),
                ("vis-red", "u1"), ("vis-green", "u1"), ("vis-blue", "u1")])
        array["SCL"] = [[3, 11], [0, 0]]
        array["valid"] = 1
        array["vis-red"] = 50
        self.assertEqual(api.scene_stats(array), {"hires_coverage": 1., "cloud_frac": .25, "snow_frac": .25})
        self.assertEqual(api.rgb_of(array)[0, 0].tolist(), [50, 0, 0])

    def test_job_validation_and_serial_failures(self):
        with self.assertRaises(ValueError):
            api.run_download_jobs([], lambda _: None, workers=0)
        self.assertEqual(api.run_download_jobs([], lambda _: None), [])
        seen = []

        def worker(job):
            seen.append(job["id"])
            raise api.EarthEngineRateLimitError("429")

        failures = api.run_download_jobs([{"id": 1}, {"id": 2}], worker, workers=1)
        self.assertEqual(seen, [1, 2])
        self.assertEqual(failures[0]["job"], {"id": 1})
        self.assertEqual(len(failures), 2)

    def test_parallel_rate_limit_retries_only_unfinished_work_serially(self):
        import threading
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        attempts = []

        def worker(job):
            parallel = api._JOB_STATE.parallel
            with lock:
                attempts.append((job["id"], parallel))
            if job["id"] in (0, 1) and parallel:
                barrier.wait(timeout=5)
                if job["id"] == 0:
                    raise api.EarthEngineRateLimitError("429")

        self.assertEqual(api.run_download_jobs([{"id": i} for i in range(4)], worker, workers=2), [])
        self.assertEqual(attempts.count((0, True)), 1)
        self.assertEqual(attempts.count((0, False)), 1)
        self.assertEqual(sum(i == 1 for i, _ in attempts), 1)
        self.assertEqual(len(attempts), 5)

    def test_serial_rate_limit_after_fallback_is_reported(self):
        def worker(job):
            raise api.EarthEngineRateLimitError("429")
        failures = api.run_download_jobs([{"id": 0}, {"id": 1}], worker, workers=2)
        self.assertEqual(len(failures), 2)

    def test_process_batches_fall_back_without_repeating_completed_jobs(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        attempts = []

        def worker(job):
            attempts.append((job["id"], api._JOB_STATE.parallel))
            if job["id"] == 0 and api._JOB_STATE.parallel:
                raise api.EarthEngineRateLimitError("429")

        def fake_pool(**kwargs):
            return ThreadPoolExecutor(max_workers=kwargs["max_workers"])

        context = SimpleNamespace(BoundedSemaphore=lambda _: object())
        with patch.object(api.multiprocessing, "get_context", return_value=context), \
             patch.object(api, "ProcessPoolExecutor", side_effect=fake_pool):
            failures = api.run_download_jobs([{"id": i} for i in range(6)], worker, workers=2, processes=2)
        self.assertEqual(failures, [])
        self.assertIn((0, False), attempts)
        self.assertEqual(sum(i == 1 for i, _ in attempts), 1)
        self.assertTrue(all(not parallel for i, parallel in attempts if i >= 4))

    def test_reference_metadata_and_missing_selection(self):
        meta = api.ref_meta({"lens": "FOUND", "frame_id": "r", "center_lat": -20,
                             "center_lon": 10, "land_frac": .5, "class": "coast", "lighting": "day"})
        self.assertEqual(meta["season"], "dec-feb")
        self.assertEqual(meta["projection"], "aeqd")
        rows = [{"lens": "FOUND", "id": "a"}, {"lens": "FOUND", "id": "b"}]
        with patch.object(api, "frame_complete", side_effect=[True, False]), \
             patch.object(api, "run_download_jobs", return_value=[]) as jobs:
            pending, failures = api._download_missing(rows, Path("unused"), "id", lambda _: None, 1, "test")
        self.assertEqual(pending, rows[1:])
        jobs.assert_called_once()
        self.assertEqual(failures, [])

    def test_fetch_stitches_tiles_with_shifted_affines(self):
        requests = []

        def compute(request):
            requests.append(request)
            size = request["grid"]["dimensions"]
            return np.ones((size["height"], size["width"]), np.uint8)

        grid = {"center_lat": 45, "center_lon": -120, "width": 4, "height": 4,
                "transform": [10, 0, -20, 0, -10, 20]}
        with patch.object(api, "ee", SimpleNamespace(data=SimpleNamespace(computePixels=compute))), \
             patch.object(api, "EE_MAX_CONCURRENT", 1):
            result = api.fetch("image", grid, tiles=2)
        self.assertEqual(result.shape, (4, 4))
        self.assertEqual(len(requests), 4)
        transforms = [request["grid"]["affineTransform"] for request in requests]
        self.assertEqual([t["translateX"] for t in transforms], [-20, 0, -20, 0])
        self.assertEqual([t["translateY"] for t in transforms], [20, 20, 0, 0])

    def test_reference_download_day_and_night(self):
        row = {"lens": "FOUND", "frame_id": "r", "center_lat": 45,
               "center_lon": -120, "land_frac": 1, "class": "land"}
        day = np.zeros((4, 4), dtype=[("SCL", "u1"), ("valid", "u1"),
              ("vis-red", "u1"), ("vis-green", "u1"), ("vis-blue", "u1")])
        night = np.zeros((4, 4), dtype=[("rad", "f4"), ("valid", "u1")])
        for lighting, pixels in [("day", day), ("night", night)]:
            with self.subTest(lighting=lighting), patch.object(api, "ee", MagicMock()), \
                 patch.object(api, "frame_image", return_value="day"), \
                 patch.object(api, "night_image", return_value="night"), \
                 patch.object(api, "fetch_retry", return_value=pixels), patch.object(api, "save_frame") as save:
                api.download_reference({**row, "lighting": lighting}, "unused")
                self.assertEqual(save.call_args.args[2].shape, (4, 4, 3))
                self.assertEqual(save.call_args.args[4]["lighting"], lighting)
