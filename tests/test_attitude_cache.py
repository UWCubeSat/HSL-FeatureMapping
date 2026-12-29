import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import unittest

from experimentation.attitude_cache import AttitudeCache, attitude_key


def _request_in_process(args):
    folder, meta = args
    cache = AttitudeCache(folder)
    key = cache.request(meta)
    with cache.lock(key):
        return key


class AttitudeCacheTests(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "satellite_lat": 44.0, "satellite_lon": -118.0, "altitude_m": 420000,
            "lens": "FOUND", "focal_px": 2300, "width": 2064, "height": 1544,
            "season": "mar-may", "lighting": "day",
            "body_to_ecef_xyzw": [0, 0, 0, 1],
        }

    def test_key_ignores_query_id_and_quaternion_sign(self):
        other = {**self.meta, "source_query_id": "other", "body_to_ecef_xyzw": [0, 0, 0, -1]}
        self.assertEqual(attitude_key(self.meta), attitude_key(other))
        self.assertNotEqual(attitude_key(self.meta), attitude_key({**other, "satellite_lat": 45}))
        self.assertNotEqual(attitude_key(self.meta), attitude_key(self.meta, "cloud"))

    def test_existing_scene_is_indexed(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = AttitudeCache(folder)
            rgb, mask, metadata = cache.paths("legacy")
            rgb.touch()
            mask.touch()
            metadata.write_text(json.dumps(self.meta), encoding="utf-8")
            cache.index_existing()
            self.assertEqual(cache.lookup(cache.request(self.meta)), "legacy")
            mask.unlink()
            self.assertIsNone(cache.lookup(cache.request(self.meta)))

    def test_spawned_workers_share_requests_and_locks(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = AttitudeCache(folder)
            with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
                keys = list(pool.map(_request_in_process, [(folder, self.meta)] * 4))
            self.assertEqual(len(set(keys)), 1)
            self.assertEqual(cache.request(self.meta), keys[0])


if __name__ == "__main__":
    unittest.main()
