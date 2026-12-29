import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import dataset as d
import feature_database as db
import feature_mapping as fm


class DatasetIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = {"mini": (self.root, self.root / "archive.zip", self.root / "queries", self.root / "features")}
        self.patch = patch.dict(d.DATASET_PATHS, self.paths)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_reference_metadata_validation_and_roundtrip(self):
        refs = self.root / "reference"
        refs.mkdir()
        with self.assertRaises(FileNotFoundError):
            d._read_reference_records(refs)
        index = refs / "index.csv"
        index.write_text("wrong\nvalue\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            d._read_reference_records(refs)
        index.write_text("lens,frame_id\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            d._read_reference_records(refs)
        index.write_text("lens,frame_id\nFOUND,r1\n", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            d._read_reference_records(refs)
        (refs / "FOUND").mkdir()
        (refs / "FOUND" / "r1.json").write_text('{"center_lat": 47, "lighting": "day"}', encoding="utf-8")
        records = d._read_reference_records(refs)
        self.assertEqual(records[0]["lighting"], "day")
        features = self.root / "features"
        features.mkdir()
        db._write_reference_metadata(features, records)
        self.assertEqual(d.read_reference_metadata(features)["r1"], records[0])
        archive = self.root / "archive.zip"
        d.archive_folder(refs, archive)
        with zipfile.ZipFile(archive) as source:
            self.assertEqual(d.archive_reference_records(source)[0]["center_lat"], 47)

    def test_feature_index_sampling_and_empty_index(self):
        folder = self.root / "features"
        folder.mkdir()
        db._write_reference_metadata(folder, [{"reference_id": "r1", "lens": "FOUND"}])
        empty = fm.FeatureSet(np.empty((0, 2)), np.empty((0, 3)), "sift", (10, 10))
        path = folder / "sift" / "FOUND" / "r1.npz"
        db.save_image_features(path, empty)
        with self.assertRaises(ValueError):
            db.build_search_index(folder, "sift", "FOUND")
        points = np.arange(20).reshape(10, 2)
        descriptors = np.arange(30).reshape(10, 3)
        db.save_image_features(path, fm.FeatureSet(points, descriptors, "sift", (10, 10), np.ones(10)))
        with patch.object(d, "INDEX_SAMPLE_PER_REFERENCE", 4):
            db.build_search_index(folder, "sift", "FOUND")
        with np.load(path.parent / "index.npz") as index:
            self.assertEqual(index["descriptors"].shape, (4, 3))
            self.assertEqual(index["reference_ids"].tolist(), ["r1"])
        with np.load(path) as saved:
            self.assertIn("scores", saved)
        self.assertFalse(d.check_database_ready(folder))

    def test_archive_schema_and_reuse(self):
        archive = self.root / "archive.zip"
        self.assertFalse(d._reference_archive_current(archive))
        archive.write_bytes(b"bad zip")
        self.assertFalse(d._reference_archive_current(archive))
        with zipfile.ZipFile(archive, "w") as source:
            source.writestr("reference_schema.json", json.dumps({"version": d.REFERENCE_SCHEMA}))
        self.assertTrue(d._reference_archive_current(archive))
        feature_dir = self.root / "features"
        feature_dir.mkdir()
        self.assertFalse(d._reference_features_current(feature_dir))
        (feature_dir / "REFERENCE_SCHEMA").write_text(str(d.REFERENCE_SCHEMA), encoding="utf-8")
        self.assertTrue(d._reference_features_current(feature_dir))
        with patch.object(d, "check_database_ready", return_value=True):
            self.assertEqual(d.ensure_feature_database("mini"), feature_dir)

    def test_install_restores_previous_files_on_failure(self):
        old = self.root / "destination"
        old.write_text("old", encoding="utf-8")
        with self.assertRaises(OSError):
            d._install_paths([(self.root / "missing", old)])
        self.assertEqual(old.read_text(encoding="utf-8"), "old")
        replacement = self.root / "replacement"
        replacement.write_text("new", encoding="utf-8")
        d._install_paths([(replacement, old)])
        self.assertEqual(old.read_text(encoding="utf-8"), "new")

    def test_query_and_reference_image_loading(self):
        folder = self.root / "queries" / "FOUND"
        folder.mkdir(parents=True)
        (folder / "q.json").write_text('{"id":"q"}', encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            d.fetch_test_query("q", "FOUND", "mini")
        bgr = np.full((8, 8, 3), [10, 20, 30], np.uint8)
        cv2.imwrite(str(folder / "q_rgb.png"), bgr)
        cv2.imwrite(str(folder / "q_valid.png"), np.full((8, 8), 255, np.uint8))
        image, mask, meta = d.fetch_test_query("q", "FOUND", "mini")
        np.testing.assert_array_equal(image[0, 0], [30, 20, 10])
        self.assertEqual(mask[0, 0], 255)
        self.assertEqual(meta["id"], "q")
        d.archive_folder(self.root / "queries", self.root / "archive.zip")
        np.testing.assert_array_equal(d.fetch_reference_image("q", "FOUND", "mini"), image)
        with zipfile.ZipFile(self.root / "archive.zip", "w") as source:
            source.writestr("FOUND/q_rgb.png", b"invalid")
        with self.assertRaises(OSError):
            d.fetch_reference_image("q", "FOUND", "mini")

    def test_mode_and_query_index_validation(self):
        with self.assertRaises(ValueError):
            d._paths("unknown")
        with patch("earth_engine_api.download_queries") as download:
            with self.assertRaises(FileNotFoundError):
                d.ensure_test_queries("mini")
            download.assert_called_once_with("mini")
        queries = self.root / "queries"
        queries.mkdir()
        (queries / "index.csv").write_text("query_id,season_name\n", encoding="utf-8")
        self.assertEqual(d.ensure_test_queries("mini"), queries)

    def test_parallel_feature_build_and_readiness(self):
        refs = self.root / "references"
        refs.mkdir()
        (refs / "index.csv").write_text("lens,frame_id\nFOUND,a\nLOST,b\n", encoding="utf-8")
        for lens, name in [("FOUND", "a"), ("LOST", "b")]:
            folder = refs / lens
            folder.mkdir()
            (folder / f"{name}.json").write_text('{"center_lat": 45}', encoding="utf-8")
            cv2.imwrite(str(folder / f"{name}_rgb.png"), np.zeros((8, 8, 3), np.uint8))
            cv2.imwrite(str(folder / f"{name}_valid.png"), np.full((8, 8), 255, np.uint8))
        features = self.root / "features"
        points = np.array([[1, 1], [3, 3]], np.float32)
        descriptors = np.eye(2, dtype=np.float32)
        sift = fm.FeatureSet(points, descriptors, "sift", (8, 8))
        splg = fm.FeatureSet(points, descriptors, "splg", (8, 8))
        with self.assertRaises(ValueError):
            db.build_feature_database(refs, features, workers=0)
        with patch.object(fm, "extract_sift", return_value=sift), patch.object(fm, "extract_splg", return_value=splg):
            db.build_feature_database(refs, features, workers=2)
        self.assertFalse(db.check_database_ready(features))
        (features / "READY").write_text("ready", encoding="utf-8")
        self.assertTrue(db.check_database_ready(features))
        (features / "splg" / "LOST" / "b.npz").unlink()
        self.assertFalse(db.check_database_ready(features))


class PlanningTests(unittest.TestCase):
    def test_sampling_and_classes(self):
        self.assertEqual([d.surface_class(x) for x in [0, .02, .5, .9, 1]],
                         ["ocean", "coast", "coast", "coast", "land"])
        self.assertEqual(d.ref_season(0), "jun-aug")
        self.assertEqual(d.season_window("winter", -1), "jun-aug")
        lat, lon = d.random_points(20, np.random.default_rng(0), (40, 50, -125, -110))
        self.assertTrue(d.in_region(lat, lon, (40, 50, -125, -110)).all())
        self.assertTrue(d.in_region(lat, lon).all())
        lat, lon = d.fibonacci_points(10000)
        self.assertEqual(len(lat), len(lon))
        self.assertTrue(np.all(np.abs(lon) <= 180))

    def test_frame_containment_and_capture_time(self):
        pi, fi = d.frames_containing(np.array([0.]), np.array([0.]), 1000,
                                     np.array([0., 60.]), np.array([0., 60.]))
        self.assertEqual(pi.tolist(), [0])
        self.assertEqual(fi.tolist(), [0])
        rng = np.random.default_rng(0)
        result = d.pick_capture_time(0, 0, "jun-aug", (10, 90), rng)
        self.assertIsNotNone(result)
        self.assertTrue(10 <= result[1] < 90)
        self.assertIsNone(d.pick_capture_time(0, 0, "jun-aug", (100, 110), rng, tries=1))
