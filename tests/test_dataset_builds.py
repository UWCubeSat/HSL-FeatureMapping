import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import dataset as d


class DatasetBuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "reference_images.zip"
        self.features = self.root / "features"
        self.queries = self.root / "queries"
        paths = patch.dict(d.DATASET_PATHS, {
            "mini": (self.root, self.archive, self.queries, self.features)})
        paths.start()
        self.addCleanup(paths.stop)

    def make_archive(self):
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("reference_schema.json", json.dumps({"version": d.REFERENCE_SCHEMA}))
            archive.writestr("index.csv", "lens,frame_id\nFOUND,r\n")

    def test_locked_backup_does_not_fail_completed_install(self):
        destination = self.root / "reference"
        destination.mkdir()
        (destination / "old").write_text("old", encoding="utf-8")
        source = self.root / "new"
        source.mkdir()
        (source / "new").write_text("new", encoding="utf-8")
        with patch.object(d.shutil, "rmtree", side_effect=PermissionError("locked")), \
             patch.object(d.time, "sleep"), self.assertWarnsRegex(RuntimeWarning, "Installation succeeded"):
            d._install_paths([(source, destination)])
        self.assertTrue((destination / "new").is_file())
        backups = list(self.root.glob("reference.backup-*"))
        self.assertEqual(len(backups), 1)
        self.assertTrue((backups[0] / "old").is_file())

    def test_rebuild_from_current_archive(self):
        self.make_archive()

        def build(reference_dir, feature_dir, workers):
            self.assertTrue((reference_dir / "index.csv").is_file())
            self.assertEqual(workers, 2)
            feature_dir.mkdir()

        with patch.object(d, "build_feature_database", side_effect=build):
            self.assertEqual(d.ensure_feature_database("mini", workers=2), self.features)
        self.assertTrue((self.features / "READY").is_file())
        self.assertTrue(d._reference_features_current(self.features))

    def test_rebuild_failure_preserves_existing_features(self):
        self.make_archive()
        self.features.mkdir()
        (self.features / "old").write_text("original", encoding="utf-8")
        with patch.object(d, "build_feature_database", side_effect=ValueError("failed")), \
             self.assertRaisesRegex(ValueError, "failed"):
            d.ensure_feature_database("mini")
        self.assertEqual((self.features / "old").read_text(encoding="utf-8"), "original")

    def test_upgrade_stages_old_references_before_fetching(self):
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("reference_schema.json", json.dumps({"version": 2}))
            archive.writestr("FOUND/summer.json", '{"season": "jun-aug"}')

        def upgrade(mode, data_dir):
            references = data_dir / "reference"
            self.assertTrue((references / "FOUND" / "summer.json").is_file())
            (references / "reference_schema.json").write_text(
                json.dumps({"version": d.REFERENCE_SCHEMA}), encoding="utf-8")

        def build(references, features, workers):
            features.mkdir()

        with patch("earth_engine_api.download_reference_images", side_effect=upgrade), \
             patch.object(d, "build_feature_database", side_effect=build):
            d.ensure_feature_database("mini")
        self.assertTrue(d._reference_archive_current(self.archive))
        with zipfile.ZipFile(self.archive) as archive:
            self.assertIn("FOUND/summer.json", archive.namelist())

    def test_refetch_installs_staged_artifacts(self):
        def references(mode, data_dir):
            folder = data_dir / "reference"
            folder.mkdir()
            (folder / "index.csv").write_text("lens,frame_id\n", encoding="utf-8")

        def queries(mode, data_dir):
            folder = data_dir / "queries"
            folder.mkdir()
            (folder / "index.csv").write_text("query_id\n", encoding="utf-8")

        def features(reference_dir, feature_dir, workers):
            feature_dir.mkdir()

        with patch("earth_engine_api.download_reference_images", side_effect=references), \
             patch("earth_engine_api.download_queries", side_effect=queries), \
             patch.object(d, "build_feature_database", side_effect=features):
            self.assertEqual(d.refetch_dataset("mini"), self.features)
        self.assertTrue(self.archive.is_file())
        self.assertTrue((self.queries / "index.csv").is_file())
        self.assertTrue((self.features / "READY").is_file())

    def test_install_directory_rollback_and_backup_cleanup(self):
        old = self.root / "old"
        old.mkdir()
        (old / "value").write_text("old", encoding="utf-8")
        new = self.root / "new"
        new.mkdir()
        (new / "value").write_text("new", encoding="utf-8")
        with self.assertRaises(OSError):
            d._install_paths([(new, old), (self.root / "missing", self.root / "other")])
        self.assertEqual((old / "value").read_text(encoding="utf-8"), "old")
        self.assertEqual(list(self.root.glob("*.backup-*")), [])
