import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import dataset


class SharedDatasetTests(unittest.TestCase):
    def test_modes_request_only_land_and_coast(self):
        for config in dataset.MODES.values():
            self.assertEqual(set(config["n_queries"]), {"land", "coast"})
            self.assertEqual(sum(config["n_queries"].values()) * len(dataset.REF_LENSES)
                             * len(dataset.LIGHTING) * len(dataset.SEASON_NAMES), 480)

    def test_query_index_reads_current_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "index.csv").write_text(
                "query_id,lens,class\na,FOUND,land\nb,FOUND,coast\n",
                encoding="utf-8",
            )
            with patch.dict(dataset.DATASET_PATHS, {"mini": (root, root / "ref.zip", root, root / "features")}):
                self.assertEqual([row["query_id"] for row in dataset.read_query_index("mini")], ["a", "b"])

    def test_existing_matching_features_are_reused_without_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, features = root / "reference_images.zip", root / "features"
            features.mkdir()
            (features / "REFERENCE_SCHEMA").write_text(str(dataset.REFERENCE_SCHEMA), encoding="utf-8")
            metadata = {"frame_id": "r", "lens": "FOUND", "class": "land", "lighting": "day"}
            with zipfile.ZipFile(archive, "w") as source:
                source.writestr("reference_schema.json", json.dumps({"version": dataset.REFERENCE_SCHEMA}))
                source.writestr("index.csv", "lens,frame_id\nFOUND,r\n")
                source.writestr("FOUND/r.json", json.dumps(metadata))
            (features / "metadata.csv").write_text(
                'reference_id,lens,metadata_json\nr,FOUND,"{""frame_id"":""r"",""class"":""land"",""lighting"":""day""}"\n',
                encoding="utf-8",
            )
            paths = {"mini": (root, archive, root / "queries", features)}
            with patch.dict(dataset.DATASET_PATHS, paths), \
                 patch.object(dataset, "check_database_ready", return_value=True), \
                 patch.object(dataset, "build_feature_database") as build, \
                 patch("earth_engine_api.download_reference_images") as download:
                self.assertEqual(dataset.ensure_feature_database("mini"), features)
            build.assert_not_called()
            download.assert_not_called()
            self.assertTrue(dataset._reference_features_current(features))
