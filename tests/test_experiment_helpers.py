import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import dataset
import feature_mapping
import position
from geometry import Attitude, detect_land_patch
from feature_mapping import cluster_places, confident_place
from redirection import redirect
from experimentation.success_experiments import build_success_model
from success_model import compare_backends


class StructureTests(unittest.TestCase):
    def test_feature_database_paths_are_fixed_by_mode(self):
        self.assertEqual(dataset.MINI_FEATURE_DATABASE, dataset.MINI_DIR / "feature_database")
        self.assertEqual(dataset.FULL_FEATURE_DATABASE, dataset.FULL_DIR / "feature_database")
        self.assertNotIn("v3_runtime", str(dataset.MINI_FEATURE_DATABASE))

    def test_sift_feature_extractor_accepts_any_image(self):
        image = np.random.default_rng(10).integers(0, 256, (128, 160, 3), dtype=np.uint8)
        features = feature_mapping.extract_sift(image)
        self.assertEqual(features.backend, "sift")
        self.assertEqual(features.points_xy.shape[1], 2)
        self.assertEqual(features.descriptors.shape[1], 128)

    def test_splg_dependency_error_is_explicit_when_not_installed(self):
        image = np.zeros((64, 64, 3), np.uint8)
        with patch.dict("sys.modules", {"torch": None, "lightglue": None}):
            with self.assertRaisesRegex(ImportError, "SuperPoint/LightGlue"):
                feature_mapping.extract_splg(image)

    def test_rough_prior_searches_only_allowed_references(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "sift" / "FOUND"
            folder.mkdir(parents=True)
            np.savez(folder / "index.npz", descriptors=np.array([[0., 0.], [10., 10.]], np.float32),
                     owners=np.array([0, 1], np.int32), reference_ids=np.array(["far", "near"]))
            result = feature_mapping._shortlist_reference_ids(
                np.array([[0., 0.]], np.float32), root, "FOUND", "sift", limit=1,
                allowed_ids={"near"})
            self.assertEqual(result, ["near"])

    def test_feature_database_contains_both_backend_indexes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            references = root / "reference"
            camera_dir = references / "FOUND"
            camera_dir.mkdir(parents=True)
            lost_dir = references / "LOST"
            lost_dir.mkdir(parents=True)
            (references / "index.csv").write_text(
                "lens,frame_id\nFOUND,ref.1\nLOST,ref.2\n", encoding="utf-8")
            metadata = {
                "center_lat": 47.0, "center_lon": -120.0, "gsd_m": 200.0,
                "width": 32, "height": 32, "projection": "camera", "focal_px": 100.0,
                "altitude_m": 420000.0, "rotation_deg": 0.0, "transform": [1, 0, 0, 0, -1, 0],
                "class": "land", "lens": "FOUND", "frame_id": "ref.1",
            }
            (camera_dir / "ref.1.json").write_text(__import__("json").dumps(metadata), encoding="utf-8")
            import cv2
            cv2.imwrite(str(camera_dir / "ref.1_rgb.png"), np.zeros((32, 32, 3), np.uint8))
            cv2.imwrite(str(camera_dir / "ref.1_valid.png"), np.full((32, 32), 255, np.uint8))
            lost_metadata = {**metadata, "lens": "LOST", "frame_id": "ref.2"}
            (lost_dir / "ref.2.json").write_text(__import__("json").dumps(lost_metadata), encoding="utf-8")
            cv2.imwrite(str(lost_dir / "ref.2_rgb.png"), np.zeros((32, 32, 3), np.uint8))
            cv2.imwrite(str(lost_dir / "ref.2_valid.png"), np.full((32, 32), 255, np.uint8))

            def fake_extract(image, backend, mask=None):
                descriptors = (np.random.default_rng(2).random((8, 128), dtype=np.float32)
                               if backend == "sift" else
                               np.random.default_rng(3).random((8, 256), dtype=np.float32))
                return feature_mapping.FeatureSet(
                    np.random.default_rng(4).random((8, 2), dtype=np.float32) * 30,
                    descriptors, backend, (32, 32),
                    np.ones(8, np.float32) if backend == "splg" else None,
                )

            feature_dir = root / "feature_database"
            with patch.object(feature_mapping, "extract_sift", side_effect=lambda image, mask=None: fake_extract(image, "sift", mask)), \
                 patch.object(feature_mapping, "extract_splg", side_effect=lambda image, mask=None: fake_extract(image, "splg", mask)):
                dataset.build_feature_database(references, feature_dir)

            self.assertTrue((feature_dir / "metadata.csv").is_file())
            for backend in ("sift", "splg"):
                for camera in ("FOUND", "LOST"):
                    self.assertTrue((feature_dir / backend / camera / "index.npz").is_file())
                self.assertTrue((feature_dir / backend / "FOUND" / "index.npz").is_file())
                self.assertTrue((feature_dir / backend / "FOUND" / "ref.1.npz").is_file())

    def test_sift_match_and_position_identification_use_feature_folder_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference_dir = root / "reference"
            rng = np.random.default_rng(42)
            image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
            for camera, reference_id in (("FOUND", "ref.1"), ("LOST", "ref.2")):
                folder = reference_dir / camera
                folder.mkdir(parents=True)
                metadata = {
                    "center_lat": 47.0, "center_lon": -120.0, "gsd_m": 200.0,
                    "width": 256, "height": 256, "projection": "camera", "focal_px": 1000,
                    "altitude_m": 420000.0, "rotation_deg": 0.0,
                    "class": "land", "lens": camera, "frame_id": reference_id,
                }
                (folder / f"{reference_id}.json").write_text(
                    __import__("json").dumps(metadata), encoding="utf-8")
                import cv2
                cv2.imwrite(str(folder / f"{reference_id}_rgb.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(folder / f"{reference_id}_valid.png"), np.full((256, 256), 255, np.uint8))
            (reference_dir / "index.csv").write_text(
                "lens,frame_id\nFOUND,ref.1\nLOST,ref.2\n", encoding="utf-8")
            sift_features = feature_mapping.extract_sift(image)

            def fake_extract(source, backend, mask=None):
                if backend == "sift":
                    return sift_features
                points = sift_features.points_xy.copy()
                descriptors = rng.random((len(points), 256), dtype=np.float32)
                return feature_mapping.FeatureSet(points, descriptors, "splg",
                                                  sift_features.image_size_xy, np.ones(len(points), np.float32))

            feature_dir = root / "feature_database"
            with patch.object(feature_mapping, "extract_sift", side_effect=lambda image, mask=None: fake_extract(image, "sift", mask)), \
                 patch.object(feature_mapping, "extract_splg", side_effect=lambda image, mask=None: fake_extract(image, "splg", mask)):
                dataset.build_feature_database(reference_dir, feature_dir)
            matches = feature_mapping.sift(image, feature_dir, "FOUND")
            self.assertTrue(matches)
            result = position.identify_position(image, feature_dir, "FOUND", "sift")
            self.assertEqual(result.status, "identified")
            self.assertIsNotNone(result.ground_location)

    def test_missing_ready_database_is_built_and_then_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mode_dir = root / "mini"
            refs = mode_dir / "reference"
            refs.mkdir(parents=True)
            (refs / "index.csv").write_text("lens,frame_id\n", encoding="utf-8")
            with zipfile.ZipFile(mode_dir / "reference_images.zip", "w"):
                pass
            queries = mode_dir / "queries"
            feature_dir = mode_dir / "feature_database"
            archive = mode_dir / "reference_images.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("reference_schema.json", '{"version": %d}' % dataset.REFERENCE_SCHEMA)
            paths = {"mini": (mode_dir, archive, queries, feature_dir)}
            with patch.dict(dataset.DATASET_PATHS, paths):
                with patch.object(dataset, "build_feature_database") as build:
                    with patch.object(dataset, "_read_reference_records", return_value=[]), \
                         patch.object(dataset, "_reference_archive_current", return_value=True):
                        # The ready check is exercised without needing Earth Engine or model packages.
                        build.side_effect = lambda ref_dir, out, **kwargs: (out.mkdir(parents=True, exist_ok=True),
                            [((out / backend / camera).mkdir(parents=True, exist_ok=True),
                              np.savez(out / backend / camera / "index.npz", x=np.zeros(1)),
                              np.savez(out / backend / camera / "ref.npz", x=np.zeros(1)))
                             for backend in dataset.BACKENDS for camera in ("FOUND", "LOST")],
                            (out / "metadata.csv").write_text(
                                'reference_id,lens,metadata_json\nref,FOUND,{}\nref,LOST,{}\n', encoding="utf-8"))
                        path = dataset.ensure_feature_database("mini")
                        self.assertTrue((path / "READY").is_file())
                        build.reset_mock()
                        self.assertEqual(dataset.ensure_feature_database("mini"), path)
                        build.assert_not_called()

    def test_position_hypotheses_cluster_and_confidence_threshold_applies(self):
        metadata = {"gsd_m": 200.0}
        candidates = [
            {"reference_id": "a", "inliers": 22, "latitude": 47.0,
             "longitude": -120.0, "metadata": metadata},
            {"reference_id": "b", "inliers": 18, "latitude": 47.0001,
             "longitude": -120.0, "metadata": metadata},
        ]
        groups = cluster_places(candidates)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["score"], 40)
        self.assertIsNotNone(confident_place(groups))

    def test_success_model_compares_both_backends(self):
        rows = [{"query_id": "q1", "lens": "FOUND", "lighting": "day", "class": "land"}]
        outcomes = {("sift", "q1"): "correct fix", ("splg", "q1"): "no fix"}
        model = build_success_model(outcomes, rows)
        ranked = compare_backends(model, "day", "FOUND", "land")
        self.assertEqual(ranked[0]["backend"], "sift")
        self.assertEqual(ranked[0]["correct_fixes"], 1)
        self.assertEqual(ranked[1]["no_fixes"], 1)

    def test_redirection_does_not_invent_action_without_evidence(self):
        image = np.full((120, 120, 3), 255, np.uint8)
        result = redirect(
            image, Path("unused"), "FOUND", Attitude.from_xyzw((0, 0, 0, 1)),
            "day", 1700.0, {"groups": []}, {}, seed=4)
        self.assertEqual(result["status"], "no_supported_redirection")
        self.assertIsNone(result["requested_attitude"])

    def test_small_corner_cue_is_detected(self):
        image = np.full((200, 200, 3), 255, np.uint8)
        image[8:38, 8:38] = (0, 160, 0)
        cue = detect_land_patch(image)
        self.assertIsNotNone(cue)
        self.assertLessEqual(cue["centroid_px"][0], 50)
        self.assertLessEqual(cue["centroid_px"][1], 50)
        self.assertLessEqual(cue["area_fraction"], 0.10)


if __name__ == "__main__":
    unittest.main()

