import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import camera
import feature_mapping as fm
import main
import position
import redirection
import success_model
from geometry import Attitude, GroundLocation, SatellitePosition


class CameraTests(unittest.TestCase):
    def test_render_camera_warps_all_bands(self):
        meta = camera.camera_meta("FOUND", 47, -120, 0, 0)
        pixels = np.zeros((100, 100), dtype=[("valid", "u1"), ("SCL", "u1"), ("red", "u1")])
        pixels["valid"] = 255
        pixels["red"] = 100
        with patch.object(camera, "W", 20), patch.object(camera, "H", 16), \
             patch.dict(camera.CAMERA_MODEL, render_oversample_factor=1), \
             patch("earth_engine_api.fetch_retry", return_value=pixels) as fetch:
            original, bands = camera.render_camera(meta, "image", 5)
        self.assertIs(original, pixels)
        self.assertEqual(set(bands), {"valid", "SCL", "red"})
        self.assertEqual(bands["red"].shape, (16, 20))
        fetch.assert_called_once()

    def test_effects_formats_and_disabled(self):
        image = np.full((24, 32, 3), 120, np.uint8)
        for fmt in ("JPEG", "PNG"):
            with patch.dict(camera.CAMERA_MODEL, downlink_format=fmt):
                output = camera.camera_effects(image, "FOUND", seed=4)
                self.assertEqual(output.shape, image.shape)
                np.testing.assert_array_equal(output, camera.camera_effects(image, "FOUND", seed=4))
        with patch.dict(camera.CAMERA_MODEL, downlink_format="BAD"), self.assertRaises(ValueError):
            camera.camera_effects(image, "FOUND")
        with patch.object(camera.cv2, "imencode", return_value=(False, None)), self.assertRaises(RuntimeError):
            camera.camera_effects(image, "FOUND")
        with patch.object(camera, "CAMERA_EFFECTS", False):
            np.testing.assert_array_equal(camera.finish_photo(image, "FOUND", 0, 3), np.full_like(image, 255))

    def test_metadata_interpolation_and_lighting(self):
        meta = camera.camera_meta("LOST", 47, -120, 15, .02)
        self.assertAlmostEqual(meta["altitude_m"], 428400)
        nodes = np.array([[0, 2], [2, 4]])
        np.testing.assert_allclose(camera.upsample_nodes(nodes, [0, .5, 1], [0, .5, 1]),
                                   [[0, 1, 2], [1, 2, 3], [2, 3, 4]])
        rgb = np.full((2, 3, 3), 100, np.uint8)
        shade = np.full((2, 3), 255, np.uint8)
        self.assertGreater(camera.low_sun(rgb, shade, 45).mean(), camera.low_sun(rgb, shade, -10).mean())
        self.assertEqual(camera.night_signal(np.zeros((2, 3))).shape, rgb.shape)
        self.assertGreater(camera.night_signal(np.full((2, 3), 100)).sum(), 0)


class FeatureTests(unittest.TestCase):
    def features(self, points, descriptors, backend="sift"):
        return fm.FeatureSet(np.asarray(points), np.asarray(descriptors), backend, (100, 100))

    def test_feature_validation(self):
        for points, desc, backend, size, scores in [
            ([1, 2], [[1]], "sift", (1, 1), None),
            ([[1, 2]], [], "sift", (1, 1), None),
            ([[1, 2]], [[1]], "bad", (1, 1), None),
            ([[1, 2]], [[1]], "sift", (0, 1), None),
            ([[1, 2]], [[1]], "sift", (1, 1), [1, 2]),
        ]:
            with self.subTest(backend=backend, size=size), self.assertRaises(ValueError):
                fm.FeatureSet(np.asarray(points), np.asarray(desc), backend, size, scores)

    def test_extraction_validation_and_blank_image(self):
        image = np.zeros((32, 32, 3), np.uint8)
        self.assertEqual(len(fm.extract_sift(image).points_xy), 0)
        with self.assertRaises(ValueError):
            fm.extract_sift(image, np.ones((2, 2)))
        with self.assertRaises(ValueError):
            fm.extract_sift(image, config=fm.SIFTConfig(max_features=0))
        with self.assertRaises(ValueError):
            fm.extract_sift(image.astype(float))
        with self.assertRaises(ValueError):
            fm.extract_splg(image, config=fm.SuperPointConfig(max_keypoints=0))

    def test_matching_and_transform_rejection(self):
        points = np.array([[0, 0], [20, 0], [0, 20], [20, 20], [10, 10]], np.float32)
        desc = np.eye(5, dtype=np.float32)
        query = self.features(points, desc)
        reference = self.features(points + [3, 4], desc)
        result = fm._match_sift_features(query, reference)
        self.assertEqual(result.inlier_count, 5)
        np.testing.assert_allclose(result.transform_3x3[:2, 2], [3, 4], atol=1e-5)
        rejected = fm._estimate_transform(points, points * 2, 3, scale_range=(.9, 1.1))
        self.assertIsNone(rejected.transform_3x3)
        with self.assertRaises(ValueError):
            fm._match_sift_features(query, self.features(points, desc, "splg"))
        with self.assertRaises(ValueError):
            fm._match_sift_features(query, self.features(points, np.ones((5, 2))))
        small = self.features(points[:1], desc[:1])
        self.assertEqual(fm._match_sift_features(small, small).good_match_count, 0)

    def test_confidence_thresholds_and_separate_clusters(self):
        candidates = [{"reference_id": str(i), "inliers": score, "latitude": lat,
                       "longitude": 0, "metadata": {"gsd_m": 100}}
                      for i, (score, lat) in enumerate([(20, 0), (15, .0001), (25, 10)])]
        groups = fm.cluster_places(candidates)
        self.assertEqual([g["score"] for g in groups], [35, 25])
        self.assertIsNone(fm.confident_place(groups))
        self.assertIsNotNone(fm.confident_place(groups, min_ratio=1.2))
        self.assertIsNone(fm.confident_place([]))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.attitude = Attitude.from_xyzw([0, 0, 0, 1])
        self.request = main.Request(Path("query.png"), "mini", "FOUND", "day", self.attitude)
        self.no_fix = position.PositionResult(None, 1, 0, (), 0, "no_fix")

    def test_request_validation(self):
        from dataclasses import replace
        for field, value in [("dataset", "bad"), ("current_camera", "bad"), ("backend", "bad")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                main.run_pipeline(replace(self.request, **{field: value}), {})

    def test_no_fix_passes_prior_and_serializes_recommendation(self):
        from dataclasses import replace
        request = replace(self.request, rough_position=SatellitePosition(47, -120, 420))
        with patch.object(main, "_read_query_image", return_value=np.zeros((10, 10, 3), np.uint8)), \
             patch.object(main, "identify_position", return_value=self.no_fix) as identify, \
             patch.object(main, "redirect", return_value={"status": "no_supported_redirection"}):
            result = main.run_pipeline(request, {"feature_dir": "unused"})
        self.assertEqual(identify.call_args.kwargs["rough_position"], (47, -120))
        output = main.serialize_result(result)
        self.assertIsNone(output["ground_location"])
        self.assertEqual(output["position"]["status"], "no_fix")

    def test_image_io_runtime_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                main._read_query_image(root / "missing.png")
            image = np.zeros((10, 10, 3), np.uint8)
            image[:, :, 2] = 255
            cv2.imwrite(str(root / "image.png"), image)
            np.testing.assert_array_equal(main._read_query_image(root / "image.png")[0, 0], [255, 0, 0])
            with patch.object(main, "ensure_feature_database", return_value=root):
                self.assertEqual(main.load_runtime("mini")["success_model"], {"groups": []})
                (root / "success_model.json").write_text('{"groups": [1]}')
                (root / "random_attitude_comparison.json").write_text('{"status": "complete"}')
                self.assertEqual(main.load_runtime("mini")["sweep"]["status"], "complete")
            result = main.Result("no_fix", self.no_fix)
            with patch.object(main, "load_runtime", return_value={}), patch.object(main, "run_pipeline", return_value=result), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main.main(["--dataset", "mini", "--image", str(root / "image.png"),
                    "--camera", "FOUND", "--lighting", "day", "--attitude", "0", "0", "0", "1"]), 0)
            self.assertEqual(json.loads(output.getvalue())["status"], "no_fix")

    def test_position_invalid_backend_and_unverified_matches(self):
        image = np.zeros((10, 10, 3), np.uint8)
        with self.assertRaises(ValueError):
            position.identify_position(image, Path("unused"), "FOUND", "bad")
        match = fm.VerifiedReferenceMatch("ref", 2, 0, None, None)
        with patch.object(fm, "sift", return_value=[match]), patch.object(position, "read_reference_metadata", return_value={}):
            result = position.identify_position(image, Path("unused"), "FOUND")
        self.assertEqual(result.status, "no_fix")
        self.assertEqual(result.references_checked, 1)


class SuccessTests(unittest.TestCase):
    def test_geographic_recommendation_uses_visible_land_features(self):
        from geometry import nadir_body_to_ecef
        attitude = nadir_body_to_ecef(0, 0, "LOST")
        records = {"land": {"reference_id": "land", "lens": "LOST", "class": "land",
                            "center_lat": 0., "center_lon": 0., "width": 100, "height": 100, "gsd_m": 1},
                   "ocean": {"reference_id": "ocean", "lens": "FOUND", "class": "ocean",
                             "center_lat": 0., "center_lon": 0.}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "sift" / "LOST"
            folder.mkdir(parents=True)
            np.savez(folder / "land.npz", points=np.array([[1, 1], [80, 80]], np.float32))
            with patch.object(redirection, "read_reference_metadata", return_value=records):
                plan = redirection.recommend_geographic_target(
                    root, {}, {"latitude": 0, "longitude": 0, "altitude_km": 420}, attitude, "day")
        self.assertEqual(plan["recommendation"]["reference_id"], "land")
        self.assertEqual(plan["recommendation"]["feature_patch"]["occupied_grid_cells_8x8"], 2)
        with patch.object(redirection, "read_reference_metadata", return_value={}):
            self.assertIsNone(redirection.recommend_geographic_target(
                Path("unused"), {}, {"latitude": 0, "longitude": 0, "altitude_km": 420}, attitude, "day"))

    def test_unmeasured_and_measured_choices(self):
        self.assertEqual(success_model.choose_backend_and_camera({}, "day", "LOST")["status"],
                         "no_calibration_use_current")
        model = {"groups": [{"backend": "splg", "camera": "FOUND", "lighting": "day",
                             "surface": "land", "success_mean": .9, "n": 10}]}
        self.assertEqual(success_model.choose_backend_and_camera(model, "day", "LOST")["backend"], "splg")
        self.assertEqual(success_model.compare_backends(model, "day", "FOUND")[0]["backend"], "splg")

    def test_redirection_decision_paths(self):
        attitude = Attitude.from_xyzw([0, 0, 0, 1])
        image = np.full((100, 100, 3), 255, np.uint8)
        args = (image, Path("unused"), "FOUND", attitude, "day", 1000, {})
        self.assertIsNone(redirection.choose_validated_attitude_cap({"status": "incomplete"}))
        sweep = {"status": "complete", "selected_max_angle_deg": 3, "selected_backend": "sift"}
        self.assertEqual(redirection.redirect(*args, sweep)["status"], "random_redirection")
        with patch.object(redirection, "recommend_geographic_target", return_value=None):
            self.assertEqual(redirection.redirect(*args, {}, satellite_position={})["status"], "geographic_redirection")
        image[10:30, 10:30] = [0, 160, 0]
        self.assertEqual(redirection.redirect(*args, {})["status"], "cue_redirection")
