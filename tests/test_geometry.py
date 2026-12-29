import math
import unittest

import numpy as np

import geometry as g


class GeometryTests(unittest.TestCase):
    def test_attitude_validation_and_normalization(self):
        self.assertEqual(g.Attitude.from_xyzw((0, 0, 0, 2)).as_xyzw(), (0, 0, 0, 1))
        for values in [(1, 2), (0, 0, 0, 0), (0, 0, 0, float("nan"))]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                g.Attitude.from_xyzw(values)
        for values in [(0, 0, 0), (0, 0, 0, 0), (0, 0, 0, float("inf"))]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                g.normalize_quaternion(values)
        for vector in [[0, 0, 0], [float("nan"), 1]]:
            with self.assertRaises(ValueError):
                g.normalize(vector)

    def test_location_validation(self):
        g.GroundLocation(-90, 180)
        g.SatellitePosition(90, -180, 0)
        for lat, lon in [(91, 0), (0, 181), (float("nan"), 0), (0, float("inf"))]:
            with self.subTest(lat=lat, lon=lon), self.assertRaises(ValueError):
                g.GroundLocation(lat, lon)
        for altitude in [-1, float("inf")]:
            with self.assertRaises(ValueError):
                g.SatellitePosition(0, 0, altitude)

    def test_quaternion_matrix_branches_and_rotation(self):
        matrices = [np.eye(3), np.diag([1, -1, -1]), np.diag([-1, 1, -1]),
                    np.diag([-1, -1, 1])]
        for matrix in matrices:
            with self.subTest(matrix=matrix):
                q = g.quaternion_from_matrix(matrix)
                np.testing.assert_allclose(g.quaternion_rotate(q, [1, 2, 3]), matrix @ [1, 2, 3], atol=1e-12)
        with self.assertRaises(ValueError):
            g.quaternion_from_matrix(np.zeros((2, 2)))
        q = [0, 0, math.sqrt(.5), math.sqrt(.5)]
        np.testing.assert_allclose(g.quaternion_rotate(q, [1, 0, 0]), [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(g.quaternion_multiply(q, [0, 0, 0, 1]), q)

    def test_rotation_between_parallel_antiparallel_and_general(self):
        for source, target, angle in [([1, 0, 0], [1, 0, 0], 0),
                                      ([1, 0, 0], [-1, 0, 0], math.pi),
                                      ([1, 0, 0], [0, 1, 0], math.pi / 2)]:
            axis, actual = g.rotation_between(source, target)
            self.assertAlmostEqual(actual, angle)
            q = np.r_[axis * math.sin(actual / 2), math.cos(actual / 2)]
            np.testing.assert_allclose(g.quaternion_rotate(q, source), target, atol=1e-12)

    def test_geodesy_roundtrip_and_antimeridian(self):
        lat, lon = g.local_to_geo(45, 179.99, [0, 10, -10], [0, 5, -5])
        east, north = g.local_xy_km(45, 179.99, lat, lon)
        np.testing.assert_allclose(east, [0, 10, -10], atol=1e-8)
        np.testing.assert_allclose(north, [0, 5, -5], atol=1e-8)
        self.assertAlmostEqual(float(g.km_between(0, 0, 0, 180)), math.pi * g.MEAN_EARTH_RADIUS_KM)
        np.testing.assert_allclose(g.geodetic_to_ecef(0, 0), [g.A_WGS, 0, 0])

    def test_pixel_projection_roundtrips(self):
        base = {"center_lat": 47., "center_lon": -120., "width": 100, "height": 80}
        projections = [dict(base, projection="camera", focal_px=1000., altitude_m=420000., rotation_deg=20),
                       dict(base, projection="aeqd", transform=g.map_transform(100, 100, 80))]
        points = np.array([[49.5, 39.5], [10, 10], [80, 60]])
        for metadata in projections:
            with self.subTest(projection=metadata["projection"]):
                lat, lon = g.pix_to_geo(metadata, points)
                np.testing.assert_allclose(g.geo_to_pix(metadata, lat, lon), points, atol=1e-6)
        np.testing.assert_allclose(g.ref_to_photo(projections[1], projections[0], points),
                                   g.geo_to_pix(projections[0], *g.pix_to_geo(projections[1], points)))
        with self.assertRaises(ValueError):
            g.pix_to_geo(base, [1, 2])
        with self.assertRaises(ValueError):
            g.geo_to_pix(projections[0], [0, 1], [0])
        with self.assertRaises(ValueError):
            g.geo_to_pix(dict(base, transform=[0, 0, 0, 0, 0, 0]), [47], [-120])

    def test_camera_orientation_and_limits(self):
        for camera in ("FOUND", "LOST"):
            attitude = g.nadir_body_to_ecef(0, 0, camera)
            direction = g.quaternion_rotate(attitude.as_xyzw(), g.BORESIGHTS[camera])
            np.testing.assert_allclose(direction, [-1, 0, 0], atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(g.pixel_direction_body(camera, 0, 0, 100)), 1)
            axis, angle = g.tangent_random_correction(camera, 5, np.random.default_rng(1))
            self.assertLessEqual(angle, 5)
            self.assertAlmostEqual(np.linalg.norm(axis), 1)
            correction = g.correction_to_ecef_direction(attitude, camera, [0, 1, 0])
            requested = correction["requested_body_to_ecef_xyzw"]
            np.testing.assert_allclose(g.quaternion_rotate(requested, g.BORESIGHTS[camera]), [0, 1, 0], atol=1e-12)
        for operation in [lambda: g.normalize_camera("bad"), lambda: g.pixel_direction_body("LOST", 0, 0, 0),
                          lambda: g.horizon_angle_deg(-1),
                          lambda: g.tangent_random_correction("LOST", -1, np.random.default_rng())]:
            with self.assertRaises(ValueError):
                operation()
        self.assertEqual(g.horizon_angle_deg(0), 0)
        self.assertGreater(g.horizon_angle_deg(420), 0)
        self.assertTrue(g.ellipsoid_visible(g.geodetic_to_ecef(0, 0, 420000), 0, 0))
        self.assertFalse(g.ellipsoid_visible(g.geodetic_to_ecef(0, 0, 420000), 0, 180))
        self.assertGreater(g.iss_drift_margin_deg(-10), 0)

    def test_land_patch_rejects_empty_and_extreme_areas(self):
        with self.assertRaises(ValueError):
            g.detect_land_patch(np.empty((0, 0, 3)))
        for color in [[0, 0, 255], [255, 255, 255], [0, 160, 0]]:
            image = np.full((100, 100, 3), color, np.uint8)
            self.assertIsNone(g.detect_land_patch(image))
        image = np.full((100, 100, 3), 255, np.uint8)
        image[10:30, 10:30] = [0, 160, 0]
        cue = g.detect_land_patch(image)
        self.assertIsNotNone(cue)
        self.assertEqual(cue["mask"].shape, (100, 100))
