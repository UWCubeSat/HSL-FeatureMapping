"""Choose a safe next camera observation after a query cannot be located."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
from dataset import read_reference_metadata, REF_LENSES
from geometry import (
    CAMERA_TO_BODY,
    MEAN_EARTH_RADIUS_KM,
    Attitude,
    correction_to_ecef_direction,
    detect_land_patch,
    ellipsoid_visible,
    geodetic_to_ecef,
    horizon_angle_deg,
    iss_drift_margin_deg,
    km_between,
    quaternion_rotate,
    slew_minutes,
    tangent_random_correction,
    quaternion_multiply,
)
from success_model import choose_backend_and_camera, compare_backends


# Return the tested backend and cap only when final-test validation passed.
def choose_validated_attitude_cap(sweep: Mapping[str, object]) -> dict | None:
    if sweep.get("status") != "complete" or sweep.get("selected_max_angle_deg") is None:
        return None
    return {
        "backend": sweep.get("selected_backend"),
        "max_angle_deg": float(sweep["selected_max_angle_deg"]),
    }


# Rank visible geographic patches using measured backend success and feature coverage.
def recommend_geographic_target(
    feature_dir: Path,
    success_model: Mapping[str, object],
    satellite_position: Mapping[str, float],
    current_attitude: Attitude,
    lighting: str,
    *,
    limit: int = 10,
) -> dict | None:
    latitude = float(satellite_position["latitude"])
    longitude = float(satellite_position["longitude"])
    altitude_km = float(satellite_position["altitude_km"])
    satellite_ecef = geodetic_to_ecef(latitude, longitude, altitude_km * 1000)
    horizon = horizon_angle_deg(altitude_km)
    horizon_radius = math.radians(horizon) * MEAN_EARTH_RADIUS_KM
    metadata = read_reference_metadata(feature_dir)
    candidates = []
    estimates = {}
    for record in metadata.values():
        camera = record["lens"]
        if camera not in REF_LENSES:
            continue
        surface = str(record.get("class", "ocean"))
        if surface not in ("land", "coast"):
            continue
        target_lat, target_lon = float(record["center_lat"]), float(record["center_lon"])
        distance_km = float(km_between(latitude, longitude, target_lat, target_lon))
        if distance_km > horizon_radius or not ellipsoid_visible(
                satellite_ecef, target_lat, target_lon):
            continue
        line_of_sight = geodetic_to_ecef(target_lat, target_lon, 0.0) - satellite_ecef
        pointing = correction_to_ecef_direction(current_attitude, camera, line_of_sight)
        angle = float(pointing["angle_deg"])
        gsd_km = float(record.get("gsd_m", 1.0)) / 1000
        half_diagonal = math.hypot(float(record.get("width", 2064)),
                                   float(record.get("height", 1544))) * gsd_km / 2
        distance_deg = distance_km / MEAN_EARTH_RADIUS_KM * 180 / math.pi
        drift = iss_drift_margin_deg(angle)
        edge = math.degrees(half_diagonal / MEAN_EARTH_RADIUS_KM)
        clearance = horizon - distance_deg - drift - edge
        if clearance <= 0:
            continue
        key = (camera, surface)
        if key not in estimates:
            estimates[key] = compare_backends(success_model, lighting, camera, surface)[0]
        backend_choice = estimates[key]
        feature_path = feature_dir / backend_choice["backend"] / camera / f"{record['reference_id']}.npz"
        with np.load(feature_path) as data:
            points = np.asarray(data["points"], np.float32)
        keypoints, occupied = _feature_coverage(record, points)
        candidates.append({
            "target": {"latitude": target_lat, "longitude": target_lon},
            "surface_class": surface,
            "camera": camera,
            "backend": backend_choice["backend"],
            "success": backend_choice,
            "feature_patch": {"unique_keypoints": keypoints, "occupied_grid_cells_8x8": occupied},
            "pointing": pointing,
            "slew_minutes": slew_minutes(angle),
            "horizon_clearance_deg": clearance,
            "reference_id": record["reference_id"],
        })
    candidates.sort(key=lambda row: (
        -row["success"]["success_mean"],
        -row["feature_patch"]["occupied_grid_cells_8x8"],
        -row["feature_patch"]["unique_keypoints"],
        row["pointing"]["angle_deg"],
        -row["horizon_clearance_deg"],
    ))
    return None if not candidates else {"recommendation": candidates[0], "alternatives": candidates[:limit]}


# Count distinct feature locations and occupied image cells for target quality.
def _feature_coverage(record: dict, points: np.ndarray) -> tuple[int, int]:
    if not len(points):
        return 0, 0
    width, height = float(record.get("width", 2064)), float(record.get("height", 1544))
    x = np.clip((points[:, 0] / width * 8).astype(int), 0, 7)
    y = np.clip((points[:, 1] / height * 8).astype(int), 0, 7)
    return len(points), len(set(zip(x.tolist(), y.tolist())))


# Aim a selected camera at a detected land cue in the current image.
def recommend_image_cue(
    image_rgb: np.ndarray,
    current_camera: str,
    current_attitude: Attitude,
    target_camera: str,
    focal_px: float,
) -> dict | None:
    cue = detect_land_patch(image_rgb)
    if cue is None:
        return None
    x = cue["centroid_px"][0] - (image_rgb.shape[1] / 2 - 0.5)
    y = cue["centroid_px"][1] - (image_rgb.shape[0] / 2 - 0.5)
    ray = np.array([x / focal_px, y / focal_px, 1.0], float)
    ray /= np.linalg.norm(ray)
    ray_ecef = quaternion_rotate(
        current_attitude.as_xyzw(), CAMERA_TO_BODY[current_camera] @ ray)
    pointing = correction_to_ecef_direction(current_attitude, target_camera, ray_ecef)
    return {"visual_cue": {key: value for key, value in cue.items() if key != "mask"},
            "pointing": pointing, "slew_minutes": slew_minutes(pointing["angle_deg"])}


# Select the best supported cue, geographic, or validated random redirection.
def redirect(
    image_rgb: np.ndarray,
    feature_dir: Path,
    current_camera: str,
    current_attitude: Attitude,
    lighting: str,
    focal_px: float,
    success_model: Mapping[str, object],
    sweep: Mapping[str, object],
    *,
    satellite_position: Mapping[str, float] | None = None,
    seed: int = 0,
) -> dict:
    selected = choose_backend_and_camera(success_model, lighting, current_camera)
    cue = recommend_image_cue(
        image_rgb, current_camera, current_attitude, selected["camera"], focal_px)
    if cue is not None:
        return {"status": "cue_redirection", "backend": selected["backend"], **cue}
    if satellite_position is not None:
        return {"status": "geographic_redirection", "plan": recommend_geographic_target(
            feature_dir, success_model, satellite_position,
            current_attitude, lighting)}
    validated_cap = choose_validated_attitude_cap(sweep)
    if validated_cap is None:
        return {"status": "no_supported_redirection", "requested_attitude": None}
    rng = np.random.default_rng(seed)
    axis, angle = tangent_random_correction(current_camera,
        validated_cap["max_angle_deg"], rng)
    half_angle = math.radians(angle) / 2
    delta = np.r_[axis * math.sin(half_angle), math.cos(half_angle)]
    requested = quaternion_multiply(current_attitude.as_xyzw(), delta)
    return {"status": "random_redirection", "backend": validated_cap["backend"],
            "requested_attitude": requested.tolist(), "angle_deg": angle,
            "slew_minutes": slew_minutes(angle)}
