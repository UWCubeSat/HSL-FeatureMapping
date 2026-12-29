"""Read calibrated success estimates for each backend and camera condition."""

from __future__ import annotations

from typing import Mapping
from geometry import CAMERA_FOCAL_LENGTH_MM

BACKENDS = ("sift", "splg")

# Retrieve a backend-specific Beta success estimate for one operating condition.
def success_estimate(model: Mapping[str, object], backend: str, camera: str,
                     lighting: str, surface: str) -> dict:
    groups = model.get("groups", [])
    matches = [
        group for group in groups if all(group.get(key) == value for key, value in {
            "backend": backend, "camera": camera, "lighting": lighting, "surface": surface,
        }.items())
    ] if isinstance(groups, list) else []
    return dict(matches[0]) if matches else {
        "backend": backend, "camera": camera, "lighting": lighting, "surface": surface,
        "alpha": 1, "beta": 1, "success_mean": 0.5, "n": 0,
    }


# Compare backend estimates under the requested lighting and camera.
def compare_backends(model: Mapping[str, object], lighting: str, camera: str,
                     surface: str = "land") -> list[dict]:
    estimates = [success_estimate(model, backend, camera, lighting, surface) for backend in BACKENDS]
    return sorted(estimates, key=lambda row: (row["n"] == 0, -row["success_mean"], -row["n"], row["backend"]))


# Choose the backend and camera with the strongest measured success estimate.
def choose_backend_and_camera(model: Mapping[str, object], lighting: str,
                              current_camera: str, surface: str = "land") -> dict:
    candidates = [
        success_estimate(model, backend, camera, lighting, surface)
        for backend in BACKENDS for camera in CAMERA_FOCAL_LENGTH_MM
    ]
    measured = [row for row in candidates if row["n"] > 0]
    measured.sort(key=lambda row: (-row["success_mean"], -row["n"], row["backend"], row["camera"]))
    if not measured:
        best = success_estimate(model, "sift", current_camera, lighting, surface)
        best["status"] = "no_calibration_use_current"
    else:
        best = measured[0]
        best["status"] = "selected_from_tested_success"
    return best

