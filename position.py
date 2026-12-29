"""Convert verified image matches into a confidence-qualified ground position."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import feature_mapping
from dataset import read_reference_metadata
from geometry import GroundLocation, pix_to_geo



@dataclass(frozen=True)
class PositionResult:
    ground_location: GroundLocation | None
    confidence_score: int
    runner_up_score: int
    matched_references: tuple[str, ...]
    references_checked: int
    status: str


# Map a matched query center into a reference image using the verified transform.
def _query_center_in_reference(
    image_width: int,
    image_height: int,
    transform: np.ndarray,
) -> np.ndarray:
    center = np.array([[[image_width / 2 - 0.5, image_height / 2 - 0.5]]], np.float32)
    return cv2.perspectiveTransform(center, transform)[0, 0].astype(np.float64)


# Identify the query image center from SIFT or SPLG verified reference matches.
def identify_position(
    query_image: np.ndarray,
    feature_dir: Path,
    camera: str,
    backend: str = "sift",
    query_mask: np.ndarray | None = None,
    rough_position: tuple[float, float] | None = None,
    prior_radius_km: float = 100.0,
    cache_query_features: bool = True,
) -> PositionResult:
    matcher = feature_mapping.sift if backend == "sift" else feature_mapping.splg if backend == "splg" else None
    if matcher is None:
        raise ValueError("Backend must be 'sift' or 'splg'")
    if cache_query_features:
        matches = matcher(query_image, feature_dir, camera, query_mask, rough_position,
                          prior_radius_km)
    else:
        matches = matcher(query_image, feature_dir, camera, query_mask, rough_position,
                          prior_radius_km, cache_query_features=False)
    metadata = read_reference_metadata(feature_dir)
    candidates = []
    height, width = query_image.shape[:2]
    for match in matches:
        if match.transform_3x3 is None or match.inlier_count < 4:
            continue
        reference = metadata[match.reference_id]
        center = _query_center_in_reference(width, height, match.transform_3x3)
        latitude, longitude = pix_to_geo(reference, center.reshape(1, 2))
        candidates.append({
            "reference_id": match.reference_id,
            "inliers": match.inlier_count,
            "good_matches": match.good_match_count,
            "latitude": float(latitude[0]),
            "longitude": float(longitude[0]),
            "metadata": reference,
        })
    groups = feature_mapping.cluster_places(candidates)
    confident = feature_mapping.confident_place(groups)
    if confident is None:
        runner = groups[1]["score"] if len(groups) > 1 else 0
        best_score = int(groups[0]["score"]) if groups else 0
        return PositionResult(None, best_score, int(runner), (), len(matches), "no_fix")
    return PositionResult(
        GroundLocation(confident["latitude"], confident["longitude"]),
        int(confident["score"]),
        int(groups[1]["score"]) if len(groups) > 1 else 0,
        tuple(member["reference_id"] for member in confident["members"]),
        len(matches),
        "identified",
    )


