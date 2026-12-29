"""Find difficult stored queries and rank references for notebook experiments."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import numpy as np
import feature_mapping
from dataset import DATASET_PATHS, fetch_test_query, read_reference_metadata, read_query_index
from geometry import GroundLocation, SatellitePosition, pix_to_geo
from position import PositionResult

@dataclass(frozen=True)
class ReferenceCandidate:
    reference_id: str
    good_match_count: int
    inlier_count: int
    estimated_center: GroundLocation | None


@dataclass(frozen=True)
class ChallengingQuery:
    query_id: str
    category: str
    query: Mapping[str, object]
    cue: Mapping[str, object] | None
    rough_position: SatellitePosition
    no_prior: PositionResult
    with_rough_position: PositionResult
    reference_candidates: tuple[ReferenceCandidate, ...]


# Rank verified references for notebook display without changing the position decision.
def rank_reference_candidates(query_image: np.ndarray, feature_dir: Path, camera: str,
                              backend: str = "sift", limit: int = 3) -> list[ReferenceCandidate]:
    from position import _query_center_in_reference
    matcher = feature_mapping.sift if backend == "sift" else feature_mapping.splg
    metadata = read_reference_metadata(feature_dir)
    candidates = []
    for match in matcher(query_image, feature_dir, camera, limit=limit):
        estimated = None
        if match.transform_3x3 is not None:
            height, width = query_image.shape[:2]
            center = _query_center_in_reference(width, height, match.transform_3x3)
            latitude, longitude = pix_to_geo(metadata[match.reference_id], center.reshape(1, 2))
            estimated = GroundLocation(float(latitude[0]), float(longitude[0]))
        candidates.append(ReferenceCandidate(
            match.reference_id, match.good_match_count, match.inlier_count, estimated))
    return candidates


# Find difficult stored test queries, compare a rough position, and collect reference examples.
def find_challenging_queries(mode: str, feature_dir: Path, seed: int = 0,
                             reference_limit: int = 3,
                             query_ids: set[str] | None = None,
                             position_records: Mapping[str, dict] | None = None) -> list[ChallengingQuery]:
    from position import PositionResult, identify_position
    from geometry import detect_land_patch, local_to_geo

    rows = read_query_index(mode)
    rng = np.random.default_rng(seed)
    cases = []
    for row in sorted(rows, key=lambda item: item["query_id"]):
        if query_ids is not None and row["query_id"] not in query_ids:
            continue
        image, mask, metadata = fetch_test_query(row["query_id"], row["lens"], mode)
        saved = (position_records or {}).get(f"sift:{row['query_id']}")
        if saved is None:
            no_prior = identify_position(image, feature_dir, row["lens"], query_mask=mask)
        else:
            location = saved["ground_location"]
            no_prior = PositionResult(
                GroundLocation(**location) if location else None,
                saved["confidence_score"], saved["runner_up_score"],
                tuple(saved["matched_references"]), saved["references_checked"], saved["status"])
        if no_prior.ground_location is not None:
            continue
        cue = detect_land_patch(image)
        if cue is None:
            category = "no_cue_no_fix"
        else:
            x, y = cue["centroid_px"]
            h, w = image.shape[:2]
            corner = (x <= .25*w or x >= .75*w) and (y <= .25*h or y >= .75*h)
            if not corner or cue["area_fraction"] > .10:
                continue
            category = "corner_cue_no_fix"
        azimuth = float(rng.uniform(0, 2*np.pi))
        rough_lat, rough_lon = local_to_geo(
            float(metadata["center_lat"]), float(metadata["center_lon"]),
            50*np.sin(azimuth), 50*np.cos(azimuth))
        rough = (float(rough_lat), float(rough_lon))
        with_prior = identify_position(
            image, feature_dir, row["lens"], query_mask=mask,
            rough_position=rough, prior_radius_km=100.0)
        candidates = rank_reference_candidates(
            image, feature_dir, row["lens"], limit=reference_limit)
        cases.append(ChallengingQuery(
            row["query_id"], category, metadata, cue,
            SatellitePosition(rough[0], rough[1], float(metadata.get("altitude_m", 420000))/1000),
            no_prior, with_prior, tuple(candidates)))
    return cases


