"""Evaluate and calibrate success estimates on held-out experiment queries."""
from __future__ import annotations
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence
import cv2
import numpy as np
import pandas as pd
from dataset import (DATASET_PATHS, SEASON_NAMES, fetch_test_query,
                     read_query_index, read_reference_metadata, season_name)
from geometry import geo_to_pix, geodetic_to_ecef, km_between, local_to_geo, pix_to_geo
from position import PositionResult, identify_position
from success_model import BACKENDS, success_estimate, compare_backends, choose_backend_and_camera
from experimentation.query_cache import QueryCache, path_signature

# Split query IDs deterministically so backend choice is not tuned on final cases.
def split_evaluation_queries(rows: list[dict], seed: int = 0) -> dict[str, list[str]]:
    ordered = sorted(rows, key=lambda row: row["query_id"])
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(ordered))
    ids = [str(ordered[index]["query_id"]) for index in permutation]
    first = max(1, int(round(len(ids) * 0.5)))
    second = max(first + 1, int(round(len(ids) * 0.75)))
    second = min(second, len(ids))
    return {
        "calibration": ids[:first],
        "tuning": ids[first:second],
        "final_test": ids[second:],
    }


# Label one position result against its query's known center.
def label_position_result(query: dict, result: PositionResult) -> str:
    if result.ground_location is None:
        return "no fix"
    error_km = float(km_between(
        float(query["center_lat"]), float(query["center_lon"]),
        result.ground_location.latitude_deg, result.ground_location.longitude_deg))
    tolerance_km = max(1.0, 5 * float(query.get("gsd_m", 1.0)) / 1000)
    return "correct fix" if error_km <= tolerance_km else "WRONG fix"


def estimate_center_from_known_feature(
    feature_lat: float,
    feature_lon: float,
    query_pixel_xy: Sequence[float],
    camera: dict,
) -> tuple[float, float, float]:
    """Estimate camera center from one exact landmark-to-pixel correspondence.

    Camera altitude, focal length, image size, and rotation are known. The
    center latitude/longitude are deliberately not read from ``camera``.
    Returns estimated latitude, longitude, and reprojection residual in pixels.
    """
    from scipy.optimize import least_squares

    pixel_x, pixel_y = map(float, query_pixel_xy)
    width, height = int(camera["width"]), int(camera["height"])
    altitude_m = float(camera["altitude_m"])
    focal_px = float(camera["focal_px"])
    rotation = math.radians(float(camera.get("rotation_deg", 0.0)))
    dx = pixel_x - (width / 2 - 0.5)
    dy = pixel_y - (height / 2 - 0.5)
    # Near-nadir initialization: convert the pixel offset to a ground offset,
    # then put the camera center on the opposite side of the known feature.
    feature_east_m = altitude_m / focal_px * (dx * math.cos(rotation) + dy * math.sin(rotation))
    feature_north_m = altitude_m / focal_px * (dx * math.sin(rotation) - dy * math.cos(rotation))
    initial = np.array([-feature_east_m, -feature_north_m], dtype=float)

    def center_from_offset(offset_m):
        lat, lon = local_to_geo(feature_lat, feature_lon,
                                offset_m[0] / 1000, offset_m[1] / 1000)
        return float(lat), float(lon)

    def residual(offset_m):
        center_lat, center_lon = center_from_offset(offset_m)
        estimate_camera = {
            "projection": "camera", "center_lat": center_lat, "center_lon": center_lon,
            "altitude_m": altitude_m, "focal_px": focal_px,
            "rotation_deg": float(camera.get("rotation_deg", 0.0)),
            "width": width, "height": height,
        }
        predicted = geo_to_pix(estimate_camera, [feature_lat], [feature_lon])[0]
        return predicted - np.array([pixel_x, pixel_y])

    solved = least_squares(residual, initial, max_nfev=100,
                           xtol=1e-12, ftol=1e-12, gtol=1e-12)
    center_lat, center_lon = center_from_offset(solved.x)
    residual_px = float(np.linalg.norm(residual(solved.x)))
    return center_lat, center_lon, residual_px


def evaluate_oracle_feature_positions(
    mode: str,
    feature_dir: Path,
    rows: list[dict] | None = None,
    max_reference_candidates: int = 32,
    points_per_reference: int = 64,
    workers: int = 4,
) -> pd.DataFrame:
    """Measure geometry-only position accuracy with supplied exact correspondences.

    Reference keypoints provide known anchor locations. Their corresponding
    query pixels are projected from the stored camera geometry, so this is an
    oracle control for the position solver, not a visual-matching benchmark.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    rows = read_query_index(mode) if rows is None else list(rows)
    cache = QueryCache(mode, "oracle_feature_position", {
        "max_reference_candidates": max_reference_candidates,
        "points_per_reference": points_per_reference,
    }, path_signature((Path(feature_dir) / "metadata.csv", Path(feature_dir) / "sift",
                       Path(__file__), Path(__file__).resolve().parents[1] / "geometry.py")))
    metadata = read_reference_metadata(Path(feature_dir))
    anchors = {}
    for reference_id, reference in metadata.items():
        camera = reference["lens"]
        path = Path(feature_dir) / "sift" / camera / f"{reference_id}.npz"
        if not path.is_file():
            continue
        with np.load(path) as saved:
            points = np.asarray(saved["points"], dtype=np.float32)
        if not len(points):
            continue
        width, height = int(reference["width"]), int(reference["height"])
        center = np.array([width / 2 - 0.5, height / 2 - 0.5])
        order = np.argsort(np.linalg.norm(points - center, axis=1))[:points_per_reference]
        points = points[order]
        latitude, longitude = pix_to_geo(reference, points)
        anchors[reference_id] = {"metadata": reference, "points_xy": points,
                                 "latitude": latitude, "longitude": longitude}

    def evaluate_row(row):
        base = DATASET_PATHS[mode][2] / row["lens"] / str(row["query_id"])
        image_signature = path_signature(base.with_name(base.name + suffix)
                                          for suffix in ("_rgb.png", "_valid.png", ".json"))
        cache_key = f"{row['query_id']}:{image_signature}"
        saved = cache.get(cache_key)
        if saved is not None:
            return saved
        image, mask, query = fetch_test_query(row["query_id"], row["lens"], mode)
        query_season = query.get("season_name") or season_name(
            query["season"], float(query["center_lat"]))
        candidates = []
        for reference_id, anchor in anchors.items():
            reference = anchor["metadata"]
            if reference["lens"] != row["lens"]:
                continue
            reference_season = reference.get("season_name") or season_name(
                reference["season"], float(reference["center_lat"]))
            mismatches = sum((reference.get(field) != query.get(field)) for field in
                             ("lighting", "class")) + (reference_season != query_season)
            distance = float(km_between(float(query["center_lat"]), float(query["center_lon"]),
                                        float(reference["center_lat"]), float(reference["center_lon"])))
            candidates.append((mismatches, distance, reference_id, anchor))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        chosen = None
        height, width = mask.shape
        target_radius = 0.2 * min(width, height)
        for _, _, reference_id, anchor in candidates[:max_reference_candidates]:
            projected = geo_to_pix(query, anchor["latitude"], anchor["longitude"])
            px, py = projected[:, 0], projected[:, 1]
            finite = np.isfinite(px) & np.isfinite(py)
            ix = np.zeros(len(px), dtype=int)
            iy = np.zeros(len(py), dtype=int)
            ix[finite] = np.rint(px[finite]).astype(int)
            iy[finite] = np.rint(py[finite]).astype(int)
            inside = finite & (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
            visible = np.zeros(len(anchor["points_xy"]), dtype=bool)
            visible[inside] = mask[iy[inside], ix[inside]] > 0
            indexes = np.flatnonzero(visible)
            if len(indexes):
                radii = np.hypot(px[indexes] - (width / 2 - 0.5),
                                 py[indexes] - (height / 2 - 0.5))
                selected = indexes[int(np.argmin(np.abs(radii - target_radius)))]
                chosen = (reference_id, anchor, selected, projected[selected])
                break

        base_record = {"query_id": row["query_id"], "lens": row["lens"],
                       "lighting": row.get("lighting"), "class": row.get("class"),
                       "season_name": query_season, "backend": "oracle_feature",
                       "feature_limit": None, "night_method": "oracle correspondence"}
        if chosen is None:
            record = {**base_record, "outcome": "no oracle feature", "error_km": np.nan,
                      "satellite_error_km": np.nan, "residual_px": np.nan}
            cache.put(cache_key, record)
            return record

        reference_id, anchor, point_index, query_pixel = chosen
        reference_pixel = anchor["points_xy"][point_index]
        feature_lat = float(anchor["latitude"][point_index])
        feature_lon = float(anchor["longitude"][point_index])
        camera = {key: query[key] for key in
                  ("altitude_m", "focal_px", "rotation_deg", "width", "height")}
        estimated_lat, estimated_lon, residual_px = estimate_center_from_known_feature(
            feature_lat, feature_lon, query_pixel, camera)
        error_km = float(km_between(float(query["center_lat"]), float(query["center_lon"]),
                                    estimated_lat, estimated_lon))
        altitude = float(query["altitude_m"])
        truth_ecef = geodetic_to_ecef(float(query["center_lat"]), float(query["center_lon"]), altitude)
        estimate_ecef = geodetic_to_ecef(estimated_lat, estimated_lon, altitude)
        tolerance_km = max(1.0, 5 * float(query.get("gsd_m", 1.0)) / 1000)
        record = {**base_record,
                        "outcome": "correct fix" if error_km <= tolerance_km else "WRONG fix",
                        "error_km": error_km,
                        "satellite_error_km": float(np.linalg.norm(estimate_ecef - truth_ecef) / 1000),
                        "estimated_lat": estimated_lat, "estimated_lon": estimated_lon,
                        "feature_reference_id": reference_id,
                        "reference_x": float(reference_pixel[0]),
                        "reference_y": float(reference_pixel[1]),
                        "query_x": float(query_pixel[0]), "query_y": float(query_pixel[1]),
                        "residual_px": residual_px}
        cache.put(cache_key, record)
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = []
        for completed, record in enumerate(pool.map(evaluate_row, rows), 1):
            records.append(record)
            if completed % 10 == 0 or completed == len(rows):
                print(f"Oracle feature position: {completed}/{len(rows)} queries")
    return pd.DataFrame(records)


# Build Beta success summaries by algorithm, camera, lighting, and surface.
def build_success_model(outcomes: Mapping[tuple[str, str], str], rows: list[dict]) -> dict:
    by_id = {str(row["query_id"]): row for row in rows}
    groups = []
    for backend in BACKENDS:
        keys = sorted({
            (backend, str(row["lens"]), str(row.get("lighting", "unknown")),
             str(row.get("class", "unknown"))) for row in rows
        })
        for key in keys:
            _, camera, lighting, surface = key
            ids = [
                query_id for (candidate_backend, query_id), outcome in outcomes.items()
                if candidate_backend == backend
                and query_id in by_id
                and str(by_id[query_id]["lens"]) == camera
                and str(by_id[query_id].get("lighting", "unknown")) == lighting
                and str(by_id[query_id].get("class", "unknown")) == surface
            ]
            labels = [outcomes[(backend, query_id)] for query_id in ids]
            correct = labels.count("correct fix")
            wrong = labels.count("WRONG fix")
            no_fix = labels.count("no fix")
            groups.append({
                "backend": backend,
                "camera": camera,
                "lighting": lighting,
                "surface": surface,
                "alpha": correct + 1,
                "beta": len(labels) - correct + 1,
                "success_mean": (correct + 1) / (len(labels) + 2),
                "correct_fixes": correct,
                "wrong_fixes": wrong,
                "no_fixes": no_fix,
                "n": len(labels),
            })
    return {"prior": {"alpha": 1, "beta": 1}, "groups": groups}


# Evaluate both backends on the same stored testing-query split.
def evaluate_success_model(mode: str, feature_dir: Path, seed: int = 0,
                           workers: int = 4) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    rows = read_query_index(mode)
    feature_signature = path_signature((Path(feature_dir) / "metadata.csv",
                                        Path(feature_dir) / "sift", Path(feature_dir) / "splg",
                                        Path(__file__), Path(__file__).resolve().parents[1] / "position.py",
                                        Path(__file__).resolve().parents[1] / "geometry.py"))
    cache = QueryCache(mode, "success_model_positions", {"seed": seed}, feature_signature)
    by_id = {row["query_id"]: row for row in rows}
    split = split_evaluation_queries(rows, seed)
    outcomes = {}
    position_results = {}
    def evaluate_query(query_id):
        row = by_id[query_id]
        query_outcomes, query_positions = {}, {}
        base = DATASET_PATHS[mode][2] / row["lens"] / str(query_id)
        image_signature = path_signature(base.with_name(base.name + suffix)
                                          for suffix in ("_rgb.png", "_valid.png", ".json"))
        image = mask = query = None
        for backend in BACKENDS:
            key = f"{backend}:{query_id}:{image_signature}"
            saved = cache.get(key)
            if saved is None:
                if image is None:
                    image, mask, query = fetch_test_query(query_id, row["lens"], mode)
                result = identify_position(image, feature_dir, row["lens"], backend, mask)
                saved = {"outcome": label_position_result(query, result), "position": asdict(result)}
                cache.put(key, saved)
            query_outcomes[backend] = saved["outcome"]
            query_positions[backend] = saved["position"]
        return query_id, query_outcomes, query_positions

    ordered_ids = split["calibration"] + split["tuning"] + split["final_test"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for query_id, query_outcomes, query_positions in pool.map(evaluate_query, ordered_ids):
            for backend in BACKENDS:
                outcomes[(backend, query_id)] = query_outcomes[backend]
                position_results[f"{backend}:{query_id}"] = query_positions[backend]
    calibration_ids = set(split["calibration"])
    calibration_outcomes = {
        key: value for key, value in outcomes.items() if key[1] in calibration_ids
    }
    calibration_rows = [row for row in rows if row["query_id"] in calibration_ids]
    model = build_success_model(calibration_outcomes, calibration_rows)
    model["split_ids"] = split
    model["outcomes"] = {f"{backend}:{query_id}": outcome
                         for (backend, query_id), outcome in outcomes.items()}
    model["position_results"] = position_results
    model["heldout_rates"] = {
        split_name: {
            backend: {
                "queries": len(split[split_name]),
                "correct_fixes": sum(outcomes.get((backend, q)) == "correct fix" for q in split[split_name]),
                "wrong_fixes": sum(outcomes.get((backend, q)) == "WRONG fix" for q in split[split_name]),
                "no_fixes": sum(outcomes.get((backend, q)) == "no fix" for q in split[split_name]),
                "correct_fix_rate": [
                    outcomes[(backend, query_id)] for query_id in split[split_name]
                    if (backend, query_id) in outcomes
                ].count("correct fix") / max(1, len(split[split_name])),
                "wrong_fix_rate": [
                    outcomes[(backend, query_id)] for query_id in split[split_name]
                    if (backend, query_id) in outcomes
                ].count("WRONG fix") / max(1, len(split[split_name])),
                "no_fix_rate": [
                    outcomes[(backend, query_id)] for query_id in split[split_name]
                    if (backend, query_id) in outcomes
                ].count("no fix") / max(1, len(split[split_name])),
            }
            for backend in BACKENDS
        }
        for split_name in ("tuning", "final_test")
    }
    # Report seasonal performance separately so winter failures remain visible
    # even when the runtime model pools seasons for more stable estimates.
    model["heldout_seasonal_rates"] = {}
    for split_name in ("tuning", "final_test"):
        seasonal = {}
        for season in SEASON_NAMES:
            ids = [q for q in split[split_name]
                   if (by_id[q].get("season_name") or
                       season_name(by_id[q]["season"], float(by_id[q]["center_lat"]))) == season]
            seasonal[season] = {}
            for backend in BACKENDS:
                labels = [outcomes[(backend, q)] for q in ids]
                seasonal[season][backend] = {
                    "queries": len(labels),
                    "correct_fixes": labels.count("correct fix"),
                    "wrong_fixes": labels.count("WRONG fix"),
                    "no_fixes": labels.count("no fix"),
                    "correct_fix_rate": labels.count("correct fix") / len(labels) if labels else None,
                }
        model["heldout_seasonal_rates"][split_name] = seasonal
    path = feature_dir / "success_model.json"
    path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    return model


# Translate an image and mask by the pinhole-equivalent shift for one attitude draw.
def _translated_query(image: np.ndarray, mask: np.ndarray, focal_px: float,
                      angle_deg: float, azimuth: float) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    shift = focal_px * math.tan(math.radians(angle_deg))
    transform = np.array([
        [1.0, 0.0, -shift * math.cos(azimuth)],
        [0.0, 1.0, -shift * math.sin(azimuth)],
    ], np.float32)
    translated = cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_CONSTANT)
    translated_mask = cv2.warpAffine(mask, transform, (width, height),
                                     flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return translated, np.where(translated_mask > 0, 255, 0).astype(np.uint8)


# Compare paired random-attitude cap trials for SIFT and SPLG on eligible no-cue cases.
def evaluate_random_attitude_caps(
    mode: str,
    feature_dir: Path,
    caps_deg: Sequence[float] = (0.0, 5.0, 10.0, 15.0),
    directions_per_query: int = 16,
    seed: int = 0,
    workers: int = 4,
) -> dict:
    from geometry import detect_land_patch

    if (not caps_deg or directions_per_query < 1 or workers < 1
            or any(cap < 0 for cap in caps_deg)):
        raise ValueError("Caps must be non-negative and directions_per_query and workers positive")
    rows = read_query_index(mode)
    split = split_evaluation_queries(rows, seed)
    by_id = {row["query_id"]: row for row in rows}
    feature_signature = path_signature((Path(feature_dir) / "metadata.csv",
                                        Path(feature_dir) / "sift", Path(feature_dir) / "splg",
                                        Path(__file__), Path(__file__).resolve().parents[1] / "position.py",
                                        Path(__file__).resolve().parents[1] / "geometry.py"))
    baseline_cache = QueryCache(mode, "attitude_baseline", {"seed": seed}, feature_signature)
    trial_cache = QueryCache(mode, "attitude_trials", {
        "seed": seed, "directions_per_query": directions_per_query,
    }, feature_signature)
    rng = np.random.default_rng(seed)
    results = {backend: {split_name: {} for split_name in ("tuning", "final_test")}
               for backend in BACKENDS}
    for split_name in ("tuning", "final_test"):
        eligible = []
        print(f"{split_name}: checking {len(split[split_name])} baseline queries")
        baseline_jobs = []
        for query_id in split[split_name]:
            row = by_id[query_id]
            baseline_azimuth = float(rng.uniform(0, 2*np.pi))
            baseline_jobs.append((row, baseline_azimuth))

        def evaluate_baseline(job):
            row, baseline_azimuth = job
            query_id = row["query_id"]
            image, mask, query = fetch_test_query(query_id, row["lens"], mode)
            base = DATASET_PATHS[mode][2] / row["lens"] / str(query_id)
            image_signature = path_signature(base.with_name(base.name + suffix)
                                              for suffix in ("_rgb.png", "_valid.png", ".json"))
            baseline_key = f"{query_id}:{image_signature}"
            saved_baseline = baseline_cache.get(baseline_key)
            if saved_baseline is None:
                rough_lat, rough_lon = local_to_geo(
                    float(query["center_lat"]), float(query["center_lon"]),
                    50*np.sin(baseline_azimuth), 50*np.cos(baseline_azimuth))
                rough = (float(rough_lat), float(rough_lon))
                baseline = [identify_position(image, feature_dir, row["lens"], backend,
                                              mask, rough, 100) for backend in BACKENDS]
                is_eligible = (all(result.ground_location is None for result in baseline)
                               and detect_land_patch(image) is None)
                saved_baseline = {"eligible": is_eligible, "rough": list(rough)}
                baseline_cache.put(baseline_key, saved_baseline)
            return row, query, image, mask, tuple(saved_baseline["rough"]), saved_baseline["eligible"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row, query, image, mask, rough, is_eligible in pool.map(evaluate_baseline, baseline_jobs):
                if is_eligible:
                    eligible.append((row, query, image, mask, rough))
        print(f"{split_name}: {len(eligible)} queries eligible for attitude trials")
        unit_angles = rng.uniform(0, 1, (len(eligible), directions_per_query))
        azimuths = rng.uniform(0, 2*np.pi, (len(eligible), directions_per_query))
        for cap in caps_deg:
            for backend in BACKENDS:
                # The zero-degree case is exactly the baseline image and mask.
                # Reuse its already-computed no-fix labels instead of repeating
                # the same position search directions_per_query times.
                if float(cap) == 0.0:
                    total = len(eligible) * directions_per_query
                    unobservable = sum(
                        mask[mask.shape[0] // 2, mask.shape[1] // 2] == 0
                        for _, _, _, mask, _ in eligible
                    ) * directions_per_query
                    results[backend][split_name][str(float(cap))] = {
                        "queries": len(eligible),
                        "attempts": total,
                        "correct_fix_rate": 0.0,
                        "wrong_fix_rate": 0.0,
                        "no_fix_rate": (total - unobservable) / total if total else 0.0,
                        "unobservable_rate": unobservable / total if total else 0.0,
                    }
                    continue
                labels = []
                def evaluate_trial(job):
                    query, row, image, mask, rough, angle, azimuth = job
                    translated, moved_mask = _translated_query(
                        image, mask, float(query["focal_px"]), angle, azimuth)
                    height, width = mask.shape
                    cx, cy = width // 2, height // 2
                    if moved_mask[cy, cx] == 0:
                        return "unobservable"
                    shift = float(query["focal_px"]) * math.tan(math.radians(angle))
                    source_center = np.array([[width / 2 - 0.5 + shift * math.cos(azimuth),
                                               height / 2 - 0.5 + shift * math.sin(azimuth)]])
                    lat, lon = pix_to_geo(query, source_center)
                    shifted_query = {**query, "center_lat": float(lat[0]), "center_lon": float(lon[0])}
                    result = identify_position(
                        translated, feature_dir, row["lens"], backend, moved_mask, rough, 100,
                        cache_query_features=False)
                    return label_position_result(shifted_query, result)

                def evaluate_query_trials(query_job):
                    query_index, row, query, image, mask, rough = query_job
                    base = DATASET_PATHS[mode][2] / row["lens"] / str(row["query_id"])
                    image_signature = path_signature(
                        base.with_name(base.name + suffix)
                        for suffix in ("_rgb.png", "_valid.png", ".json"))
                    query_labels = []
                    for trial in range(directions_per_query):
                        key = f"{split_name}:{row['query_id']}:{backend}:{float(cap)}:{trial}:{image_signature}"
                        saved_label = trial_cache.get(key)
                        if saved_label is not None:
                            query_labels.append(saved_label["outcome"])
                        else:
                            angle = float(unit_angles[query_index, trial] * cap)
                            azimuth = float(azimuths[query_index, trial])
                            outcome = evaluate_trial((query, row, image, mask, rough,
                                                      angle, azimuth))
                            query_labels.append(outcome)
                            trial_cache.put(key, {"outcome": outcome})
                    return query_index, query_labels

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    query_jobs = ((query_index, *item)
                                  for query_index, item in enumerate(eligible))
                    labels = [outcome for _, query_labels in pool.map(evaluate_query_trials, query_jobs)
                              for outcome in query_labels]
                total = len(labels)
                results[backend][split_name][str(float(cap))] = {
                    "queries": len(eligible),
                    "attempts": total,
                    "correct_fix_rate": labels.count("correct fix") / total if total else 0.0,
                    "wrong_fix_rate": labels.count("WRONG fix") / total if total else 0.0,
                    "no_fix_rate": labels.count("no fix") / total if total else 0.0,
                    "unobservable_rate": labels.count("unobservable") / total if total else 0.0,
                }
                print(f"{split_name}: cap {cap:g}°, {backend} complete ({total} trials)")
    selected = None
    selected_backend = None
    cap_keys = [str(float(cap)) for cap in caps_deg]
    for backend in BACKENDS:
        tuning_rates = results[backend]["tuning"]
        baseline = tuning_rates.get("0.0", tuning_rates[cap_keys[0]])
        eligible_caps = [
            cap for cap in cap_keys
            if tuning_rates[cap]["correct_fix_rate"] > 0
            and tuning_rates[cap]["wrong_fix_rate"] <= baseline["wrong_fix_rate"] + 0.05
        ]
        if eligible_caps:
            candidate = max(eligible_caps, key=lambda cap: (
                tuning_rates[cap]["correct_fix_rate"], -float(cap)))
            if selected is None or tuning_rates[candidate]["correct_fix_rate"] > results[selected_backend]["tuning"][selected]["correct_fix_rate"]:
                selected, selected_backend = candidate, backend
    if selected is not None:
        final = results[selected_backend]["final_test"].get(selected, {})
        baseline_final = results[selected_backend]["final_test"].get("0.0", {})
        if (not final or final["correct_fix_rate"] <= 0
                or final["wrong_fix_rate"] > baseline_final.get("wrong_fix_rate", 0) + 0.05):
            selected, selected_backend = None, None
    report = {
        "status": "complete" if selected is not None else "no_validated_cap",
        "split_ids": split,
        "caps_deg": list(caps_deg),
        "directions_per_query": directions_per_query,
        "workers": workers,
        "backend_rates": results,
        "selected_backend": selected_backend,
        "selected_max_angle_deg": None if selected is None else float(selected),
        "model": "focal_px*tan(angle) image translation; not a physical orbital renderer",
        "seed": seed,
    }
    (feature_dir / "random_attitude_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report

