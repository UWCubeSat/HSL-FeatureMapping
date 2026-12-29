"""Evaluate existing observation recommendations on recorded imagery."""

import cv2
import numpy as np
import pandas as pd

import feature_mapping as fm
from dataset import fetch_test_query, season_name
from geometry import (CAMERA_TO_BODY, CAMERA_FOCAL_LENGTH_PX, detect_land_patch,
                      km_between, nadir_body_to_ecef, quaternion_rotate)
from redirection import recommend_geographic_target, recommend_image_cue
from experimentation.success_experiments import build_success_model, split_evaluation_queries


def _rotation(quaternion):
    return np.column_stack([quaternion_rotate(quaternion, axis) for axis in np.eye(3)])


def cue_trials(mode, rows):
    """Pure-rotation reprojection of recorded pixels. No new scene content is available."""
    records = []
    for row in rows:
        image, mask, meta = fetch_test_query(row["query_id"], row["lens"], mode)
        cue = detect_land_patch(image)
        if cue is None:
            continue
        h, w = mask.shape
        x, y = cue["centroid_px"]
        if not ((x < .25*w or x > .75*w) and (y < .25*h or y > .75*h)
                and cue["area_fraction"] <= .1):
            continue
        lens = row["lens"]
        focal = CAMERA_FOCAL_LENGTH_PX[lens]
        attitude = nadir_body_to_ecef(float(meta["center_lat"]), float(meta["center_lon"]), lens)
        plan = recommend_image_cue(image, lens, attitude, lens, focal)
        if plan is None:
            continue
        old = _rotation(attitude.as_xyzw()) @ CAMERA_TO_BODY[lens]
        new = _rotation(plan["pointing"]["requested_body_to_ecef_xyzw"]) @ CAMERA_TO_BODY[lens]
        k = np.array([[focal, 0, w/2-.5], [0, focal, h/2-.5], [0, 0, 1.]])
        transform = k @ new.T @ old @ np.linalg.inv(k)
        warped = cv2.warpPerspective(image, transform, (w, h))
        valid = cv2.warpPerspective(mask, transform, (w, h), flags=cv2.INTER_NEAREST)
        cue_mask = cv2.warpPerspective(cue["mask"].astype(np.uint8), transform, (w, h),
                                       flags=cv2.INTER_NEAREST)
        center = cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), transform)[0, 0]
        for backend in ("sift", "splg"):
            config = fm.SIFTConfig() if backend == "sift" else fm.SuperPointConfig()
            features = fm._extract_query_features(warped, valid, backend, config)
            points = features.points_xy.astype(int)
            px = np.clip(points[:, 0], 0, w-1)
            py = np.clip(points[:, 1], 0, h-1)
            records.append({"query_id": row["query_id"], "backend": backend, "lens": lens,
                            "lighting": row.get("lighting"), "class": row.get("class"),
                            "season_name": row.get("season_name") or season_name(meta["season"], float(meta["center_lat"])),
                            "angle_deg": plan["pointing"]["angle_deg"],
                            "center_error_px": float(np.linalg.norm(center - [w/2-.5, h/2-.5])),
                            "visible_fraction": float((valid > 0).mean()),
                            "cue_keypoints": int((cue_mask[py, px] > 0).sum()),
                            "total_keypoints": len(points)})
    return pd.DataFrame(records)


def success_model_from_results(results, rows):
    outcomes = {(r.backend, r.query_id): r.outcome for r in results.itertuples()}
    return build_success_model(outcomes, rows)


def geographic_trials(rows, results, feature_dir, limit=20):
    """Use held-out recorded queries near recommendations as a follow-up proxy."""
    split = split_evaluation_queries(rows, seed=2026)
    calibration = set(split["calibration"])
    heldout = set(split["final_test"])
    model = success_model_from_results(results[results.query_id.isin(calibration)],
                                       [r for r in rows if r["query_id"] in calibration])
    followups = [r for r in rows if r["query_id"] in heldout]
    outcomes = {(r.query_id, r.backend): r.outcome for r in results.itertuples()}
    records = []
    for row in rows[:limit]:
        # Query index rows include center coordinates from the generated index.
        lat, lon = float(row["center_lat"]), float(row["center_lon"])
        altitude = float(row.get("altitude_m", 420000)) / 1000
        attitude = nadir_body_to_ecef(lat, lon, row["lens"])
        plan = recommend_geographic_target(feature_dir, model,
                    {"latitude": lat, "longitude": lon, "altitude_km": altitude},
                    attitude, row.get("lighting", "day"), limit=1)
        record = {"initial_query": row["query_id"], "followup": None, "outcome": "unobserved"}
        if plan:
            choice = plan["recommendation"]
            target = choice["target"]
            record.update(camera=choice["camera"], angle_deg=choice["pointing"]["angle_deg"])
            candidates = [r for r in followups if r["lens"] == choice["camera"]
                          and r.get("lighting") == row.get("lighting")]
            if candidates:
                distances = [float(km_between(float(target["latitude"]), float(target["longitude"]),
                                                float(r["center_lat"]), float(r["center_lon"])))
                         for r in candidates]
                index = int(np.argmin(distances))
                candidate = candidates[index]
                radius = 1544 * (420000 * 0.00345 / (8 if choice["camera"] == "FOUND" else 16)) / 2000
                record["nearest_km"] = distances[index]
                if distances[index] <= radius:
                    record.update(followup=candidate["query_id"],
                                  outcome=outcomes.get((candidate["query_id"], choice["backend"]), "unobserved"))
        records.append(record)
    return pd.DataFrame(records)
