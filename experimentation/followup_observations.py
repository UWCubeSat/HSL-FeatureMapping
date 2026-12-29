"""Fetch and score new camera observations for position experiment 2."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from camera import finish_photo, low_sun, night_signal
from dataset import DATASET_PATHS, SEASONS, fetch_test_query
from geometry import (CAMERA_FOCAL_LENGTH_PX, CAMERA_TO_BODY, _ecef_to_geo,
                      detect_land_patch, geodetic_to_ecef, km_between,
                      nadir_body_to_ecef, pix_to_geo, quaternion_multiply, quaternion_rotate,
                      tangent_random_correction)
from position import identify_position
from redirection import recommend_geographic_target, recommend_image_cue
from experimentation.query_cache import QueryCache, path_signature
from experimentation.attitude_cache import AttitudeCache

_EE_INITIALIZED = False
_WORKER_CONTEXT = None


def satellite_error_km(meta, ground_location):
    """Infer satellite position from the returned ground fix and known attitude/altitude."""
    from scipy.optimize import brentq

    ground = geodetic_to_ecef(ground_location.latitude_deg, ground_location.longitude_deg, 0)
    direction = quaternion_rotate(meta["body_to_ecef_xyzw"], CAMERA_TO_BODY[meta["lens"]][:, 2])
    altitude = float(meta["altitude_m"])
    def height_residual(distance):
        point = ground - distance * direction
        return float(_ecef_to_geo().transform(*point)[2]) - altitude
    upper = max(altitude * 10, 1_000_000)
    if height_residual(upper) < 0:
        return float("inf")
    distance = brentq(height_residual, 0, upper)
    estimate = ground - distance * direction
    truth = geodetic_to_ecef(meta["satellite_lat"], meta["satellite_lon"], altitude)
    return float(np.linalg.norm(estimate - truth) / 1000)


def followup_camera_meta(query, quaternion):
    """Keep the satellite fixed and intersect the requested boresight with Earth."""
    meta = dict(query)
    meta.update(projection="camera", satellite_lat=float(query["center_lat"]),
                satellite_lon=float(query["center_lon"]),
                body_to_ecef_xyzw=np.asarray(quaternion, float).tolist())
    center = [[float(meta["width"]) / 2 - .5, float(meta["height"]) / 2 - .5]]
    lat, lon = pix_to_geo(meta, center)
    meta.update(center_lat=float(lat[0]), center_lon=float(lon[0]))
    return meta


def _fetch_scene(meta, seed):
    """Use the same Earth Engine sources and camera effects as the query dataset."""
    global _EE_INITIALIZED
    import earth_engine_api as ee_api
    from camera import render_camera

    if not _EE_INITIALIZED:
        ee_api.initialize()
        _EE_INITIALIZED = True

    start, end = SEASONS[meta["season"]]
    region = ee_api.ee.Geometry.Point([meta["center_lon"], meta["center_lat"]]).buffer(
        float(meta["gsd_m"]) * int(meta["width"]) * .8)
    if meta["lighting"] == "night":
        _, bands = render_camera(meta, ee_api.night_image(start, end), bytes_per_px=5)
        rgb = finish_photo(night_signal(bands["rad"]), meta["lens"], seed)
    else:
        image = ee_api.frame_image(region, start, end, meta["center_lat"])
        if meta["lighting"] == "sunset":
            image = image.addBands(ee_api.hillshade(meta["sun_elev"], meta["sun_az"]))
        _, bands = render_camera(meta, image, bytes_per_px=6)
        rgb = np.dstack([bands["vis-red"], bands["vis-green"], bands["vis-blue"]])
        gain = 1.0
        if meta["lighting"] == "sunset":
            dim = low_sun(rgb, bands["shade"], meta["sun_elev"])
            gain = float(np.clip(rgb.mean() / max(dim.mean(), 1e-3), 1, 16))
            rgb = dim
        rgb = finish_photo(rgb, meta["lens"], seed, gain)
    return rgb, ((bands["valid"] > 0) * 255).astype(np.uint8)


def _scene_paths(folder, key):
    return tuple(folder / (key + suffix) for suffix in ("_rgb.png", "_valid.png", ".json"))


@lru_cache(maxsize=4)
def _attitude_cache(folder):
    return AttitudeCache(folder)


def _load_or_fetch(folder, meta, fetch):
    from earth_engine_api import save_frame

    index = _attitude_cache(folder)
    request_key = index.request(meta)
    key = index.lookup(request_key)
    if key is None:
        if not fetch:
            return request_key[:24], None, None
        with index.lock(request_key):
            key = index.lookup(request_key)
            if key is None:
                key = request_key[:24]
                print(f"Fetching follow-up {key} for {meta.get('source_query_id', 'request')}", flush=True)
                rgb, mask = _fetch_scene(meta, int(key[:8], 16))
                save_frame(folder, key, rgb, mask, meta)
                index.register(meta, key)
    rgb_path, mask_path, _ = index.paths(key)
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if rgb is None or mask is None:
        raise OSError(f"Could not read follow-up scene {key}")
    return key, cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), mask


def _source_signature(feature_dir):
    return path_signature([Path(feature_dir) / "metadata.csv", Path(feature_dir) / "sift",
                           Path(feature_dir) / "splg", Path(__file__),
                           Path(__file__).with_name("attitude_cache.py"),
                           Path(__file__).resolve().parents[1] / "geometry.py",
                           Path(__file__).resolve().parents[1] / "position.py",
                           Path(__file__).resolve().parents[1] / "feature_mapping.py"])


def _evaluate_serial(mode, rows, feature_dir, experiment, *, model=None, fetch=False,
                     caps=(5, 10, 15), directions=1, seed=2026, signature=None):
    """Evaluate both backends on the same newly rendered observations.

    Missing scenes remain pending and never count as matching failures.
    The geographic experiment uses the supplied position as its rough prior.
    """
    if experiment not in ("cue", "geographic", "random") or directions < 1:
        raise ValueError("Invalid experiment or direction count")
    if experiment == "geographic" and model is None:
        raise ValueError("Geographic redirection requires a calibrated success model")
    folder = DATASET_PATHS[mode][0] / "followup_images"
    signature = signature or _source_signature(feature_dir)
    cache = QueryCache(mode, "followup_positions", {"version": 1}, signature)
    records = []
    for row in rows:
        image, mask, query = fetch_test_query(row["query_id"], row["lens"], mode)
        lens = row["lens"]
        focal = CAMERA_FOCAL_LENGTH_PX[lens]
        attitude = nadir_body_to_ecef(float(query["center_lat"]), float(query["center_lon"]), lens)
        cue = detect_land_patch(image)
        h, w = mask.shape
        if experiment == "cue":
            if cue is None:
                continue
            x, y = cue["centroid_px"]
            if not ((x < .25*w or x > .75*w) and (y < .25*h or y > .75*h)
                    and cue["area_fraction"] <= .1):
                continue
            plan = recommend_image_cue(image, lens, attitude, lens, focal)
            plans = [(None, 0, plan["pointing"])] if plan else []
        else:
            if cue is not None:
                continue
            if experiment == "geographic":
                plan = recommend_geographic_target(feature_dir, model,
                    {"latitude": float(query["center_lat"]), "longitude": float(query["center_lon"]),
                     "altitude_km": float(query["altitude_m"]) / 1000},
                    attitude, row.get("lighting", "day"), limit=1)
                plans = [(None, 0, plan["recommendation"]["pointing"],
                          plan["recommendation"]["camera"])] if plan else []
            else:
                # Stable per-query draws, shared across the two matching backends.
                digest = hashlib.sha256(f"{seed}:{row['query_id']}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
                plans = []
                for cap in caps:
                    for trial in range(directions):
                        axis, angle = tangent_random_correction(lens, float(cap), rng)
                        half = np.radians(angle) / 2
                        delta = np.r_[axis * np.sin(half), np.cos(half)]
                        requested = quaternion_multiply(attitude.as_xyzw(), delta)
                        plans.append((float(cap), trial, {"angle_deg": angle,
                            "requested_body_to_ecef_xyzw": requested.tolist()}))
        if experiment == "cue":
            plans = [(*plan, lens) for plan in plans]
        elif experiment == "random":
            plans = [(*plan, lens) for plan in plans]
        # Only evaluate recovery after both backends failed on the initial view.
        baseline_key = f"baseline:{mode}:{lens}:{row['query_id']}:{path_signature(_scene_paths(DATASET_PATHS[mode][2] / lens, row['query_id']))}"
        baseline = cache.get(baseline_key)
        if baseline is None:
            baseline = {b: identify_position(image, feature_dir, lens, b, mask,
                        cache_query_features=False).ground_location is not None for b in ("sift", "splg")}
            cache.put(baseline_key, baseline)
        if any(baseline.values()):
            continue
        if not plans:
            records.append({"query_id": row["query_id"], "experiment": experiment,
                            "outcome": "no recommendation", "backend": None})
            continue
        for cap, trial, pointing, followup_lens in plans:
            camera_query = {**query, "lens": followup_lens,
                            "focal_px": float(CAMERA_FOCAL_LENGTH_PX[followup_lens])}
            camera_query["gsd_m"] = float(query["altitude_m"]) / camera_query["focal_px"]
            meta = followup_camera_meta(camera_query, pointing["requested_body_to_ecef_xyzw"])
            meta["source_query_id"] = row["query_id"]
            key, followup, valid = _load_or_fetch(folder, meta, fetch)
            for backend in ("sift", "splg"):
                record = {"query_id": row["query_id"], "experiment": experiment, "backend": backend,
                          "lens": followup_lens, "lighting": row.get("lighting"), "cap": cap, "trial": trial,
                          "angle_deg": pointing["angle_deg"], "scene_id": key,
                          "target_lat": meta["center_lat"], "target_lon": meta["center_lon"]}
                if followup is None:
                    record["outcome"] = "pending image"
                else:
                    result_key = f"{key}:{backend}:{experiment}"
                    saved = cache.get(result_key)
                    if saved is None:
                        # The prior comes from the initial position estimate in 2.2.
                        prior = ((float(query["center_lat"]), float(query["center_lon"]))
                                 if experiment == "geographic" else None)
                        result = identify_position(followup, feature_dir, followup_lens, backend, valid,
                                                   prior, 100, cache_query_features=False)
                        center_valid = valid[valid.shape[0] // 2, valid.shape[1] // 2] > 0
                        error = (float(km_between(meta["center_lat"], meta["center_lon"],
                                   result.ground_location.latitude_deg, result.ground_location.longitude_deg))
                                 if result.ground_location else None)
                        sat_error = satellite_error_km(meta, result.ground_location) if result.ground_location else None
                        tolerance = max(1.0, 5 * float(meta["gsd_m"]) / 1000)
                        if sat_error is not None:
                            outcome = "correct fix" if sat_error <= tolerance else "WRONG fix"
                        else:
                            outcome = "no fix" if center_valid else "unobservable"
                        saved = {"outcome": outcome, "error_km": error, "satellite_error_km": sat_error}
                        cache.put(result_key, saved)
                    record.update(saved)
                records.append(record)
    return pd.DataFrame(records)


def available_workers():
    """Use the CPU allocation visible to this process, respecting Windows' pool limit."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return min(count, 61) if sys.platform == "win32" else count


def _initialize_worker(context, request_gate):
    global _WORKER_CONTEXT
    # Each process owns its models. Keep OpenCV and Torch from creating a pool per process.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass
    import earth_engine_api as ee_api
    ee_api._EE_GATE = request_gate
    _WORKER_CONTEXT = context


def _evaluate_worker(row):
    mode, feature_dir, experiment, options = _WORKER_CONTEXT
    return _evaluate_serial(mode, [row], feature_dir, experiment, **options).to_dict("records")


def evaluate_followups(mode, rows, feature_dir, experiment, *, model=None, fetch=False,
                       caps=(5, 10, 15), directions=1, seed=2026, workers=None,
                       ee_requests=None):
    """Evaluate independent queries in spawned processes, reusing indexed attitudes first.

    CPU workers default to the available CPU count. Earth Engine requests share the
    project's configured concurrency limit unless ee_requests is explicitly supplied.
    Parallel workers use CPU inference to avoid loading one model per GPU process.
    """
    import earth_engine_api as ee_api

    rows = list(rows)
    workers = available_workers() if workers is None else int(workers)
    if workers < 1 or (ee_requests is not None and int(ee_requests) < 1):
        raise ValueError("workers and ee_requests must be positive")
    if sys.platform == "win32":
        workers = min(workers, 61)
    workers = min(workers, max(1, len(rows)))
    requests = min(workers, ee_api.EE_MAX_CONCURRENT if ee_requests is None else int(ee_requests))
    folder = DATASET_PATHS[mode][0] / "followup_images"
    _attitude_cache(folder).index_existing()
    options = dict(model=model, fetch=fetch, caps=caps, directions=directions,
                   seed=seed, signature=_source_signature(feature_dir))
    if workers == 1:
        return _evaluate_serial(mode, rows, feature_dir, experiment, **options)

    context = mp.get_context("spawn")
    gate = context.BoundedSemaphore(requests)
    worker_context = (mode, feature_dir, experiment, options)
    print(f"Experiment {experiment}: {workers} CPU workers, {requests} concurrent Earth Engine requests", flush=True)
    results = [None] * len(rows)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=_initialize_worker, initargs=(worker_context, gate)) as pool:
        futures = {pool.submit(_evaluate_worker, row): i for i, row in enumerate(rows)}
        for completed, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            print(f"{experiment}: {completed}/{len(rows)} queries complete", flush=True)
    return pd.DataFrame(record for batch in results for record in batch)


def followup_summary(table):
    """Report rates over evaluated images and show pending attempts separately."""
    if table.empty:
        return pd.DataFrame()
    groups = [c for c in ("backend", "lens", "lighting", "cap") if c in table]
    counts = (table.groupby(groups + ["outcome"], dropna=False).size()
              .unstack("outcome", fill_value=0))
    outcomes = ["correct fix", "WRONG fix", "no fix", "unobservable"]
    for outcome in outcomes + ["pending image", "no recommendation"]:
        if outcome not in counts:
            counts[outcome] = 0
    counts["evaluated"] = counts[outcomes].sum(axis=1)
    for outcome in outcomes:
        counts[outcome + " rate"] = counts[outcome] / counts["evaluated"].replace(0, np.nan)
    return counts.reset_index()
