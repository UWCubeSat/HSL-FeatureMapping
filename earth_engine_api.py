"""Earth Engine acquisition and preparation of the fixed source datasets."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
import threading
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from geometry import frame_wkt, pix_to_geo, map_transform

try:
    import ee
except ModuleNotFoundError:
    ee = None

from geometry import IMAGE_WIDTH_PX as W, IMAGE_HEIGHT_PX as H, pix_to_geo
from camera import (render_camera, finish_photo, low_sun, night_signal, CAMERA_MAX_AUTO_GAIN)
import dataset as planning

EE_PROJECTS = [
    "eeshaaj-ee-1",
    "eeshaaj-ee-2",
    "eeshaaj-ee-3",
    "eeshaaj-ee-4",
    "eeshaaj-ee-5",
    "featuremapping2",
]
PROJECT = EE_PROJECTS[0]
_PROJECT_INDEX = 0
S2 = "COPERNICUS/S2_SR_HARMONIZED"

LANDSAT = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC08/C02/T2_L2", "LANDSAT/LC09/C02/T1_L2", "LANDSAT/LC09/C02/T2_L2"]

LANDSAT_FILL_LAT = 55                            # Sentinel-2 thins out poleward of this; Tier 2 covers Antarctica to ~82 S

MODIS = "MODIS/061/MOD09A1"                      # 500 m; fills open ocean and the area near the South Pole

VIIRS = "NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG"     # monthly night-lights radiance

DEM = "COPERNICUS/DEM/GLO30_2024_1"

WORLDCOVER = "ESA/WorldCover/v200"

LAND_COVER = {10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland", 50: "built-up",
              60: "bare/sparse", 70: "snow and ice", 80: "water", 90: "wetland", 95: "mangroves",
              100: "moss and lichen"}

# init earth engine.
def init_earth_engine():
    # the high-volume endpoint is Google's recommendation for many parallel computePixels requests
    global ee
    if ee is None:
        try:
            import ee as earth_engine
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install earthengine-api to download imagery") from exc
        ee = earth_engine
    ee.Initialize(project=PROJECT, opt_url="https://earthengine-highvolume.googleapis.com")
    ee.data.setDeadline(EE_DEADLINE_S * 1000)     # a stalled request fails after this long and is retried

EE_MAX_CONCURRENT = 4       # Maximum simultaneous requests before rate-limit fallback.
EE_DOWNLOAD_WORKERS = 4     # Maximum number of in-flight image downloads.
EE_DOWNLOAD_PROCESSES = 1   # Use threads by default for network-bound downloads.
FETCHER_REVISION = 3

EE_DEADLINE_S = 120            # seconds before a stalled request is abandoned and retried

_EE_GATE = threading.BoundedSemaphore(EE_MAX_CONCURRENT)
_EE_PROJECT_LOCK = threading.RLock()
_JOB_STATE = threading.local()

_RETRYABLE = ("429", "too many", "quota", "rate limit", "deadline", "timed out", "timeout", "503", "unavailable")


class EarthEngineRateLimitError(RuntimeError):
    """Earth Engine continued rejecting requests after backoff."""


def _rate_limited(error):
    message = str(error).lower()
    return (any(term in message for term in ("429", "too many requests", "too many concurrent",
                                              "too many simultaneous", "concurrency limit", "restricted mode"))
            or ("too many" in message and "at one time" in message))


def _quota_exhausted(error):
    message = str(error).lower()
    return any(term in message for term in (
        "quota exceeded", "exceeded its quota", "quota has been exceeded",
        "usage exceeded the custom quota", "noncommercial compute quota",
        "daily_eecu_usage_time", "eecu quota",
    ))


def _advance_earth_engine_project():
    """Initialize the next configured project, returning False when all are exhausted."""
    global PROJECT, _PROJECT_INDEX
    if _PROJECT_INDEX + 1 >= len(EE_PROJECTS):
        return False
    _PROJECT_INDEX += 1
    PROJECT = EE_PROJECTS[_PROJECT_INDEX]
    init_earth_engine()
    print(f"Earth Engine quota exhausted; continuing with project {PROJECT}.")
    return True


# Run one Earth Engine request inside the concurrency gate, retrying (with backoff) when it is.
def ee_call(fn, *args, retries=6, **kwargs):
    """Run one Earth Engine request inside the concurrency gate, retrying (with backoff) when it is
    rate-limited or stalls."""
    attempt = 0
    while attempt < retries:
        with _EE_GATE:
            # Earth Engine's client configuration is process-global. Keep switching projects and
            # dispatching requests atomic so concurrent workers cannot use a half-switched client.
            with _EE_PROJECT_LOCK:
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    if _quota_exhausted(e):
                        if _advance_earth_engine_project():
                            continue
                        raise RuntimeError(
                            f"Earth Engine quota exhausted for every configured project: {EE_PROJECTS}"
                        ) from e
                    msg = f"{type(e).__name__} {e}".lower()
                    limited = _rate_limited(e)
                    if limited and getattr(_JOB_STATE, "parallel", False):
                        raise EarthEngineRateLimitError(str(e)) from e
                    if limited and attempt >= min(3, retries - 1):
                        raise EarthEngineRateLimitError(str(e)) from e
                    if attempt == retries - 1 or not any(k in msg for k in _RETRYABLE):
                        raise
        delay = min(120, 15 * 2 ** attempt) if limited else min(60, 2 ** attempt)
        time.sleep(delay * (1 + np.random.random() * .25))  # outside the gate
        attempt += 1

# Median (or mode) of a collection that may be empty; everything is cast to float so the bands match.
def composite(col, bands=("B4", "B3", "B2"), reducer="median"):
    """Median (or mode) of a collection that may be empty; everything is cast to float so the bands match."""
    empty = ee.Image.constant([0] * len(bands)).rename(list(bands)).toFloat().updateMask(0)
    col = col.map(lambda img: img.toFloat()).merge(ee.ImageCollection([empty]))
    return col.median() if reducer == "median" else col.mode()

# Seasonal cloud-masked composite: RGB (uint8), Sentinel-2 SCL labels, and a high-resolution coverage flag.
def frame_image(region, start, end, lat):
    """Seasonal cloud-masked composite: RGB (uint8), Sentinel-2 SCL labels, and a high-resolution coverage flag."""
    # 1. Sentinel-2 (10 m): drop cloudy scenes, mask clouds and shadows per pixel, take the median of the rest
    col = (ee.ImageCollection(S2).filterBounds(region).filterDate(start, end)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)))
    def clear(img):
        scl = img.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        return img.updateMask(ok)
    hires = composite(col.map(clear).select(["B4", "B3", "B2"]))
    # 2. Landsat 8/9 (30 m) fills polar gaps where Sentinel-2 has no imagery
    if abs(lat) >= LANDSAT_FILL_LAT:
        def landsat_clear(img):
            ok = img.select("QA_PIXEL").bitwiseAnd(0b11110).eq(0)    # dilated cloud, cirrus, cloud, cloud shadow
            rgb = img.select(["SR_B4", "SR_B3", "SR_B2"], ["B4", "B3", "B2"]).multiply(0.275).subtract(2000)
            return rgb.updateMask(ok)                                 # rescaled to Sentinel-2 reflectance x 10000
        landsat = ee.ImageCollection(LANDSAT[0])
        for name in LANDSAT[1:]:
            landsat = landsat.merge(ee.ImageCollection(name))
        hires = hires.unmask(composite(landsat.filterBounds(region).filterDate(start, end).map(landsat_clear)))
    # 3. MODIS (500 m) fills whatever is still empty, e.g. open ocean; it is not counted as valid for matching
    modis = (ee.ImageCollection(MODIS).filterDate(start, end)
             .select(["sur_refl_b01", "sur_refl_b04", "sur_refl_b03"], ["B4", "B3", "B2"]).median())
    # camera-like curve: dark land keeps detail and bright snow/ice doesn't saturate
    rgb = hires.unmask(modis).visualize(bands=["B4", "B3", "B2"], min=0, max=10000, gamma=2.2)
    scl = composite(col.select("SCL"), ("SCL",), "mode").unmask(0).toUint8().rename("SCL")
    valid = hires.select("B4").mask().gt(0).unmask(0).toUint8().rename("valid")      # 1 where Sentinel-2/Landsat exist
    return rgb.addBands(scl).addBands(valid)

# VIIRS Day/Night Band radiance (nW/cm^2/sr), median of the season's monthly composites.
def night_image(start, end):
    """VIIRS Day/Night Band radiance (nW/cm^2/sr), median of the season's monthly composites."""
    radiance = ee.ImageCollection(VIIRS).filterDate(start, end).select("avg_rad").median().rename("rad").toFloat()
    valid = radiance.mask().gt(0).unmask(0).toUint8().rename("valid")
    return radiance.unmask(0).addBands(valid)

# Terrain shading (0-255) for the sun's position; ocean gets the flat-ground value.
def hillshade(sun_elev, sun_az):
    """Terrain shading (0-255) for the sun's position; ocean gets the flat-ground value."""
    dem = ee.ImageCollection(DEM).select("DEM")
    dem = dem.mosaic().setDefaultProjection(dem.first().projection())
    elev = max(float(sun_elev), 0.5)
    flat = int(round(255 * np.sin(np.radians(elev))))
    return ee.Terrain.hillshade(dem, float(sun_az), elev).unmask(flat).rename("shade").toUint8()

# Pixels on a frame grid (centre, size, and affine transform), requested as tiles x tiles pieces.
def fetch(image, grid, tiles=1):
    """Pixels on a frame grid (centre, size, and affine transform), requested as tiles x tiles pieces."""
    a, b, x0, d, e, y0 = grid["transform"]
    wkt = frame_wkt(float(grid["center_lat"]), float(grid["center_lon"]))
    def piece(r, c):
        # each piece is its own request; the affine translation is shifted to that piece's top-left pixel
        return ee_call(ee.data.computePixels, {
            "expression": image, "fileFormat": "NUMPY_NDARRAY",
            "grid": {"dimensions": {"width": len(c), "height": len(r)},
                     "affineTransform": {"scaleX": a, "shearX": b, "translateX": x0 + a * c[0] + b * r[0],
                                         "shearY": d, "scaleY": e, "translateY": y0 + d * c[0] + e * r[0]},
                     "crsWkt": wkt}})
    # Parallelism is across images. Keeping each image's pieces sequential makes
    # the request limit and serial fallback apply in both thread and process modes.
    return np.concatenate([
        np.concatenate([piece(r, c) for c in np.array_split(np.arange(grid["width"]), tiles)], axis=1)
        for r in np.array_split(np.arange(grid["height"]), tiles)], axis=0)

# Request in pieces of about 8 MB (fast for Earth Engine); split further if it still runs out of memory.
def fetch_retry(image, grid, bytes_per_px=5):
    """Request in pieces of about 8 MB (fast for Earth Engine); split further if it still runs out of memory."""
    tiles = max(1, math.ceil(math.sqrt(grid["width"] * grid["height"] * bytes_per_px / 8e6)))
    for t in (tiles, tiles * 2, tiles * 4):
        try:
            return fetch(image, grid, t)
        except ee.EEException as e:
            msg = str(e).lower()
            if "memory" not in msg and "timed out" not in msg and "too large" not in msg:
                raise
            print(f"      too large as {t}x{t}, retrying in smaller tiles")
    raise RuntimeError(f"still too large after splitting into {tiles * 4}x{tiles * 4} tiles")

CLOUD_CLASSES = [3, 8, 9, 10]        # Sentinel-2 SCL: cloud shadow, medium/high cloud, cirrus

# High-resolution coverage and cloud/snow shares of a fetched frame (cloud and snow from Sentinel-2 SCL).
def scene_stats(arr):
    """High-resolution coverage and cloud/snow shares of a fetched frame (cloud and snow from Sentinel-2 SCL)."""
    scl = arr["SCL"]
    return {"hires_coverage": round(float((arr["valid"] > 0).mean()), 4),
            "cloud_frac": round(float(np.isin(scl, CLOUD_CLASSES).mean()), 4),
            "snow_frac": round(float((scl == 11).mean()), 4)}

# rgb of.
def rgb_of(arr):
    return np.dstack([arr["vis-red"], arr["vis-green"], arr["vis-blue"]]).astype(np.uint8)

# save frame.
def save_frame(folder, name, rgb, valid, meta):
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, name)
    for suffix, image in (("_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
                          ("_valid.png", ((valid > 0) * 255).astype(np.uint8))):
        temporary = base + suffix + ".tmp.png"
        if not cv2.imwrite(temporary, image):
            raise OSError(f"Could not save {temporary}")
        os.replace(temporary, base + suffix)
    with open(base + ".json.tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    os.replace(base + ".json.tmp", base + ".json")

# A frame's JSON metadata, or None if it hasn't been downloaded.
def read_meta(folder, lens, name):
    """A frame's JSON metadata, or None if it hasn't been downloaded."""
    path = os.path.join(folder, lens, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def frame_complete(folder, lens, name):
    """A frame is reusable only after its metadata and both images were saved."""
    base = Path(folder) / lens / name
    try:
        metadata = read_meta(folder, lens, name)
        return bool(metadata) and all(
            path.is_file() and path.stat().st_size > 0
            for path in (base.with_name(base.name + "_rgb.png"), base.with_name(base.name + "_valid.png")))
    except (OSError, ValueError):
        return False

# index.csv listing the frames of the current mode (the notebooks load exactly these).
def write_index(folder, df):
    """index.csv listing the frames of the current mode (the notebooks load exactly these)."""
    os.makedirs(folder, exist_ok=True)
    df.drop(columns=["transform"], errors="ignore").to_csv(os.path.join(folder, "index.csv"), index=False)

# ref meta.
def ref_meta(t):
    gsd = planning.LENSES[t["lens"]]
    return {"frame_id": t["frame_id"], "set": "reference", "lens": t["lens"],
            "season": t.get("season", planning.ref_season(t["center_lat"])),
            "lighting": t["lighting"],
            "projection": "aeqd", "gsd_m": gsd, "width": W, "height": H,
            "center_lat": float(t["center_lat"]), "center_lon": float(t["center_lon"]),
            "transform": map_transform(gsd), "land_frac": round(float(t["land_frac"]), 4), "class": t["class"]}

# Fetch one reference frame from Earth Engine and save it.
def download_reference(t, folder):
    """Fetch one reference frame from Earth Engine and save it."""
    meta = ref_meta(t)
    region = ee.Geometry.Point([meta["center_lon"], meta["center_lat"]]).buffer(meta["gsd_m"] * W * 0.75)
    start, end = planning.SEASONS[meta["season"]]
    if meta["lighting"] == "night":
        arr = fetch_retry(night_image(start, end), meta, bytes_per_px=5)
        rgb = np.clip(night_signal(arr["rad"]), 0, 255).astype(np.uint8)
        valid = (arr["valid"] > 0).astype(np.uint8) * 255
        meta["source"] = "VIIRS monthly radiance composite"
    else:
        arr = fetch_retry(frame_image(region, start, end, meta["center_lat"]), meta)
        meta.update(scene_stats(arr))
        rgb, valid = rgb_of(arr), arr["valid"]
        meta["source"] = "Daylight satellite composite"
    save_frame(os.path.join(folder, meta["lens"]), meta["frame_id"], rgb, valid, meta)

# Most common ESA WorldCover land class under the photo, from n random pixels (water ignored).
def land_cover(meta, seed, n=200):
    """Most common ESA WorldCover land class under the photo, from n random pixels (water ignored)."""
    xy = np.random.default_rng(seed).uniform([0, 0], [W, H], (n, 2))
    lat, lon = pix_to_geo(meta, xy)
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(b), float(a)])) for a, b in zip(lat, lon)])
    vals = ee_call((ee.ImageCollection(WORLDCOVER).first().select("Map")
                    .sampleRegions(pts, scale=10).aggregate_array("Map")).getInfo)
    vals = [v for v in vals if v != 80]
    if vals:
        return LAND_COVER.get(max(set(vals), key=vals.count), "other")
    return "snow and ice" if meta["center_lat"] < -60 else "no data"   # WorldCover stops short of Antarctica

# Render one query photo for its lighting condition and save it.
def download_query(q, folder):
    """Render one query photo for its lighting condition and save it."""
    meta = dict(q)
    start, end = planning.SEASONS[meta["season"]]
    region = ee.Geometry.Point([meta["center_lon"], meta["center_lat"]]).buffer(meta["gsd_m"] * W * 0.8)
    seed = zlib.crc32(meta["query_id"].encode())       # same noise every time this photo is made
    if meta["lighting"] == "night":
        # night: only artificial lights are visible; the whole frame counts as valid
        _, cam = render_camera(meta, night_image(start, end), bytes_per_px=5)
        photo = finish_photo(night_signal(cam["rad"]), meta["lens"], seed)
        valid = (cam["valid"] > 0).astype(np.uint8) * 255
    else:
        image = frame_image(region, start, end, meta["center_lat"])
        if meta["lighting"] == "sunset":
            image = image.addBands(hillshade(meta["sun_elev"], meta["sun_az"]))
        arr, cam = render_camera(meta, image, bytes_per_px=6)
        meta.update(scene_stats(arr))
        rgb, valid = np.dstack([cam["vis-red"], cam["vis-green"], cam["vis-blue"]]), cam["valid"]
        if meta["lighting"] == "sunset":
            # darker scene; auto-exposure brightens it back (up to CAMERA_MAX_AUTO_GAIN), amplifying noise
            dim = low_sun(rgb, cam["shade"], meta["sun_elev"])
            gain = float(np.clip(rgb.mean() / max(dim.mean(), 1e-3), 1, CAMERA_MAX_AUTO_GAIN))
            meta["exposure_gain"] = round(gain, 2)
            photo = finish_photo(dim, meta["lens"], seed, gain)
        else:
            photo = finish_photo(rgb, meta["lens"], seed)
    meta["land_cover"] = land_cover(meta, seed)
    save_frame(os.path.join(folder, meta["lens"]), meta["query_id"], photo, valid, meta)

# Initialize Earth Engine for the configured project.
def initialize(project_id: str = PROJECT) -> None:
    global PROJECT, _PROJECT_INDEX
    if project_id in EE_PROJECTS:
        _PROJECT_INDEX = EE_PROJECTS.index(project_id)
    else:
        _PROJECT_INDEX = -1
    PROJECT = project_id
    init_earth_engine()


# Run independent downloads with bounded concurrency and collect failures.
def _run_download_job(worker, job, parallel):
    _JOB_STATE.parallel = parallel
    try:
        return worker(job)
    finally:
        _JOB_STATE.parallel = False


def _initialize_download_process(project, gate):
    global _EE_GATE
    _EE_GATE = gate
    initialize(project)


def _download_batch(worker, jobs, threads, parallel):
    """Run one small wave in a process and return each job's status."""
    def run(job):
        try:
            _run_download_job(worker, job, parallel)
            return job, None, False
        except Exception as exc:
            return job, str(exc), isinstance(exc, EarthEngineRateLimitError) or _rate_limited(exc)

    with ThreadPoolExecutor(max_workers=min(threads, len(jobs))) as pool:
        return list(pool.map(run, jobs))


def _run_process_downloads(jobs, worker, workers, processes, label):
    """Share the request gate across spawned processes and drain each wave before fallback."""
    context = multiprocessing.get_context("spawn")
    gate = context.BoundedSemaphore(EE_MAX_CONCURRENT)
    limit = min(workers * processes, EE_MAX_CONCURRENT)
    failures, retry, completed = [], [], 0
    with ProcessPoolExecutor(max_workers=processes, mp_context=context,
                             initializer=_initialize_download_process, initargs=(PROJECT, gate)) as pool:
        for start in range(0, len(jobs), limit):
            wave = jobs[start:start+limit]
            batch_count = min(processes, len(wave))
            batches = [wave[i::batch_count] for i in range(batch_count)]
            futures = [pool.submit(_download_batch, worker, batch, workers, limit > 1) for batch in batches]
            limited = False
            for future in futures:
                for job, error, rate_limited in future.result():
                    if error is None:
                        completed += 1
                    elif rate_limited:
                        limited = True
                        retry.append(job)
                    else:
                        failures.append({"job": job, "error": error})
            if label and (completed % 10 == 0 or completed == len(jobs) or limited):
                print(f"{label}: {completed}/{len(jobs)} completed, {len(failures)} failed")
            if limited:
                retry.extend(jobs[start+limit:])
                if label:
                    print(f"{label}: Earth Engine rate limited requests. Retrying remaining jobs one at a time.")
                break
    # The parent has already initialized Earth Engine. No process is active here.
    for job in retry:
        try:
            _run_download_job(worker, job, False)
            completed += 1
        except Exception as exc:
            failures.append({"job": job, "error": str(exc)})
        if label and completed and completed % 10 == 0:
            print(f"{label}: {completed}/{len(jobs)} completed, {len(failures)} failed")
    return failures


def run_download_jobs(jobs: list[dict], worker, *, workers: int = 1, processes: int = 1, label=None) -> list[dict]:
    """Use threads per process, then retry unfinished jobs serially after a rate limit."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if processes < 1:
        raise ValueError("processes must be positive")
    failures, completed, submitted = [], 0, 0
    if not jobs:
        return failures
    if processes > 1:
        return _run_process_downloads(jobs, worker, workers, processes, label)
    limit = min(workers, EE_MAX_CONCURRENT)
    with ThreadPoolExecutor(max_workers=limit) as pool:
        futures = {}
        retry = []
        serial = limit == 1

        def submit(job):
            parallel = not serial
            futures[pool.submit(_run_download_job, worker, job, parallel)] = (job, parallel)

        def fill():
            nonlocal submitted
            while not serial and len(futures) < limit and submitted < len(jobs):
                submit(jobs[submitted])
                submitted += 1

        fill()
        while futures or retry or submitted < len(jobs):
            if not futures:
                if serial:
                    if retry:
                        submit(retry.pop(0))
                    elif submitted < len(jobs):
                        submit(jobs[submitted])
                        submitted += 1
                else:
                    fill()
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                job, parallel = futures.pop(future)
                try:
                    future.result()
                    completed += 1
                except Exception as exc:
                    if parallel and (isinstance(exc, EarthEngineRateLimitError) or _rate_limited(exc)):
                        retry.append(job)
                        if not serial and label:
                            print(f"{label}: Earth Engine rate limited requests. Retrying remaining jobs one at a time.")
                        serial = True
                    else:
                        failures.append({"job": job, "error": str(exc)})
                if label and (completed and completed % 10 == 0 or completed == len(jobs)):
                    print(f"{label}: {completed}/{len(jobs)} completed, {len(failures)} failed")
            if not serial:
                fill()
    return failures


# Fetch reference images and write the index after all downloads finish.
def download_reference_images(dataset: str, *, workers: int = EE_DOWNLOAD_WORKERS,
                              processes: int = EE_DOWNLOAD_PROCESSES, data_dir: Path | None = None) -> int:
    from dataset import DATASET_PATHS

    from functools import partial
    reference_dir = (Path(data_dir) if data_dir is not None else DATASET_PATHS[dataset][0]) / "reference"
    initialize()
    lat, lon = planning.land_points(dataset)
    tiles_and_reports = [planning.reference_plan(lens, lat, lon, dataset) for lens in planning.REF_LENSES]
    tiles = pd.concat([rows for rows, _ in tiles_and_reports], ignore_index=True)
    reference_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([report for _, report in tiles_and_reports]).to_csv(reference_dir / "coverage.csv", index=False)
    planned = tiles.to_dict("records")
    start = time.perf_counter()
    jobs, failures = _download_missing(planned, reference_dir, "frame_id", partial(download_reference, folder=reference_dir), workers, "References", processes)
    if jobs:
        elapsed = time.perf_counter() - start
        with (reference_dir / "download_runs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "workers": workers,
                                     "processes": processes, "request_concurrency": min(workers * processes, EE_MAX_CONCURRENT),
                                     "seconds": elapsed,
                                     "pending_at_start": len(jobs), "failed": len(failures),
                                     "completed": sum(frame_complete(reference_dir, r["lens"], r["frame_id"])
                                                      for r in jobs)}) + "\n")
    if failures:
        raise RuntimeError(f"{len(failures)} reference downloads failed; first failure: {failures[0]}")
    records = [read_meta(reference_dir, row["lens"], row["frame_id"]) for row in planned]
    if any(record is None for record in records):
        raise RuntimeError("Reference metadata missing after download")
    for row, record in zip(planned, records):
        if any(record.get(key) != row[key] for key in ("lighting", "class", "season")):
            record.update({key: row[key] for key in ("lighting", "class", "season")})
            path = os.path.join(reference_dir, row["lens"], row["frame_id"] + ".json")
            with open(path + ".tmp", "w", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2)
            os.replace(path + ".tmp", path)
    references = pd.DataFrame(records)
    write_index(reference_dir, references)
    (reference_dir / "reference_schema.json").write_text(
        json.dumps({"version": planning.REFERENCE_SCHEMA, "minimum_per_class": planning.MIN_REFERENCE_PER_CLASS}),
        encoding="utf-8")
    return len(references)


# Download missing frames and report failures before writing the index.
def _download_missing(planned, folder, id_key, worker, workers, label, processes=1):
    jobs = [row for row in planned if not frame_complete(folder, row["lens"], row[id_key])]
    print(f"{label}: reusing {len(planned) - len(jobs)} complete frames; {len(jobs)} remaining.")
    failures = run_download_jobs(jobs, worker, workers=workers, processes=processes, label=label)
    return jobs, failures


# Fetch testing queries and write their index after all downloads finish.
def download_queries(dataset: str, *, workers: int = EE_DOWNLOAD_WORKERS,
                     processes: int = EE_DOWNLOAD_PROCESSES, data_dir: Path | None = None) -> int:
    from dataset import DATASET_PATHS

    from functools import partial
    query_dir = (Path(data_dir) if data_dir is not None else DATASET_PATHS[dataset][0]) / "queries"
    initialize()
    # Partial downloads from earlier runs may have no index yet.
    saved = []
    for path in query_dir.glob("*/*.json"):
        if path.parent.name not in planning.REF_LENSES or not frame_complete(query_dir, path.parent.name, path.stem):
            continue
        row = read_meta(query_dir, path.parent.name, path.stem)
        if row and row.get("query_id") == path.stem and "center_lat" in row:
            saved.append(row)
    planned = [query for index, lens in enumerate(planning.REF_LENSES)
               for query in planning.sample_queries(lens, np.random.default_rng([planning.SEED, index]), dataset,
                                                    existing=[row for row in saved if row.get("lens") == lens])]
    _, failures = _download_missing(planned, query_dir, "query_id", partial(download_query, folder=query_dir), workers, "Queries", processes)
    if failures:
        raise RuntimeError(f"{len(failures)} query downloads failed; first failure: {failures[0]}")
    records = [read_meta(query_dir, row["lens"], row["query_id"]) for row in planned]
    if any(record is None for record in records):
        raise RuntimeError("Query metadata missing after download")
    queries = pd.DataFrame([{**record, "season_name": row["season_name"]}
                            for record, row in zip(records, planned)])
    write_index(query_dir, queries)
    return len(queries)
