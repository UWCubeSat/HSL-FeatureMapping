"""Dataset inspection and opt-in concurrency benchmarks."""

import csv
import json
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from scipy.spatial import cKDTree

import cv2
import numpy as np
import pandas as pd

import dataset
import earth_engine_api as api
import geometry
import camera
import feature_mapping as fm
from geometry import km_between, unit_vec
from experimentation.camera_cache import folder_for, read_json, signature, write_json


def check_lenses(mode):
    archive = dataset.DATASET_PATHS[mode][1]
    if not archive.exists():
        raise FileNotFoundError(f"Acquire the {mode} reference archive first: {archive}")
    with zipfile.ZipFile(archive) as z:
        rows = dataset.archive_reference_records(z)
    if not rows or any(int(r["gsd_m"]) != dataset.LENSES[r["lens"]] for r in rows):
        raise ValueError("Reference archive predates the new lenses. Reacquire into a fresh dataset location.")
    return pd.DataFrame(rows)


def query_inventory(mode):
    folder = dataset.DATASET_PATHS[mode][2]
    rows = dataset.read_query_index(mode)
    def read_query(row):
        path = folder / row["lens"] / (row["query_id"] + ".json")
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["season_name"] = row.get("season_name") or dataset.season_name(meta["season"], float(meta["center_lat"]))
        return meta
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(read_query, rows))
    expected = {c: camera.CAMERA_MODEL["lenses"][c]["focal_length_mm"] /
                camera.CAMERA_MODEL["pixel_pitch_mm"] for c in dataset.REF_LENSES}
    if any(not np.isclose(float(r["focal_px"]), expected[r["lens"]]) for r in records):
        raise ValueError("Stored queries use old lens specifications. Reacquire queries in a fresh location.")
    return pd.DataFrame(records)


def coverage(mode, spacing_km=10):
    refs = check_lenses(mode)
    lat, lon = dataset.land_points(mode, spacing_km)
    def lens_coverage(lens):
        subset = refs[refs.lens == lens]
        pairs, _ = dataset.frames_containing(subset.center_lat.to_numpy(), subset.center_lon.to_numpy(),
                                          dataset.LENSES[lens], lat, lon)
        covered = np.zeros(len(lat), bool)
        covered[pairs] = True
        return lens, covered
    with ThreadPoolExecutor(max_workers=len(dataset.REF_LENSES)) as pool:
        masks = dict(pool.map(lens_coverage, dataset.REF_LENSES))
    rows = [{"lens": lens, "sample_points": len(lat), "covered": int(mask.sum()),
             "coverage_pct": 100*mask.mean(), "spacing_km": spacing_km}
            for lens, mask in masks.items()]
    return pd.DataFrame(rows), lat, lon, masks


def cached_coverage(mode, spacing_km=10):
    folder = folder_for(mode)
    archive = dataset.DATASET_PATHS[mode][1]
    key = signature([archive, Path(__file__), Path(api.__file__)],
                    {"spacing": spacing_km, "region": dataset.MODES[mode]["region"]})
    path, meta = folder / "coverage.npz", folder / "coverage.json"
    if path.exists() and read_json(meta, {}).get("key") == key:
        with np.load(path) as data:
            lat, lon = data["lat"], data["lon"]
            masks = {lens: data[lens] for lens in dataset.REF_LENSES}
        table = pd.DataFrame([{"lens": lens, "sample_points": len(lat), "covered": int(mask.sum()),
                               "coverage_pct": 100*mask.mean(), "spacing_km": spacing_km}
                              for lens, mask in masks.items()])
        return table, lat, lon, masks
    result = coverage(mode, spacing_km)
    _, lat, lon, masks = result
    temporary = folder / "coverage.tmp.npz"
    np.savez_compressed(temporary, lat=lat, lon=lon, **masks)
    temporary.replace(path)
    write_json(meta, {"key": key})
    return result


def region_points(mode, spacing_km=100):
    folder = folder_for(mode)
    key = signature([Path(api.__file__)], {"spacing": spacing_km, "region": dataset.MODES[mode]["region"]})
    path, meta = folder / "region.npz", folder / "region.json"
    if path.exists() and read_json(meta, {}).get("key") == key:
        with np.load(path) as data:
            return data["lat"], data["lon"]
    lat, lon = dataset.land_points(mode, spacing_km)
    temporary = folder / "region.tmp.npz"
    np.savez_compressed(temporary, lat=lat, lon=lon)
    temporary.replace(path)
    write_json(meta, {"key": key})
    return lat, lon


def region_raster(mode):
    """Cached land/ocean raster with geographic bounds for map display."""
    from global_land_mask import globe

    region = dataset.MODES[mode]["region"]
    if region is None:
        bounds, step = (-180., 180., -90., 90.), 1.
    else:
        south, north, west, east = region
        bounds, step = (west-2, east+2, south-2, north+2), .1
    folder = folder_for(mode)
    key = signature([Path(api.__file__), Path(__file__)], {"bounds": bounds, "step": step})
    path, meta = folder / "map.npz", folder / "map.json"
    if path.exists() and read_json(meta, {}).get("key") == key:
        with np.load(path) as data:
            return data["land"], bounds
    west, east, south, north = bounds
    lon = np.arange(west + step/2, east, step)
    lat = np.arange(south + step/2, north, step)
    x, y = np.meshgrid(lon, lat)
    land = globe.is_land(y, x)
    temporary = folder / "map.tmp.npz"
    np.savez_compressed(temporary, land=land)
    temporary.replace(path)
    write_json(meta, {"key": key})
    return land, bounds


def camera_overlay(mode):
    refs = check_lenses(mode)
    found = refs[refs.lens == "FOUND"]
    lost = refs[refs.lens == "LOST"]
    tree = cKDTree(unit_vec(lost.center_lat.to_numpy(), lost.center_lon.to_numpy()))
    distances, indices = tree.query(unit_vec(found.center_lat.to_numpy(), found.center_lon.to_numpy()), k=1)
    i = int(np.argmin(distances))
    f, l = found.iloc[i].to_dict(), lost.iloc[int(indices[i])].to_dict()
    found_image = dataset.fetch_reference_image(f["frame_id"], "FOUND", mode)
    lost_image = dataset.fetch_reference_image(l["frame_id"], "LOST", mode)
    corners = np.array([[0, 0], [l["width"]-1, 0], [l["width"]-1, l["height"]-1],
                        [0, l["height"]-1], [0, 0]])
    lat, lon = geometry.pix_to_geo(l, corners)
    x, y = geometry.frame_crs(float(f["center_lat"]), float(f["center_lon"]))[1].transform(lon, lat)
    a, b, x0, d, e, y0 = f["transform"]
    pixels = np.linalg.inv([[a, b], [d, e]]) @ np.array([x-x0, y-y0])
    return found_image, lost_image, pixels - .5, f["frame_id"], l["frame_id"]


def benchmark_features(mode, workers=(1, 2, 4), sample_size=8, backend="sift"):
    refs = check_lenses(mode).head(sample_size).to_dict("records")
    images = [dataset.fetch_reference_image(r["frame_id"], r["lens"], mode) for r in refs]
    rows = []
    for n in workers:
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(lambda im: len((fm.extract_sift if backend == "sift" else fm.extract_splg)(im).points_xy), images))
        rows.append({"workers": n, "seconds": perf_counter()-start, "stage": "features",
                     "backend": backend, "images": len(images)})
    return pd.DataFrame(rows)


def benchmark_fetch(mode, workers=(1, 2, 4), sample_size=4):
    """Repeat real Earth Engine downloads into temporary folders. This incurs API requests."""
    refs = check_lenses(mode).head(sample_size).to_dict("records")
    api.initialize()
    rows = []
    for n in workers:
        with tempfile.TemporaryDirectory() as temporary:
            jobs = [{k: r[k] for k in ("frame_id", "lens", "center_lat", "center_lon",
                                        "land_frac", "class")} for r in refs]
            for job, ref in zip(jobs, refs):
                job["lighting"] = ref.get("lighting", "day")
            start = perf_counter()
            failures = api.run_download_jobs(jobs, lambda job: api.download_reference(job, temporary), workers=n)
            elapsed = perf_counter() - start
            if failures:
                raise RuntimeError(f"Download benchmark failed: {failures[0]}")
            rows.append({"workers": n, "seconds": elapsed, "stage": "fetch", "images": len(jobs)})
    return pd.DataFrame(rows)
