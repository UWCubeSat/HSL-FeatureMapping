"""Opt-in Sentinel-2 cloud experiments using the free Earth Search STAC catalog.

Cloud fractions are scene-classification estimates within the rendered footprint.
Sentinel-2 does not provide nighttime visible imagery or optical depth.
"""

import json
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd

from experimentation.analysis_tools import measured_stages
from dataset import fetch_test_query, SEASONS, LIGHTING, season_name
from camera import render_camera
from geometry import km_between
from position import identify_position
from experimentation.success_experiments import label_position_result
from experimentation.query_cache import QueryCache, path_signature

BINS = ((.05, .10), (.10, .20), (.20, .40), (.40, 1.00001))
STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"


def _search_scenes(lat, lon, start, end, limit, collection="sentinel-2-l2a"):
    """Find Sentinel-2 L2A COGs by location and season."""
    import requests
    start = f"{start}T00:00:00Z" if len(start) == 10 else start
    end = f"{end}T00:00:00Z" if len(end) == 10 else end
    response = requests.post(STAC_SEARCH, json={
        "collections": [collection],
        "intersects": {"type": "Point", "coordinates": [float(lon), float(lat)]},
        "datetime": f"{start}/{end}", "limit": int(limit),
    }, timeout=60)
    if not response.ok:
        raise requests.HTTPError(
            f"Earth Search returned HTTP {response.status_code}: {response.text[:1000]}",
            response=response,
        )
    return response.json().get("features", [])


def _cached_search(folder, lat, lon, start, end, limit, collection="sentinel-2-l2a"):
    """Reuse successful catalog responses, including searches with no results."""
    params = [float(lat), float(lon), start, end, int(limit), collection, STAC_SEARCH]
    key = hashlib.sha256(json.dumps(params, separators=(",", ":")).encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.json"
    if path.exists():
        try:
            features = json.loads(path.read_text(encoding="utf-8"))["features"]
            if isinstance(features, list):
                return features
        except (OSError, ValueError, KeyError, TypeError):
            pass
    features = _search_scenes(lat, lon, start, end, limit, collection=collection)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps({"params": params, "features": features}), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return features


def _sun_elevation(properties):
    """Accept both current and legacy STAC solar-angle fields."""
    if properties.get("view:sun_elevation") is not None:
        return float(properties["view:sun_elevation"])
    if properties.get("s2:mean_solar_zenith") is not None:
        return 90 - float(properties["s2:mean_solar_zenith"])
    return None


def _fetch_cogs(item, grid, bytes_per_px, *, bands=("SCL", "vis-red", "vis-green", "vis-blue")):
    """Read only the needed COG windows and reproject them onto the camera grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject
    from geometry import frame_wkt

    width, height = int(grid["width"]), int(grid["height"])
    transform = Affine(*grid["transform"])
    crs = frame_wkt(float(grid["center_lat"]), float(grid["center_lon"]))
    out = np.zeros((height, width), dtype=[(name, "u1") for name in bands])
    for name, asset, resampling in (("vis-red", "red", Resampling.bilinear),
                                     ("vis-green", "green", Resampling.bilinear),
                                     ("vis-blue", "blue", Resampling.bilinear),
                                     ("SCL", "scl", Resampling.nearest)):
        if name not in bands:
            continue
        href = _asset_href(item, asset)
        if not href:
            raise ValueError(f"STAC item {item.get('id')} has no {asset} COG asset")
        dest = np.zeros((height, width), dtype=np.float32)
        # Earth Search's public COGs can be read without AWS credentials.
        with rasterio.Env(AWS_NO_SIGN_REQUEST="YES"), rasterio.open(href) as source:
            reproject(source=rasterio.band(source, 1), destination=dest,
                      src_transform=source.transform, src_crs=source.crs,
                      dst_transform=transform, dst_crs=crs, resampling=resampling,
                      dst_nodata=0)
        if name == "SCL":
            out[name] = dest.astype(np.uint8)
        else:
            # Match the prior Earth Engine visualize(min=0, max=10000, gamma=2.2).
            out[name] = np.clip((np.clip(dest, 0, 10000) / 10000) ** (1 / 2.2) * 255,
                                0, 255).astype(np.uint8)
    return out


def _asset_href(item, name):
    """Resolve an asset key, including catalogs that use uppercase band names."""
    assets = item.get("assets") or {}
    aliases = {"scl": ("scl", "SCL"), "red": ("red", "B04"),
               "green": ("green", "B03"), "blue": ("blue", "B02")}
    for key in aliases.get(name, (name,)):
        href = (assets.get(key) or {}).get("href")
        if href:
            return href
    return None


def _fetch_scl(item, grid, bytes_per_px):
    return _fetch_cogs(item, grid, bytes_per_px, bands=("SCL",))


def _fetch_rgb(item, grid, bytes_per_px):
    return _fetch_cogs(item, grid, bytes_per_px, bands=("vis-red", "vis-green", "vis-blue"))


def acquire_cloud_cases(mode, rows, *, per_bin=25, max_scenes=30):
    """Search individual daytime scenes. Existing cached cases are reused."""
    rows = list(rows)
    print(f"Cloud acquisition started: {len(rows)} queries; loading saved cases...", flush=True)
    folder = Path(__file__).resolve().parent / "cloud_cases" / mode
    folder.mkdir(parents=True, exist_ok=True)
    search_folder = Path(__file__).resolve().parent / "cloud_search_cache" / mode
    manifest = []
    rejected = Counter()
    counts = {}
    seen = set()
    valid_query_ids = {str(row["query_id"]) for row in rows}
    # Seed the quotas from saved cases first. Without this, reruns queried STAC
    # Engine again before discovering that the required bins were already full.
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            key = record["key"]
            if str(record["query_id"]) not in valid_query_ids:
                continue
            if not (folder / f"{key}.png").is_file() or not (folder / f"{key}_mask.png").is_file():
                continue
            group = (record["lens"], record["lighting"], record["class"],
                     record["season_name"], int(record["bin"]))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
        if key in seen or counts.get(group, 0) >= per_bin:
            continue
        seen.add(key)
        counts[group] = counts.get(group, 0) + 1
        manifest.append(record)

    def report_progress(row_number):
        if row_number % 10 == 0 or row_number == len(rows):
            print(f"Cloud acquisition: {row_number}/{len(rows)} queries processed; "
                  f"{len(manifest)} cases cached so far", flush=True)

    for row_number, row in enumerate(rows, 1):
        _, _, meta = fetch_test_query(row["query_id"], row["lens"], mode)
        if meta["lighting"] == "night":
            report_progress(row_number)
            continue
        season = season_name(meta["season"], float(meta["center_lat"]))
        category = (meta["lens"], meta["lighting"], meta["class"], season)
        if all(counts.get((*category, i), 0) >= per_bin for i in range(len(BINS))):
            report_progress(row_number)
            continue
        print(f"Cloud scan {row_number}/{len(rows)}: searching Sentinel-2 COGs near {row['query_id']}", flush=True)
        start, end = SEASONS[meta["season"]]
        candidates = _cached_search(search_folder, meta["center_lat"], meta["center_lon"], start, end, max_scenes)
        required_assets = ("scl", "red", "green", "blue")
        if not any(all(_asset_href(item, band) for band in required_assets) for item in candidates):
            print("  No complete COG assets in this collection; searching Sentinel-2 Collection 1.", flush=True)
            candidates = _cached_search(search_folder, meta["center_lat"], meta["center_lon"], start, end,
                                        max_scenes, collection="sentinel-2-c1-l2a")
        def candidate_priority(item):
            cloud = item.get("properties", {}).get("eo:cloud_cover")
            if cloud is None:
                return (True, 1.0)
            scene_bin = next((i for i, (lo, hi) in enumerate(BINS)
                              if lo <= float(cloud) / 100 < hi), None)
            return (scene_bin is None or counts.get((*category, scene_bin), 0) >= per_bin,
                    float(cloud))
        candidates.sort(key=candidate_priority)
        print(f"  Earth Search returned {len(candidates)} scene records", flush=True)
        missing_assets = 0
        for item in candidates:
            scene_id = item["id"]
            key = f"{row['query_id']}_{scene_id}"
            if key in seen:
                continue
            path = folder / (key + ".json")
            image_path = folder / (key + ".png")
            mask_path = folder / (key + "_mask.png")
            if path.exists() and image_path.is_file() and mask_path.is_file():
                record = json.loads(path.read_text(encoding="utf-8"))
            else:
                if not all(_asset_href(item, band) for band in required_assets):
                    missing_assets += 1
                    rejected["missing assets"] += 1
                    continue
                elevation = _sun_elevation(item.get("properties", {}))
                if elevation is None:
                    rejected["missing solar elevation"] += 1
                    continue
                elevation = float(elevation)
                low, high = LIGHTING[meta["lighting"]]
                if not low <= elevation < high:
                    rejected["lighting mismatch"] += 1
                    continue
                _, classification = render_camera(meta, item, bytes_per_px=1, fetcher=_fetch_scl)
                scl = classification["SCL"].astype(np.uint8)
                valid = scl != 0
                if valid.mean() < .95:
                    rejected["less than 95% valid SCL coverage"] += 1
                    continue
                fraction = float(np.isin(scl, [3, 8, 9, 10])[valid].mean())
                index = next((i for i, (lo, hi) in enumerate(BINS) if lo <= fraction < hi), None)
                if index is None:
                    rejected["cloud fraction below 5%"] += 1
                    continue
                if counts.get((*category, index), 0) >= per_bin:
                    rejected["cloud bin already full"] += 1
                    continue
                print(f"  Reading RGB for {scene_id} (cloud bin {index})", flush=True)
                _, rendered = render_camera(meta, item, bytes_per_px=3, fetcher=_fetch_rgb)
                image_rgb = np.stack([rendered["vis-red"], rendered["vis-green"],
                                      rendered["vis-blue"]], axis=-1).astype(np.uint8)
                if not cv2.imwrite(str(image_path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"Could not write cloud image: {image_path}")
                if not cv2.imwrite(str(mask_path), valid.astype(np.uint8)*255):
                    raise OSError(f"Could not write cloud mask: {mask_path}")
                record = {"key": key, "query_id": row["query_id"], "scene_id": scene_id,
                          "lens": meta["lens"], "lighting": meta["lighting"], "class": meta["class"],
                          "season_name": season,
                          "center_lat": meta["center_lat"], "center_lon": meta["center_lon"],
                          "gsd_m": meta["gsd_m"], "cloud_fraction": fraction, "bin": index,
                          "cirrus_fraction": float((scl == 10)[valid].mean()),
                          "solar_elevation": elevation}
                path.write_text(json.dumps(record), encoding="utf-8")
            group = (*category, record["bin"])
            if counts.get(group, 0) < per_bin:
                counts[group] = counts.get(group, 0) + 1
                seen.add(record["key"])
                manifest.append({**record, "season_name": season})
            if all(counts.get((*category, i), 0) >= per_bin for i in range(len(BINS))):
                break
        if missing_assets:
            print(f"  Skipped {missing_assets} scenes missing SCL or RGB assets", flush=True)
        if row_number % 10 == 0 or row_number == len(rows):
            print(f"  Scene rejections so far: {dict(rejected)}", flush=True)
        report_progress(row_number)
    columns = ["key", "query_id", "scene_id", "lens", "lighting", "class", "season_name", "center_lat",
               "center_lon", "gsd_m", "cloud_fraction", "bin", "cirrus_fraction", "solar_elevation"]
    print(f"Cloud acquisition complete: {len(manifest)} cached cases", flush=True)
    return pd.DataFrame(manifest, columns=columns)


def evaluate_cloud_cases(cases, mode, feature_dir, workers=4):
    if workers < 1:
        raise ValueError("workers must be positive")
    folder = Path(__file__).resolve().parent / "cloud_cases" / mode
    source_signature = path_signature((Path(feature_dir) / "metadata.csv",
                                       Path(feature_dir) / "sift", Path(feature_dir) / "splg",
                                       Path(__file__), Path(__file__).resolve().parents[1] / "position.py"))
    cache = QueryCache(mode, "cloud_evaluation", {}, source_signature)
    def evaluate_case(row):
        image_path = folder / (row["key"] + ".png")
        mask_path = folder / (row["key"] + "_mask.png")
        asset_signature = path_signature((image_path, mask_path))
        case_results = []
        image = mask = None
        for backend in ("sift", "splg"):
            cache_key = f"{row['key']}:{backend}:{asset_signature}"
            saved = cache.get(cache_key)
            if saved is not None:
                case_results.append(saved)
                continue
            if image is None:
                image = cv2.imread(str(image_path))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            start = perf_counter()
            with measured_stages() as times:
                result = identify_position(image, feature_dir, row["lens"], backend, mask)
            location = result.ground_location
            error = float(km_between(row["center_lat"], row["center_lon"],
                                     location.latitude_deg, location.longitude_deg)) if location else np.nan
            record = {**row, "backend": backend, "outcome": label_position_result(row, result),
                      "error_km": error, "confidence": result.confidence_score,
                      "seconds": perf_counter()-start, **times}
            case_results.append(record)
            cache.put(cache_key, record)
        return case_results

    rows = cases.to_dict("records")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [record for case_results in pool.map(evaluate_case, rows)
                   for record in case_results]
    return pd.DataFrame(results)
