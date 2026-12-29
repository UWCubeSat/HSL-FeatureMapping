"""Build alternative reference products from the same archived LOST imagery."""

import csv
import json
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

import dataset
import feature_database
import earth_engine_api as ee_api
import geometry
from geometry import km_between
from experimentation.camera_cache import read_json, signature, write_json


def product_location(mode, variant):
    """Choose a versioned product when inputs or feature code change."""
    here = Path(__file__).resolve().parent
    root = here / "products" / mode / variant
    code = [Path(__file__), *(here.parent / name for name in
                              ("dataset.py", "feature_mapping.py", "geometry.py", "earth_engine_api.py"))]
    key = signature([dataset.DATASET_PATHS[mode][1], *code], {"variant": variant})
    manifest = root / "product_manifest.json"
    if (root / "READY").exists() and manifest.exists() and read_json(manifest, {}).get("key") != key:
        root = root.with_name(variant + "-" + key[:12])
    return root, key


def _read_image(archive, row, suffix, flags):
    name = f"{row['lens']}/{row['frame_id']}_{suffix}.png"
    image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), flags)
    if image is None:
        raise OSError(f"Cannot decode {name}")
    return image


def _metadata(archive):
    rows = dataset.archive_reference_records(archive)
    if any(int(row["gsd_m"]) != dataset.LENSES[row["lens"]] for row in rows):
        raise ValueError("Archive uses old lens specifications. Acquire a new dataset first.")
    if not all(any(r["lens"] == lens for r in rows) for lens in ("FOUND", "LOST")):
        raise ValueError("Archive must contain both camera layouts.")
    return rows


def _write_record(folder, row, rgb_bgr, mask):
    path = folder / row["lens"]
    path.mkdir(parents=True, exist_ok=True)
    base = path / row["frame_id"]
    for suffix, image in (("_rgb.png", rgb_bgr), ("_valid.png", mask)):
        if not cv2.imwrite(str(base.with_name(base.name + suffix)), image):
            raise OSError(f"Cannot write {base}{suffix}")
    base.with_name(base.name + ".json").write_text(json.dumps(row), encoding="utf-8")


def _map_with_progress(pool, function, rows, label, total):
    """Run parallel work while reporting completions as they happen."""
    rows = list(rows)
    results = [None] * len(rows)
    futures = {pool.submit(function, row): index for index, row in enumerate(rows)}
    for completed, future in enumerate(as_completed(futures), 1):
        results[futures[future]] = future.result()
        if completed % 25 == 0 or completed == total:
            print(f"{label}: {completed}/{total} frames", flush=True)
    return results


def _mosaic(target, sources, archive):
    """Reproject LOST rasters into a FOUND grid. Missing pixels remain invalid."""
    width, height = int(target["width"]), int(target["height"])
    a, b, x0, d, e, y0 = target["transform"]
    to_geo = geometry.frame_crs(float(target["center_lat"]), float(target["center_lon"]))[0]
    output = np.zeros((height, width, 3), np.uint8)
    valid = np.zeros((height, width), np.uint8)
    radius = (np.hypot(width, height) * float(target["gsd_m"]) +
              np.hypot(geometry.IMAGE_WIDTH_PX, geometry.IMAGE_HEIGHT_PX) * dataset.LENSES["LOST"]) / 2000 + 20
    nearby = [s for s in sources if float(km_between(
        target["center_lat"], target["center_lon"], s["center_lat"], s["center_lon"])) < radius]
    for source in nearby:
        image = _read_image(archive, source, "rgb", cv2.IMREAD_COLOR)
        mask = _read_image(archive, source, "valid", cv2.IMREAD_GRAYSCALE)
        to_src = geometry.frame_crs(float(source["center_lat"]), float(source["center_lon"]))[1]
        sa, sb, sx, sd, se, sy = source["transform"]
        inverse = np.linalg.inv(np.array([[sa, sb], [sd, se]]))
        for top in range(0, height, 128):
            bottom = min(top + 128, height)
            c, r = np.meshgrid(np.arange(width) + .5, np.arange(top, bottom) + .5)
            lon, lat = to_geo.transform(a*c + b*r + x0, d*c + e*r + y0)
            x, y = to_src.transform(lon, lat)
            dx, dy = x - sx, y - sy
            mx = (inverse[0, 0]*dx + inverse[0, 1]*dy - .5).astype(np.float32)
            my = (inverse[1, 0]*dx + inverse[1, 1]*dy - .5).astype(np.float32)
            warped = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
            usable = cv2.remap(mask, mx, my, cv2.INTER_NEAREST) > 0
            take = usable & (valid[top:bottom] == 0)
            output[top:bottom][take] = warped[take]
            valid[top:bottom][take] = 255
    return output, valid


def build_variant(mode, variant, workers=1):
    """Build a separate product without changing the production database."""
    if variant == "separate":
        return dataset.ensure_feature_database(mode, workers=workers)
    if variant not in ("mosaic", "shared"):
        raise ValueError(variant)
    archive_path = dataset.DATASET_PATHS[mode][1]
    root, key = product_location(mode, variant)
    if (root / "READY").exists():
        if not (root / "product_manifest.json").exists():
            raise RuntimeError(f"Product manifest missing at {root}.")
        return root
    if root.exists():
        raise RuntimeError(f"Incomplete product at {root}. Move it aside before rebuilding.")
    root.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        rows = _metadata(archive)
        lost = [r for r in rows if r["lens"] == "LOST"]
        with tempfile.TemporaryDirectory(dir=root.parent) as temporary:
            source_dir = Path(temporary) / "reference"
            source_dir.mkdir()
            written = []
            def copy_source(source):
                _write_record(source_dir, source, _read_image(archive, source, "rgb", cv2.IMREAD_COLOR),
                              _read_image(archive, source, "valid", cv2.IMREAD_GRAYSCALE))
                return source

            def make_mosaic(target):
                sources = [r for r in lost if r.get("lighting", "day") == target.get("lighting", "day")]
                image, mask = _mosaic(target, sources, archive)
                _write_record(source_dir, target, image, mask)
                return {**target, "valid_fraction": float((mask > 0).mean())}

            with ThreadPoolExecutor(max_workers=workers) as pool:
                if variant == "mosaic":
                    written.extend(_map_with_progress(pool, copy_source, lost,
                                                      "Mosaic source copy", len(lost)))
                    targets = [r for r in rows if r["lens"] == "FOUND"]
                    written.extend(_map_with_progress(pool, make_mosaic, targets,
                                                      "Mosaic reprojection", len(targets)))
                else:
                    # Read pixels using the original archive lens before changing the output label.
                    def copy_shared_source(source):
                        shared = {**source, "lens": "SHARED", "source_lens": "LOST"}
                        _write_record(source_dir, shared, _read_image(archive, source, "rgb", cv2.IMREAD_COLOR),
                                      _read_image(archive, source, "valid", cv2.IMREAD_GRAYSCALE))
                        return shared
                    written.extend(pool.map(copy_shared_source, lost))
            with (source_dir / "index.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["lens", "frame_id"])
                writer.writeheader()
                writer.writerows({k: r[k] for k in ("lens", "frame_id")} for r in written)
            built = Path(temporary) / "features"
            feature_database.build_feature_database(source_dir, built, workers=workers)
            write_json(built / "product_manifest.json", {"key": key})
            if variant == "mosaic":
                write_json(built / "mosaic_validity.json",
                           {r["frame_id"]: r["valid_fraction"] for r in written
                            if "valid_fraction" in r})
            (built / "READY").write_text("ready\n", encoding="utf-8")
            built.rename(root)
    return root
