"""Build and validate the on-disk feature database."""
from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

import feature_mapping

# Persist metadata in one compact table used by both matching algorithms.
def _write_reference_metadata(feature_dir: Path, records: list[dict]) -> None:
    path = feature_dir / "metadata.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("reference_id", "lens", "metadata_json"))
        writer.writeheader()
        for record in records:
            metadata = {key: value for key, value in record.items() if key not in ("reference_id", "lens")}
            writer.writerow({
                "reference_id": record["reference_id"],
                "lens": record["lens"],
                "metadata_json": json.dumps(metadata, separators=(",", ":")),
            })


# Save one reference image's extracted keypoints and descriptors clearly and atomically.
def save_image_features(path: Path, features: feature_mapping.FeatureSet) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    values = {
        "points": np.asarray(features.points_xy, np.float32),
        "descriptors": np.asarray(features.descriptors),
        "image_size_xy": np.asarray(features.image_size_xy, dtype=np.int32),
    }
    if features.scores is not None:
        values["scores"] = np.asarray(features.scores, np.float32)
    np.savez_compressed(temporary, **values)
    os.replace(temporary, path)


# Build a per-camera descriptor index and keep its mapping to reference IDs.
def build_search_index(feature_dir: Path, backend: str, camera: str) -> None:
    from dataset import read_reference_metadata, INDEX_SEED, INDEX_SAMPLE_PER_REFERENCE
    backend_dir = feature_dir / backend / camera
    metadata = read_reference_metadata(feature_dir)
    reference_ids = [reference_id for reference_id, row in metadata.items() if row["lens"] == camera]
    rng = np.random.default_rng(INDEX_SEED)
    descriptor_rows, owners = [], []
    for owner, reference_id in enumerate(reference_ids):
        path = backend_dir / f"{reference_id}.npz"
        with np.load(path) as data:
            descriptors = np.asarray(data["descriptors"], np.float32)
        if len(descriptors) > INDEX_SAMPLE_PER_REFERENCE:
            picks = np.sort(rng.choice(len(descriptors), INDEX_SAMPLE_PER_REFERENCE, replace=False))
            descriptors = descriptors[picks]
        if len(descriptors):
            descriptor_rows.append(descriptors)
            owners.append(np.full(len(descriptors), owner, np.int32))
    if not descriptor_rows:
        raise ValueError(f"No descriptors available to index for {backend}/{camera}")
    np.savez_compressed(
        backend_dir / "index.npz",
        descriptors=np.concatenate(descriptor_rows),
        owners=np.concatenate(owners),
        reference_ids=np.asarray(reference_ids),
    )


# Extract and index both feature backends from the same reference images.
def build_feature_database(reference_dir: Path, feature_dir: Path, workers: int = 1) -> None:
    from dataset import _read_reference_records, BACKENDS
    if workers < 1:
        raise ValueError("Feature workers must be positive")
    records = _read_reference_records(reference_dir)
    feature_dir.mkdir(parents=True, exist_ok=True)
    _write_reference_metadata(feature_dir, records)
    def process_record(record):
        camera = record["lens"]
        reference_id = record["reference_id"]
        base = reference_dir / camera / reference_id
        bgr = cv2.imread(str(base.with_name(base.name + "_rgb.png")), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(base.with_name(base.name + "_valid.png")), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask is None:
            raise FileNotFoundError(f"Reference pixels or mask missing for {camera}/{reference_id}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        valid_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        for backend in BACKENDS:
            new_path = feature_dir / backend / camera / f"{reference_id}.npz"
            features = (feature_mapping.extract_sift if backend == "sift" else feature_mapping.extract_splg)(image, valid_mask)
            save_image_features(new_path, features)
    if workers == 1:
        for record in records:
            process_record(record)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_record, record) for record in records]
            for completed, future in enumerate(as_completed(futures), 1):
                future.result()
                if completed % 25 == 0 or completed == len(futures):
                    print(f"Feature extraction: {completed}/{len(futures)} reference frames")
    for backend in BACKENDS:
        for camera in sorted({record["lens"] for record in records}):
            build_search_index(feature_dir, backend, camera)


# Check the completion marker and required index files for both algorithms.
def check_database_ready(feature_dir: Path) -> bool:
    from dataset import BACKENDS, REF_LENSES
    if not (feature_dir / "READY").is_file() or not (feature_dir / "metadata.csv").is_file():
        return False
    indexes_present = all(
        (feature_dir / backend / camera / "index.npz").is_file()
        for backend in BACKENDS for camera in REF_LENSES
    )
    if not indexes_present:
        return False
    try:
        with (feature_dir / "metadata.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        return bool(rows) and all(
            row.get("lens") in REF_LENSES and bool(row.get("reference_id"))
            and all((feature_dir / backend / row["lens"] / f"{row['reference_id']}.npz").is_file()
                    for backend in BACKENDS)
            for row in rows
        )
    except (OSError, csv.Error, UnicodeError):
        return False


# Check whether the extracted features were built for the current reference format.
def _reference_features_current(path: Path) -> bool:
    from dataset import REFERENCE_SCHEMA

    marker = path / "REFERENCE_SCHEMA"
    return marker.is_file() and marker.read_text(encoding="utf-8").strip() == str(REFERENCE_SCHEMA)


