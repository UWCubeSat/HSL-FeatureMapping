"""Persistent build metrics and parallel, reusable camera comparisons."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import dataset
import earth_engine_api as api
from geometry import km_between
from position import identify_position
from experimentation.success_experiments import label_position_result

HERE = Path(__file__).resolve().parent


def folder_for(mode):
    path = HERE / "results" / mode / "camera_cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def storage_bytes(path):
    path = Path(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def signature(paths, extra=None):
    entries = []
    for path in paths:
        path = Path(path)
        stat = path.stat() if path.exists() else None
        entries.append((str(path), stat.st_size, stat.st_mtime_ns) if stat else (str(path), None, None))
    payload = json.dumps([entries, extra], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def prepare(mode, workers=4):
    """Prepare missing data and retain actual build durations across notebook runs."""
    folder, archive, queries, features = dataset.DATASET_PATHS[mode]
    metrics_path = folder_for(mode) / "build_metrics.json"
    metrics = read_json(metrics_path, {})

    def record(stage, action):
        start = perf_counter()
        action()
        metrics[stage] = {"seconds": perf_counter()-start,
                          "completed_utc": datetime.now(timezone.utc).isoformat()}
        write_json(metrics_path, metrics)

    if not archive.exists():
        loose = folder / "reference"
        if not (loose / "index.csv").exists():
            record("reference_fetch", lambda: api.download_reference_images(mode))
        record("reference_archive", lambda: dataset.archive_folder(loose, archive))
    if not dataset.check_database_ready(features) or not dataset._reference_features_current(features):
        upgrading = dataset.check_database_ready(features)
        record("separate_features", lambda: dataset.ensure_feature_database(mode, workers=workers))
        if upgrading:
            metrics["separate_features"]["scope"] = "reference upgrade and feature reuse/build"
            write_json(metrics_path, metrics)
    else:
        # Validate lens metadata even when the product is already complete.
        dataset.ensure_feature_database(mode, workers=workers)
    if not dataset._query_index_seasonal(queries / "index.csv"):
        record("query_fetch", lambda: dataset.ensure_test_queries(mode))
    return metrics


def prepare_variant(mode, variant, workers=4):
    from reference_variants import build_variant, product_location

    metrics_path = folder_for(mode) / "build_metrics.json"
    metrics = read_json(metrics_path, {})
    root = product_location(mode, variant)[0] if variant != "separate" else dataset.DATASET_PATHS[mode][3]
    existed = (root / "READY").exists() if variant != "separate" else dataset.check_database_ready(
        dataset.DATASET_PATHS[mode][3])
    start = perf_counter()
    path = build_variant(mode, variant, workers=workers)
    if not existed:
        timing = {"seconds": perf_counter()-start,
                  "completed_utc": datetime.now(timezone.utc).isoformat()}
        metrics[variant + "_features"] = timing
        write_json(metrics_path, metrics)
        if variant != "separate":
            manifest = path / "product_manifest.json"
            info = read_json(manifest, {})
            info["build_timing"] = timing
            write_json(manifest, info)
    return path


def build_statistics(mode):
    from reference_variants import product_location

    folder, archive, queries, features = dataset.DATASET_PATHS[mode]
    metrics = read_json(folder_for(mode) / "build_metrics.json", {})
    rows = []
    for variant, path in (("separate", features), ("mosaic", product_location(mode, "mosaic")[0]),
                          ("shared", product_location(mode, "shared")[0])):
        if not (path / "READY").exists():
            continue
        timing = (read_json(path / "product_manifest.json", {}).get("build_timing", {})
                  if variant != "separate" else metrics.get("separate_features", {}))
        rows.append({"reference": variant, "feature_storage_GiB": storage_bytes(path)/1024**3,
                     "build_seconds": timing.get("seconds", np.nan),
                     "completed_utc": timing.get("completed_utc"),
                     "timing": "recorded" if timing else "existing, duration unknown"})
    shared = pd.DataFrame([{"source_archive_GiB": storage_bytes(archive)/1024**3,
                            "loose_reference_GiB": storage_bytes(folder / "reference")/1024**3,
                            "query_storage_GiB": storage_bytes(queries)/1024**3,
                            "reference_fetch_seconds": metrics.get("reference_fetch", {}).get("seconds", np.nan),
                            "archive_seconds": metrics.get("reference_archive", {}).get("seconds", np.nan),
                            "query_fetch_seconds": metrics.get("query_fetch", {}).get("seconds", np.nan)}])
    return pd.DataFrame(rows), shared


def _evaluate_query(job):
    from dataset import fetch_test_query

    mode, path, variant, row = job
    image, mask, meta = fetch_test_query(row["query_id"], row["lens"], mode)
    records = []
    for backend in ("sift", "splg"):
        start = perf_counter()
        result = identify_position(image, path, "SHARED" if variant == "shared" else row["lens"],
                                   backend, mask)
        elapsed = perf_counter() - start
        loc = result.ground_location
        error = float(km_between(meta["center_lat"], meta["center_lon"],
                                 loc.latitude_deg, loc.longitude_deg)) if loc else np.nan
        records.append({"query_id": row["query_id"], "lens": row["lens"], "lighting": row.get("lighting"),
                        "class": row.get("class"),
                        "season_name": row.get("season_name") or dataset.season_name(meta["season"], float(meta["center_lat"])),
                        "backend": backend, "variant": variant,
                        "outcome": label_position_result(meta, result), "error_km": error,
                        "seconds": elapsed, "confidence": result.confidence_score})
    return records


def compare_cached(mode, variant, path, workers=2):
    """Reuse complete comparison results when inputs and code have not changed."""
    path = Path(path)
    query_dir = dataset.DATASET_PATHS[mode][2]
    code = [HERE / "camera_cache.py", HERE / "reference_variants.py"]
    root = HERE.parent
    code += [root / name for name in ("feature_mapping.py", "position.py", "geometry.py",
                                      "dataset.py", "earth_engine_api.py", "success_model.py")]
    inputs = [dataset.DATASET_PATHS[mode][1], query_dir / "index.csv", path / "READY",
              path / "metadata.csv", *code]
    inputs += sorted(path.glob("*/**/index.npz"))
    inputs += sorted(p for p in query_dir.glob("*/*") if p.is_file())
    fingerprint = signature(inputs, {"variant": variant})
    output = folder_for(mode) / f"{variant}_comparison.csv"
    manifest = output.with_suffix(".json")
    if output.exists() and read_json(manifest, {}).get("fingerprint") == fingerprint:
        print(f"Reusing {variant} comparison")
        return pd.read_csv(output)
    rows = dataset.read_query_index(mode)
    start = perf_counter()
    batches = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = ((mode, path, variant, row) for row in rows)
        for completed, batch in enumerate(pool.map(_evaluate_query, jobs), 1):
            batches.append(batch)
            if completed % 25 == 0 or completed == len(rows):
                print(f"{variant} comparison: {completed}/{len(rows)} queries")
    frame = pd.DataFrame(record for batch in batches for record in batch)
    temporary = output.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, output)
    write_json(manifest, {"fingerprint": fingerprint, "seconds": perf_counter()-start,
                          "workers": workers, "queries": len(rows)})
    return frame


def cached_benchmarks(mode):
    """Benchmark local feature generation without repeating Earth Engine downloads."""
    from dataset_tools import benchmark_features

    folder = folder_for(mode)
    key = signature([dataset.DATASET_PATHS[mode][1], Path(__file__),
                     HERE / "dataset_tools.py", HERE.parent / "feature_mapping.py"],
                    {"workers": [1, 2, 4], "samples": [8, 4]})
    path, meta = folder / "thread_benchmark.csv", folder / "thread_benchmark.json"
    if path.exists() and read_json(meta, {}).get("key") == key:
        return pd.read_csv(path)
    frames = [benchmark_features(mode, backend=backend) for backend in ("sift", "splg")]
    frame = pd.concat(frames, ignore_index=True)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)
    write_json(meta, {"key": key})
    return frame


def fetch_history(mode):
    """Read observed download runs without making Earth Engine requests."""
    folder, archive, _, _ = dataset.DATASET_PATHS[mode]
    log = folder / "reference" / "download_runs.jsonl"
    if log.exists():
        lines = log.read_text(encoding="utf-8").splitlines()
    elif archive.exists():
        import zipfile

        with zipfile.ZipFile(archive) as source:
            lines = (source.read("download_runs.jsonl").decode("utf-8").splitlines()
                     if "download_runs.jsonl" in source.namelist() else [])
    else:
        lines = []
    rows = [json.loads(line) for line in lines if line.strip()]
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["frames_per_hour"] = frame["completed"] * 3600 / frame["seconds"]
    return frame
