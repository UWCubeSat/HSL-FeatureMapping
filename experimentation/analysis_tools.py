"""Helpers for reproducible, offline notebook analyses of stored queries."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

import feature_mapping as fm
from dataset import (DATASET_PATHS, SEASON_NAMES, fetch_test_query, fetch_reference_image,
                     read_reference_metadata, read_query_index, season_name)
from geometry import geodetic_to_ecef, km_between
from position import identify_position
from experimentation.success_experiments import label_position_result
from experimentation.query_cache import QueryCache, path_signature

_ACTIVE_STAGE_TIMINGS = ContextVar("active_stage_timings", default=None)


def query_rows(mode):
    return read_query_index(mode)


def with_seasons(frame, mode):
    """Attach local seasons to older saved results using the query index."""
    if frame.empty or "query_id" not in frame:
        return frame
    frame = frame.copy()
    if "season_name" not in frame:
        frame["season_name"] = None
    if frame["season_name"].notna().all():
        return frame
    rows = read_query_index(mode)
    seasons = {row["query_id"]: (row.get("season_name") or
               season_name(row["season"], float(row["center_lat"]))) for row in rows}
    frame["season_name"] = frame["season_name"].fillna(frame["query_id"].map(seasons))
    if frame["season_name"].isna().any():
        raise ValueError("Some results have no matching seasonal query metadata. Regenerate the results.")
    return frame


def distances_in_meters(frame):
    """Return a display/export copy with kilometer columns converted to meters."""
    converted = frame.copy()
    for column in frame.columns:
        if column.endswith("_km"):
            converted[column[:-3] + "_m"] = pd.to_numeric(frame[column], errors="coerce") * 1000
            converted = converted.drop(columns=column)
    return converted


def plot_category_success(results, distance_unit="km"):
    """Plot mean position error for returned fixes by query category and backend."""
    if distance_unit not in ("km", "m"):
        raise ValueError("distance_unit must be 'km' or 'm'")
    if distance_unit == "m":
        results = distances_in_meters(results)
    error_column = f"error_{distance_unit}"
    mean_column = f"mean_error_{distance_unit}"
    if error_column not in results:
        results = results.assign(**{error_column: np.nan})
    dimensions = ["lens", "lighting", "class", "season_name"]
    summary = summarize(results, ["backend", *dimensions])
    if summary.empty:
        return summary
    errors = (results[results[error_column].notna()]
              .groupby(["backend", *dimensions], dropna=False)[error_column]
              .agg(**{"error_n": "size", mean_column: "mean"})
              .reset_index())
    summary = summary.merge(errors, on=["backend", *dimensions], how="left")
    table = summary.assign(category=summary[dimensions].astype(str).agg(" / ".join, axis=1))
    order = (table.groupby("category")[mean_column].mean()
             .sort_values(ascending=False).index)
    backends = sorted(table.backend.unique())
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(15, max(8, len(order) * .48)))
    positions = np.arange(len(order))
    height = .8 / len(backends)
    for i, backend in enumerate(backends):
        subset = table[table.backend == backend].set_index("category").reindex(order)
        y = positions + (i - (len(backends)-1)/2) * height
        bars = ax.barh(y, subset[mean_column], height=height, label=backend)
        ax.bar_label(bars, labels=[f"n={int(n)}" if pd.notna(n) else ""
                                   for n in subset.error_n], padding=3, fontsize=8)
    ax.set_yticks(positions, order)
    ax.invert_yaxis()
    ax.set(xlabel=f"Mean center position error ({distance_unit})",
           ylabel="Lens / lighting / surface / season",
           title="Mean position error by query category")
    ax.legend()
    fig.tight_layout()
    plt.show()
    return summary


def reference_counts(feature_dir):
    rows = pd.DataFrame(read_reference_metadata(Path(feature_dir)).values())
    if rows.empty:
        return rows
    rows["season_name"] = [season_name(row.season, row.center_lat) for row in rows.itertuples()]
    counts = rows.groupby(["lens", "lighting", "class", "season_name"], dropna=False).size()
    expected = pd.MultiIndex.from_product([("FOUND", "LOST"), ("day", "night"), ("coast", "land"), SEASON_NAMES],
                                          names=["lens", "lighting", "class", "season_name"])
    table = counts.reindex(expected, fill_value=0).rename("photos").reset_index()
    table["meets_minimum_25"] = table["photos"] >= 25
    return table


def wilson_interval(successes, count):
    if not count:
        return np.nan, np.nan
    z = 1.959963984540054
    p = successes / count
    denom = 1 + z*z/count
    center = (p + z*z/(2*count))/denom
    half = z * np.sqrt(p*(1-p)/count + z*z/(4*count*count))/denom
    return max(0., center-half), min(1., center+half)


def summarize(results, by):
    if results.empty:
        return pd.DataFrame()
    rows = []
    for key, group in results.groupby(list(by), dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        n = len(group)
        k = int((group["outcome"] == "correct fix").sum())
        lo, hi = wilson_interval(k, n)
        rows.append({**dict(zip(by, key)), "n": n, "correct": k,
                     "wrong": int((group["outcome"] == "WRONG fix").sum()),
                     "no_fix": int((group["outcome"] == "no fix").sum()),
                     "rate": k/n, "low": lo, "high": hi,
                     "mean_seconds": group["seconds"].mean()})
    return pd.DataFrame(rows)


@contextmanager
def measured_stages(max_features=None):
    """Measure position stages in the current call, including worker threads."""
    timings = {}
    def timed(name, fn):
        def wrapped(*args, **kwargs):
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                active = _ACTIVE_STAGE_TIMINGS.get()
                if active is not None:
                    active[name] = active.get(name, 0.) + perf_counter() - start
        return wrapped

    originals = (fm.extract_sift, fm.extract_splg)
    original_cached_extract = fm._extract_query_features
    def extract(fn, config_type, field):
        def wrapped(image, valid_mask=None, **kwargs):
            if max_features is not None:
                kwargs["config"] = replace(config_type(), **{field: max_features})
            features = timed("extract_seconds", fn)(image, valid_mask, **kwargs)
            active = _ACTIVE_STAGE_TIMINGS.get()
            if active is not None:
                active["keypoints"] = len(features.points_xy)
            return features
        return wrapped

    def cached_extract(image, valid_mask, backend, config):
        if max_features is not None:
            if backend == "sift":
                config = replace(config, max_features=max_features)
            elif backend == "splg":
                config = replace(config, max_keypoints=max_features)
        return original_cached_extract(image, valid_mask, backend, config)

    token = _ACTIVE_STAGE_TIMINGS.set(timings)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(fm, "extract_sift", extract(originals[0], fm.SIFTConfig, "max_features")))
            stack.enter_context(patch.object(fm, "extract_splg", extract(originals[1], fm.SuperPointConfig, "max_keypoints")))
            stack.enter_context(patch.object(fm, "_extract_query_features", cached_extract))
            stack.enter_context(patch.object(fm, "_shortlist_reference_ids",
                                             timed("search_seconds", fm._shortlist_reference_ids)))
            stack.enter_context(patch.object(fm, "_match_sift_features",
                                             timed("verify_seconds", fm._match_sift_features)))
            stack.enter_context(patch.object(fm.LightGlueMatcher, "match",
                                             timed("verify_seconds", fm.LightGlueMatcher.match)))
            yield timings
    finally:
        _ACTIVE_STAGE_TIMINGS.reset(token)


@contextmanager
def _capture_stage_timings():
    """Give one evaluation task its own stage counters inside a worker thread."""
    timings = {}
    token = _ACTIVE_STAGE_TIMINGS.set(timings)
    try:
        yield timings
    finally:
        _ACTIVE_STAGE_TIMINGS.reset(token)


def night_transform(image, method):
    if method == "original":
        return image
    if method == "gamma":
        table = np.round(255 * (np.arange(256)/255.)**0.5).astype(np.uint8)
        return cv2.LUT(image, table)
    if method == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    raise ValueError(method)


def evaluate(mode, feature_dir, *, backends=("sift", "splg"), feature_counts=(None,),
             night_methods=("original",), rows=None, shared=False, workers=1):
    """Evaluate identical stored queries; no-fix and wrong-fix remain separate."""
    if workers < 1:
        raise ValueError("workers must be positive")
    selected_rows = list(query_rows(mode) if rows is None else rows)
    records = []
    sources = [Path(feature_dir) / "metadata.csv", Path(__file__), Path(fm.__file__),
               Path(__file__).resolve().parents[1] / "position.py"]
    for backend in backends:
        candidate = Path(feature_dir) / backend
        if candidate.exists():
            sources.append(candidate)
    source_signature = path_signature(sources)

    def evaluate_row(row, count):
        row_records = []
        image, mask, metadata = fetch_test_query(row["query_id"], row["lens"], mode)
        methods = night_methods if row.get("lighting") == "night" else ("original",)
        for method in methods:
            query = night_transform(image, method)
            for backend in backends:
                with _capture_stage_timings() as timings:
                    start = perf_counter()
                    result = identify_position(query, Path(feature_dir),
                                               "SHARED" if shared else row["lens"], backend, mask)
                    elapsed = perf_counter() - start
                location = result.ground_location
                error = (float(km_between(float(metadata["center_lat"]), float(metadata["center_lon"]),
                                          location.latitude_deg, location.longitude_deg))
                         if location else np.nan)
                # Generated queries are nadir views. Altitude is assumed known.
                altitude = float(metadata.get("altitude_m", 420000))
                satellite_error = np.nan
                if location:
                    truth = geodetic_to_ecef(float(metadata["center_lat"]),
                                             float(metadata["center_lon"]), altitude)
                    estimate = geodetic_to_ecef(location.latitude_deg, location.longitude_deg, altitude)
                    satellite_error = float(np.linalg.norm(estimate - truth) / 1000)
                row_records.append({"query_id": row["query_id"], "lens": row["lens"],
                                    "lighting": row.get("lighting"), "class": row.get("class"),
                                    "season_name": row.get("season_name") or season_name(metadata["season"], float(metadata["center_lat"])),
                                    "backend": backend, "feature_limit": count,
                                    "night_method": method, "outcome": label_position_result(metadata, result),
                                    "error_km": error, "satellite_error_km": satellite_error,
                                    "estimated_lat": location.latitude_deg if location else np.nan,
                                    "estimated_lon": location.longitude_deg if location else np.nan,
                                    "keypoints": timings.get("keypoints", 0), "seconds": elapsed,
                                    "confidence": result.confidence_score,
                                    **{name: timings.get(name, 0.) for name in
                                       ("extract_seconds", "search_seconds", "verify_seconds")}})
        return row_records

    for count in feature_counts:
        cache = QueryCache(mode, "matching", {
            "backends": list(backends), "feature_count": count,
            "night_methods": list(night_methods), "shared": shared,
        }, source_signature)

        def evaluate_or_load(row):
            base = DATASET_PATHS[mode][2] / row["lens"] / str(row["query_id"])
            query_signature = path_signature(
                base.with_name(base.name + suffix)
                for suffix in ("_rgb.png", "_valid.png", ".json"))
            key = f"{row['query_id']}:{count}:{query_signature}"
            saved = cache.get(key)
            if saved is not None:
                return saved
            batch = evaluate_row(row, count)
            cache.put(key, batch)
            return batch

        with measured_stages(count):
            if workers == 1:
                for completed, row in enumerate(selected_rows, 1):
                    records.extend(evaluate_or_load(row))
                    if completed % 10 == 0 or completed == len(selected_rows):
                        print(f"Matching evaluation: {completed}/{len(selected_rows)} queries")
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    jobs = iter(selected_rows)
                    for completed, batch in enumerate(
                            pool.map(evaluate_or_load, jobs), 1):
                        records.extend(batch)
                        if completed % 10 == 0 or completed == len(selected_rows):
                            print(f"Matching evaluation: {completed}/{len(selected_rows)} queries")
    return pd.DataFrame(records)


def save_results(frame, name, mode):
    folder = Path(__file__).resolve().parent / "results" / mode
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)
    return path


def results_exist(name, mode):
    return (Path(__file__).resolve().parent / "results" / mode / f"{name}.csv").is_file()


def paired_comparison(results):
    """Exact McNemar test on paired correct/not-correct outcomes."""
    from scipy.stats import binomtest

    table = results.assign(correct=results.outcome.eq("correct fix")).pivot(
        index="query_id", columns="backend", values="correct").dropna()
    sift_only = int((table["sift"] & ~table["splg"]).sum())
    splg_only = int((table["splg"] & ~table["sift"]).sum())
    discordant = sift_only + splg_only
    return {"pairs": len(table), "sift_only_correct": sift_only, "splg_only_correct": splg_only,
            "exact_p": binomtest(sift_only, discordant, .5).pvalue if discordant else 1.}


def load_results(name, mode):
    return with_seasons(pd.read_csv(Path(__file__).resolve().parent / "results" / mode / f"{name}.csv"), mode)


def annotated(image, backend, mask=None, limit=1024):
    features = (fm.extract_sift(image, mask, config=fm.SIFTConfig(max_features=limit))
                if backend == "sift" else
                fm.extract_splg(image, mask, config=fm.SuperPointConfig(max_keypoints=limit)))
    output = image.copy()
    for x, y in features.points_xy:
        cv2.circle(output, (round(float(x)), round(float(y))), 2, (255, 70, 40), -1)
    return output


def example_pair(mode, feature_dir, row, backend):
    """Show the closest geographic reference even when matching fails."""
    query, mask, meta = fetch_test_query(row["query_id"], row["lens"], mode)
    refs = [r for r in read_reference_metadata(Path(feature_dir)).values() if r["lens"] == row["lens"]]
    distances = [float(km_between(meta["center_lat"], meta["center_lon"],
                                  r["center_lat"], r["center_lon"])) for r in refs]
    result = identify_position(query, Path(feature_dir), row["lens"], backend, mask)
    by_id = {r["reference_id"]: r for r in refs}
    reference = (by_id[result.matched_references[0]] if result.matched_references
                 else refs[int(np.argmin(distances))])
    image = fetch_reference_image(reference["reference_id"], reference["lens"], mode)
    return image, query, annotated(image, backend), annotated(query, backend, mask), reference["reference_id"]
