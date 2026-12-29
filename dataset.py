"""Plan datasets, access stored imagery, and manage database lifecycles."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import tempfile
import time
import uuid
import warnings
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from camera import CAMERA_MODEL, MIN_SUN_ELEV, camera_meta
from feature_database import build_feature_database, check_database_ready, _reference_features_current
from geometry import (
    CAMERA_FOCAL_LENGTH_MM,
    IMAGE_HEIGHT_PX as H,
    IMAGE_WIDTH_PX as W,
    MEAN_EARTH_RADIUS_KM,
    PIXEL_PITCH_MM,
    local_to_geo,
    local_xy_km,
    unit_vec,
)


ROOT = Path(__file__).resolve().parent
# The executable and notebooks share the existing experiment data store.
DATA_ROOT = ROOT / "experimentation" / "data"
MINI_DIR = DATA_ROOT / "mini"
FULL_DIR = DATA_ROOT / "full"
MINI_REFERENCE_ARCHIVE = MINI_DIR / "reference_images.zip"
FULL_REFERENCE_ARCHIVE = FULL_DIR / "reference_images.zip"
MINI_QUERY_DIR = MINI_DIR / "queries"
FULL_QUERY_DIR = FULL_DIR / "queries"
MINI_FEATURE_DATABASE = MINI_DIR / "feature_database"
FULL_FEATURE_DATABASE = FULL_DIR / "feature_database"
DATASET_PATHS = {
    "mini": (MINI_DIR, MINI_REFERENCE_ARCHIVE, MINI_QUERY_DIR, MINI_FEATURE_DATABASE),
    "full": (FULL_DIR, FULL_REFERENCE_ARCHIVE, FULL_QUERY_DIR, FULL_FEATURE_DATABASE),
}
BACKENDS = ("sift", "splg")
INDEX_SAMPLE_PER_REFERENCE = 500
INDEX_SEED = 0


# Dataset planning uses explicit mode settings so independent runs do not share state.
MODES = {
    "mini": {"region": (40, 50, -125, -110), "n_queries": {"land": 10, "coast": 10}},
    "full": {"region": None, "n_queries": {"land": 10, "coast": 10}},
}
REF_LENSES = tuple(CAMERA_FOCAL_LENGTH_MM)
REFERENCE_SCHEMA = 3
# Keep the original spatial plan when adding seasonal images to an existing archive.
REFERENCE_PLAN_SEED = 2
MIN_REFERENCE_PER_CLASS = 25
SEED = 0
REF_OVERLAP = 0.10
COVERAGE_SAMPLE_KM = 10
OCEAN_MAX_LAND, LAND_MIN_LAND = 0.02, 0.90
R_KM = MEAN_EARTH_RADIUS_KM
SEASONS = {
    "dec-feb": ("2023-12-01", "2024-03-01"),
    "mar-may": ("2024-03-01", "2024-06-01"),
    "jun-aug": ("2024-06-01", "2024-09-01"),
    "sep-nov": ("2024-09-01", "2024-12-01"),
}
SEASON_NAMES = ("spring", "summer", "fall", "winter")
NORTHERN_WINDOWS = dict(zip(SEASON_NAMES, ("mar-may", "jun-aug", "sep-nov", "dec-feb")))
SOUTHERN_WINDOWS = dict(zip(SEASON_NAMES, ("sep-nov", "dec-feb", "mar-may", "jun-aug")))
LIGHTING = {"day": (MIN_SUN_ELEV, 90), "sunset": (-6, MIN_SUN_ELEV), "night": (-90, -6)}
QUERY_POSE = {"max_rotation_deg": 2.0, "max_altitude_change": 0.02}
LENSES = {name: int(CAMERA_MODEL["altitude_km"] * 1000 * PIXEL_PITCH_MM / focal)
          for name, focal in CAMERA_FOCAL_LENGTH_MM.items()}

def season_window(name, lat):
    """Return the date window for a local season in the given hemisphere."""
    return (NORTHERN_WINDOWS if lat >= 0 else SOUTHERN_WINDOWS)[name]


def season_name(window, lat):
    """Translate a saved date window into its local season."""
    return next(name for name in SEASON_NAMES if season_window(name, lat) == window)


def ref_season(lat):
    return season_window("summer", lat)

# Land share of frame footprints centred at (lat0, lon0), sampled on an nx x ny grid.

# Return the fixed source, archive, query, and feature paths for one mode.
def _paths(mode: str) -> tuple[Path, Path, Path, Path]:
    try:
        return DATASET_PATHS[mode]
    except KeyError as exc:
        raise ValueError("Dataset mode must be 'mini' or 'full'") from exc


# Read source reference metadata and preserve each record's georeferencing fields.
def _read_reference_records(reference_dir: Path) -> list[dict]:
    index_path = reference_dir / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Reference image index is missing: {index_path}")
    records = []
    with index_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "lens" not in reader.fieldnames or "frame_id" not in reader.fieldnames:
            raise ValueError(f"Reference index needs lens and frame_id columns: {index_path}")
        for row in reader:
            reference_id = row["frame_id"]
            metadata_path = reference_dir / row["lens"] / f"{reference_id}.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"Reference metadata missing: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["reference_id"] = reference_id
            metadata["lens"] = row["lens"]
            records.append(metadata)
    if not records:
        raise ValueError(f"Reference index has no records: {index_path}")
    return records


# Read the reference table stored beside the backend feature folders.
def read_reference_metadata(feature_dir: Path) -> dict[str, dict]:
    rows_by_id = {}
    with (feature_dir / "metadata.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            metadata = json.loads(row["metadata_json"])
            metadata["reference_id"] = row["reference_id"]
            metadata["lens"] = row["lens"]
            rows_by_id[row["reference_id"]] = metadata
    return rows_by_id


# Read only indexed frames, excluding obsolete files retained in the archive.
def archive_reference_records(archive: zipfile.ZipFile) -> list[dict]:
    with archive.open("index.csv") as raw, io.TextIOWrapper(raw, encoding="utf-8") as stream:
        index = list(csv.DictReader(stream))
    rows = []
    for row in index:
        metadata = json.loads(archive.read(f"{row['lens']}/{row['frame_id']}.json"))
        rows.append(metadata)
    return rows


# Check whether the saved archive uses the reference format this code expects.
def _reference_archive_current(path: Path) -> bool:

    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read("reference_schema.json"))["version"] == REFERENCE_SCHEMA
    except (KeyError, ValueError, zipfile.BadZipFile):
        return False


def _reference_archive_version(path: Path):
    """Read the version before deciding whether an older archive can be extended."""
    if not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read("reference_schema.json")).get("version")
    except (KeyError, ValueError, zipfile.BadZipFile):
        return None


def _remove_install_backup(destination: Path, backup: Path) -> None:
    """Remove only the backup created beside this destination, if Windows permits it."""
    if (backup.parent.resolve() != destination.parent.resolve()
            or not backup.name.startswith(destination.name + ".backup-")
            or backup.is_symlink() or getattr(backup, "is_junction", lambda: False)()):
        warnings.warn(f"Leaving unexpected backup path in place: {backup}", RuntimeWarning)
        return
    for attempt in range(3):
        try:
            if backup.is_dir():
                shutil.rmtree(backup)
            else:
                backup.unlink()
            return
        except OSError as exc:
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
            else:
                warnings.warn(f"Installation succeeded, but the old backup could not be removed: "
                              f"{backup} ({exc}). It can be removed after the lock is released.",
                              RuntimeWarning)


def _install_paths(pairs: list[tuple[Path, Path]]) -> None:
    """Replace completed artifacts, restoring originals if a rename fails."""
    backups = []
    installed = []
    try:
        for source, destination in pairs:
            backup = None
            if destination.exists():
                backup = destination.with_name(destination.name + ".backup-" + uuid.uuid4().hex)
                os.replace(destination, backup)
            backups.append((destination, backup))
            os.replace(source, destination)
            installed.append(destination)
    except OSError:
        for destination, backup in reversed(backups):
            if destination in installed:
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()
            if backup is not None:
                os.replace(backup, destination)
        raise
    for destination, backup in backups:
        if backup is not None:
            _remove_install_backup(destination, backup)


def _build_from_references(reference_dir: Path, feature_dir: Path, workers: int) -> None:
    build_feature_database(reference_dir, feature_dir, workers=workers)
    (feature_dir / "REFERENCE_SCHEMA").write_text(str(REFERENCE_SCHEMA), encoding="utf-8")
    (feature_dir / "READY").write_text("ready\n", encoding="utf-8")


def ensure_feature_database(mode: str, workers: int = 1) -> Path:
    """Reuse a current database or build a replacement before installing it."""
    data_dir, archive, _, features = _paths(mode)
    data_dir.mkdir(parents=True, exist_ok=True)
    if check_database_ready(features) and _reference_features_current(features) and _reference_archive_current(archive):
        return features
    with tempfile.TemporaryDirectory(prefix="build-", dir=data_dir) as temporary:
        stage = Path(temporary)
        pairs = []
        if _reference_archive_current(archive):
            references = stage / "reference"
            with zipfile.ZipFile(archive) as source:
                source.extractall(references)
        else:
            from earth_engine_api import download_reference_images

            # The previous archive contains summer frames with the same IDs.
            # Stage them first so only the missing winter frames are fetched.
            if _reference_archive_version(archive) == 2:
                with zipfile.ZipFile(archive) as source:
                    source.extractall(stage / "reference")
            download_reference_images(mode, data_dir=stage)
            references = stage / "reference"
            new_archive = stage / archive.name
            archive_folder(references, new_archive)
            pairs.extend([(references, data_dir / "reference"), (new_archive, archive)])
        built = stage / "feature_database"
        _build_from_references(references, built, workers)
        pairs.append((built, features))
        _install_paths(pairs)
    return features


# Ensure the optional stored testing-query set exists for notebook experiments.
def ensure_test_queries(mode: str) -> Path:
    data_dir, _, queries, _ = _paths(mode)
    index = queries / "index.csv"
    if not _query_index_seasonal(index):
        from earth_engine_api import download_queries

        download_queries(mode)
    if not _query_index_seasonal(index):
        raise FileNotFoundError(f"Seasonal testing-query index was not created: {index}")
    return queries


def _query_index_seasonal(index: Path) -> bool:
    """Older indexes lack the local season needed for seasonal evaluation."""
    if not index.is_file():
        return False
    with index.open(newline="", encoding="utf-8") as stream:
        return "season_name" in (csv.DictReader(stream).fieldnames or ())


def refetch_dataset(mode: str) -> Path:
    """Fetch and build replacements before replacing the existing dataset."""
    from earth_engine_api import download_reference_images, download_queries

    data_dir, archive, queries, features = _paths(mode)
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="refetch-", dir=data_dir) as temporary:
        stage = Path(temporary)
        download_reference_images(mode, data_dir=stage)
        download_queries(mode, data_dir=stage)
        archive_folder(stage / "reference", stage / archive.name)
        _build_from_references(stage / "reference", stage / "feature_database", 1)
        _install_paths([
            (stage / "reference", data_dir / "reference"),
            (stage / archive.name, archive),
            (stage / "queries", queries),
            (stage / "feature_database", features),
        ])
    return features


def archive_folder(source_dir: Path, archive_path: Path) -> None:
    """Zip a folder using paths relative to its root."""
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_name(archive_path.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(source_dir.rglob("*")):
                if path.is_file() and path not in (archive_path, temporary):
                    archive.write(path, path.relative_to(source_dir))
        os.replace(temporary, archive_path)
    finally:
        temporary.unlink(missing_ok=True)


# Load one saved test query with its pixels, mask, and metadata.
def read_query_index(mode: str) -> list[dict]:
    """Read the current query index."""
    query_dir = _paths(mode)[2]
    with (query_dir / "index.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def fetch_test_query(query_id: str, camera: str, mode: str) -> tuple[np.ndarray, np.ndarray, dict]:
    _, _, query_dir, _ = _paths(mode)
    base = query_dir / camera / query_id
    metadata_path = base.with_name(base.name + ".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    bgr = cv2.imread(str(base.with_name(base.name + "_rgb.png")), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(base.with_name(base.name + "_valid.png")), cv2.IMREAD_GRAYSCALE)
    if bgr is None or mask is None:
        raise FileNotFoundError(f"Test query image or mask missing: {camera}/{query_id}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mask, metadata


# Load one archived reference image for notebook review without unpacking the archive.
def fetch_reference_image(reference_id: str, camera: str, mode: str) -> np.ndarray:
    _, archive_path, _, _ = _paths(mode)
    member = f"{camera}/{reference_id}_rgb.png"
    with zipfile.ZipFile(archive_path) as archive:
        image_bytes = np.frombuffer(archive.read(member), dtype=np.uint8)
    bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Could not decode archived reference image {member}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def footprint_land_fraction(lat0, lon0, gsd, nx=41, ny=31, chunk=2000):
    """Land share of frame footprints centred at (lat0, lon0), sampled on an nx x ny grid."""
    from global_land_mask import globe

    w, h = W * gsd / 1000, H * gsd / 1000
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(h / 2, -h / 2, ny))
    lat0, lon0 = np.atleast_1d(np.asarray(lat0, float)), np.atleast_1d(np.asarray(lon0, float))
    out = np.empty(len(lat0))
    for s in range(0, len(lat0), chunk):
        la, lo = local_to_geo(lat0[s:s + chunk, None, None], lon0[s:s + chunk, None, None], x, y)
        out[s:s + chunk] = globe.is_land(la, lo).mean(axis=(1, 2))
    return out

# surface class.
def surface_class(land_frac):
    return "ocean" if land_frac < OCEAN_MAX_LAND else "land" if land_frac > LAND_MIN_LAND else "coast"

# in region.
def in_region(lat, lon, region=None):
    if region is None:
        return np.ones(np.shape(lat), bool)
    la0, la1, lo0, lo1 = region
    return (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)

# Points spread uniformly over the sphere (or over `region`, by default REF_REGION when it is set).
def random_points(n, rng, region=None):
    """Sample uniformly over the sphere or within the supplied region."""
    la0, la1, lo0, lo1 = region if region is not None else (-90, 90, -180, 180)
    lat = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(la0)), np.sin(np.radians(la1)), n)))
    return lat, rng.uniform(lo0, lo1, n)

# Nearly evenly spaced points covering the whole sphere.
def fibonacci_points(spacing_km):
    """Nearly evenly spaced points covering the whole sphere."""
    n = int(4 * np.pi * R_KM ** 2 / spacing_km ** 2)
    i = np.arange(n) + 0.5
    lat = np.degrees(np.arcsin(1 - 2 * i / n))
    lon = (np.degrees(np.pi * (1 + 5 ** 0.5) * i) + 180) % 360 - 180
    return lat, lon

# Approximate sun elevation and azimuth (degrees; azimuth clockwise from north).
def sun_position(lat, lon, times):
    """Approximate sun elevation and azimuth (degrees; azimuth clockwise from north)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    doy = np.array([t.timetuple().tm_yday for t in times])
    hr = np.array([t.hour + t.minute / 60 + t.second / 3600 for t in times])
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    cz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    elev = 90 - np.degrees(np.arccos(np.clip(cz, -1, 1)))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi))) + 180
    return elev, az % 360

# A random time in the season when the sun's elevation at (lat, lon) is inside elev_range, or None.
def pick_capture_time(lat, lon, season, elev_range, rng, tries=10):
    """A random time in the season when the sun's elevation at (lat, lon) is inside elev_range, or None."""
    start, end = (datetime.fromisoformat(s).replace(tzinfo=timezone.utc) for s in SEASONS[season])
    for _ in range(tries):
        # try a random day, check the sun every 10 minutes, and pick one of the times that fits
        day = start + timedelta(days=int(rng.integers((end - start).days)))
        times = [day + timedelta(minutes=10 * k) for k in range(144)]
        elev, az = sun_position(np.full(144, lat), np.full(144, lon), times)
        ok = np.flatnonzero((elev >= elev_range[0]) & (elev < elev_range[1]))
        if len(ok):
            k = int(rng.choice(ok))
            return times[k], float(elev[k]), float(az[k])
    return None

# Rows of frames from pole to pole, with columns spaced for each row's equatorward edge.
def frame_layout(gsd):
    """Rows of frames from pole to pole, with columns spaced for each row's equatorward edge."""
    w, h = W * gsd / 1000 * (1 - REF_OVERLAP), H * gsd / 1000 * (1 - REF_OVERLAP)   # step between frames, km
    dlat = np.degrees(h / R_KM)
    lats, lons = [], []
    for lat in np.arange(-90 + dlat / 2, 90, dlat):
        # rows near the poles are shorter, so they need fewer frames to go around the globe
        edge = max(abs(lat) - dlat / 2, 0.0)
        n = max(1, math.ceil(2 * np.pi * R_KM * np.cos(np.radians(edge)) / w))
        lats += [lat] * n
        lons += list(-180 + (np.arange(n) + 0.5) * 360 / n)
    return np.array(lats), np.array(lons)

# (point index, frame index) pairs where a point lies inside a frame (footprint shrunk by `margin`).
def frames_containing(flat, flon, gsd, lat, lon, margin=0.98, chunk=200_000):
    """(point index, frame index) pairs where a point lies inside a frame (footprint shrunk by `margin`)."""
    hw, hh = W * gsd / 2000 * margin, H * gsd / 2000 * margin
    tree = cKDTree(unit_vec(flat, flon))       # fast "which frame centres are near this point" lookup
    pis, fis = [], []
    for s in range(0, len(lat), chunk):
        # candidate frames: centres within half a frame diagonal of the point
        cand = tree.query_ball_point(unit_vec(lat[s:s + chunk], lon[s:s + chunk]), np.hypot(hw, hh) / R_KM)
        n = np.fromiter((len(c) for c in cand), int, len(cand))
        if not n.sum():
            continue
        pi = np.repeat(np.arange(s, s + len(cand)), n)
        fi = np.fromiter((f for c in cand for f in c), int, n.sum())
        # exact test: is the point inside the frame's rectangle?
        x, y = local_xy_km(flat[fi], flon[fi], lat[pi], lon[pi])
        keep = (np.abs(x) <= hw) & (np.abs(y) <= hh)
        pis.append(pi[keep]); fis.append(fi[keep])
    if not pis:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(pis), np.concatenate(fis)

# Evenly spaced land points (every COVERAGE_SAMPLE_KM) inside REF_REGION, used to place and check frames.
def land_points(mode, spacing_km=COVERAGE_SAMPLE_KM):
    """Evenly spaced land points (every COVERAGE_SAMPLE_KM) inside REF_REGION, used to place and check frames."""
    try:
        from global_land_mask import globe
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install global-land-mask to generate the global reference-frame layout") from exc
    lat, lon = fibonacci_points(spacing_km)
    keep = in_region(lat, lon, MODES[mode]["region"])
    lat, lon = lat[keep], lon[keep]
    keep = globe.is_land(lat, lon)
    return lat[keep], lon[keep]

# Reference frames covering the sampled land points for one lens.
def build_tiles(lens, lat, lon):
    """Place reference frames over the supplied land points."""
    gsd = LENSES[lens]
    flat, flon = frame_layout(gsd)
    pi, _ = frames_containing(flat, flon, gsd, lat, lon)
    covered = np.zeros(len(lat), bool)
    covered[pi] = True
    # near the poles the corners of neighbouring rows leave small gaps: add frames centred on uncovered points
    gap, extra = np.flatnonzero(~covered), []
    while len(gap):
        i = gap[0]
        extra.append((lat[i], lon[i]))
        inside, _ = frames_containing(lat[[i]], lon[[i]], gsd, lat[gap], lon[gap])
        gap = np.delete(gap, inside)
    if extra:
        flat, flon = np.r_[flat, [e[0] for e in extra]], np.r_[flon, [e[1] for e in extra]]
    pi, fi = frames_containing(flat, flon, gsd, lat, lon)
    land = np.unique(fi)                       # every frame that contains at least one land point

    idx = land
    tiles = pd.DataFrame({"lens": lens, "center_lat": flat[idx], "center_lon": flon[idx]})
    # IDs come from the frame centre, so they stay the same across reruns and modes
    tiles.insert(0, "frame_id", [f"{lens[0]}_{a:+06.2f}_{b:+07.2f}" for a, b in zip(tiles.center_lat, tiles.center_lon)])
    tiles["land_frac"] = footprint_land_fraction(tiles.center_lat.values, tiles.center_lon.values, gsd)
    tiles["class"] = [surface_class(f) for f in tiles.land_frac]
    stats = {"lens": lens, "land_points": len(lat), "uncovered_points": len(lat) - len(np.unique(pi)),
             "frames": len(tiles), "gap_fill_frames": len(extra),
             "frame_km": f"{W * gsd / 1000:.0f} x {H * gsd / 1000:.0f}"}
    return tiles, stats


def reference_plan(lens, lat, lon, mode):
    """Pair daylight and VIIRS night references, supplementing rare land classes."""
    tiles, report = build_tiles(lens, lat, lon)
    # Every base tile contains a sampled land point.
    # Keep coastal slivers that fall below the usual 2% ocean threshold.
    tiles = tiles.copy()
    tiles.loc[tiles["class"] == "ocean", "class"] = "coast"
    rows = tiles.to_dict("records")
    rng = np.random.default_rng([SEED, REF_LENSES.index(lens), REFERENCE_PLAN_SEED])
    gsd = LENSES[lens]
    # Keep supplemental centers distinct and spread within each class.
    separation_km = min(W, H) * gsd / 1000 * 0.15
    ids = {r["frame_id"] for r in rows}
    for cls in ("land", "coast"):
        selected = [r for r in rows if r["class"] == cls]
        for _ in range(30):
            if len(selected) >= MIN_REFERENCE_PER_CLASS:
                break
            la, lo = random_points(200, rng, MODES[mode]["region"])
            fractions = footprint_land_fraction(la, lo, gsd)
            for a, b, frac in zip(la, lo, fractions):
                if surface_class(frac) != cls:
                    continue
                fid = f"{lens[0]}_extra_{a:+07.3f}_{b:+08.3f}"
                if fid in ids or any(math.hypot(*local_xy_km(a, b, r["center_lat"], r["center_lon"])) < separation_km
                                     for r in selected):
                    continue
                row = {"lens": lens, "frame_id": fid, "center_lat": float(a), "center_lon": float(b),
                       "land_frac": float(frac), "class": cls}
                rows.append(row)
                selected.append(row)
                ids.add(fid)
                if len(selected) >= MIN_REFERENCE_PER_CLASS:
                    break
        if len(selected) < MIN_REFERENCE_PER_CLASS:
            raise RuntimeError(f"Only {len(selected)} {lens} {cls} frames fit the region. "
                               "Expand the region or reduce the minimum spacing.")
    paired = [{**row, "lighting": "day", "season": ref_season(row["center_lat"])} for row in rows]
    night_rows = []
    for cls in ("land", "coast"):
        candidates = [r for r in rows if r["class"] == cls]
        vectors = unit_vec(np.asarray([r["center_lat"] for r in candidates]),
                           np.asarray([r["center_lon"] for r in candidates]))
        # Spread the night sample geographically without downloading the whole globe again.
        chosen = [int(rng.integers(len(candidates)))]
        distance = np.linalg.norm(vectors - vectors[chosen[0]], axis=1)
        while len(chosen) < MIN_REFERENCE_PER_CLASS:
            distance[chosen] = -1
            index = int(np.argmax(distance))
            chosen.append(index)
            distance = np.minimum(distance, np.linalg.norm(vectors - vectors[index], axis=1))
        for index in chosen:
            row = candidates[index]
            night_rows.append({**row, "frame_id": row["frame_id"] + "_night", "lighting": "night",
                               "season": ref_season(row["center_lat"])})
    paired.extend(night_rows)
    # Preserve the summer IDs so existing downloads can be reused. Winter uses
    # the same footprints and night sample for a direct seasonal comparison.
    paired.extend([{**row, "frame_id": row["frame_id"] + "_winter",
                    "season": season_window("winter", row["center_lat"])} for row in paired])
    # Report coverage of the retained land/coast frames after removing ocean frames.
    centers_lat = np.asarray([r["center_lat"] for r in rows])
    centers_lon = np.asarray([r["center_lon"] for r in rows])
    pi, _ = frames_containing(centers_lat, centers_lon, gsd, lat, lon)
    report.update(frames=len(rows), uncovered_points=len(lat)-len(np.unique(pi)),
                  day_frames=2 * len(rows), night_frames=2 * len(night_rows))
    return pd.DataFrame(paired), report

# Random query locations per lighting and surface class, each with a capture time giving that lighting.
def sample_queries(lens, rng, mode, existing=()):
    """Sample each season, lighting and surface combination, reusing saved queries."""
    config = MODES[mode]
    ref_region = config["region"]
    gsd = LENSES[lens]
    hw, hh = W * gsd / 2000, H * gsd / 2000
    rows = []
    saved = sorted(existing, key=lambda row: row["query_id"])
    used = {row["query_id"] for row in saved}
    for season_label in SEASON_NAMES:
        for lighting, elev_range in LIGHTING.items():
            for cls in ("land", "coast"):
                n = config["n_queries"].get(cls, 0)
                matches = [row for row in saved if row.get("lens") == lens
                           and row.get("lighting") == lighting and row.get("class") == cls
                           and row.get("season") in SEASONS
                           and season_name(row["season"], row["center_lat"]) == season_label][:n]
                rows.extend({**row, "season_name": season_label} for row in matches)
                got = len(matches)
                for _ in range(500 * n):
                    if got == n:
                        break
                    lat, lon = (float(v[0]) for v in random_points(1, rng, ref_region))
                    # Keep the entire photo inside the reference region.
                    clat, clon = local_to_geo(lat, lon, np.array([-hw, hw, hw, -hw]), np.array([hh, hh, -hh, -hh]))
                    if not in_region(clat, clon, ref_region).all():
                        continue
                    frac = float(footprint_land_fraction(lat, lon, gsd)[0])
                    if surface_class(frac) != cls:
                        continue
                    query_id = f"{lens[0]}q_{lat:+07.3f}_{lon:+08.3f}_{season_label}"
                    if query_id in used:
                        continue
                    season = season_window(season_label, lat)
                    capture = pick_capture_time(lat, lon, season, elev_range, rng)
                    if capture is None:
                        continue
                    # Simulate the small pose errors left after north-up correction.
                    meta = camera_meta(lens, lat, lon, rng.uniform(-1, 1) * QUERY_POSE["max_rotation_deg"],
                                       rng.uniform(-1, 1) * QUERY_POSE["max_altitude_change"])
                    meta.update({"query_id": query_id, "set": "query", "lens": lens,
                                 "class": cls, "land_frac": round(frac, 4), "lighting": lighting,
                                 "season": season, "season_name": season_label,
                                 "capture_time": capture[0].isoformat(), "sun_elev": round(capture[1], 1),
                                 "sun_az": round(capture[2], 1)})
                    rows.append(meta)
                    used.add(query_id)
                    got += 1
                if got < n:
                    print(f"  {lens} {season_label} {lighting} {cls}: only found {got} of {n} locations")
    return rows

