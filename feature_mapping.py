"""Explicit feature extraction and geometric matching backends."""

from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
from threading import local
import tempfile
from geometry import km_between, unit_vec
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

FeatureBackendName = Literal["sift", "splg"]


@dataclass(frozen=True)
class FeatureSet:
    points_xy: NDArray[np.float32]
    descriptors: NDArray
    backend: FeatureBackendName
    image_size_xy: tuple[int, int]
    scores: NDArray[np.float32] | None = None

    # Validate feature array dimensions and backend metadata.
    def __post_init__(self) -> None:
        points = np.asarray(self.points_xy, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Feature points must have shape (n, 2)")
        descriptors = np.asarray(self.descriptors)
        if descriptors.ndim != 2 or len(descriptors) != len(points):
            raise ValueError("Feature descriptors must have shape (n, d)")
        if self.backend not in ("sift", "splg"):
            raise ValueError(f"Unsupported feature backend {self.backend!r}")
        if len(self.image_size_xy) != 2 or min(self.image_size_xy) <= 0:
            raise ValueError("Image size must be positive (width, height)")
        if self.scores is not None and np.asarray(self.scores).shape != (len(points),):
            raise ValueError("Feature scores must have one value per keypoint")
        object.__setattr__(self, "points_xy", points)
        object.__setattr__(self, "descriptors", descriptors)


@dataclass(frozen=True)
class MatchResult:
    good_match_count: int
    inlier_count: int
    inlier_mask: NDArray[np.bool_]
    transform_3x3: NDArray[np.float64] | None
    reprojection_error_px: float | None


@dataclass(frozen=True)
class SIFTConfig:
    max_features: int = 4000
    clahe_clip_limit: float = 2.0
    ratio_threshold: float = 0.8
    ransac_reprojection_px: float = 3.0
    scale_range: tuple[float, float] = (0.9, 1.1)
    max_rotation_deg: float = 15.0

    def __post_init__(self):
        if (self.max_features < 1 or self.clahe_clip_limit <= 0
                or not 0 < self.ratio_threshold < 1 or self.ransac_reprojection_px <= 0
                or not 0 < self.scale_range[0] < self.scale_range[1] or self.max_rotation_deg <= 0):
            raise ValueError("SIFT feature, contrast, ratio, scale, and rotation limits must be valid")


@dataclass(frozen=True)
class SuperPointConfig:
    max_keypoints: int = 1024
    device: str | None = None


@dataclass(frozen=True)
class VerifiedReferenceMatch:
    reference_id: str
    good_match_count: int
    inlier_count: int
    transform_3x3: NDArray[np.float64] | None
    reprojection_error_px: float | None


# Convert an RGB uint8 image to grayscale.
def _gray(image_rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image")
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


# Extract SIFT features from an RGB image.
def extract_sift(
    image_rgb: NDArray[np.uint8],
    valid_mask: NDArray[np.uint8] | None = None,
    *,
    config: SIFTConfig = SIFTConfig(),
) -> FeatureSet:
    gray = _gray(image_rgb)
    mask = None if valid_mask is None else np.asarray(valid_mask, dtype=np.uint8)
    if mask is not None and mask.shape != gray.shape:
        raise ValueError("Valid mask must match the image dimensions")
    gray = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit, tileGridSize=(8, 8)).apply(gray)
    detector = cv2.SIFT_create(nfeatures=config.max_features)
    keypoints, descriptors = detector.detectAndCompute(gray, mask)
    points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32).reshape(-1, 2)
    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.uint8)
    else:
        descriptors = np.clip(np.rint(descriptors), 0, 255).astype(np.uint8)
    height, width = gray.shape
    return FeatureSet(points, descriptors, "sift", (width, height))


_models = local()


def _search_cache():
    """Return this thread's small cache of ready descriptor indexes."""
    if not hasattr(_models, "search_indexes"):
        _models.search_indexes = OrderedDict()
    return _models.search_indexes


def _reference_feature_cache():
    """Return this thread's bounded cache of decoded reference feature files."""
    if not hasattr(_models, "reference_features"):
        _models.reference_features = OrderedDict()
    return _models.reference_features


def _extract_query_features(image, mask, backend, config):
    """Reuse query descriptors across experiments when pixels and settings match."""
    image = np.ascontiguousarray(image)
    mask_bytes = b"" if mask is None else np.ascontiguousarray(mask).tobytes()
    digest = hashlib.sha256()
    digest.update(image.tobytes())
    digest.update(mask_bytes)
    digest.update(backend.encode("ascii"))
    digest.update(repr(config).encode("utf-8"))
    digest.update(b"query-feature-cache-v1")
    path = (Path(__file__).resolve().parent / "experimentation" / "results" /
            "query_features" / backend / f"{digest.hexdigest()}.npz")
    if path.is_file():
        with np.load(path) as saved:
            return FeatureSet(np.asarray(saved["points"], np.float32),
                              np.asarray(saved["descriptors"]), backend,
                              tuple(int(value) for value in saved["image_size_xy"]),
                              np.asarray(saved["scores"], np.float32)
                              if "scores" in saved else None)
    features = (extract_sift(image, mask, config=config) if backend == "sift"
                else extract_splg(image, mask, config=config))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            values = {"points": features.points_xy, "descriptors": features.descriptors,
                      "image_size_xy": features.image_size_xy}
            if features.scores is not None:
                values["scores"] = features.scores
            np.savez_compressed(stream, **values)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return features


def _load_reference_feature(path: Path, backend: FeatureBackendName) -> FeatureSet:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cache = _reference_feature_cache()
    features = cache.get(key)
    if features is None:
        with np.load(path) as data:
            features = FeatureSet(
                np.asarray(data["points"], np.float32), np.asarray(data["descriptors"]),
                backend, tuple(data["image_size_xy"]),
                np.asarray(data["scores"], np.float32) if "scores" in data else None,
            )
        cache[key] = features
        while len(cache) > 128:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return features


def _superpoint(max_keypoints: int, device: str):
    from lightglue import SuperPoint

    if not hasattr(_models, "extractors"):
        _models.extractors = {}
    key = (max_keypoints, device)
    if key not in _models.extractors:
        _models.extractors[key] = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
    return _models.extractors[key]


# Extract SuperPoint features using the optional model backend.
def extract_splg(
    image_rgb: NDArray[np.uint8],
    valid_mask: NDArray[np.uint8] | None = None,
    *,
    config: SuperPointConfig = SuperPointConfig(),
) -> FeatureSet:
    if config.max_keypoints < 1:
        raise ValueError("max_keypoints must be positive")
    try:
        import torch
        from lightglue.utils import numpy_image_to_torch
    except ImportError as exc:
        raise ImportError(
            "SuperPoint/LightGlue requires the optional 'lightglue' and 'torch' packages"
        ) from exc
    image = np.asarray(image_rgb)
    gray = _gray(image)
    if valid_mask is not None and np.asarray(valid_mask).shape != gray.shape:
        raise ValueError("Valid mask must match the image dimensions")
    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    extractor = _superpoint(config.max_keypoints, device)
    tensor = numpy_image_to_torch(image).to(device)
    with torch.inference_mode():
        output = extractor.extract(tensor)
    points = output["keypoints"][0].detach().cpu().numpy().astype(np.float32)
    descriptors = output["descriptors"][0].detach().cpu().numpy().astype(np.float32)
    scores = output["keypoint_scores"][0].detach().cpu().numpy().astype(np.float32)
    if valid_mask is not None:
        mask = np.asarray(valid_mask) > 0
        x = np.clip(points[:, 0].astype(int), 0, mask.shape[1] - 1)
        y = np.clip(points[:, 1].astype(int), 0, mask.shape[0] - 1)
        valid = mask[y, x]
        points, descriptors, scores = points[valid], descriptors[valid], scores[valid]
    height, width = gray.shape
    return FeatureSet(points, descriptors, "splg", (width, height), scores)


# Match SIFT descriptors and estimate a robust image transform.
def _match_sift_features(
    query: FeatureSet,
    reference: FeatureSet,
    *,
    config: SIFTConfig = SIFTConfig(),
) -> MatchResult:
    if query.backend != "sift" or reference.backend != "sift":
        raise ValueError("SIFT matching requires SIFT features on both sides")
    if query.descriptors.shape[1:] != reference.descriptors.shape[1:]:
        raise ValueError("Query and reference SIFT descriptor dimensions differ")
    empty = np.zeros(0, dtype=np.bool_)
    if len(query.descriptors) < 2 or len(reference.descriptors) < 2:
        return MatchResult(0, 0, empty, None, None)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(
        np.asarray(query.descriptors, np.float32),
        np.asarray(reference.descriptors, np.float32),
        k=2,
    )
    good = [first for pair in pairs if len(pair) == 2
            for first, second in [pair] if first.distance < config.ratio_threshold * second.distance]
    if len(good) < 4:
        return MatchResult(len(good), 0, np.zeros(len(good), dtype=np.bool_), None, None)
    query_points = np.asarray([query.points_xy[item.queryIdx] for item in good], np.float32)
    reference_points = np.asarray([reference.points_xy[item.trainIdx] for item in good], np.float32)
    return _estimate_transform(query_points, reference_points, config.ransac_reprojection_px,
                               scale_range=config.scale_range, max_rotation=config.max_rotation_deg)


def _estimate_transform(query_points, reference_points, threshold, *, scale_range=None, max_rotation=None):
    """Fit a partial affine transform and measure its inlier error."""
    count = len(query_points)
    affine, mask = cv2.estimateAffinePartial2D(
        query_points, reference_points, method=cv2.RANSAC, ransacReprojThreshold=threshold)
    transform = None
    if affine is not None:
        scale = float(np.hypot(affine[0, 0], affine[1, 0]))
        rotation = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))
        if (scale_range is None or scale_range[0] < scale < scale_range[1]) and (
                max_rotation is None or abs(rotation) < max_rotation):
            transform = np.vstack((affine, [0.0, 0.0, 1.0]))
    inliers = np.zeros(count, dtype=bool) if mask is None else mask.ravel().astype(bool)
    if transform is None:
        inliers[:] = False
    error = None
    if transform is not None and inliers.any():
        projected = cv2.perspectiveTransform(query_points[:, None, :], transform)[:, 0, :]
        error = float(np.mean(np.linalg.norm(projected[inliers] - reference_points[inliers], axis=1)))
    return MatchResult(count, int(inliers.sum()), inliers, transform, error)


class LightGlueMatcher:
    # Create a LightGlue matcher on the selected device.
    def __init__(self, *, device: str | None = None) -> None:
        try:
            import torch
            from lightglue import LightGlue
        except ImportError as exc:
            raise ImportError(
                "SuperPoint/LightGlue requires the optional 'lightglue' and 'torch' packages"
            ) from exc
        self._torch = torch
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._matcher = LightGlue(features="superpoint").eval().to(self._device)

    # Match two SuperPoint feature sets and estimate their geometric transform.
    def match(self, query: FeatureSet, reference: FeatureSet) -> MatchResult:
        if query.backend != "splg" or reference.backend != "splg":
            raise ValueError("LightGlue requires SuperPoint features on both sides")
        from lightglue.utils import rbd

        query_data = {
            "keypoints": self._torch.from_numpy(query.points_xy[None]).to(self._device),
            "descriptors": self._torch.from_numpy(query.descriptors[None]).to(self._device),
            "image_size": self._torch.tensor(query.image_size_xy, device=self._device)[None],
        }
        reference_data = {
            "keypoints": self._torch.from_numpy(reference.points_xy[None]).to(self._device),
            "descriptors": self._torch.from_numpy(reference.descriptors[None]).to(self._device),
            "image_size": self._torch.tensor(reference.image_size_xy, device=self._device)[None],
        }
        with self._torch.inference_mode():
            matches = rbd(self._matcher({"image0": query_data, "image1": reference_data}))
        pairs = matches["matches"].detach().cpu().numpy()
        if len(pairs) < 4:
            return MatchResult(len(pairs), 0, np.zeros(len(pairs), bool), None, None)
        query_points = query.points_xy[pairs[:, 0]]
        reference_points = reference.points_xy[pairs[:, 1]]
        return _estimate_transform(query_points, reference_points, 3.0)


def _lightglue_matcher() -> LightGlueMatcher:
    if not hasattr(_models, "matcher"):
        _models.matcher = LightGlueMatcher()
    return _models.matcher


# Load the feature metadata needed to map search-index owners to reference IDs.
def _feature_metadata(feature_dir: Path, camera: str) -> dict[str, dict]:
    from dataset import read_reference_metadata

    return {reference_id: row for reference_id, row in read_reference_metadata(feature_dir).items()
            if row.get("lens") == camera}


# Rank reference IDs by descriptor votes in a backend-specific index.
def _shortlist_reference_ids(
    query_descriptors: NDArray,
    feature_dir: Path,
    camera: str,
    backend: FeatureBackendName,
    *,
    limit: int,
    allowed_ids: set[str] | None,
) -> list[str]:
    backend_folder = backend
    index_dir = feature_dir / backend_folder / camera
    index_path = index_dir / "index.npz"
    stat = index_path.stat()
    allowed_key = None if allowed_ids is None else tuple(sorted(allowed_ids))
    cache_key = (str(index_path.resolve()), stat.st_size, stat.st_mtime_ns, allowed_key)
    cache = _search_cache()
    cached = cache.get(cache_key)
    if cached is None:
        with np.load(index_path) as data:
            indexed = np.asarray(data["descriptors"], np.float32)
            owners = np.asarray(data["owners"], np.int32)
            reference_ids = np.asarray(data["reference_ids"]).astype(str)
        # Keep filtering semantics identical to the uncached search. The FLANN
        # object and its backing array stay together in this thread-local entry.
        if allowed_ids is not None:
            allowed_owners = np.asarray([name in allowed_ids for name in reference_ids], dtype=bool)
            keep = allowed_owners[owners]
            indexed, owners = indexed[keep], owners[keep]
        if not len(indexed):
            return []
        flann = cv2.flann_Index(indexed, dict(algorithm=1, trees=4))
        cached = (indexed, owners, reference_ids, flann)
        cache[cache_key] = cached
        while len(cache) > 8:
            cache.popitem(last=False)
    else:
        cache.move_to_end(cache_key)
    indexed, owners, reference_ids, flann = cached
    if not len(query_descriptors) or not len(indexed):
        return []
    k = min(2, len(indexed))
    neighbors, _ = flann.knnSearch(
        np.asarray(query_descriptors, np.float32), k, params={"checks": 64})
    neighbors = np.asarray(neighbors, dtype=np.int32)
    votes = np.bincount(owners[neighbors.reshape(-1)], minlength=len(reference_ids))
    ordered = sorted(range(len(reference_ids)), key=lambda i: (-int(votes[i]), str(reference_ids[i])))
    selected = [str(reference_ids[i]) for i in ordered if votes[i] > 0]
    return selected[:limit]


# Match one query image against the selected backend's image-free reference database.
def _match_database(
    query_image: NDArray[np.uint8],
    feature_dir: Path,
    camera: str,
    backend: FeatureBackendName,
    query_mask: NDArray[np.uint8] | None,
    rough_position: tuple[float, float] | None,
    prior_radius_km: float,
    limit: int,
    sift_config: SIFTConfig = SIFTConfig(),
    cache_query_features: bool = True,
) -> list[VerifiedReferenceMatch]:
    from geometry import km_between

    if limit < 1 or prior_radius_km < 0:
        raise ValueError("Candidate limit must be positive and prior radius non-negative")
    root = feature_dir
    extraction_config = sift_config if backend == "sift" else SuperPointConfig()
    features = (_extract_query_features(query_image, query_mask, backend, extraction_config)
                if cache_query_features else
                (extract_sift(query_image, query_mask, config=extraction_config)
                 if backend == "sift" else extract_splg(query_image, query_mask,
                                                        config=extraction_config)))
    metadata = _feature_metadata(root, camera)
    allowed = None
    if rough_position is not None:
        allowed = {
            reference_id for reference_id, row in metadata.items()
            if float(km_between(rough_position[0], rough_position[1],
                                float(row["center_lat"]), float(row["center_lon"]))) <= prior_radius_km
        }
    reference_ids = _shortlist_reference_ids(
        features.descriptors, root, camera, backend, limit=limit, allowed_ids=allowed)
    matcher = _lightglue_matcher() if backend == "splg" and reference_ids else None
    output = []
    for reference_id in reference_ids:
        backend_folder = backend
        feature_path = root / backend_folder / camera / f"{reference_id}.npz"
        reference = _load_reference_feature(feature_path, backend)
        if backend == "sift":
            result = _match_sift_features(features, reference, config=sift_config)
        else:
            assert matcher is not None
            result = matcher.match(features, reference)
        output.append(VerifiedReferenceMatch(
            reference_id, result.good_match_count, result.inlier_count,
            result.transform_3x3, result.reprojection_error_px))
    return output


# Run SIFT matching against a feature database and return verified reference matches.
def sift(
    query_image: NDArray[np.uint8],
    feature_dir: Path,
    camera: str,
    query_mask: NDArray[np.uint8] | None = None,
    rough_position: tuple[float, float] | None = None,
    prior_radius_km: float = 100.0,
    limit: int = 20,
    *,
    config: SIFTConfig = SIFTConfig(),
    cache_query_features: bool = True,
) -> list[VerifiedReferenceMatch]:
    return _match_database(query_image, feature_dir, camera, "sift", query_mask,
                           rough_position, prior_radius_km, limit, config,
                           cache_query_features)


# Run SuperPoint plus LightGlue matching against a feature database.
def splg(
    query_image: NDArray[np.uint8],
    feature_dir: Path,
    camera: str,
    query_mask: NDArray[np.uint8] | None = None,
    rough_position: tuple[float, float] | None = None,
    prior_radius_km: float = 100.0,
    limit: int = 20,
    *,
    cache_query_features: bool = True,
) -> list[VerifiedReferenceMatch]:
    return _match_database(query_image, feature_dir, camera, "splg", query_mask,
                           rough_position, prior_radius_km, limit,
                           cache_query_features=cache_query_features)




MIN_INLIERS = 30
MIN_RATIO = 2.0
SAME_PLACE_PX = 10.0

# Group nearby position hypotheses and combine independent reference evidence.
def cluster_places(candidates: list[dict]) -> list[dict]:
    groups: list[dict] = []
    for candidate in sorted(candidates, key=lambda row: (-row["inliers"], row["reference_id"])):
        metadata = candidate["metadata"]
        gsd_km = float(metadata.get("gsd_m", 1.0)) / 1000
        for group in groups:
            distance = float(km_between(
                candidate["latitude"], candidate["longitude"], group["latitude"], group["longitude"]))
            tolerance = SAME_PLACE_PX * max(gsd_km, group["gsd_km"])
            if distance <= tolerance:
                group["members"].append(candidate)
                locations = group["members"]
                weights = np.asarray([row["inliers"] for row in locations], float)
                vectors = np.asarray([
                    unit_vec(row["latitude"], row["longitude"]) for row in locations
                ])
                mean = np.sum(vectors * weights[:, None], axis=0)
                mean /= np.linalg.norm(mean)
                group["latitude"] = float(np.degrees(np.arcsin(mean[2])))
                group["longitude"] = float(np.degrees(np.arctan2(mean[1], mean[0])))
                group["score"] += candidate["inliers"]
                group["gsd_km"] = max(group["gsd_km"], gsd_km)
                break
        else:
            groups.append({
                "latitude": candidate["latitude"],
                "longitude": candidate["longitude"],
                "score": candidate["inliers"],
                "gsd_km": gsd_km,
                "members": [candidate],
            })
    return sorted(groups, key=lambda row: (-row["score"], row["latitude"], row["longitude"]))


# Reject weak or ambiguous position groups instead of returning a guess.
def confident_place(groups: list[dict], min_inliers: int = MIN_INLIERS,
                     min_ratio: float = MIN_RATIO) -> dict | None:
    if not groups:
        return None
    best = groups[0]
    runner_up = groups[1]["score"] if len(groups) > 1 else 0
    return best if best["score"] >= min_inliers and best["score"] >= min_ratio * max(runner_up, 1) else None


