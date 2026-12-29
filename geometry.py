"""Camera geometry, geodesy, and typed attitude operations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

ISS_PERIOD_MIN = 92.68
SLEW_MIN_PER_DEG = 12.0 / 90.0
MEAN_EARTH_RADIUS_KM = 6371.0
A_WGS = 6378137.0
B_WGS = 6356752.314245
E2 = 1.0 - (B_WGS / A_WGS) ** 2
IMAGE_WIDTH_PX = 2064
IMAGE_HEIGHT_PX = 1544
PIXEL_PITCH_MM = 3.45e-3
CAMERA_FOCAL_LENGTH_MM = {"FOUND": 8.0, "LOST": 16.0}
CAMERA_FOCAL_LENGTH_PX = {
    camera: focal / PIXEL_PITCH_MM for camera, focal in CAMERA_FOCAL_LENGTH_MM.items()
}

CAMERA_TO_BODY: dict[str, NDArray[np.float64]] = {
    "FOUND": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
    "LOST": np.eye(3),
}
BORESIGHTS: dict[str, NDArray[np.float64]] = {
    "FOUND": np.array([0.0, 1.0, 0.0]),
    "LOST": np.array([0.0, 0.0, 1.0]),
}


@dataclass(frozen=True)
class Attitude:
    """Normalized scalar-last quaternion rotating body coordinates into ECEF."""

    x: float
    y: float
    z: float
    w: float

    # Validate the values stored by this geographic type.
    def __post_init__(self) -> None:
        values = np.asarray((self.x, self.y, self.z, self.w), dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Attitude components must be finite")
        norm = float(np.linalg.norm(values))
        if norm <= 1e-12:
            raise ValueError("Attitude quaternion must be non-zero")
        normalized = values / norm
        for name, value in zip(("x", "y", "z", "w"), normalized):
            object.__setattr__(self, name, float(value))

    @classmethod
    # Normalize and validate scalar-last quaternion components.
    def from_xyzw(cls, values: Sequence[float]) -> Attitude:
        if len(values) != 4:
            raise ValueError("Attitude requires four x,y,z,w values")
        return cls(*(float(value) for value in values))

    # Return normalized quaternion components in x, y, z, w order.
    def as_xyzw(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.z, self.w


@dataclass(frozen=True)
class GroundLocation:
    latitude_deg: float
    longitude_deg: float

    # Validate the values stored by this geographic type.
    def __post_init__(self) -> None:
        if not math.isfinite(self.latitude_deg) or not -90 <= self.latitude_deg <= 90:
            raise ValueError("Ground latitude must be finite and within [-90, 90]")
        if not math.isfinite(self.longitude_deg) or not -180 <= self.longitude_deg <= 180:
            raise ValueError("Ground longitude must be finite and within [-180, 180]")


@dataclass(frozen=True)
class SatellitePosition:
    latitude_deg: float
    longitude_deg: float
    altitude_km: float

    # Validate the values stored by this geographic type.
    def __post_init__(self) -> None:
        GroundLocation(self.latitude_deg, self.longitude_deg)
        if not math.isfinite(self.altitude_km) or self.altitude_km < 0:
            raise ValueError("Satellite altitude must be finite and non-negative")


# Return a unit vector from a finite nonzero vector.
def normalize(vector: ArrayLike) -> NDArray[np.float64]:
    value = np.asarray(vector, dtype=float)
    magnitude = float(np.linalg.norm(value))
    if not np.isfinite(magnitude) or magnitude <= 1e-12:
        raise ValueError("Expected a finite, non-zero direction vector")
    return value / magnitude


# Return a normalized scalar-last quaternion.
def normalize_quaternion(quaternion: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(quaternion, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("Attitude quaternion must contain four finite x,y,z,w values")
    magnitude = float(np.linalg.norm(values))
    if magnitude <= 1e-12:
        raise ValueError("Attitude quaternion must be non-zero")
    return values / magnitude


# Hamilton product for scalar-last quaternions.
def quaternion_multiply(left: ArrayLike, right: ArrayLike) -> NDArray[np.float64]:
    lx, ly, lz, lw = normalize_quaternion(left)
    rx, ry, rz, rw = normalize_quaternion(right)
    return normalize_quaternion(np.array([
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ]))


# Rotate a vector with a scalar-last quaternion.
def quaternion_rotate(quaternion: ArrayLike, vector: ArrayLike) -> NDArray[np.float64]:
    x, y, z, w = normalize_quaternion(quaternion)
    qv = np.array([x, y, z])
    value = np.asarray(vector, dtype=float)
    return value + 2.0 * np.cross(qv, np.cross(qv, value) + w * value)


# Convert a rotation matrix to a scalar-last quaternion.
def quaternion_from_matrix(matrix: ArrayLike) -> NDArray[np.float64]:
    m = np.asarray(matrix, dtype=float)
    if m.shape != (3, 3) or not np.all(np.isfinite(m)):
        raise ValueError("Rotation matrix must be a finite 3 by 3 matrix")
    trace = float(np.trace(m))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / scale,
                      (m[0, 2] - m[2, 0]) / scale,
                      (m[1, 0] - m[0, 1]) / scale,
                      0.25 * scale])
    else:
        index = int(np.argmax(np.diag(m)))
        if index == 0:
            scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = np.array([0.25 * scale, (m[0, 1] + m[1, 0]) / scale,
                          (m[0, 2] + m[2, 0]) / scale, (m[2, 1] - m[1, 2]) / scale])
        elif index == 1:
            scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = np.array([(m[0, 1] + m[1, 0]) / scale, 0.25 * scale,
                          (m[1, 2] + m[2, 1]) / scale, (m[0, 2] - m[2, 0]) / scale])
        else:
            scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = np.array([(m[0, 2] + m[2, 0]) / scale,
                          (m[1, 2] + m[2, 1]) / scale, 0.25 * scale,
                          (m[1, 0] - m[0, 1]) / scale])
    return normalize_quaternion(q)


# Convert geodetic latitude, longitude, and height to ECEF metres.
def geodetic_to_ecef(
    latitude_deg: ArrayLike,
    longitude_deg: ArrayLike,
    height_m: ArrayLike = 0.0,
) -> NDArray[np.float64]:
    latitude, longitude, height = np.broadcast_arrays(
        np.radians(latitude_deg), np.radians(longitude_deg), height_m)
    prime_vertical = A_WGS / np.sqrt(1.0 - E2 * np.sin(latitude) ** 2)
    return np.stack([
        (prime_vertical + height) * np.cos(latitude) * np.cos(longitude),
        (prime_vertical + height) * np.cos(latitude) * np.sin(longitude),
        (prime_vertical * (1.0 - E2) + height) * np.sin(latitude),
    ], axis=-1)


# Convert geographic coordinates to unit-sphere vectors.
def unit_vec(latitude_deg: ArrayLike, longitude_deg: ArrayLike) -> NDArray[np.float64]:
    latitude = np.radians(latitude_deg)
    longitude = np.radians(longitude_deg)
    return np.stack([np.cos(latitude) * np.cos(longitude),
                     np.cos(latitude) * np.sin(longitude), np.sin(latitude)], axis=-1)


# Compute great-circle distances in kilometres.
def km_between(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
) -> NDArray[np.float64]:
    a = unit_vec(lat1, lon1)
    b = unit_vec(lat2, lon2)
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return MEAN_EARTH_RADIUS_KM * np.arctan2(cross, dot)


# Convert a geographic point to local east and north offsets.
def local_xy_km(
    latitude_origin: float,
    longitude_origin: float,
    latitude: ArrayLike,
    longitude: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lat0 = np.radians(latitude_origin)
    lat, lon = np.radians(latitude), np.radians(longitude)
    delta_lat = lat - lat0
    delta_lon = (lon - np.radians(longitude_origin) + math.pi) % (2 * math.pi) - math.pi
    haversine = (np.sin(delta_lat / 2) ** 2
                 + np.cos(lat0) * np.cos(lat) * np.sin(delta_lon / 2) ** 2)
    central_angle = 2 * np.arctan2(np.sqrt(np.clip(haversine, 0.0, 1.0)),
                                   np.sqrt(np.clip(1.0 - haversine, 0.0, 1.0)))
    bearing = np.arctan2(
        np.sin(delta_lon) * np.cos(lat),
        np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(delta_lon),
    )
    distance = MEAN_EARTH_RADIUS_KM * central_angle
    east = distance * np.sin(bearing)
    north = distance * np.cos(bearing)
    return east, north


# Convert local east and north offsets to geographic coordinates.
def local_to_geo(
    latitude_origin: float,
    longitude_origin: float,
    east_km: ArrayLike,
    north_km: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    east, north = np.broadcast_arrays(np.asarray(east_km), np.asarray(north_km))
    distance = np.hypot(east, north) / MEAN_EARTH_RADIUS_KM
    bearing = np.arctan2(east, north)
    latitude0 = np.radians(latitude_origin)
    latitude = np.arcsin(
        np.sin(latitude0) * np.cos(distance)
        + np.cos(latitude0) * np.sin(distance) * np.cos(bearing))
    longitude = np.radians(longitude_origin) + np.arctan2(
        np.sin(bearing) * np.sin(distance) * np.cos(latitude0),
        np.cos(distance) - np.sin(latitude0) * np.sin(latitude),
    )
    return np.degrees(latitude), (np.degrees(longitude) + 180.0) % 360.0 - 180.0


# Build the local azimuthal-equidistant CRS for a reference frame.
def frame_wkt(latitude: float, longitude: float) -> str:
    return (
        'PROJCS["frame",GEOGCS["WGS 84",DATUM["WGS_1984",'
        'SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433]],PROJECTION["Azimuthal_Equidistant"],'
        f'PARAMETER["latitude_of_center",{latitude:.8f}],'
        f'PARAMETER["longitude_of_center",{longitude:.8f}],'
        'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]'
    )


# Return cached CRS transformers for a north-up reference-frame projection.
@lru_cache(maxsize=4096)
def frame_crs(latitude: float, longitude: float):
    from pyproj import CRS, Transformer

    crs = CRS.from_wkt(frame_wkt(float(latitude), float(longitude)))
    return (
        Transformer.from_crs(crs, "EPSG:4326", always_xy=True),
        Transformer.from_crs("EPSG:4326", crs, always_xy=True),
    )


# Return ECEF satellite position and right, down, and boresight camera axes.
def camera_axes(metadata: dict) -> tuple[NDArray[np.float64], ...]:
    if "body_to_ecef_xyzw" in metadata:
        satellite = geodetic_to_ecef(float(metadata["satellite_lat"]),
                                     float(metadata["satellite_lon"]),
                                     float(metadata["altitude_m"]))
        camera = CAMERA_TO_BODY[metadata["lens"]]
        attitude = metadata["body_to_ecef_xyzw"]
        right, down, boresight = (quaternion_rotate(attitude, camera[:, i]) for i in range(3))
        return satellite, right, down, boresight
    latitude = math.radians(float(metadata["center_lat"]))
    longitude = math.radians(float(metadata["center_lon"]))
    rotation = math.radians(float(metadata.get("rotation_deg", 0.0)))
    up = np.array([math.cos(latitude) * math.cos(longitude),
                   math.cos(latitude) * math.sin(longitude), math.sin(latitude)])
    east = np.array([-math.sin(longitude), math.cos(longitude), 0.0])
    north = np.cross(up, east)
    satellite = geodetic_to_ecef(
        float(metadata["center_lat"]), float(metadata["center_lon"]),
        float(metadata["altitude_m"]))
    right = math.cos(rotation) * east + math.sin(rotation) * north
    down = math.sin(rotation) * east - math.cos(rotation) * north
    return satellite, right, down, -up


@lru_cache(maxsize=1)
def _ecef_to_geo():
    from pyproj import Transformer

    return Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)


# Convert reference-frame pixel coordinates to latitude and longitude.
def pix_to_geo(metadata: dict, points_xy: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    points = np.asarray(points_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must have shape (n, 2)")
    if metadata.get("projection") == "camera":
        satellite, right, down, boresight = camera_axes(metadata)
        focal = float(metadata["focal_px"])
        rays = (
            ((points[:, 0] - (float(metadata.get("width", IMAGE_WIDTH_PX)) / 2 - 0.5)) / focal)[:, None] * right
            + ((points[:, 1] - (float(metadata.get("height", IMAGE_HEIGHT_PX)) / 2 - 0.5)) / focal)[:, None] * down
            + boresight
        )
        scale = np.array([1 / A_WGS, 1 / A_WGS, 1 / B_WGS])
        scaled_satellite, scaled_rays = satellite * scale, rays * scale
        qa = np.sum(scaled_rays * scaled_rays, axis=1)
        qb = 2 * scaled_rays @ scaled_satellite
        qc = float(np.sum(scaled_satellite * scaled_satellite) - 1)
        discriminant = np.maximum(qb * qb - 4 * qa * qc, 0)
        distance = (-qb - np.sqrt(discriminant)) / (2 * qa)
        ground = satellite + distance[:, None] * rays
        ecef_to_geo = _ecef_to_geo()
        longitude, latitude, _ = ecef_to_geo.transform(ground[:, 0], ground[:, 1], ground[:, 2])
        return np.asarray(latitude, float), np.asarray(longitude, float)
    latitude0 = float(metadata["center_lat"])
    longitude0 = float(metadata["center_lon"])
    a, b, x0, d, e, y0 = metadata["transform"]
    column, row = points[:, 0] + 0.5, points[:, 1] + 0.5
    x = a * column + b * row + x0
    y = d * column + e * row + y0
    to_geo = frame_crs(latitude0, longitude0)[0]
    longitude, latitude = to_geo.transform(x, y)
    return np.asarray(latitude), np.asarray(longitude)


# Convert geographic coordinates to pixel coordinates in a reference frame or camera image.
def geo_to_pix(
    metadata: dict,
    latitude_deg: ArrayLike,
    longitude_deg: ArrayLike,
) -> NDArray[np.float64]:
    latitude = np.atleast_1d(np.asarray(latitude_deg, dtype=float))
    longitude = np.atleast_1d(np.asarray(longitude_deg, dtype=float))
    if latitude.shape != longitude.shape:
        raise ValueError("Latitude and longitude arrays must have matching shapes")
    if metadata.get("projection") == "camera":
        satellite, right, down, boresight = camera_axes(metadata)
        points = geodetic_to_ecef(latitude, longitude) - satellite
        depth = points @ boresight
        focal = float(metadata["focal_px"])
        return np.column_stack((
            float(metadata.get("width", IMAGE_WIDTH_PX)) / 2 - 0.5 + focal * (points @ right) / depth,
            float(metadata.get("height", IMAGE_HEIGHT_PX)) / 2 - 0.5 + focal * (points @ down) / depth,
        ))
    a, b, x0, d, e, y0 = metadata["transform"]
    to_frame = frame_crs(float(metadata["center_lat"]), float(metadata["center_lon"]))[1]
    x, y = to_frame.transform(longitude, latitude)
    dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
    determinant = a * e - b * d
    if abs(determinant) < 1e-12:
        raise ValueError("Reference-frame pixel transform is singular")
    return np.column_stack((
        (e * dx - b * dy) / determinant - 0.5,
        (a * dy - d * dx) / determinant - 0.5,
    ))


# Project reference-frame pixels into a query camera image through their geographic locations.
def ref_to_photo(
    reference_metadata: dict,
    query_metadata: dict,
    points_xy: ArrayLike,
) -> NDArray[np.float64]:
    latitude, longitude = pix_to_geo(reference_metadata, points_xy)
    return geo_to_pix(query_metadata, latitude, longitude)


# Validate and normalize a camera name.
def normalize_camera(camera: str) -> str:
    if camera not in CAMERA_TO_BODY:
        raise ValueError(f"Unknown camera {camera!r}; expected FOUND or LOST")
    return camera


# Construct a body-to-ECEF attitude pointing the selected camera nadir.
def nadir_body_to_ecef(latitude_deg: float, longitude_deg: float, camera: str = "LOST") -> Attitude:
    normalize_camera(camera)
    up = unit_vec(latitude_deg, longitude_deg)
    longitude = math.radians(longitude_deg)
    east = np.array([-math.sin(longitude), math.cos(longitude), 0.0])
    north = np.cross(up, east)
    camera_to_ecef = np.column_stack((east, -north, -up))
    body_to_camera = CAMERA_TO_BODY[camera].T
    return Attitude.from_xyzw(quaternion_from_matrix(camera_to_ecef @ body_to_camera))


# Find the shortest rotation from one direction to another.
def rotation_between(source: ArrayLike, target: ArrayLike) -> tuple[NDArray[np.float64], float]:
    source_vector, target_vector = normalize(source), normalize(target)
    cross = np.cross(source_vector, target_vector)
    magnitude = float(np.linalg.norm(cross))
    angle = math.atan2(magnitude, float(np.clip(np.dot(source_vector, target_vector), -1.0, 1.0)))
    if magnitude > 1e-10:
        axis = cross / magnitude
    elif angle < 1e-10:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        basis = np.eye(3)[int(np.argmin(np.abs(source_vector)))]
        axis = normalize(np.cross(source_vector, basis))
    return axis, angle


# Apply a body-frame correction to an ECEF target direction.
def correction_to_ecef_direction(
    current_body_to_ecef: Attitude | ArrayLike,
    camera: str,
    target_direction_ecef: ArrayLike,
) -> dict:
    normalize_camera(camera)
    current = (current_body_to_ecef.as_xyzw() if isinstance(current_body_to_ecef, Attitude)
               else normalize_quaternion(current_body_to_ecef))
    target_body = quaternion_rotate(
        np.asarray(current) * np.array([-1.0, -1.0, -1.0, 1.0]),
        normalize(target_direction_ecef))
    axis, angle = rotation_between(BORESIGHTS[camera], target_body)
    half = angle / 2.0
    delta = np.r_[axis * math.sin(half), math.cos(half)]
    requested = quaternion_multiply(current, delta)
    return {
        "axis_body": axis.tolist(),
        "angle_deg": math.degrees(angle),
        "delta_quaternion_xyzw": delta.tolist(),
        "requested_body_to_ecef_xyzw": requested.tolist(),
    }


# Return the body-frame ray through an image pixel offset.
def pixel_direction_body(camera: str, x: float, y: float, focal_px: float) -> NDArray[np.float64]:
    normalize_camera(camera)
    if not math.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("Focal length in pixels must be finite and positive")
    return normalize(CAMERA_TO_BODY[camera] @ normalize(np.array([x / focal_px, y / focal_px, 1.0])))


# Estimate slew duration from an angular displacement.
def slew_minutes(angle_deg: float) -> float:
    return abs(float(angle_deg)) * SLEW_MIN_PER_DEG


# Estimate pointing drift during a slew.
def iss_drift_margin_deg(angle_deg: float) -> float:
    return 360.0 / ISS_PERIOD_MIN * slew_minutes(angle_deg)


# Compute the geometric horizon angle at an altitude.
def horizon_angle_deg(altitude_km: float) -> float:
    if altitude_km < 0 or not math.isfinite(altitude_km):
        raise ValueError("Altitude must be a finite non-negative number of kilometres")
    return math.degrees(math.acos(
        MEAN_EARTH_RADIUS_KM / (MEAN_EARTH_RADIUS_KM + altitude_km)))


# Check whether an ECEF satellite can see a surface point.
def ellipsoid_visible(satellite_ecef_m: ArrayLike, target_lat: float, target_lon: float) -> bool:
    target = geodetic_to_ecef(target_lat, target_lon, 0.0)
    normal = normalize(unit_vec(target_lat, target_lon))
    return float(np.dot(np.asarray(satellite_ecef_m) - target, normal)) > 0.0


# Sample a bounded random correction in the tangent plane.
def tangent_random_correction(
    camera: str,
    max_angle_deg: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], float]:
    normalize_camera(camera)
    if not math.isfinite(max_angle_deg) or max_angle_deg < 0:
        raise ValueError("Maximum blind angle must be finite and non-negative")
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    angle = math.radians(float(rng.uniform(0.0, max_angle_deg)))
    tangent = (math.cos(phi) * CAMERA_TO_BODY[camera][:, 0]
               + math.sin(phi) * CAMERA_TO_BODY[camera][:, 1])
    target = math.cos(angle) * BORESIGHTS[camera] + math.sin(angle) * tangent
    axis, actual_angle = rotation_between(BORESIGHTS[camera], target)
    return axis, math.degrees(actual_angle)


# Find a prominent land-like image patch and its image cue.
def detect_land_patch(image_rgb: ArrayLike) -> dict | None:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a non-empty RGB image")
    hsv = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    water_blue = (hue >= 82) & (hue <= 138) & (saturation >= 45) & (value >= 25)
    bright_low_chroma = (value >= 205) & (saturation <= 42)
    land = (~water_blue & ~bright_low_chroma & (value >= 20)).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    land = cv2.morphologyEx(land, cv2.MORPH_OPEN, kernel)
    land = cv2.morphologyEx(land, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(land, 8)
    minimum = max(64, int(image.shape[0] * image.shape[1] * 0.002))
    components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum]
    if not components:
        return None
    index = max(components, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    area = int(stats[index, cv2.CC_STAT_AREA])
    area_fraction = area / float(image.shape[0] * image.shape[1])
    if area_fraction >= 0.8:
        return None
    x, y = centroids[index]
    return {
        "centroid_px": [float(x), float(y)],
        "area_fraction": area_fraction,
        "bbox_xywh": stats[index, :4].astype(int).tolist(),
        "mask": labels == index,
    }


# Return the north-up pixel grid used by Earth Engine.
def map_transform(gsd, width=IMAGE_WIDTH_PX, height=IMAGE_HEIGHT_PX):
    return [gsd, 0.0, -gsd * width / 2, 0.0, -gsd, gsd * height / 2]
