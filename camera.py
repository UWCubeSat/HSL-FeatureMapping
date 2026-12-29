"""Camera configuration and simulated image formation."""
from __future__ import annotations

import math
import cv2
import numpy as np
from geometry import (IMAGE_WIDTH_PX as W, IMAGE_HEIGHT_PX as H, PIXEL_PITCH_MM,
                      CAMERA_FOCAL_LENGTH_MM, pix_to_geo, frame_crs)

CAMERA_MODEL = {
    "altitude_km": 420.0,
    "pixel_pitch_mm": PIXEL_PITCH_MM,
    "resolution_px": (W, H),
    "downlink_format": "JPEG",
    "render_oversample_factor": 2,
    "lenses": {
        "FOUND": {"focal_length_mm": CAMERA_FOCAL_LENGTH_MM["FOUND"], "blur_sigma_px": 0.8,
                  "vignetting_strength": 0.30, "noise_std_8bit": 3.0, "jpeg_quality": 85},
        "LOST": {"focal_length_mm": CAMERA_FOCAL_LENGTH_MM["LOST"], "blur_sigma_px": 0.8,
                 "vignetting_strength": 0.30, "noise_std_8bit": 3.0, "jpeg_quality": 85},
    },
}

CAMERA_EFFECTS = True
CAMERA_MAX_AUTO_GAIN = 16.0
NIGHT_FULL_SCALE_RAD = 60.0
NIGHT_TINT = np.array([1.0, 0.85, 0.6])
TWILIGHT_TINT = np.array([1.0, 0.75, 0.45])
MIN_SUN_ELEV = 10

# Lens and sensor effects. `gain` is the auto-exposure gain; it amplifies the sensor noise with the signal.
def camera_effects(img, lens, seed=0, gain=1.0):
    """Lens and sensor effects. `gain` is the auto-exposure gain; it amplifies the sensor noise with the signal."""
    config = CAMERA_MODEL["lenses"][lens]
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if config["blur_sigma_px"] > 0:
        out = cv2.GaussianBlur(out, (0, 0), config["blur_sigma_px"])
    yy, xx = np.mgrid[0:h, 0:w]
    radius_sq = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    out *= (1 - config["vignetting_strength"] * radius_sq)[..., None]
    out += np.random.default_rng(seed).normal(0, config["noise_std_8bit"], out.shape)
    out = np.clip(out * gain, 0, 255).astype(np.uint8)
    image_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    downlink_format = CAMERA_MODEL["downlink_format"].upper()
    if downlink_format == "JPEG":
        extension = ".jpg"
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, config["jpeg_quality"]]
    elif downlink_format == "PNG":
        extension, encode_params = ".png", []
    else:
        raise ValueError(f"Unsupported downlink format: {downlink_format}")
    ok, enc = cv2.imencode(extension, image_bgr, encode_params)
    if not ok:
        raise RuntimeError(f"Could not encode simulated {downlink_format} image")
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

# finish photo.
def finish_photo(signal, lens, seed, gain=1.0):
    if CAMERA_EFFECTS:
        return camera_effects(signal, lens, seed, gain)
    return np.clip(np.asarray(signal, np.float32) * gain, 0, 255).astype(np.uint8)

# Pinhole camera looking straight down from above (lat, lon), rotated by rotation_deg from north-up.
def camera_meta(lens, lat, lon, rotation_deg, altitude_change):
    """Pinhole camera looking straight down from above (lat, lon), rotated by rotation_deg from north-up."""
    f = CAMERA_MODEL["lenses"][lens]["focal_length_mm"] / CAMERA_MODEL["pixel_pitch_mm"]
    alt = CAMERA_MODEL["altitude_km"] * 1000 * (1 + altitude_change)
    return {"projection": "camera", "center_lat": float(lat), "center_lon": float(lon), "altitude_m": alt,
            "focal_px": f, "rotation_deg": float(rotation_deg), "gsd_m": alt / f, "width": W, "height": H}

# Bilinear interpolation of a node grid at fractional node indices iu (columns) and iv (rows).
def upsample_nodes(nodes, iu, iv):
    """Bilinear interpolation of a node grid at fractional node indices iu (columns) and iv (rows)."""
    nodes = nodes.astype(np.float32)
    i0 = np.minimum(np.floor(iu).astype(int), nodes.shape[1] - 2)
    fu = (iu - i0).astype(np.float32)
    rows = nodes[:, i0] * (1 - fu) + nodes[:, i0 + 1] * fu
    j0 = np.minimum(np.floor(iv).astype(int), nodes.shape[0] - 2)
    fv = (iv - j0).astype(np.float32)[:, None]
    return rows[j0] * (1 - fv) + rows[j0 + 1] * fv

# Fetch a north-up map around the photo at the render resolution, then warp it into the camera's view.
def render_camera(meta, image, bytes_per_px, fetcher=None):
    """Render source imagery onto the simulated camera footprint."""
    if fetcher is None:
        from earth_engine_api import fetch_retry
        fetcher = fetch_retry
    k = CAMERA_MODEL["render_oversample_factor"]
    wr, hr, step = W * k, H * k, 16
    # ray-cast a coarse grid of camera pixels (every 16th) to find the ground each one sees
    cu = np.unique(np.r_[np.arange(0, wr - 1, step), wr - 1])
    cr = np.unique(np.r_[np.arange(0, hr - 1, step), hr - 1])
    uu, vv = np.meshgrid(cu, cr)
    lat, lon = pix_to_geo(meta, np.c_[(uu.ravel() + 0.5) / k - 0.5, (vv.ravel() + 0.5) / k - 0.5])
    # a north-up map just big enough to contain that ground, plus a small margin
    gsd = meta["gsd_m"] / k
    x, y = frame_crs(float(meta["center_lat"]), float(meta["center_lon"]))[1].transform(lon, lat)
    x0, y1 = x.min() - 4 * gsd, y.max() + 4 * gsd
    grid = {"center_lat": meta["center_lat"], "center_lon": meta["center_lon"],
            "width": int(math.ceil((x.max() + 4 * gsd - x0) / gsd)),
            "height": int(math.ceil((y1 - y.min() + 4 * gsd) / gsd)),
            "transform": [gsd, 0.0, x0, 0.0, -gsd, y1]}
    arr = fetcher(image, grid, bytes_per_px)
    # map pixel seen by each node of the camera grid, interpolated to every render pixel
    iu = np.interp(np.arange(wr), cu, np.arange(len(cu)))
    iv = np.interp(np.arange(hr), cr, np.arange(len(cr)))
    map_c = upsample_nodes(((x - x0) / gsd - 0.5).reshape(uu.shape), iu, iv)
    map_r = upsample_nodes(((y1 - y) / gsd - 0.5).reshape(uu.shape), iu, iv)
    # warp every band into the camera view, then shrink from render resolution to the sensor resolution
    out = {}
    for band in arr.dtype.names:
        nearest = band in ("valid", "SCL")
        warped = cv2.remap(arr[band].astype(np.float32), map_c, map_r,
                           cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[band] = cv2.resize(warped, (W, H), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    return arr, out

# Re-light a daylight image (sun around 45 deg) for a low sun: terrain shading, warmer and dimmer light.
def low_sun(rgb, shade, sun_elev):
    """Re-light a daylight image (sun around 45 deg) for a low sun: terrain shading, warmer and dimmer light."""
    # direct sunlight: hillshade relative to a 45 deg sun, and none once the sun is below the horizon
    direct = shade.astype(np.float32) / 255 / np.sin(np.radians(45)) * (sun_elev > 0)
    sky = 0.05 * np.clip((sun_elev + 6) / 16, 0, 1)                 # sky light fades out by -6 deg
    tint = 1 + (TWILIGHT_TINT - 1) * np.clip(1 - sun_elev / MIN_SUN_ELEV, 0, 1)
    return rgb.astype(np.float32) * (direct + sky)[..., None] * tint

# night signal.
def night_signal(rad):
    return np.clip(rad / NIGHT_FULL_SCALE_RAD, 0, 1)[..., None] * 255 * NIGHT_TINT

