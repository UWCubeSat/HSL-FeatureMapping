"""Reusable, process-safe index of rendered observations by camera attitude."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np


def attitude_key(meta, product="rendered"):
    """Identify the physical camera view and rendering conditions independently of query ID."""
    q = np.asarray(meta["body_to_ecef_xyzw"], dtype=float)
    q = q / np.linalg.norm(q)
    # q and -q describe the same attitude.
    if q[np.flatnonzero(np.abs(q) > 1e-12)[0]] < 0:
        q = -q
    q = np.round(q, 12)
    q[q == 0] = 0.0
    fields = {key: meta.get(key) for key in (
        "satellite_lat", "satellite_lon", "altitude_m", "lens", "focal_px",
        "width", "height", "season", "lighting", "sun_elev", "sun_az")}
    for key in ("satellite_lat", "satellite_lon", "altitude_m", "focal_px", "sun_elev", "sun_az"):
        if fields[key] is not None:
            fields[key] = round(float(fields[key]), 9)
    fields.update(quaternion=q.tolist(), product=product, version=1)
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class AttitudeCache:
    """Index requests and image assets. Each operation opens its own SQLite connection."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = self.folder / "attitudes.sqlite3"
        with self.connect() as con:
            con.execute("CREATE TABLE IF NOT EXISTS requests (key TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS assets (key TEXT PRIMARY KEY, scene_id TEXT NOT NULL)")

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.db, timeout=60)
        try:
            with con:
                yield con
        finally:
            con.close()

    def request(self, meta, product="rendered"):
        key = attitude_key(meta, product)
        with self.connect() as con:
            con.execute("INSERT OR IGNORE INTO requests VALUES (?, ?)",
                        (key, json.dumps(meta, sort_keys=True, default=str)))
        return key

    def register(self, meta, scene_id, product="rendered"):
        key = self.request(meta, product)
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO assets VALUES (?, ?)", (key, scene_id))

    def lookup(self, key):
        with self.connect() as con:
            row = con.execute("SELECT scene_id FROM assets WHERE key = ?", (key,)).fetchone()
        if row and all(p.is_file() for p in self.paths(row[0])):
            return row[0]
        return None

    def paths(self, scene_id):
        return tuple(self.folder / (scene_id + suffix) for suffix in ("_rgb.png", "_valid.png", ".json"))

    def index_existing(self):
        """Import follow-up scenes saved before the attitude index existed."""
        for path in self.folder.glob("*.json"):
            if not all(p.is_file() for p in self.paths(path.stem)):
                continue
            meta = json.loads(path.read_text(encoding="utf-8"))
            if "body_to_ecef_xyzw" in meta:
                self.register(meta, path.stem, meta.get("cache_product", "rendered"))

    @contextmanager
    def lock(self, key, timeout=3600):
        """Prevent two processes from fetching the same view simultaneously."""
        path = self.folder / (key + ".lock")
        deadline = time.monotonic() + timeout
        # OS locks are released when a worker exits, including after a crash.
        with path.open("a+b") as stream:
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            while True:
                try:
                    stream.seek(0)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for attitude cache lock {key}")
                    time.sleep(.25)
            try:
                yield
            finally:
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
