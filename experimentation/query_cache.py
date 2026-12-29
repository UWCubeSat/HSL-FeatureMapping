"""Atomic, resumable storage for expensive per-query experiment results."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
CACHE_SCHEMA = 1


def path_signature(paths: Iterable[Path]) -> str:
    """Fingerprint files by path, size, and modification time without reading them."""
    entries = []
    for root in sorted((Path(path) for path in paths), key=lambda item: str(item)):
        if root.is_dir():
            candidates = sorted(p for p in root.rglob("*") if p.is_file())
        else:
            candidates = [root] if root.is_file() else []
        for path in candidates:
            stat = path.stat()
            entries.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    payload = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class QueryCache:
    """Store JSON-safe results separately so interrupted runs resume cleanly."""

    def __init__(self, mode: str, experiment: str, config: dict,
                 source_signature: str = ""):
        identity = {"schema": CACHE_SCHEMA, "config": config,
                    "source_signature": source_signature}
        encoded = json.dumps(identity, sort_keys=True, default=str, separators=(",", ":"))
        run_id = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]
        self.folder = HERE / "results" / mode / "query_cache" / experiment / run_id
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe_key = hashlib.sha256(str(key).encode("utf-8")).hexdigest()
        return self.folder / f"{safe_key}.json"

    def get(self, key: str):
        path = self._path(key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, value) -> None:
        path = self._path(key)
        fd, temporary = tempfile.mkstemp(dir=self.folder, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(value, stream, allow_nan=True, default=str)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

