"""SHA256 / AutoV2 hashing for model files, with an on-disk cache.

Civitai identifies a resource by its **AutoV2** hash: the first 10 characters of
the (lowercase hex) SHA256 of the model file. InvokeAI stores BLAKE3 hashes in
its model records, so we cannot reuse those -- we have to hash the files
ourselves. Model files are multi-gigabyte, so results are cached keyed on
(path, size, mtime).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Optional

CACHE_FILENAME = "civitai_hash_cache.json"
_CHUNK = 8 * 1024 * 1024

_lock = threading.Lock()
_cache: dict[str, str] = {}
_cache_path: Optional[Path] = None
_cache_dirty = False


def _entry_key(path: Path, stat: os.stat_result) -> str:
    return f"{path.resolve().as_posix()}|{stat.st_size}|{int(stat.st_mtime)}"


def _load_cache(cache_dir: Path) -> None:
    """Load the cache file once. Assumes _lock is held."""
    global _cache, _cache_path

    path = cache_dir / CACHE_FILENAME
    if _cache_path == path:
        return

    _cache_path = path
    _cache = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            _cache = {str(k): str(v) for k, v in data.items() if isinstance(v, str)}
    except (OSError, ValueError):
        # A missing or corrupt cache is not an error -- we just rehash.
        pass


def _flush_cache() -> None:
    """Write the cache back to disk. Assumes _lock is held."""
    global _cache_dirty

    if not _cache_dirty or _cache_path is None:
        return
    try:
        _cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_cache, f, indent=1)
        os.replace(tmp, _cache_path)
        _cache_dirty = False
    except OSError:
        pass


def sha256_file(path: Path, cache_dir: Optional[Path] = None) -> Optional[str]:
    """Return the lowercase hex SHA256 of ``path``, or None if it is unreadable.

    Directory-format (diffusers) models return None: there is no single file to
    hash, and Civitai has nothing to match such a hash against anyway.
    """
    global _cache_dirty

    try:
        path = Path(path)
        stat = path.stat()
    except OSError:
        return None

    if not path.is_file():
        return None

    key = _entry_key(path, stat)

    if cache_dir is not None:
        with _lock:
            _load_cache(Path(cache_dir))
            hit = _cache.get(key)
        if hit:
            return hit

    digest = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while chunk := f.read(_CHUNK):
                digest.update(chunk)
    except OSError:
        return None

    result = digest.hexdigest()

    if cache_dir is not None:
        with _lock:
            _load_cache(Path(cache_dir))
            _cache[key] = result
            _cache_dirty = True
            _flush_cache()

    return result


def autov2(sha256: Optional[str]) -> Optional[str]:
    """Civitai's AutoV2 hash: the first 10 hex chars of the SHA256."""
    if not sha256 or len(sha256) < 10:
        return None
    return sha256[:10].lower()
