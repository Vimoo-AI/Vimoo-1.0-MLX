"""Verify public file bindings without making model tensors resident."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from .config import ModelError


def _identity(path, stat):
    return {
        "path": str(path.resolve()),
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
    }


def verify_file(path, expected):
    """Stream SHA-256 once per payload identity; always hash small configs.

    The cache is local to the current user and is never part of a model package.
    Changing a file, its symlink target, or the expected digest invalidates it.
    """
    path = Path(path)
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ModelError(f"{path.name}: invalid SHA-256 binding")
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vimoo-mlx/bindings"
    with path.open("rb") as stream:
        before = _identity(path, os.fstat(stream.fileno()))
        cache_key = hashlib.sha256(json.dumps([before, expected], sort_keys=True).encode()).hexdigest()
        cache_path = cache_root / (cache_key + ".json")
        cached = False
        if before["size"] > 1 << 20:
            try:
                cached = json.loads(cache_path.read_text()) == {"identity": before, "sha256": expected}
            except (OSError, ValueError):
                pass
        if not cached:
            digest = hashlib.sha256()
            while chunk := stream.read(8 << 20):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ModelError(f"{path.name}: SHA-256 differs from the selected distilled recipe")
        after = _identity(path, os.fstat(stream.fileno()))
        if before != after or before != _identity(path, path.stat()):
            raise ModelError(f"{path.name}: file changed during binding verification")
    if not cached and before["size"] > 1 << 20:
        temporary = None
        try:
            cache_root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=cache_root, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"identity": before, "sha256": expected}, stream)
            temporary.replace(cache_path)
        except OSError:
            # A read-only user cache never prevents a verified model loading.
            pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {"sha256": expected, "size": before["size"], "verification": "identity_cache" if cached else "sha256"}


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
