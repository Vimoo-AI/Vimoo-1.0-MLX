"""Native safetensors loading with explicit weight lifetimes."""

import json
import math
import struct
from pathlib import Path
from .config import ModelError, unique_object, read_json, safe_path

DTYPE_BYTES = {"BF16": 2, "F32": 4, "F16": 2}


def header(path):
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ModelError(f"{path}: truncated safetensors header")
        size = struct.unpack("<Q", raw)[0]
        if not 2 <= size <= min(64 << 20, path.stat().st_size - 8):
            raise ModelError(f"{path}: invalid header length {size}")
        try:
            h = json.loads(f.read(size), object_pairs_hook=unique_object)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ModelError(f"{path}: malformed safetensors header") from exc
    if not isinstance(h, dict):
        raise ModelError(f"{path}: safetensors header must be an object")
    h.pop("__metadata__", None)
    intervals = []
    for key, meta in h.items():
        if not isinstance(meta, dict):
            raise ModelError(f"{path.name}:{key}: invalid tensor header")
        dtype, shape = meta.get("dtype"), meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in DTYPE_BYTES or not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
            raise ModelError(f"{path.name}:{key}: invalid dtype/shape {meta}")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise ModelError(f"{path.name}:{key}: invalid offsets")
        a, b = offsets
        if a < 0 or b - a != math.prod(shape) * DTYPE_BYTES[dtype]:
            raise ModelError(f"{path.name}:{key}: invalid tensor byte range")
        intervals.append((a, b, key))
    cursor = 0
    for a, b, key in sorted(intervals):
        if a != cursor:
            raise ModelError(f"{path.name}:{key}: overlapping or noncontiguous payload")
        cursor = b
    if cursor + size + 8 != path.stat().st_size:
        raise ModelError(f"{path.name}: truncated or trailing payload")
    return h, size + 8


class TensorStore:
    """Load tensors on demand and cache them until the caller releases them.

    Linear storage is [output,input] in both formats. Conv kernels remain
    [output,input,time,height,width] on disk and transpose explicitly in conv().
    No dtype conversion is performed when mapping a BF16 payload.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.entries = {}
        self._cache = {}
        self._pending = {}
        self._prefetch_pending = {}
        files = sorted(p for p in self.directory.glob("*.safetensors") if not p.name.startswith("._"))
        if not files:
            raise ModelError(f"{self.directory.name}: missing safetensors weights")
        for path in files:
            h, start = header(path)
            for key, meta in h.items():
                if key in self.entries:
                    raise ModelError(f"{self.directory.name}: duplicate weight {key}")
                self.entries[key] = (path, start, meta, key)
        indexes = list(self.directory.glob("*.safetensors.index.json"))
        if len(indexes) > 1:
            raise ModelError(f"{self.directory.name}: multiple weight indexes")
        if indexes:
            mapping = read_json(indexes[0]).get("weight_map", {})
            if not isinstance(mapping, dict):
                raise ModelError(f"{self.directory.name}: weight_map must be an object")
            if set(mapping) != set(self.entries):
                raise ModelError(
                    f"{self.directory.name}: index/weights keys differ; missing={sorted(set(mapping) - self.entries.keys())[:8]}, extra={sorted(self.entries.keys() - set(mapping))[:8]}"
                )
            for key, filename in mapping.items():
                if safe_path(self.directory, filename) != self.entries[key][0]:
                    raise ModelError(f"{self.directory.name}:{key}: index points at wrong shard")

    @property
    def schema(self):
        return {k: {"shape": e[2]["shape"], "dtype": e[2]["dtype"]} for k, e in self.entries.items()}

    def validate(self, expected):
        missing = sorted(set(expected) - self.entries.keys())
        extra = sorted(self.entries.keys() - set(expected))
        actual = self.schema
        mismatches = {
            k: {"expected": expected[k], "actual": actual[k]}
            for k in expected.keys() & self.entries.keys()
            if expected[k] != actual[k]
        }
        if missing or extra or mismatches:
            raise ModelError(
                f"{self.directory.name}: weight schema mismatch: missing={missing[:12]}, extra={extra[:12]}, shape/dtype={dict(list(mismatches.items())[:6])}"
            )

    def _load(self, key, pending, stream=None):
        import mlx.core as mx

        path, _, _, source_key = self.entries[key]
        shard = pending.get(path, {})
        if source_key not in shard:
            shard = mx.load(str(path), stream=stream)
            pending[path] = shard
        return shard.pop(source_key)

    def get(self, key):
        if key not in self._cache:
            if key not in self.entries:
                raise ModelError(f"{self.directory.name}: missing weight {key}")
            self._cache[key] = self._load(key, self._pending)
        return self._cache[key]

    def prefetch(self, prefix):
        import mlx.core as mx

        values = []
        for key in self.entries:
            if key.startswith(prefix):
                if key not in self._cache:
                    self._cache[key] = self._load(key, self._prefetch_pending, mx.cpu)
                values.append(self._cache[key])
        mx.eval(values)

    def clear(self):
        """Release cached weights after their outputs have been evaluated."""
        self._cache.clear()

    def conv(self, key):
        x = self.get(key)
        if x.ndim == 5:
            return x.transpose(0, 2, 3, 4, 1)
        if x.ndim == 4:
            return x.transpose(0, 2, 3, 1)
        raise ModelError(f"{key}: expected OIHW/OITHW convolution")

    def embedding_rows(self, key, ids):
        import numpy as np
        import mlx.core as mx

        path, start, meta, _ = self.entries[key]
        rows, width = meta["shape"]
        if any(type(i) is not int or not 0 <= i < rows for i in ids):
            raise ModelError(f"{key}: token ID outside vocabulary")
        dt = {"BF16": "<u2", "F32": "<f4"}[meta["dtype"]]
        mapped = np.memmap(path, dtype=dt, mode="r", offset=start + meta["data_offsets"][0], shape=(rows, width))
        result = np.asarray(mapped)[ids]
        x = mx.array(result)
        return x.view(mx.bfloat16) if meta["dtype"] == "BF16" else x
