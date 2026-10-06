"""Small helpers for native model configuration and result metadata."""

import json
from pathlib import Path, PurePosixPath


class ModelError(ValueError):
    """An invalid model or generation request."""


def require(config, **values):
    for key, value in values.items():
        if config.get(key) != value:
            raise ModelError(f"unsupported {key}: expected {value!r}, got {config.get(key)!r}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ModelError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    try:
        value = json.loads(Path(path).read_text(), object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ModelError(f"{Path(path).name}: malformed JSON") from exc
    if not isinstance(value, dict):
        raise ModelError(f"{Path(path).name}: JSON must be an object")
    return value


def safe_path(root, relative):
    if not isinstance(relative, str):
        raise ModelError(f"invalid component path: {relative!r}")
    p = PurePosixPath(relative)
    if not relative or p.is_absolute() or ".." in p.parts or "\\" in relative:
        raise ModelError(f"unsafe component path: {relative!r}")
    return Path(root).joinpath(*p.parts)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
