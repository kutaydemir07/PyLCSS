# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Store results made of plain Python values and NumPy arrays in one file.

A record is a ``.npz`` archive: one JSON text for the structure and one entry per
array. Reading a record runs no code, unlike a pickle.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.io_manager._atomic import atomic_output_path

__all__ = ["RecordError", "read_record", "write_record"]

_STRUCTURE = "structure"
_TAG = "$"
_ARRAY_KINDS = "biufUS"


class RecordError(ValueError):
    """Raised when a record is damaged or holds something that cannot be stored."""


def write_record(path: str | Path, value: Any) -> None:
    """Write ``value``; tuples, infinite numbers, and array types are kept."""
    arrays: dict[str, np.ndarray] = {}
    text = json.dumps(_encode(value, arrays), ensure_ascii=False, allow_nan=False)
    with atomic_output_path(path) as temporary, temporary.open("wb") as handle:
        np.savez_compressed(handle, **{_STRUCTURE: np.array(text)}, **arrays)


def read_record(path: str | Path) -> Any:
    """Read what :func:`write_record` wrote."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            return _decode(json.loads(str(archive[_STRUCTURE][()])), archive)
    except (KeyError, IndexError, TypeError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise RecordError(f"{Path(path).name} is damaged: {exc}") from exc


def _encode(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return {_TAG: "float", "value": str(value)}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in _ARRAY_KINDS:
            raise RecordError(f"Arrays of type {value.dtype} cannot be stored.")
        name = f"array_{len(arrays)}"
        arrays[name] = value
        return {_TAG: "array", "name": name}
    if isinstance(value, list):
        return [_encode(item, arrays) for item in value]
    if isinstance(value, tuple):
        return {_TAG: "tuple", "items": [_encode(item, arrays) for item in value]}
    if isinstance(value, dict):
        if _TAG in value or not all(isinstance(key, str) for key in value):
            pairs = [[_encode(k, arrays), _encode(v, arrays)] for k, v in value.items()]
            return {_TAG: "map", "items": pairs}
        return {key: _encode(item, arrays) for key, item in value.items()}
    raise RecordError(f"{type(value).__name__} cannot be stored in a project.")


def _decode(value: Any, archive: Any) -> Any:
    if isinstance(value, list):
        return [_decode(item, archive) for item in value]
    if not isinstance(value, dict):
        return value
    tag = value.get(_TAG)
    if tag is None:
        return {key: _decode(item, archive) for key, item in value.items()}
    if tag == "float":
        return float(value["value"])
    if tag == "array":
        return archive[value["name"]]
    if tag == "tuple":
        return tuple(_decode(item, archive) for item in value["items"])
    if tag == "map":
        return {_decode(k, archive): _decode(v, archive) for k, v in value["items"]}
    raise ValueError(f"unknown entry {tag!r}")
