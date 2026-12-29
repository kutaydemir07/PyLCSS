# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Write triangles as a binary STL file and check that a reader gets a closed surface.

An STL file holds no list of points: every triangle has corners of its own, in single precision. The
rounding can make corners fall together, so the check uses the rounded ones.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# An ASCII file of a lattice with millions of triangles would take gigabytes.
_RECORD = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
_RECORDS_AT_ONCE = 1_000_000


def write_closed_stl(path: str, vertices: Any, faces: Any) -> dict[str, Any]:
    """Write a closed surface. Returns the number of triangles, and what the rounding changed."""
    corners, faces = _checked(vertices, faces)
    # Adding zero turns -0.0 into 0.0, so that equal points have equal bytes.
    stored = corners.astype(np.float32) + np.float32(0.0)
    if not np.isfinite(stored).all():
        raise ValueError("The coordinates are too large for STL (single precision).")
    points, number, uses = np.unique(stored, axis=0, return_inverse=True, return_counts=True)
    number = number.reshape(-1)
    triangles = number[faces]
    a, b, c = triangles.T
    has_area = (a != b) & (b != c) & (a != c)
    triangles = triangles[has_area]
    # Only triangles at corners that fell together can lie on another one.
    folded = _folded_pairs(triangles, np.flatnonzero((uses > 1)[triangles].any(axis=1)))
    triangles = triangles[~folded]
    _require_closed(points, triangles)
    _write(path, points, triangles)
    return {
        "triangles": len(triangles),
        "encoding": "binary_float32",
        "maximum_coordinate_rounding": float(np.max(np.abs(stored - corners))),
        "collapsed_triangles_omitted": int(np.count_nonzero(~has_area)),
        "folded_triangle_pairs_omitted": int(np.count_nonzero(folded)) // 2,
    }


def _checked(vertices: Any, faces: Any) -> tuple[np.ndarray, np.ndarray]:
    corners = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if (corners.ndim != 2 or corners.shape[1:] != (3,) or faces.ndim != 2 or faces.shape[1:] != (3,)
            or not len(faces) or not np.isfinite(corners).all()
            or faces.min() < 0 or faces.max() >= len(corners)):
        raise ValueError("The STL mesh contains invalid triangles.")
    return corners, faces


def _folded_pairs(triangles: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Two triangles with the same corners and opposite sides, which enclose nothing.

    A sliver narrower than the spacing of single precision becomes such a pair. Any other triangle
    that lies on another one stays, and fails the check of the surface.
    """
    folded = np.zeros(len(triangles), dtype=bool)
    if len(candidates) < 2:
        return folded
    _, group, uses = np.unique(np.sort(triangles[candidates], axis=1), axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    in_pair = uses[group] == 2
    pairs = candidates[in_pair][np.argsort(group[in_pair], kind="stable")].reshape(-1, 2)
    first, second = triangles[pairs[:, 0]], triangles[pairs[:, 1]]
    same_side = np.any([np.all(np.roll(second, shift, axis=1) == first, axis=1) for shift in range(3)], axis=0)
    folded[pairs[~same_side]] = True
    return folded


def _require_closed(points: np.ndarray, triangles: np.ndarray) -> None:
    import trimesh

    surface = trimesh.Trimesh(points.astype(np.float64), triangles, process=False)
    if (not len(triangles) or not surface.is_watertight or not surface.is_winding_consistent
            or not np.isfinite(surface.volume) or surface.volume <= 0):
        raise ValueError("The STL triangles do not form a closed surface.")


def _write(path: str, points: np.ndarray, triangles: np.ndarray) -> None:
    with open(path, "wb") as stream:
        stream.write(b"Binary STL exported by PyLCSS".ljust(80, b"\0"))
        stream.write(np.asarray([len(triangles)], dtype="<u4").tobytes())
        for start in range(0, len(triangles), _RECORDS_AT_ONCE):
            corners = points[triangles[start:start + _RECORDS_AT_ONCE]]
            normals = np.cross((corners[:, 1] - corners[:, 0]).astype(np.float64),
                               (corners[:, 2] - corners[:, 0]).astype(np.float64))
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            records = np.zeros(len(corners), dtype=_RECORD)
            records["normal"] = np.divide(normals, lengths, out=normals, where=lengths > 0)
            records["vertices"] = corners
            records.tofile(stream)
