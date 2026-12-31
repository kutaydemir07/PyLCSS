# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Read the points and faces of a mesh in OpenFOAM's binary format."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..base import SolverBackendError

__all__ = ["mesh_faces", "patch_faces"]


def _lists(path: Path, *kinds: tuple[type, int]) -> list[np.ndarray]:
    """The lists of a file one after the other; each kind is its number type and the numbers per entry."""
    data = path.read_bytes()
    if b"binary" not in data[:2000]:
        raise SolverBackendError(f"{path.name} is not in the binary format.")
    place = data.index(b"}") + 1
    found = []
    for dtype, width in kinds:
        head = re.compile(rb"\s*(?://[^\n]*\n\s*)*(\d+)\s*\(").match(data, place)
        if head is None:
            raise SolverBackendError(f"Could not read {path.name}.")
        count = int(head[1]) * width
        found.append(np.frombuffer(data, dtype, count, head.end()))
        place = head.end() + found[-1].nbytes + 1
    return found


def mesh_faces(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(points in m, starts, corners)`` of all faces of the mesh in a case folder."""
    mesh = Path(folder) / "constant/polyMesh"
    starts, corners = _lists(mesh / "faces", (np.int32, 1), (np.int32, 1))
    return _lists(mesh / "points", (np.float64, 3))[0].reshape(-1, 3), starts.astype(np.int64), corners.astype(np.int64)


def patch_faces(folder: Path, patch: str) -> tuple[np.ndarray, np.ndarray]:
    """Centre and area vector of every face of *patch*, in the order of its boundary values."""
    mesh = folder / "constant/polyMesh"
    text = (mesh / "boundary").read_text(encoding="ascii", errors="replace")
    block = re.search(rf"\n\s*{re.escape(patch)}\s*\{{([^{{}}]*)\}}", text)
    if block is None:
        raise SolverBackendError(f"The mesh has no patch {patch}.")
    count, start = (int(re.search(rf"{name}\s+(\d+)", block[1])[1]) for name in ("nFaces", "startFace"))
    points, offsets, labels = mesh_faces(folder)
    centres, areas = np.zeros((count, 3)), np.zeros((count, 3))
    for row in range(count):
        corners = points[labels[offsets[start + row]:offsets[start + row + 1]]]
        middle = corners.mean(axis=0)
        parts = 0.5 * np.cross(corners - middle, np.roll(corners, -1, axis=0) - middle)
        sizes = np.linalg.norm(parts, axis=1)
        areas[row] = parts.sum(axis=0)
        centres[row] = np.average((corners + np.roll(corners, -1, axis=0) + middle) / 3.0, axis=0,
                                  weights=np.maximum(sizes, 1e-300))
    return centres, areas
