# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A field that is given by values at points, for example the stress of an FEA mesh."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

NEIGHBORS = 8


def _rows(path: Path) -> np.ndarray:
    """Read x, y, z and a value from each line; lines without four numbers are headers."""
    if path.suffix.lower() == ".npy":
        table = np.load(path, allow_pickle=False)
        if table.ndim != 2 or table.shape[1] < 4:
            raise ValueError(f"{path.name} must have four columns: x, y, z and a value.")
        return table[:, :4].astype(float)
    rows = []
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            words = line.split("#", 1)[0].replace(",", " ").replace(";", " ").split()[:4]
            try:
                rows.append([float(word) for word in words])
            except ValueError:
                continue
    return np.array([row for row in rows if len(row) == 4]).reshape((-1, 4))


class PointField:
    """Interpolates by the inverse squared distance to the nearest points."""

    def __init__(self, points: np.ndarray, values: np.ndarray):
        self.points, self.values = points, values
        self._tree = cKDTree(points)

    @classmethod
    def read(cls, file: str, lower, upper) -> PointField:
        """Read a field for the part in this box."""
        if not file.strip():
            raise ValueError("Choose a field file. Each of its lines needs x, y, z and a value.")
        path = Path(file.strip())
        if not path.is_file():
            raise ValueError(f"The field file {file!r} does not exist.")
        table = _rows(path)
        table = table[np.isfinite(table).all(axis=1)]
        if len(table) < 2:
            raise ValueError(f"{path.name} needs at least two lines with x, y, z and a value.")
        margin = 0.05 * (np.asarray(upper) - lower)
        if not np.any(np.all((table[:, :3] >= lower - margin) & (table[:, :3] <= upper + margin), axis=1)):
            raise ValueError(f"The points in {path.name} lie outside the part. Use the same position and units.")
        return cls(table[:, :3], table[:, 3])

    def at(self, x, y, z) -> np.ndarray:
        """Values at positions that broadcast to one shape."""
        x, y, z = np.broadcast_arrays(x, y, z)
        distance, nearest = self._tree.query(np.column_stack((x.ravel(), y.ravel(), z.ravel())),
                                             k=np.arange(1, min(NEIGHBORS, len(self.points)) + 1), workers=-1)
        weight = 1.0 / np.maximum(distance, 1e-9) ** 2
        return (np.sum(weight * self.values[nearest], axis=1) / weight.sum(axis=1)).reshape(x.shape)


__all__ = ["PointField"]
