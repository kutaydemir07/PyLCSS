# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The values that the Probe tool reads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["ProbeReading", "line_through"]


@dataclass(frozen=True)
class ProbeReading:
    """One result at chosen points, and along the straight legs between them."""

    quantity: str
    unit: str
    points: np.ndarray  # without the deformation
    values: np.ndarray
    places: np.ndarray  # of the points along the line
    distances: np.ndarray
    line_values: np.ndarray

    @property
    def title(self) -> str:
        return f"{self.quantity} ({self.unit})" if self.unit else self.quantity


def line_through(points: Sequence[np.ndarray], per_leg: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Points along the straight legs between *points*, and their distance from the first one."""
    corners = np.asarray(points, dtype=float).reshape(-1, 3)
    share = np.linspace(0.0, 1.0, per_leg + 1)[:, None]
    legs = [start + share[1:] * (end - start) for start, end in zip(corners, corners[1:])]
    path = np.vstack([corners[:1], *legs])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return path, np.concatenate([[0.0], np.cumsum(steps)])
