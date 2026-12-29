# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Closed mesh of quads with its neighborhood."""

from __future__ import annotations

from functools import cached_property

import numpy as np


class QuadNet:
    """A closed mesh of quads.

    Half-edge ``4 * quad + k`` runs from corner *k* of a quad to its corner *k + 1*.
    """

    def __init__(self, quads: np.ndarray, vertex_count: int) -> None:
        self.quads = np.asarray(quads, dtype=np.int64)
        self.vertex_count = int(vertex_count)

    def __len__(self) -> int:
        return len(self.quads)

    @cached_property
    def origin(self) -> np.ndarray:
        """Vertex at which each half-edge starts."""
        return self.quads.ravel()

    @cached_property
    def target(self) -> np.ndarray:
        """Vertex at which each half-edge ends."""
        return np.roll(self.quads, -1, axis=1).ravel()

    @cached_property
    def twins(self) -> np.ndarray:
        """The half-edge on the other side of each edge."""
        keys = self.origin * self.vertex_count + self.target
        order = np.argsort(keys)
        reverse = self.target * self.vertex_count + self.origin
        found = np.minimum(np.searchsorted(keys, reverse, sorter=order), len(keys) - 1)
        if len(np.unique(keys)) != len(keys) or np.any(keys[order[found]] != reverse):
            raise ValueError("The quads do not form a closed surface.")
        return order[found]

    @cached_property
    def next_around(self) -> np.ndarray:
        """The next half-edge that starts at the same vertex."""
        half = np.arange(4 * len(self))
        return self.twins[4 * (half // 4) + (half % 4 + 3) % 4]

    @cached_property
    def valence(self) -> np.ndarray:
        """Number of edges at each vertex."""
        return np.bincount(self.origin, minlength=self.vertex_count)

    @cached_property
    def edges(self) -> np.ndarray:
        """One half-edge of every edge."""
        return np.flatnonzero(np.arange(4 * len(self)) < self.twins)
