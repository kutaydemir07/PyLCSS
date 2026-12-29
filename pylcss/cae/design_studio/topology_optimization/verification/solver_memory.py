# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Memory of the direct equation solver for the FEA of a lattice.

The factor of the stiffness matrix takes most of it. Its size follows from the mesh by nested dissection
(George 1973, doi 10.1137/0710032): a plane of nodes separates the mesh into two halves, which are separated
again, and each separator is a dense block of the factor.
"""
from __future__ import annotations

import numpy as np

#: Domains of this many nodes are one dense block.
_SMALLEST_DOMAIN = 300
_BYTES_PER_NODE_PAIR = 3 * 3 * 8  # Three displacements each
#: Memory of CalculiX with SPOOLES per byte of this factor. Measured 0.67 to 0.68 with 72,000 to 150,000
#: elements in gyroid cantilevers. A solid block needs up to 1.7.
_MEMORY_PER_FACTOR_BYTE = 0.7


def _separated(points, elements, nodes, side):
    """Mark the two halves of the domain in ``side`` as 1 and 2 and return the smallest separator found."""
    smallest, halves = None, None
    for coordinate in points[nodes].T:
        half = np.ones(len(nodes), dtype=np.int8)
        half[np.argpartition(coordinate, len(nodes) // 2)[len(nodes) // 2:]] = 2
        side[nodes] = half
        sides = side[elements]
        across = (sides == 1).any(axis=1) & (sides == 2).any(axis=1)
        for value in (1, 2):
            separator = np.unique(elements[across][sides[across] == value])
            if smallest is None or len(separator) < len(smallest):
                smallest, halves = separator, half
    side[nodes] = halves
    return smallest


def direct_solver_memory(points, elements) -> float:
    """Bytes that CalculiX needs to solve a lattice with these nodes and elements (one row each)."""
    side = np.zeros(len(points), dtype=np.int8)  # 0 is outside of the domain at hand.
    pairs = 0.0
    domains = [(np.arange(len(points)), elements)]
    while domains:
        nodes, around = domains.pop()
        side[nodes] = 1
        border = len(np.unique(around[side[around] == 0]))
        if len(nodes) <= _SMALLEST_DOMAIN:
            pairs += len(nodes) * (0.5 * len(nodes) + border)
        else:
            separator = _separated(points, around, nodes, side)
            pairs += len(separator) * (0.5 * len(separator) + border)
            side[separator] = 0
            halves, sides = side[nodes], side[around]
            domains.extend((nodes[halves == value], around[(sides == value).any(axis=1)]) for value in (1, 2))
        side[nodes] = 0
    return _MEMORY_PER_FACTOR_BYTE * _BYTES_PER_NODE_PAIR * pairs


__all__ = ["direct_solver_memory"]
