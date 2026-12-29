# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How far the size of the elements puts the stress off.

The strain jumps from element to element, and the stress shown is the mean of the elements that
meet in a node. The distance between that mean field and the strain inside the elements, at the
points where it is most accurate, estimates the error: Zienkiewicz and Zhu, "A simple error estimator
and adaptive procedure for practical engineering analysis", Int. J. Numer. Methods Eng. 24 (1987).

The ``ERR`` field of CalculiX is something else: the spread of the stress inside one element times an
empirical factor. In bending it is several times larger than the error.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from .element_faces import corner_count, element_blocks, reference_nodes, shape_functions

_SOLID = ("tet", "hex", "wedge")
# Error over distance, measured at the nodes above 70 % of the maximum stress of a plate with a hole,
# a fillet, a tube, a flange and a bent sheet with a hole, against meshes up to eight times finer.
# Zienkiewicz and Zhu correct their estimate by a constant for each element type too. The stress of
# quadratic bricks is almost continuous, and that of C3D8I follows bending better than its nodes.
_ERROR_OVER_DISTANCE = {("hex", True): 2.5, ("wedge", True): 2.5, ("hex", False): 0.5}


@lru_cache(maxsize=None)
def _rule(family: str, quadratic: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shape values and gradients at the points of best strain, and the shares that spread them to the nodes."""
    nodes = reference_nodes(family, quadratic)
    corners = reference_nodes(family, False)
    if quadratic:
        # The points of the reduced rule: between the centre and the corners.
        centre = corners.mean(axis=0)
        sites = centre + {"tet": 1.0 / np.sqrt(5.0), "hex": 1.0 / np.sqrt(3.0)}.get(family, 0.5) * (corners - centre)
        if family == "wedge":
            sites[:, 2] = corners[:, 2] / np.sqrt(3.0)
        spread = shape_functions(family, False, nodes)[0] @ np.linalg.inv(shape_functions(family, False, sites)[0])
    else:
        sites = corners.mean(axis=0, keepdims=True)
        spread = np.ones((len(nodes), 1))
    return (*shape_functions(family, quadratic, sites), spread)


def _strains(points: np.ndarray, displacement: np.ndarray, cells: np.ndarray, gradients: np.ndarray) -> np.ndarray:
    """Deviatoric strain ``(E, Q, 6)`` as xx, yy, zz and the shear terms times sqrt(2)."""
    places = points[cells]
    jacobians = np.einsum("qdn,enc->eqdc", gradients, places - places[:, :1])
    slopes = np.linalg.solve(jacobians, np.einsum("qdn,enc->eqdc", gradients, displacement[cells]))
    strain = 0.5 * (slopes + np.swapaxes(slopes, -1, -2))
    if not np.iscomplexobj(displacement):  # The part that keeps a large rotation free of strain.
        strain += 0.5 * slopes @ np.swapaxes(slopes, -1, -2)
    normal = np.diagonal(strain, axis1=-2, axis2=-1)
    normal = normal - normal.mean(axis=-1, keepdims=True)
    return np.concatenate((normal, np.sqrt(2.0) * strain[..., (0, 1, 2), (1, 2, 0)]), axis=-1)


def _nodal_mean(cells: Sequence[np.ndarray], values: Sequence[np.ndarray], count: int) -> np.ndarray:
    """Mean over the elements at each node of the values ``(E, n, k)`` at the nodes of the elements."""
    nodes = np.concatenate([block.ravel() for block in cells])
    rows = np.concatenate([value.reshape(-1, value.shape[-1]) for value in values])
    shares = np.maximum(np.bincount(nodes, minlength=count), 1)
    parts = [np.column_stack([np.bincount(nodes, column, count) for column in part.T])
             for part in ([rows.real, rows.imag] if np.iscomplexobj(rows) else [rows])]
    return (parts[0] if len(parts) == 1 else parts[0] + 1j * parts[1]) / shares[:, None]


def stress_error_pct(
    points: np.ndarray, blocks: Sequence[tuple[str, np.ndarray]], displacement: np.ndarray,
    von_mises: np.ndarray,
) -> np.ndarray:
    """Estimated error of the von Mises stress at each node, in percent of the maximum stress.

    The displacement of a harmonic response is complex.
    """
    cells = [block for _family, block in blocks]
    rules = [_rule(family, block.shape[1] > corner_count(family)) for family, block in blocks]
    strains = [_strains(points, displacement, block, gradients)
               for block, (_values, gradients, _spread) in zip(cells, rules)]
    mean = _nodal_mean(cells, [np.einsum("nq,eqk->enk", spread, strain)
                               for strain, (_values, _gradients, spread) in zip(strains, rules)], len(points))
    # Root mean square over an element, then the mean of the elements at a node.
    distances = []
    for (family, block), strain, (values, _gradients, _spread) in zip(blocks, strains, rules):
        gap = np.einsum("qn,enk->eqk", values, mean[block]) - strain
        distance = np.sqrt((np.abs(gap) ** 2).sum(axis=-1).mean(axis=1))
        distance *= _ERROR_OVER_DISTANCE.get((family, block.shape[1] > corner_count(family)), 1.0)
        distances.append(np.repeat(distance[:, None, None], block.shape[1], axis=1))
    distance = _nodal_mean(cells, distances, len(points))[:, 0]
    # The von Mises stress belongs to the size of the strain, and its error to the distance.
    size, largest = np.linalg.norm(mean, axis=1), float(von_mises.max(initial=0.0))
    if largest <= 0.0 or not size.any():
        return np.zeros(len(points))
    return 100.0 * von_mises / largest * distance / np.maximum(size, 1e-3 * size.max())


def add_stress_error(result: dict[str, Any]) -> None:
    """Put the estimate into a result with displacements and stresses, where one can be made.

    There is none for a beam, whose solid elements are only drawn, and for a laminate, whose strain
    jumps from ply to ply. Where the material yields, the stress hardly depends on the strain.
    """
    result["stress_error_pct"] = result["peak_stress_error_pct"] = None
    stress, displacement = result.get("stress"), result.get("displacement_xyz")
    if stress is None or displacement is None or not np.size(stress) or result.get("beam_forces") is not None:
        return
    if str(result.get("safety_factor_basis") or "").endswith("(Composite)"):
        return
    mesh = result["mesh"]
    blocks = element_blocks(mesh)
    points = np.asarray(mesh.p, dtype=float).T
    if any(family not in _SOLID for family, _cells in blocks) or len(displacement) != len(points):
        return
    if result.get("displacement_imag") is not None:
        displacement = displacement + 1j * result["displacement_imag"]
    error = stress_error_pct(points, blocks, displacement, stress)
    plastic = result.get("plastic_strain")
    if plastic is not None and np.size(plastic) == error.size:
        error = np.where(plastic > 0.0, np.nan, error)
    peak = float(error[np.argmax(stress)])
    result["stress_error_pct"] = error
    result["peak_stress_error_pct"] = peak if np.isfinite(peak) else None
