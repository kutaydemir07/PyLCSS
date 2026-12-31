# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The velocity of a developed flow through an opening of any shape."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .settings import StudyError

if TYPE_CHECKING:
    from pylcss.cae.solver_backends.openfoam.case import Boundary

    from .flow_setup import FlowSetup

__all__ = ["developed_profile"]


def _laminar_shape(corners: np.ndarray, triangles: np.ndarray, places: np.ndarray, open_axis: np.ndarray | None) -> np.ndarray:
    """The speed of a laminar flow through a straight duct, from 0 at the wall to 1 where it is fastest.

    It solves the Poisson equation on the cross section. *open_axis* names the direction across a
    two-dimensional flow: edges along the plane of the flow are no walls there.
    """
    from scipy.interpolate import LinearNDInterpolator
    from skfem import Basis, ElementTriP2, MeshTri, asm, condense, solve
    from skfem.models.poisson import laplace, unit_load

    used, rows = np.unique(triangles, return_inverse=True)
    mesh = MeshTri(corners[used].T, rows.reshape(-1, 3).T)
    while mesh.nelements < 4000:
        mesh = mesh.refined()
    basis = Basis(mesh, ElementTriP2())
    facets = mesh.boundary_facets()
    if open_axis is not None:
        along = np.diff(mesh.p[:, mesh.facets[:, facets]], axis=1)[:, 0]
        across = np.abs(open_axis @ along) / np.linalg.norm(along, axis=0)
        facets = facets[across > 0.5]
    values = solve(*condense(asm(laplace, basis), asm(unit_load, basis), D=basis.get_dofs(facets)))
    # Faces a little outside the triangles of a round opening lie at the wall, where the speed is zero.
    found = LinearNDInterpolator(basis.doflocs.T, values, fill_value=0.0)(places)
    return np.clip(found / float(values.max()), 0.0, 1.0)


def developed_profile(setup: FlowSetup, item: Boundary, centres: np.ndarray, areas: np.ndarray, *,
                      turbulent: bool) -> np.ndarray:
    """Velocity on every face of an inlet, with the flow rate that was asked for."""
    surface, patch = setup.surface, item.patch
    if not surface.is_flat(patch):
        raise StudyError(f"{item.name}: a developed flow needs a flat inlet.")
    normal = surface.normal(patch)
    flat = setup.plan.flat_axis
    first = np.eye(3)[flat] if flat is not None else np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
    first = first / np.linalg.norm(first)
    frame = np.column_stack((first, np.cross(normal, first)))
    corners, places = surface.points @ frame, centres @ frame
    if flat is not None:  # the mesh is thinner than the part
        middle = 0.5 * float(np.ptp(corners[surface.triangles[surface.patches[patch]], 0]))
        places[:, 0] = corners[surface.triangles[surface.patches[patch]], 0].min() + middle
    shape = _laminar_shape(corners, surface.triangles[surface.patches[patch]], places,
                           np.array([1.0, 0.0]) if flat is not None else None)
    if turbulent:
        # A laminar pipe flow is 1 - (r/R)²; that gives the distance from the wall for the 1/7 power law.
        shape = (1.0 - np.sqrt(np.clip(1.0 - shape, 0.0, 1.0))) ** (1.0 / 7.0)
    sizes = np.linalg.norm(areas, axis=1)
    mean = item.speed if item.by == "velocity" else (
        item.flow / (1.0 if item.by == "volume" else setup.fluid.rho) / item.area)
    # The cells follow a round opening with straight edges, so that they cover a little less than its area. A given
    # flow rate is kept, and so is a given velocity. The mesh of a two-dimensional flow is only a slice of the part.
    whole = float(sizes.sum()) if item.by == "velocity" or flat is not None else item.area
    speeds = shape * mean * whole / max(float(shape @ sizes), 1e-30)
    return -speeds[:, None] * normal

