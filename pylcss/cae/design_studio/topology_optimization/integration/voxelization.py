# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Voxels of CAD bodies and closed surfaces."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np

from pylcss.cae.studies.settings import require_number

from .geometry_mapping import Bounds, _surface_mesh_arrays

logger = logging.getLogger(__name__)


def voxel_size_from_bounds(
    shape: tuple[int, int, int],
    bounds: Optional[tuple[np.ndarray, np.ndarray]],
) -> Optional[float]:
    """Average edge length of one analysis voxel, in model units."""
    if bounds is None:
        return None
    try:
        mins = np.asarray(bounds[0], dtype=float)[:3]
        maxs = np.asarray(bounds[1], dtype=float)[:3]
        dims = np.maximum(np.asarray(shape, dtype=float)[:3], 1.0)
    except (TypeError, ValueError, IndexError):
        return None
    size = float(np.mean(np.maximum(maxs - mins, 1e-12) / dims))
    return size if np.isfinite(size) and size > 0.0 else None


def density_cutoff_value(cutoff: Any) -> float | None:
    """The retained threshold of a study; 0 leaves it open, so that the volume is kept."""
    value = require_number(cutoff, "Retained threshold")
    if value == 0.0:
        return None
    if not 0.01 <= value <= 0.95:
        raise ValueError(f"Retained threshold must be between 0.01 and 0.95, got {value:g}.")
    return value


def _stencil_voxel_grid(
    vertices: np.ndarray,
    faces: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    dims: np.ndarray,
) -> np.ndarray:
    """Rasterize a closed triangle surface onto the cell-center grid with VTK.

    The result is the same as with :meth:`trimesh.Trimesh.contains`, but
    ``vtkPolyDataToImageStencil`` does the whole grid in C++ and needs no ray per point in Python.
    Both gave the same voxels for a box, a sphere, a torus, a ring and two bodies. For 1.96 million
    voxels the time went from 93 s to 0.01 s.
    """
    import vtk
    from vtkmodules.util import numpy_support

    points = vtk.vtkPoints()
    points.SetData(
        numpy_support.numpy_to_vtk(
            np.ascontiguousarray(vertices, dtype=np.float64), deep=1
        )
    )
    triangles = np.ascontiguousarray(faces, dtype=np.int64)
    # VTK cell arrays are (count, i, j, k) per polygon.
    flattened = np.hstack(
        (np.full((len(triangles), 1), 3, dtype=np.int64), triangles)
    ).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(
        len(triangles),
        numpy_support.numpy_to_vtkIdTypeArray(flattened, deep=1),
    )
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)

    step = np.maximum((maxs - mins) / np.maximum(dims, 1), 1e-12)
    origin = mins + 0.5 * step

    image = vtk.vtkImageData()
    image.SetOrigin(*(float(value) for value in origin))
    image.SetSpacing(*(float(value) for value in step))
    image.SetDimensions(*(int(value) for value in dims))
    image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    numpy_support.vtk_to_numpy(image.GetPointData().GetScalars())[:] = 1

    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(polydata)
    stencil.SetOutputOrigin(*(float(value) for value in origin))
    stencil.SetOutputSpacing(*(float(value) for value in step))
    stencil.SetOutputWholeExtent(image.GetExtent())
    stencil.SetTolerance(0.0)
    stencil.Update()

    painter = vtk.vtkImageStencil()
    painter.SetInputData(image)
    painter.SetStencilConnection(stencil.GetOutputPort())
    painter.ReverseStencilOff()
    painter.SetBackgroundValue(0)
    painter.Update()

    scalars = numpy_support.vtk_to_numpy(
        painter.GetOutput().GetPointData().GetScalars()
    )
    # VTK images run X fastest; the design domain is indexed (x, y, z).
    return (
        scalars.reshape(int(dims[2]), int(dims[1]), int(dims[0]))
        .transpose(2, 1, 0)
        > 0
    )


def _surface_design_domain_grid(
    mesh: Any,
    bounds: tuple[np.ndarray, np.ndarray],
    nelx: int,
    nely: int,
    nelz: int,
) -> Optional[np.ndarray]:
    """Voxelize a closed triangle surface at cell centers.

    Returns ``None`` for a surface that is not closed: it has no inside. The
    caller classifies the CAD solid itself, or reports the open surface.
    """
    arrays = _surface_mesh_arrays(mesh)
    if arrays is None:
        return None
    import trimesh

    vertices, faces = arrays
    surface = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=float),
        faces=np.asarray(faces, dtype=int),
        process=True,
        validate=True,
    )
    if surface.is_empty or len(surface.faces) < 4 or not surface.is_watertight:
        return None
    mins, maxs = (np.asarray(value, dtype=float)[:3] for value in bounds)
    return _stencil_voxel_grid(
        np.asarray(surface.vertices, dtype=float),
        np.asarray(surface.faces, dtype=np.int64),
        mins,
        maxs,
        np.asarray([nelx, nely, nelz], dtype=int),
    )


def _cad_design_domain_grid(
    geometry: Any,
    bounds: tuple[np.ndarray, np.ndarray],
    nelx: int,
    nely: int,
    nelz: int,
) -> Optional[np.ndarray]:
    """Test the voxel centers against the CAD body if its mesh has gaps."""
    from ..geometry.non_design import design_domain_shape
    try:
        shape = design_domain_shape(geometry)
        if not shape.isValid():
            return None
    except (ValueError, TypeError, AttributeError):
        return None
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON
    from OCP.gp import gp_Pnt

    dims = np.asarray((nelx, nely, nelz), dtype=int)
    mins, maxs = (np.asarray(value, dtype=float)[:3] for value in bounds)
    step = (maxs - mins) / dims
    axes = [mins[i] + (np.arange(dims[i]) + 0.5) * step[i] for i in range(3)]
    mask = np.zeros(tuple(dims), dtype=bool)
    tolerance = max(1e-9, float(np.min(step)) * 1e-8)
    for solid in shape.Solids():
        box = solid.BoundingBox()
        lower = (box.xmin, box.ymin, box.zmin)
        upper = (box.xmax, box.ymax, box.zmax)
        indices = [np.flatnonzero((axis >= lo - tolerance) & (axis <= hi + tolerance))
                   for axis, lo, hi in zip(axes, lower, upper)]
        classifier = BRepClass3d_SolidClassifier(solid.wrapped)
        for ix in indices[0]:
            for iy in indices[1]:
                for iz in indices[2]:
                    if mask[ix, iy, iz]:
                        continue
                    classifier.Perform(gp_Pnt(axes[0][ix], axes[1][iy], axes[2][iz]), tolerance)
                    mask[ix, iy, iz] = classifier.State() in (TopAbs_IN, TopAbs_ON)
    logger.info("Topology optimization: the CAD surface mesh could not be used, so the voxel "
                "centers were tested against the CAD body.")
    return mask


def design_domain_grid(
    geometry: Any, bounds: Bounds, shape: tuple[int, int, int],
) -> Optional[np.ndarray]:
    """The voxels whose centers lie in a CAD body or a closed surface; None for an open surface."""
    mask = _surface_design_domain_grid(geometry, bounds, *shape)
    return mask if mask is not None else _cad_design_domain_grid(geometry, bounds, *shape)


def non_design_mask(shapes: Sequence[Any], bounds: Bounds, design_domain: np.ndarray) -> np.ndarray:
    """The voxels of the design domain that lie in the non-design layers."""
    mask = np.zeros(design_domain.shape, dtype=bool)
    for layer in shapes:
        voxels = design_domain_grid(layer, bounds, design_domain.shape)
        if voxels is None or not np.any(voxels & design_domain):
            raise ValueError(
                "A non-design layer is thinner than the voxels. Make it thicker or refine the voxel mesh."
            )
        mask |= voxels & design_domain
    return mask
