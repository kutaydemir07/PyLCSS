# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Interpolate structural result fields on the undeformed analysis mesh."""

from __future__ import annotations

import numpy as np


def sample_fea_path(payload, coordinates):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    from pylcss.cae.solver_backends.mesh import tet10_connectivity

    from .viewer_simulation import set_mixed_cells, set_uniform_cells, vtk_points_from_array

    mesh = payload["mesh"]
    points = np.asarray(mesh.p, dtype=float)
    quadratic = tet10_connectivity(mesh)
    cells = quadratic.T if quadratic is not None else np.asarray(mesh.t, dtype=int).T
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(vtk_points_from_array(points))
    blocks = getattr(mesh, "cell_blocks", None)
    if blocks and payload.get("structural_elements"):
        types = {"hexahedron": vtk.VTK_HEXAHEDRON, "wedge": vtk.VTK_WEDGE}
        set_mixed_cells(grid, [(types[kind], conn) for kind, conn in blocks], points.shape[1])
    else:
        set_uniform_cells(grid, cells, vtk.VTK_QUADRATIC_TETRA if quadratic is not None else vtk.VTK_TETRA, points.shape[1])
    for name, field in (
        ("Stress", np.asarray(payload["stress"], dtype=float)),
        ("Displacement", np.asarray(payload["displacement"], dtype=float).reshape(-1, 3)),
    ):
        array = numpy_to_vtk(np.ascontiguousarray(field), deep=True)
        array.SetName(name)
        grid.GetPointData().AddArray(array)

    samples = vtk.vtkPolyData()
    samples.SetPoints(vtk_points_from_array(np.asarray(coordinates).T))
    probe = vtk.vtkProbeFilter()
    probe.SetInputData(samples)
    probe.SetSourceData(grid)
    probe.Update()
    fields = probe.GetOutput().GetPointData()
    valid = vtk_to_numpy(fields.GetArray("vtkValidPointMask")).astype(bool)
    stress = vtk_to_numpy(fields.GetArray("Stress")).astype(float, copy=True)
    displacement = np.linalg.norm(vtk_to_numpy(fields.GetArray("Displacement")), axis=1)
    stress[~valid] = np.nan
    displacement[~valid] = np.nan
    return stress, displacement
