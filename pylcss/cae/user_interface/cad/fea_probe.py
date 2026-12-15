# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Interpolate any structural, thermal, contact, or derived result field on the analysis mesh."""

from __future__ import annotations

import numpy as np


def _build_probe_grid(payload):
    import vtk

    from pylcss.cae.solver_backends.mesh import tet10_connectivity
    from .viewer_simulation import set_mixed_cells, set_uniform_cells, vtk_points_from_array

    mesh = payload["mesh"]
    points = np.asarray(mesh.p, dtype=float)
    n_pts = int(points.shape[1])
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(vtk_points_from_array(points))

    blocks = getattr(mesh, "cell_blocks", None)
    if blocks:
        vtk_map = {
            "tetra": vtk.VTK_TETRA, "c3d4": vtk.VTK_TETRA,
            "tetra10": vtk.VTK_QUADRATIC_TETRA, "c3d10": vtk.VTK_QUADRATIC_TETRA, "c3d10t": vtk.VTK_QUADRATIC_TETRA,
            "hexahedron": vtk.VTK_HEXAHEDRON, "c3d8": vtk.VTK_HEXAHEDRON, "c3d8r": vtk.VTK_HEXAHEDRON, "c3d8i": vtk.VTK_HEXAHEDRON,
            "hexahedron20": vtk.VTK_QUADRATIC_HEXAHEDRON, "c3d20": vtk.VTK_QUADRATIC_HEXAHEDRON, "c3d20r": vtk.VTK_QUADRATIC_HEXAHEDRON,
            "wedge": vtk.VTK_WEDGE, "c3d6": vtk.VTK_WEDGE,
            "wedge15": vtk.VTK_QUADRATIC_WEDGE, "c3d15": vtk.VTK_QUADRATIC_WEDGE,
            "triangle": vtk.VTK_TRIANGLE, "s3": vtk.VTK_TRIANGLE, "cps3": vtk.VTK_TRIANGLE, "cpe3": vtk.VTK_TRIANGLE, "cax3": vtk.VTK_TRIANGLE,
            "triangle6": vtk.VTK_QUADRATIC_TRIANGLE, "s6": vtk.VTK_QUADRATIC_TRIANGLE, "cps6": vtk.VTK_QUADRATIC_TRIANGLE, "cpe6": vtk.VTK_QUADRATIC_TRIANGLE, "cax6": vtk.VTK_QUADRATIC_TRIANGLE,
            "quad": vtk.VTK_QUAD, "s4": vtk.VTK_QUAD, "s4r": vtk.VTK_QUAD, "cps4": vtk.VTK_QUAD, "cpe4": vtk.VTK_QUAD, "cax4": vtk.VTK_QUAD,
            "quad8": vtk.VTK_QUADRATIC_QUAD, "s8": vtk.VTK_QUADRATIC_QUAD, "s8r": vtk.VTK_QUADRATIC_QUAD, "cps8": vtk.VTK_QUADRATIC_QUAD, "cpe8": vtk.VTK_QUADRATIC_QUAD, "cax8": vtk.VTK_QUADRATIC_QUAD,
        }
        mapped = [(vtk_map[str(kind).lower()], conn) for kind, conn in blocks if str(kind).lower() in vtk_map]
        if mapped:
            set_mixed_cells(grid, mapped, n_pts)
            return grid, n_pts

    quadratic = tet10_connectivity(mesh)
    cells = quadratic.T if quadratic is not None else np.asarray(mesh.t, dtype=int).T
    if cells.ndim == 2 and cells.shape[1] == 3:
        set_uniform_cells(grid, cells, vtk.VTK_TRIANGLE, n_pts)
    elif cells.ndim == 2 and cells.shape[1] == 8:
        set_uniform_cells(grid, cells, vtk.VTK_HEXAHEDRON, n_pts)
    elif cells.ndim == 2 and cells.shape[1] == 20:
        set_uniform_cells(grid, cells, vtk.VTK_QUADRATIC_HEXAHEDRON, n_pts)
    else:
        set_uniform_cells(
            grid, cells, vtk.VTK_QUADRATIC_TETRA if quadratic is not None else vtk.VTK_TETRA, n_pts
        )
    return grid, n_pts


def sample_fea_field_path(payload, coordinates, field_name: str = "Von Mises Stress"):
    """Interpolate any named FEA scalar field along ``coordinates`` ``(M, 3)``."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    from .result_fields import derived_nodal_field
    from .viewer_simulation import vtk_points_from_array

    grid, n_pts = _build_probe_grid(payload)
    values = None
    derived = derived_nodal_field(payload, field_name)
    if derived is not None:
        values = np.asarray(derived[0], dtype=float).reshape(-1)
    elif field_name == "Von Mises Stress" and payload.get("stress") is not None:
        values = np.asarray(payload["stress"], dtype=float).reshape(-1)
    elif field_name == "Displacement" and payload.get("displacement") is not None:
        d = np.asarray(payload["displacement"], dtype=float).reshape(-1, 3)
        values = np.linalg.norm(d, axis=1)
    elif field_name == "Safety Factor" and payload.get("safety_factor") is not None:
        values = np.asarray(payload["safety_factor"], dtype=float).reshape(-1)
    elif field_name in ("Equivalent Plastic Strain", "Plastic Strain") and payload.get("plastic_strain") is not None:
        values = np.asarray(payload["plastic_strain"], dtype=float).reshape(-1)
    elif payload.get(field_name) is not None:
        arr = np.asarray(payload[field_name], dtype=float)
        values = np.linalg.norm(arr, axis=1) if arr.ndim > 1 else arr.reshape(-1)

    if values is None or values.size < n_pts:
        return np.full(len(coordinates), np.nan, dtype=float)
    arr_vtk = numpy_to_vtk(np.ascontiguousarray(values[:n_pts]), deep=True)
    arr_vtk.SetName("ActiveField")
    grid.GetPointData().AddArray(arr_vtk)

    samples = vtk.vtkPolyData()
    samples.SetPoints(vtk_points_from_array(np.asarray(coordinates, dtype=float).T))
    probe = vtk.vtkProbeFilter()
    probe.SetInputData(samples)
    probe.SetSourceData(grid)
    probe.Update()
    fields = probe.GetOutput().GetPointData()
    valid = vtk_to_numpy(fields.GetArray("vtkValidPointMask")).astype(bool)
    sampled = vtk_to_numpy(fields.GetArray("ActiveField")).astype(float, copy=True)
    sampled[~valid] = np.nan
    return sampled


def sample_fea_path(payload, coordinates):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    from .viewer_simulation import vtk_points_from_array

    grid, n_pts = _build_probe_grid(payload)
    stress_arr = np.asarray(payload.get("stress") if payload.get("stress") is not None else np.zeros(n_pts), dtype=float)
    disp_raw = payload.get("displacement")
    disp_arr = (
        np.asarray(disp_raw, dtype=float).reshape(-1, 3)
        if disp_raw is not None and np.asarray(disp_raw).size == 3 * n_pts
        else np.zeros((n_pts, 3), dtype=float)
    )
    for name, field in (("Stress", stress_arr[:n_pts]), ("Displacement", disp_arr[:n_pts])):
        array = numpy_to_vtk(np.ascontiguousarray(field), deep=True)
        array.SetName(name)
        grid.GetPointData().AddArray(array)

    samples = vtk.vtkPolyData()
    samples.SetPoints(vtk_points_from_array(np.asarray(coordinates, dtype=float).T))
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
