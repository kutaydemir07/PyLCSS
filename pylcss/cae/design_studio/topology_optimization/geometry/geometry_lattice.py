# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Continuous lattice cells trimmed against the actual CAD/STL boundary.

The analysis density supplies member sizing only. It never supplies the part
boundary or turns high-density design material into an unrequested solid zone.
An independent geometric sampling tolerance controls triangulation accuracy.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from ..manufacturing import lattice_families as families
from ..manufacturing.structures import (
    ManufacturingStructureOptions,
    _connect_lattice_components,
    _tpms_band_for_relative_density,
)
from .analytic_shapes import _convert_legacy_to_physical_shapes, _voxel_origin_cell


_STRUT_RADIUS_CURVES: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _drop_collapsed_faces(mesh: trimesh.Trimesh) -> None:
    faces = np.asarray(mesh.faces)
    mesh.update_faces((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2]))
    mesh.remove_unreferenced_vertices()


def geometry_triangle_mesh(geometry: Any, tolerance: float) -> trimesh.Trimesh:
    """Obtain an oriented, closed boundary without an occupancy conversion."""
    from ..integration.geometry_mapping import _surface_mesh_arrays
    arrays = _surface_mesh_arrays(geometry, allow_tessellation=False)
    if isinstance(geometry, trimesh.Trimesh):
        mesh = geometry.copy()
    elif arrays is not None:
        mesh = trimesh.Trimesh(*arrays, process=True)
    else:
        from .cad_features import _coerce_to_solid
        shape = _coerce_to_solid(geometry)
        if shape is None and isinstance(geometry, dict):
            for key in ("cad_shape", "shape", "cad", "source_shape", "mesh"):
                nested = geometry.get(key)
                if nested is not None and nested is not geometry:
                    shape = _coerce_to_solid(nested)
                    if shape is not None:
                        break
        if shape is None or not shape.isValid() or not shape.Solids():
            raise ValueError("Lattice generation requires a valid CAD solid or closed STL surface.")
        from .cad_tessellation import tessellate_cad_absolute
        points, triangles = tessellate_cad_absolute(shape, float(tolerance), 0.15)
        mesh = trimesh.Trimesh(points, triangles, process=True)
    # OCC poles/seams, and recovered vertices snapped onto a boundary plane,
    # leave triangles whose corners merge into one vertex. Remove exactly those
    # collapsed faces, without reorienting cavity shells. A thin triangle with
    # three distinct corners still closes the surface and must stay.
    mesh.merge_vertices()
    _drop_collapsed_faces(mesh)
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    if not mesh.is_winding_consistent:
        trimesh.repair.fix_winding(mesh)
    _drop_collapsed_faces(mesh)
    if not len(mesh.faces) or not mesh.is_winding_consistent or not mesh.is_watertight:
        raise ValueError("The CAD/STL lattice envelope must be a closed, consistently oriented surface.")
    # Preserve inward cavity shells. Fixing every component independently would
    # turn those holes into solid material. A wholly reversed boundary is safe
    # to reverse as a whole.
    if mesh.volume < 0:
        mesh.invert()
    return mesh


class _BoundaryDistance:
    """Native signed distance to one closed mesh, sampled slab by slab.

    Built from plain arrays, so worker processes rebuild the same triangle
    locator and sample disjoint slabs with exactly the serial code.
    """

    def __init__(self, vertices, faces):
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

        points = vtkPoints()
        points.SetData(numpy_to_vtk(np.asarray(vertices, dtype=np.float64), deep=True))
        faces = np.asarray(faces, dtype=np.int64)
        cells = vtkCellArray()
        cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(
            np.column_stack((np.full(len(faces), 3, dtype=np.int64), faces)).ravel(), deep=True))
        self._poly = vtkPolyData()
        self._poly.SetPoints(points)
        self._poly.SetPolys(cells)
        self._distance = vtkImplicitPolyDataDistance()
        self._distance.SetInput(self._poly)

    def at_points(self, points) -> np.ndarray:
        """Signed distance, negative outside, at arbitrary points."""
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        from vtkmodules.vtkCommonCore import vtkDoubleArray

        points = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape((-1, 3)))
        if not len(points):
            return np.zeros(0)
        values = vtkDoubleArray()
        self._distance.FunctionValue(numpy_to_vtk(points, deep=True), values)
        return -vtk_to_numpy(values).astype(float)

    def closest_points(self, points) -> np.ndarray:
        """Nearest point on the surface to each point."""
        points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
        out = np.empty_like(points)
        closest = [0.0, 0.0, 0.0]
        for index, point in enumerate(points):
            self._distance.EvaluateFunctionAndGetClosestPoint(point.tolist(), closest)
            out[index] = closest
        return out

    def sample(self, slab_axes):
        """Signed distance, negative outside, at every node of one slab; and the native node count."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkImagingHybrid import vtkSampleFunction

        sampler = vtkSampleFunction()
        sampler.SetImplicitFunction(self._distance)
        sampler.SetModelBounds(*(float(value) for axis in slab_axes for value in (axis[0], axis[-1])))
        # A final one-plane slab uses two coincident native planes; publish
        # only its first plane. vtkSampleFunction requires at least two.
        native_dims = tuple(max(2, len(axis)) for axis in slab_axes)
        sampler.SetSampleDimensions(*native_dims)
        sampler.ComputeNormalsOff()
        sampler.SetOutputScalarTypeToFloat()
        sampler.Update()
        values = vtk_to_numpy(sampler.GetOutput().GetPointData().GetScalars())
        native = values.reshape(native_dims, order="F")
        return -native[tuple(slice(0, len(axis)) for axis in slab_axes)], int(np.prod(native_dims))


_WORKER_DISTANCE = None


def _start_distance_worker(vertices, faces):
    global _WORKER_DISTANCE
    _WORKER_DISTANCE = _BoundaryDistance(vertices, faces)


def _distance_in_worker(slab_axes):
    return _WORKER_DISTANCE.sample(slab_axes)


def _direct_mesh_signed_distance_grid(mesh: trimesh.Trimesh, axes: tuple[np.ndarray, ...], *,
                                      max_chunk_points=1_000_000,
                                      progress_callback=None, report=None) -> np.ndarray:
    from itertools import product
    from pylcss.process_utils import worker_process_count, worker_process_pool

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    # Sample bounded slabs with one native triangle locator per process.
    # Coarsening each axis to an arbitrary node count erases bores and thin
    # protected regions, even when the subsequent lattice grid has adequate
    # physical resolution.
    dims = tuple(len(axis) for axis in axes)
    field = np.empty(dims, dtype=np.float32)
    chunk_dims = np.asarray(dims, dtype=int)
    while np.prod(np.maximum(chunk_dims, 2), dtype=np.int64) > max_chunk_points:
        dimension = int(np.argmax(chunk_dims))
        chunk_dims[dimension] = max(1, (int(chunk_dims[dimension]) + 1) // 2)
    starts = tuple(range(0, dims[index], int(chunk_dims[index])) for index in range(3))
    slabs = [tuple(slice(start[index], min(start[index] + int(chunk_dims[index]), dims[index]))
                   for index in range(3)) for start in product(*starts)]
    slab_axes = [tuple(axis[selection] for axis, selection in zip(axes, slices)) for slices in slabs]
    slab_count = len(slabs)
    largest_native_chunk = 0

    def store(number, slices, sampled):
        nonlocal largest_native_chunk
        values, native_points = sampled
        field[slices] = values
        largest_native_chunk = max(largest_native_chunk, native_points)
        if callable(progress_callback):
            progress_callback(f"Measuring distance to the part surface ({number + 1} of {slab_count})")

    if callable(progress_callback):
        progress_callback(f"Measuring distance to the part surface (0 of {slab_count})")
    workers = worker_process_count(slab_count)
    if workers > 1:
        with worker_process_pool(workers, _start_distance_worker, (vertices, faces)) as pool:
            for number, (slices, sampled) in enumerate(zip(slabs, pool.map(_distance_in_worker, slab_axes))):
                store(number, slices, sampled)
    else:
        distance = _BoundaryDistance(vertices, faces)
        for number, (slices, axes_of_slab) in enumerate(zip(slabs, slab_axes)):
            store(number, slices, distance.sample(axes_of_slab))
    if report is not None:
        steps = [float(axis[1] - axis[0]) if len(axis) > 1 else 0. for axis in axes]
        report.update(method="Native triangle signed distance at every requested node",
                      grid_shape=list(dims), evaluated_node_count=int(np.prod(dims, dtype=np.int64)),
                      sampling_spacing=steps, coarse_grid_interpolation=False,
                      native_chunk_count=slab_count, maximum_chunk_points=int(max_chunk_points),
                      largest_native_chunk_points=largest_native_chunk,
                      cell_half_diagonal=float(np.linalg.norm(steps) * .5))
    return field


def _interpolate_distance_grid(field: np.ndarray, target_axes: tuple[np.ndarray, ...], src_axes: tuple[np.ndarray, ...]) -> np.ndarray:
    res = np.asarray(field, dtype=np.float32)
    for dim, (t_axis, s_axis) in enumerate(zip(target_axes, src_axes)):
        if len(t_axis) == len(s_axis) and np.allclose(t_axis, s_axis):
            continue
        step = (s_axis[-1] - s_axis[0]) / max(len(s_axis) - 1, 1)
        coords = (t_axis - s_axis[0]) / (step if step > 0 else 1.0)
        moved = np.moveaxis(res, dim, 0)
        low = np.floor(coords).astype(int)
        frac = (coords - low).reshape((-1,) + (1,) * (moved.ndim - 1)).astype(np.float32)
        low_c = np.clip(low, 0, len(moved) - 1)
        high_c = np.clip(low + 1, 0, len(moved) - 1)
        moved = moved[low_c] * (1.0 - frac) + moved[high_c] * frac
        res = np.moveaxis(moved, 0, dim)
    return res


def mesh_signed_distance_grid(mesh: trimesh.Trimesh, axes: tuple[np.ndarray, ...], *,
                              progress_callback=None, report=None,
                              max_chunk_points=1_000_000) -> np.ndarray:
    """Sample every physical grid node with bounded native temporary memory."""
    axes = tuple(np.asarray(axis, dtype=float) for axis in axes)
    if len(axes) != 3 or any(axis.ndim != 1 or not len(axis) or not np.isfinite(axis).all()
                             for axis in axes):
        raise ValueError("Signed-distance sampling needs three finite coordinate axes")
    for axis in axes:
        if len(axis) > 1 and (np.any(np.diff(axis) <= 0.) or
                not np.allclose(np.diff(axis), axis[1] - axis[0], rtol=1e-9, atol=1e-12)):
            raise ValueError("Signed-distance axes must be uniformly spaced and increasing")
    if int(max_chunk_points) < 8:
        raise ValueError("Signed-distance chunk size must allow at least eight native nodes")
    return _direct_mesh_signed_distance_grid(mesh, axes, progress_callback=progress_callback,
                                             report=report, max_chunk_points=max_chunk_points)


def _sample_analysis(field: np.ndarray, axes, lower, cell, *, order=1):
    # Broadcast one-dimensional coordinate transforms without allocating three
    # complete physical coordinate volumes.
    result = np.asarray(field, dtype=float)
    for dimension, axis in enumerate(axes):
        coords = ((axis - lower[dimension]) / cell[dimension] - 0.5)
        moved = np.moveaxis(result, dimension, 0)
        low = np.floor(coords).astype(int)
        fraction = (coords - low).reshape((-1,) + (1,) * (moved.ndim - 1))
        first = moved[np.clip(low, 0, len(moved) - 1)]
        if order:
            second = moved[np.clip(low + 1, 0, len(moved) - 1)]
            moved = first * (1.0 - fraction) + second * fraction
        else:
            moved = moved[np.clip(np.rint(coords).astype(int), 0, len(moved) - 1)]
        result = np.moveaxis(moved, 0, dimension)
    return result.astype(np.float32)


def _mask_distance(mask, axes, lower, cell):
    padded = np.pad(np.asarray(mask, dtype=bool), 1)
    field = ndi.distance_transform_edt(padded, sampling=cell) - ndi.distance_transform_edt(~padded, sampling=cell)
    return _sample_analysis(field, axes, lower - cell, cell)


def _residual_preserved_mask(saved, shapes, boxes, cylinders, bounds, tolerance):
    """Retain mask-only constraints after replacing coarse exact-region copies."""
    if saved is None:
        return None
    retained = np.asarray(saved, dtype=bool).copy()
    if not np.any(retained):
        return None
    if shapes:
        from ..integration.voxelization import _surface_design_domain_grid
        for raw in shapes:
            mesh = geometry_triangle_mesh(raw, tolerance)
            coarse = _surface_design_domain_grid(
                {"vertices": mesh.vertices, "faces": mesh.faces}, bounds, *retained.shape)
            if coarse is None:
                raise ValueError("The old non-design mask cannot be reconciled with its exact geometry.")
            retained &= ~np.asarray(coarse, dtype=bool)
    if boxes or cylinders:
        from ..manufacturing.structures import passive_region_masks
        coarse, _ = passive_region_masks(retained.shape, solid_boxes=boxes, solid_cylinders=cylinders)
        retained &= ~coarse
    return retained if np.any(retained) else None


def _strut_distance(unit, mode, shape, scale=(1.0, 1.0, 1.0)):
    """Distance to the nearest strut centreline in units of the X pitch.

    ``scale`` is the cell's ``(Lx, Ly, Lz) / Lx``. Measuring in the stretched
    cell keeps strut sections round when the cell is not cubic.
    """
    scale = tuple(float(value) for value in scale)
    result = np.full(shape, np.inf, dtype=np.float32)
    for start, end in families._tiled_edges(mode):
        vector = (end - start) * np.asarray(scale)
        offset = tuple((unit[axis] - start[axis]) * scale[axis] for axis in range(3))
        projection = sum(offset[axis] * vector[axis] for axis in range(3)) / np.dot(vector, vector)
        projection = np.clip(projection, 0.0, 1.0)
        distance = sum((offset[axis] - projection * vector[axis]) ** 2 for axis in range(3))
        np.minimum(result, distance, out=result)
    return np.sqrt(result)


def _radius_for_density(mode, density):
    # Calibrate true continuous cylinder radii, without the raster allowance
    # used to keep one-voxel members alive in the analysis representation.
    if mode not in _STRUT_RADIUS_CURVES:
        samples = 36
        axes = tuple(((np.arange(samples) + .5) / samples).reshape(
            tuple(samples if index == dimension else 1 for index in range(3))) for dimension in range(3))
        distances = np.sort(_strut_distance(axes, mode, (samples,) * 3).ravel())
        fractions = np.linspace(.001, .95, 512)
        _STRUT_RADIUS_CURVES[mode] = fractions, np.quantile(distances, fractions)
    fractions, radii = _STRUT_RADIUS_CURVES[mode]
    return np.interp(np.clip(density, .001, .95), fractions, radii).astype(np.float32)


_NORMALIZED_TPMS_LUT: dict[str, np.ndarray] = {}


def _normalized_tpms_half_thickness(mode, relative):
    """Half wall thickness, in pitch units, of a gradient-normalized sheet at ``relative``.

    Read from the sorted ``|f / |grad f||`` of one periodic cell, evaluated
    with the same normalization the build uses, so it holds at any density
    rather than only in the thin-wall limit ``t = rho * pitch / area``.
    """
    from .lattice_fields import gradient_normalized_tpms_sdf

    table = _NORMALIZED_TPMS_LUT.get(mode)
    if table is None:
        samples, pad = 64, 2
        field = families.tpms_implicit_field((samples + 2 * pad,) * 3, mode, float(samples),
                                             origin=(-pad, -pad, -pad))
        normalized = gradient_normalized_tpms_sdf(field, (1.0 / samples,) * 3)
        table = np.sort(np.abs(normalized[pad:-pad, pad:-pad, pad:-pad]).ravel().astype(float))
        _NORMALIZED_TPMS_LUT[mode] = table
    requested = np.clip(np.asarray(relative, dtype=float), 0.0, 1.0)
    indices = np.clip(np.ceil(requested * table.size).astype(int) - 1, 0, table.size - 1)
    return table[indices]


_SKELETAL_CHORD_TABLES: dict[str, tuple[np.ndarray, np.ndarray]] = {}

#: Strut length per volume of the relaxed Voronoi foam, times pitch squared.
#: A Poisson-Voronoi foam has 5.83; two Lloyd steps lower it. The larger value
#: gives the thinner (resolution-conservative) strut.
VORONOI_STRUT_LENGTH_DENSITY = 5.9


def _skeletal_mean_chord(mode, relative):
    """Mean solid chord ``4 rho / S_V``, in pitch units, of a skeletal TPMS network."""
    table = _SKELETAL_CHORD_TABLES.get(mode)
    if table is None:
        from skimage.measure import mesh_surface_area

        samples, pad = 48, 2
        field = families.tpms_implicit_field((samples + 2 * pad,) * 3, mode, float(samples),
                                             origin=(-pad, -pad, -pad))
        core = field[pad:-pad, pad:-pad, pad:-pad]
        densities = np.linspace(0.03, 0.6, 20)
        chords = []
        for rho in densities:
            band = float(_tpms_band_for_relative_density(np.asarray(rho), mode))
            vertices, faces, _, _ = marching_cubes(field, level=band)
            centroids = vertices[faces].mean(axis=1)
            inside = np.all((centroids >= pad) & (centroids < pad + samples), axis=1)
            area = float(mesh_surface_area(vertices, faces[inside])) / float(samples ** 2)
            occupancy = float(np.mean(core <= band))
            chords.append(4.0 * occupancy / max(area, 1e-9))
        table = densities, np.asarray(chords)
        _SKELETAL_CHORD_TABLES[mode] = table
    densities, chords = table
    return float(np.interp(float(relative), densities, chords))


def member_fraction_for_density(family, relative):
    """Thinnest designed member, as a fraction of the pitch, at relative density ``relative``.

    The member each family is calibrated to: strut diameter (struts, Voronoi
    foam), wall thickness (sheet TPMS, prismatic walls), or mean solid chord
    (skeletal TPMS, spinodoid). Build planning sizes its grid on this.
    """
    rho = float(np.clip(float(relative), 1e-4, 1.0))
    if family.is_strut:
        return 2.0 * float(_radius_for_density(family.key, rho))
    if family.is_voronoi:
        return 2.0 * math.sqrt(rho / (math.pi * VORONOI_STRUT_LENGTH_DENSITY))
    if family.is_mesh_lattice:
        from .lattice_mesh import MESH_LATTICE_STRUT_LENGTH_DENSITY

        return 2.0 * math.sqrt(rho / (math.pi * MESH_LATTICE_STRUT_LENGTH_DENSITY))
    if family.is_spinodoid:
        from .lattice_conformal import spinodoid_mean_chord

        return spinodoid_mean_chord(rho)
    if family.is_prismatic:
        from .lattice_fields import prismatic_half_wall_for_density

        return 2.0 * float(prismatic_half_wall_for_density(family.base, rho))
    if family.is_tpms and family.wall_mode == "skeletal":
        return _skeletal_mean_chord(family.key, rho)
    # Sheet: material volume over midsurface area.
    return rho / families.tpms_specific_surface_area(family.key)


def _tpms_member_band(options, pitch, thickness, relative):
    family = options.family
    fraction = families.tpms_specific_surface_area(options.mode) * thickness / pitch
    if family.wall_mode == "skeletal":
        fraction *= .5
    floor = _tpms_band_for_relative_density(np.asarray(np.clip(fraction, .02, .8)), options.mode)
    if relative is None:
        return floor
    return np.maximum(floor, _tpms_band_for_relative_density(relative, options.mode))


def _built_member(options, pitch, thickness, level_shift, contour_level):
    """Dimensions of the fitted periodic cell away from clips and ligaments."""
    relative = options.target_relative_density or None
    if options.variable_density or relative == 1.0:
        return {}
    shift = level_shift - contour_level
    family = options.family
    if family.is_strut:
        radius = thickness / 2.
        if relative is not None:
            calibrated = float(_radius_for_density(options.mode, relative))
            radius = max(radius, pitch * calibrated * options.member_scale)
        fitted = max(radius + shift, thickness / 2. - contour_level)
        return {"label": "Strut diameter", "value": 2. * fitted}
    if family.is_tpms:
        hybrid = str(getattr(options, "hybrid_second_family", "") or "").strip().lower() not in {"", "none"}
        if family.wall_mode == "skeletal" or hybrid:
            # A hybrid has two cells, each with its own wall; no single value.
            return {}
        scale = 2. * np.pi / pitch
        floor = _tpms_member_band(options, pitch, thickness, None) - contour_level * scale
        band = max(floor, _tpms_member_band(options, pitch, thickness, relative) + shift * scale)
        unit_field = families.tpms_unit_cell_field(options.mode, 64)
        fraction = float(np.mean(np.abs(unit_field) <= band))
        equivalent = fraction * pitch / families.tpms_specific_surface_area(options.mode)
        return {
            "label": "Equivalent TPMS wall thickness",
            "value": equivalent,
            "description": "Fitted cell material volume divided by its midsurface area. Local thickness varies.",
        }
    if family.is_aperiodic:
        return {}
    return {"label": "Wall thickness", "value": max(thickness + 2. * shift, thickness - 2. * contour_level)}


def lattice_unit_cell_section(family, relative_density, samples=48):
    """Return a central section of the selected periodic or stochastic pattern for setup."""
    options = ManufacturingStructureOptions(mode=family, target_relative_density=relative_density)
    if options.family is None:
        raise ValueError("Choose a supported lattice family.")
    if relative_density == 1.0:
        return np.ones((samples, samples), dtype=bool)
    axis = (np.arange(samples) + .5) / samples
    level = _lattice_level((axis, axis, np.array([.5])), np.zeros(3), 1.,
                           1. / 24., options, float(relative_density), None, np.ones(3),
                           upper=np.ones(3))
    return level[:, :, 0] > 0.


def cell_coordinate_settings(options, lower, upper, pitch, cell_scale, *, axes=None) -> dict[str, Any]:
    """Keyword arguments of :func:`build_cell_coordinates` for ``options``, plus ``upper``.

    Shared by the level field and by anything that must reproduce its cells
    (the 1-D/2-D analysis export inverts this map).
    """
    px = float(pitch)
    py = float(options.cell_size_y_voxels) * cell_scale if float(getattr(options, "cell_size_y_voxels", 0.0) or 0.0) > 0.0 else px
    pz = float(options.cell_size_z_voxels) * cell_scale if float(getattr(options, "cell_size_z_voxels", 0.0) or 0.0) > 0.0 else px
    if upper is None:
        upper = np.array([float(axes[i][-1]) if len(axes[i]) else float(lower[i]) + px for i in range(3)], dtype=float)
    cell_end_mm = (
        float(options.cell_size_end_voxels) * cell_scale
        if float(getattr(options, "cell_size_end_voxels", 0.0) or 0.0) > 0.0
        else 0.0
    )
    cell_size_mode = str(getattr(options, "cell_size_grading_mode", "Uniform") or "Uniform")
    cell_size_fn = None
    if cell_size_mode in {"Formula", "Field File"}:
        from .lattice_fields import cell_size_field_function

        cell_size_fn = cell_size_field_function(
            cell_size_mode, np.asarray(lower, dtype=float), np.asarray(upper, dtype=float),
            formula=str(getattr(options, "cell_size_formula", "") or ""),
            field_path=str(getattr(options, "cell_size_field_path", "") or ""),
        )
    return {
        "upper": np.asarray(upper, dtype=float),
        "pitch_xyz": (px, py, pz),
        "coordinate_system": getattr(options, "coordinate_system", "Cartesian"),
        "rotation_deg": (
            float(getattr(options, "rotation_x_deg", 0.0)),
            float(getattr(options, "rotation_y_deg", 0.0)),
            float(getattr(options, "rotation_z_deg", 0.0)),
        ),
        "phase_offset": (
            float(getattr(options, "phase_offset_x", 0.0)),
            float(getattr(options, "phase_offset_y", 0.0)),
            float(getattr(options, "phase_offset_z", 0.0)),
        ),
        "cylindrical_axis": getattr(options, "cylindrical_axis", "Z"),
        "cylindrical_circumferential_cells": int(getattr(options, "cylindrical_circumferential_cells", 12)),
        "cell_size_grading_mode": cell_size_mode,
        "cell_size_end_mm": cell_end_mm,
        "cell_size_fn": cell_size_fn,
    }


def _lattice_level(
    axes,
    lower,
    pitch,
    thickness,
    options,
    relative,
    member_plan,
    analysis_cell,
    *,
    upper=None,
    envelope_sdf=None,
    spacing=None,
    return_raw_tpms: bool = False,
    report=None,
):
    """Positive-inside level field of the selected cell family.

    ``relative`` of ``None`` asks for the member floor alone: the thinnest
    wall or strut the family may be built with (``thickness``). The uniform
    density fit relies on that meaning to keep low targets from erasing members.
    """
    from .lattice_fields import (
        build_cell_coordinates,
        gradient_normalized_tpms_sdf,
        prismatic_level_field,
        sigmoid_blend_weight,
    )

    shape = tuple(len(axis) for axis in axes)
    settings = cell_coordinate_settings(options, lower, upper, pitch, float(np.mean(analysis_cell)), axes=axes)
    px, py, pz = settings["pitch_xyz"]
    upper = settings.pop("upper")
    cell_size_mode = settings["cell_size_grading_mode"]
    cell_size_report: dict[str, Any] | None = {} if report is not None else None
    coordinates = build_cell_coordinates(
        axes,
        np.asarray(lower, dtype=float),
        np.asarray(upper, dtype=float),
        report=cell_size_report,
        **settings,
    )
    if cell_size_report:
        report["cell_size_grading"] = {"mode": cell_size_mode, **cell_size_report}
    family = options.family
    if member_plan is not None and family is not None and family.is_strut:
        nodes = lower + np.asarray(member_plan.nodes_fractional) * (analysis_cell * np.asarray(member_plan.grid_shape))
        points = tuple((axis - lower[dimension]).reshape(
            tuple(len(axis) if index == dimension else 1 for index in range(3))) for dimension, axis in enumerate(axes))
        result = np.full(shape, -np.inf, dtype=np.float32)
        for member, radius in zip(member_plan.members, member_plan.radii_voxels):
            start, end = nodes[member] - lower
            vector = end - start
            projection = np.clip(sum((points[index] - start[index]) * vector[index] for index in range(3))
                                 / max(float(np.dot(vector, vector)), 1e-30), 0., 1.)
            distance = np.sqrt(sum(((points[index] - start[index]) - projection * vector[index]) ** 2 for index in range(3)))
            np.maximum(result, radius * float(np.mean(analysis_cell)) - distance, out=result)
        return (result, None, None) if return_raw_tpms else result

    if family is not None and family.is_tpms:
        phase = tuple(coordinate * (2.0 * np.pi) for coordinate in coordinates)
        implicit = np.broadcast_to(family.implicit(*phase), shape).astype(np.float32, copy=False)
        # Optional multi-morphology hybrid S-blending with a second TPMS surface
        sec_name = str(getattr(options, "hybrid_second_family", "") or "").strip()
        blend = None  # (weight, second-family options, amplitude ratio) of a hybrid
        if sec_name and sec_name.lower() != "none":
            sec_fam = families.family_for(sec_name)
            if sec_fam is None or not sec_fam.is_tpms or sec_fam.implicit is None:
                raise ValueError(f"The hybrid blend cell {sec_name!r} is not a TPMS family.")
            if sec_fam.wall_mode != family.wall_mode:
                raise ValueError("A hybrid blend needs two sheet or two skeletal TPMS cells, not one of each.")
            imp_b = np.broadcast_to(sec_fam.implicit(*phase), shape).astype(np.float32, copy=False)
            # Normalize both implicit amplitudes so the S-blend has balanced wall thickness
            std_a = max(float(np.std(implicit)), 1e-6)
            std_b = max(float(np.std(imp_b)), 1e-6)
            w_blend = sigmoid_blend_weight(
                axes,
                np.asarray(lower, dtype=float),
                np.asarray(upper, dtype=float),
                axis=getattr(options, "hybrid_blend_axis", "Z"),
                transition_width=float(getattr(options, "hybrid_transition_width", 0.15)),
                envelope_sdf=envelope_sdf,
            )
            implicit = ((1.0 - w_blend) * implicit + w_blend * (imp_b * (std_a / std_b))).astype(np.float32)
            from dataclasses import replace

            blend = w_blend, replace(options, mode=sec_fam.key, hybrid_second_family=""), std_a / std_b

        if bool(getattr(options, "normalize_tpms_thickness", False)) and family.wall_mode == "sheet" and spacing is not None:
            sdf_mid = gradient_normalized_tpms_sdf(implicit, spacing)
            half_t = np.float32(0.5 * thickness)
            if relative is not None:
                calibrated = _normalized_tpms_half_thickness(options.mode, relative) * float(pitch)
                if blend is not None:
                    # Each cell keeps its own calibration across the transition.
                    weight, second, _ = blend
                    calibrated = ((1.0 - weight) * calibrated
                                  + weight * _normalized_tpms_half_thickness(second.mode, relative) * float(pitch))
                half_t = np.maximum(half_t, np.asarray(calibrated, dtype=np.float32))
            level_out = (half_t - np.abs(sdf_mid)).astype(np.float32)
            return (level_out, sdf_mid, half_t) if return_raw_tpms else level_out

        band = _tpms_member_band(options, pitch, thickness, relative)
        if blend is not None:
            # The second cell's band, in the first cell's amplitude units, so
            # each side of the transition is sized by its own calibration.
            weight, second, ratio = blend
            band_b = _tpms_member_band(second, pitch, thickness, relative) * ratio
            band = ((1.0 - weight) * band + weight * band_b).astype(np.float32)
        level = band - (implicit if family.wall_mode == "skeletal" else np.abs(implicit))
        level_out = (level * (pitch / (2.0 * np.pi))).astype(np.float32)
        return (level_out, implicit, band) if return_raw_tpms else level_out

    if family is not None and family.is_strut:
        unit = tuple(np.mod(coordinate, 1.0) for coordinate in coordinates)
        cartesian = str(getattr(options, "coordinate_system", "Cartesian") or "Cartesian") == "Cartesian"
        stretch = (1.0, py / px, pz / px) if cartesian else (1.0, 1.0, 1.0)
        distance = _strut_distance(unit, options.mode, shape, stretch)
        radius = thickness / (2.0 * pitch)
        if relative is not None:
            radius = np.maximum(radius, _radius_for_density(options.mode, relative) * options.member_scale)
        level_out = ((radius - distance) * pitch).astype(np.float32)
        return (level_out, None, None) if return_raw_tpms else level_out

    if family is not None and family.is_spinodoid:
        from .lattice_conformal import spinodoid_level_field

        level_out = spinodoid_level_field(
            axes,
            np.asarray(lower, dtype=float),
            pitch,
            relative,
            thickness=thickness,
            theta_deg=(
                float(getattr(options, "spinodoid_theta_x", 90.0)),
                float(getattr(options, "spinodoid_theta_y", 90.0)),
                float(getattr(options, "spinodoid_theta_z", 90.0)),
            ),
            seed=int(getattr(options, "spinodoid_seed", 42)),
        )
        return (level_out, None, None) if return_raw_tpms else level_out

    if family is not None and family.is_voronoi:
        from .lattice_conformal import voronoi_level_field

        level_out = voronoi_level_field(
            axes,
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
            pitch,
            thickness,
            relative,
            seed_count=int(getattr(options, "voronoi_seed_count", 0)),
            random_seed=int(getattr(options, "voronoi_seed", 42)),
            fillet_radius=float(getattr(options, "smooth_blend_radius_mm", 0.0)),
            envelope_sdf=envelope_sdf,
            report=report,
        )
        return (level_out, None, None) if return_raw_tpms else level_out

    if family is not None and family.is_mesh_lattice:
        from .lattice_mesh import mesh_lattice_level_field

        nominal = float(options.target_relative_density or 0.0) or float(
            getattr(options, "grading_max_density", 0.3) or 0.3)
        level_out = mesh_lattice_level_field(
            axes,
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
            pitch,
            thickness,
            relative,
            nominal_density=nominal,
            mesh_path=str(getattr(options, "mesh_lattice_file", "") or ""),
            mesh_cell=str(getattr(options, "mesh_lattice_cell", "Mesh edges") or "Mesh edges"),
            envelope_sdf=envelope_sdf,
            fillet_radius=float(getattr(options, "smooth_blend_radius_mm", 0.0)),
            report=report,
        )
        return (level_out, None, None) if return_raw_tpms else level_out

    # Unified 2-D extruded prismatic families (Hexagonal Honeycomb, Auxetic
    # Honeycomb, Triangular Isogrid, Square Grid) with consistent pitch & density.
    base_key = family.base if family is not None else "honeycomb"
    level_out = prismatic_level_field(
        base_key,
        coordinates[0],
        coordinates[1],
        coordinates[2],
        shape,
        pitch,
        thickness,
        relative,
        extrusion_axis=getattr(options, "extrusion_axis", "Z"),
        cell_sizes=(px, py, pz) if str(getattr(options, "coordinate_system", "Cartesian") or "Cartesian") == "Cartesian" else None,
    )
    return (level_out, None, None) if return_raw_tpms else level_out


def _double_precision_contour(field, spacing, origin, level):
    """Contour the same nodal field with native double-precision coordinates.

    VTK's image-data fast path returns float32 points despite the precision
    request. An explicit structured grid is needed to retain double precision.
    Populate XYZ by broadcasting, without three full meshgrid temporaries.
    """
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints, VTK_DOUBLE
    from vtkmodules.vtkCommonDataModel import vtkStructuredGrid
    from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm
    from vtkmodules.vtkFiltersCore import vtkContourFilter

    nx, ny, nz = field.shape
    coordinates = np.empty((nz, ny, nx, 3), dtype=np.float64)
    coordinates[..., 0] = origin[0] + spacing[0] * np.arange(nx)
    coordinates[..., 1] = (origin[1] + spacing[1] * np.arange(ny))[None, :, None]
    coordinates[..., 2] = (origin[2] + spacing[2] * np.arange(nz))[:, None, None]
    points = vtkPoints()
    points.SetData(numpy_to_vtk(coordinates.reshape(-1, 3), deep=False))
    scalars = np.asarray(field).ravel(order='F')
    grid = vtkStructuredGrid()
    grid.SetDimensions(nx, ny, nz)
    grid.SetPoints(points)
    grid.GetPointData().SetScalars(numpy_to_vtk(scalars, deep=False))
    contour = vtkContourFilter()
    contour.SetInputData(grid)
    contour.SetValue(0, level)
    contour.SetOutputPointsPrecision(vtkAlgorithm.DOUBLE_PRECISION)
    contour.ComputeNormalsOff()
    contour.ComputeScalarsOff()
    contour.Update()
    output = contour.GetOutput()
    if not output.GetNumberOfPoints() or output.GetPoints().GetDataType() != VTK_DOUBLE:
        raise ValueError('Native contour did not return double-precision surface coordinates.')
    vertices = vtk_to_numpy(output.GetPoints().GetData()).copy()
    faces = vtk_to_numpy(output.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
    return vertices, faces


#: Largest volume change an isotropic remesh may make before it is rejected.
REMESH_VOLUME_TOLERANCE = 0.003


def _remesh_lattice_surface(mesh: trimesh.Trimesh, target: float):
    """Isotropic remeshing (MeshLab/VCG) of a closed lattice surface, kept only if it stays valid.

    Marching cubes leaves slivers that a downstream tetrahedral mesher or a
    surface analysis handles badly. The remeshed surface must stay closed and
    consistently wound, not intersect itself and keep its volume within
    ``REMESH_VOLUME_TOLERANCE``; otherwise the contour is kept and the report
    says why.
    """
    import time

    from .mesh_screening import screen_mesh_intersections

    start = time.perf_counter()
    before_angles = np.degrees(mesh.face_angles.min(axis=1))
    report = {"applied": False, "source_faces": int(len(mesh.faces)), "target_edge_mm": float(target),
              "source_sliver_share": float(np.mean(before_angles < 15.0))}
    try:
        import pymeshlab

        mesh_set = pymeshlab.MeshSet()
        mesh_set.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, dtype=np.float64),
                                         np.asarray(mesh.faces, dtype=np.int32)))
        mesh_set.meshing_isotropic_explicit_remeshing(
            iterations=5, targetlen=pymeshlab.PureValue(float(target)), featuredeg=45.0,
            checksurfdist=True, maxsurfdist=pymeshlab.PureValue(0.05 * float(target)),
        )
        result = mesh_set.current_mesh()
        remeshed = trimesh.Trimesh(np.asarray(result.vertex_matrix(), dtype=float),
                                   np.asarray(result.face_matrix(), dtype=np.int64), process=True)
    except Exception as exc:  # the contour stays a valid surface
        report["reason"] = f"Remeshing failed: {exc}"
        return mesh, report
    report["seconds"] = time.perf_counter() - start
    change = abs(float(remeshed.volume)) / max(abs(float(mesh.volume)), 1e-30) - 1.0
    report["volume_change"] = change
    if not remeshed.is_watertight or not remeshed.is_winding_consistent:
        report["reason"] = "The remeshed surface was not closed; the contour was kept."
        return mesh, report
    if abs(change) > REMESH_VOLUME_TOLERANCE:
        report["reason"] = f"Remeshing changed the volume by {100.0 * change:+.2f} %; the contour was kept."
        return mesh, report
    screening = screen_mesh_intersections(remeshed.vertices, remeshed.faces)
    if screening.get("screening_scope") != "full" or screening.get("self_intersecting_faces") != 0:
        report["reason"] = "The remeshed surface intersected itself; the contour was kept."
        return mesh, report
    after_angles = np.degrees(remeshed.face_angles.min(axis=1))
    report.update(applied=True, faces=int(len(remeshed.faces)), sliver_share=float(np.mean(after_angles < 15.0)),
                  minimum_angle_deg=float(after_angles.min()))
    return remeshed, report


def _contour_lattice_mesh(field, spacing, origin, level):
    """Retain contour topology when moving from grid to model coordinates."""
    vertices, faces, _, _ = marching_cubes(field, level=level, spacing=tuple(spacing),
                                          allow_degenerate=False, gradient_direction="descent")
    # skimage returns float32 vertices when removing degenerate triangles.
    # In-place translation at e.g. -90 mm rounded distinct contour vertices
    # onto each other, and trimesh then welded them into nonmanifold edges.
    # Promote before adding the physical origin; do not move the isovalue or
    # repair the surface to compensate for coordinate-rounding damage.
    vertices = vertices.astype(np.float64) + np.asarray(origin, dtype=np.float64)
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    method = 'Lewiner contour with double-precision model-space translation'
    reextracted = False
    minimum_edge = float(mesh.edges_unique_length.min(initial=np.inf))
    precision_sensitive = minimum_edge < float(np.min(spacing))*1e-4
    if not mesh.is_watertight or not mesh.is_winding_consistent or precision_sensitive:
        # A cast after extraction cannot recover vertices already collapsed
        # inside float32 interpolation. Re-extract the identical field and
        # isovalue once in double precision. No healing or isovalue shift.
        vertices, faces = _double_precision_contour(field, spacing, origin, level)
        mesh = trimesh.Trimesh(vertices, faces, process=True)
        method = 'VTK structured-grid contour with double-precision points'
        reextracted = True
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("The sampled lattice boundary is not closed and consistently oriented. "
                         "Increase lattice sampling quality; no surface repair was substituted.")
    mesh.metadata['contour'] = {'method': method, 'precision_reextraction': reextracted,
                                'precision_sensitive_short_edges': precision_sensitive,
                                'isovalue': float(level), 'isovalue_changed': False,
                                'surface_healed': False}
    return mesh


def recover_geometry_lattice(density, bounds, cutoff, options: ManufacturingStructureOptions, *,
                             source_geometry, source_cad_shape=None, explicit_solid_shapes=(),
                             explicit_void_shapes=(), passive_solid_mask=None, passive_void_mask=None,
                             solid_boxes=(), void_boxes=(), solid_cylinders=(), void_cylinders=(),
                             joint_pin_cylinders=(), member_plan=None, surface_quality="Professional",
                             max_recovery_voxels=None, include_manufacturing_field=False,
                             progress_stage_callback=None, boundary_adaptation=False,
                             stress_refinement_mask=None, reserve_refined_sampling=False,
                             geometry_cache=None, **_):
    """Fill the geometric envelope with cells, preserving prescribed material.

    Numerical samples resolve the continuous surfaces; neither the source
    occupancy mask nor the SIMP cutoff determines the clipping boundary.
    """
    def stage(label):
        if callable(progress_stage_callback):
            progress_stage_callback(label)

    density = np.nan_to_num(np.asarray(density, dtype=float), nan=0., posinf=1., neginf=0.)
    if density.ndim != 3 or not density.size:
        raise ValueError("Lattice sizing density must be a nonempty 3-D array.")
    lower, cell = _voxel_origin_cell(density.shape, bounds)
    upper = lower + cell * np.asarray(density.shape)
    pitch = options.cell_size_voxels * float(np.mean(cell))
    thickness = options.member_thickness_voxels * float(np.mean(cell))
    family = options.family
    from ..integration.lattice_fit import plan_lattice_sampling
    adaptation = None
    stress_refinement = None
    if stress_refinement_mask is not None:
        stress_refinement = np.asarray(stress_refinement_mask, dtype=bool)
        if stress_refinement.shape != density.shape:
            raise ValueError('Stress refinement mask must match the physical lattice sizing grid.')
        if not np.any(stress_refinement):
            stress_refinement = None
    sampling_adaptation = None
    if boundary_adaptation or stress_refinement is not None or reserve_refined_sampling:
        if member_plan is not None:
            raise ValueError("Boundary cell refinement requires a periodic family, not an explicit member graph.")
        from .lattice_adaptation import plan_lattice_adaptation
        sampling_adaptation = plan_lattice_adaptation(pitch, thickness, family)
        if boundary_adaptation or stress_refinement is not None:
            adaptation = sampling_adaptation
    intervals, spacing, sampling_report = plan_lattice_sampling(
        upper - lower, pitch, thickness, family, surface_quality, max_samples=max_recovery_voxels,
        refined_pitch=None if sampling_adaptation is None else sampling_adaptation["refined_pitch_mm"])
    dims = tuple(int(value + 3) for value in intervals)
    # Offset samples from the bound planes. Contouring an entire plane of
    # exactly-zero distances can create zero-area triangles at cell junctions.
    axes = tuple(lower[index] + (np.arange(-1, int(intervals[index]) + 2) + .5) * spacing[index]
                 for index in range(3))
    contour_level = float(np.min(spacing)) * 1e-6
    tolerance = max(1e-6, min(0.1, float(np.min(spacing)) * 0.35))
    distance_reports = []
    def triangles(raw):
        return (geometry_triangle_mesh(raw, tolerance) if geometry_cache is None else
                geometry_cache.triangle_mesh(raw, tolerance))
    def sample_boundary(mesh, name):
        def build():
            details = {}
            result = mesh_signed_distance_grid(mesh, axes, progress_callback=stage, report=details)
            return result, details
        if geometry_cache is None:
            result, details = build()
        else:
            result, details = geometry_cache.get(geometry_cache.boundary_key(mesh, axes), build)
        details['boundary'] = name
        distance_reports.append(details)
        return result
    stage("Trimming the lattice to the part")
    envelope_mesh = triangles(source_geometry)
    envelope = sample_boundary(envelope_mesh, "Optimized CAD/STL envelope")
    original_boundary = None
    if source_cad_shape is not None:
        if source_cad_shape is source_geometry:
            original_boundary = envelope.copy()
        else:
            original = triangles(source_cad_shape)
            original_boundary = sample_boundary(original, "Original source CAD")
        np.minimum(envelope, original_boundary, out=envelope)
    if not np.any(envelope > 0):
        raise ValueError("The CAD/STL envelope contains no material samples at the selected resolution. "
                         "Check the closed source body and increase lattice sampling quality.")

    solid_level = np.full(dims, -np.inf, dtype=np.float32)
    void_level = np.full(dims, -np.inf, dtype=np.float32)
    from .bore_constraints import source_bore_records, conservative_bore_void_field
    bore_records = source_bore_records(source_cad_shape)
    if not bore_records:
        bore_records = source_bore_records(source_geometry)
    bore_allowances = []
    if bore_records:
        stage("Keeping hole clearances")
        void_level, bore_allowances = conservative_bore_void_field(axes, bore_records, spacing)
    region_meshes = {}
    prescribed_region_samples = []
    # Packed masks retain each region's identity without retaining another
    # float distance grid per region. They are discarded before contouring.
    prescribed_masks = []
    for shapes, result in ((explicit_solid_shapes, solid_level), (explicit_void_shapes, void_level)):
        for number, raw in enumerate(shapes):
            key = id(raw)
            if key not in region_meshes:
                region_meshes[key] = triangles(raw)
            sampled = sample_boundary(region_meshes[key],
                f"Prescribed {'solid' if result is solid_level else 'void'} {number + 1}")
            if result is solid_level:
                sample_count = int(np.count_nonzero(sampled > contour_level))
                if not sample_count:
                    raise ValueError("A prescribed solid region has no interior samples. "
                                     "Increase lattice sampling quality; the region was not discarded.")
                prescribed_region_samples.append({"kind": "CAD/STL solid", "index": number,
                                                   "sample_count": sample_count})
                prescribed_masks.append([(slice(0, dims[0]), np.packbits(sampled > contour_level))])
            np.maximum(result, sampled, out=result)
            del sampled
    analytic = _convert_legacy_to_physical_shapes((lower, upper), solid_boxes=solid_boxes, void_boxes=void_boxes,
                                               solid_cylinders=solid_cylinders, void_cylinders=void_cylinders)
    # Analytic evaluation is chunked so the temporary points array cannot
    # dominate the memory consumed by the geometry fields.
    analytic_counts = np.zeros(len(analytic), dtype=np.int64)
    analytic_masks = [[] for region in analytic]
    if analytic:
        for start in range(0, dims[0], 16):
            selection = slice(start, min(start + 16, dims[0]))
            points = np.stack(np.meshgrid(axes[0][selection], axes[1], axes[2], indexing="ij"), axis=-1)
            for number, region in enumerate(analytic):
                result = solid_level if region.is_solid else void_level
                sampled = -region.sdf(points)
                if region.is_solid:
                    analytic_counts[number] += np.count_nonzero(sampled > contour_level)
                    analytic_masks[number].append((selection, np.packbits(sampled > contour_level)))
                np.maximum(result[selection], sampled, out=result[selection])
            stage("Locating kept solid regions")
        for number, region in enumerate(analytic):
            if region.is_solid:
                if not analytic_counts[number]:
                    raise ValueError("A prescribed analytic solid has no interior samples. "
                                     "Increase lattice sampling quality; the region was not discarded.")
                prescribed_region_samples.append({"kind": "Analytic solid", "index": number,
                                                   "sample_count": int(analytic_counts[number])})
                prescribed_masks.append(analytic_masks[number])
        del analytic_masks
    # Exact region records supersede their own coarse mask copies, while any
    # independent saved mask-only constraints remain prescribed geometry.
    residual_solid = _residual_preserved_mask(passive_solid_mask, tuple(region_meshes[id(raw)] for raw in explicit_solid_shapes),
                                             solid_boxes, solid_cylinders, (lower, upper), tolerance)
    residual_void = _residual_preserved_mask(passive_void_mask, tuple(region_meshes[id(raw)] for raw in explicit_void_shapes),
                                            void_boxes, void_cylinders, (lower, upper), tolerance)
    if residual_solid is not None:
        sampled = _mask_distance(residual_solid, axes, lower, cell)
        count = int(np.count_nonzero(sampled > contour_level))
        if not count and np.any(residual_solid):
            raise ValueError("A saved prescribed solid mask has no interior samples at the selected resolution.")
        if count:
            prescribed_region_samples.append({"kind": "Saved solid mask", "sample_count": count})
            prescribed_masks.append([(slice(0, dims[0]), np.packbits(sampled > contour_level))])
        np.maximum(solid_level, sampled, out=solid_level)
        del sampled
    if residual_void is not None:
        np.maximum(void_level, _mask_distance(residual_void, axes, lower, cell), out=void_level)
    # A recovered STL may have approximated a collar. Its exact prescribed
    # body restores those faces, then the original source CAD still bounds the
    # part. Do not truncate non-design material to that approximated STL.
    np.maximum(envelope, solid_level, out=envelope)
    if original_boundary is not None:
        np.minimum(envelope, original_boundary, out=envelope)
    stage("Generating lattice cells")
    from .lattice_fields import (
        evaluate_density_grading_field,
        load_point_field,
        parse_attractors,
        smooth_max,
    )

    relative = None
    grading_mode = str(getattr(options, "grading_mode", "Uniform") or "Uniform").strip()
    is_graded_infill = not options.variable_density and grading_mode != "Uniform"
    grading_report = None
    if options.variable_density:
        relative = np.clip(_sample_analysis(density, axes, lower, cell),
                           options.minimum_relative_density, options.maximum_relative_density)
    elif is_graded_infill:
        field_points = field_values = None
        if grading_mode in {"Field File", "FEA Field"}:
            field_points, field_values = load_point_field(getattr(options, "grading_field_path", ""))
        attractors = (parse_attractors(getattr(options, "grading_attractors", ""))
                      if grading_mode == "Attractor" else None)
        relative = evaluate_density_grading_field(
            axes,
            lower,
            upper,
            mode=grading_mode,
            min_density=float(getattr(options, "grading_min_density", 0.15)),
            max_density=float(getattr(options, "grading_max_density", 0.55)),
            envelope_sdf=envelope,
            formula=str(getattr(options, "grading_formula", "") or ""),
            attractors=attractors,
            fea_points=field_points,
            fea_values=field_values,
            field_invert=bool(getattr(options, "grading_field_invert", False)),
        )
        inside = envelope > 0
        requested = np.asarray(relative, dtype=float)[inside] if np.any(inside) else np.asarray(relative, dtype=float)
        grading_report = {
            "mode": grading_mode,
            "minimum_density": float(getattr(options, "grading_min_density", 0.15)),
            "maximum_density": float(getattr(options, "grading_max_density", 0.55)),
            "mean_requested_density": float(np.mean(requested)),
            "field_points": None if field_points is None else int(len(field_points)),
            "basis": "Local cell sizing from each family's calibration; no global density fit",
        }
    elif options.target_relative_density > 0:
        relative = np.full(dims, options.target_relative_density, dtype=np.float32)
    use_vol_diag = int(np.prod(dims)) <= 4_000_000
    family_report: dict[str, Any] = {}
    lattice, raw_tpms_field, raw_tpms_band = _lattice_level(
        axes, lower, pitch, thickness, options, relative, member_plan, cell,
        upper=upper, envelope_sdf=envelope, spacing=spacing, return_raw_tpms=use_vol_diag,
        report=family_report,
    ) if use_vol_diag else (
        _lattice_level(
            axes, lower, pitch, thickness, options, relative, member_plan, cell,
            upper=upper, envelope_sdf=envelope, spacing=spacing, return_raw_tpms=False,
            report=family_report,
        ),
        None,
        None,
    )
    if adaptation is not None:
        stage("Refining cells near boundaries and loads")
        from .lattice_adaptation import blend_boundary_lattice_fields
        refined = _lattice_level(axes, lower, adaptation["refined_pitch_mm"], thickness,
                                 options, relative, None, cell,
                                 upper=upper, envelope_sdf=envelope, spacing=spacing)
        if stress_refinement is None:
            lattice, adaptation = blend_boundary_lattice_fields(lattice, refined, envelope,
                nominal_pitch=pitch, minimum_member=thickness, family=family)
        else:
            # Positive means the finer native family is requested. Its field
            # is continuous; both pitches coexist only in the overlap band.
            requested = _mask_distance(stress_refinement, axes, lower, cell)
            if boundary_adaptation:
                np.maximum(requested, adaptation['boundary_band_mm'] - envelope, out=requested)
            overlap = adaptation['overlap_mm']
            coarse_allowed = np.minimum(lattice, overlap - requested)
            np.minimum(refined, overlap + requested, out=refined)
            np.maximum(coarse_allowed, refined, out=lattice)
            adaptation.update(stress_guided_refinement=True,
                stress_refinement_source_voxels=int(np.count_nonzero(stress_refinement)),
                boundary_adaptation_enabled=bool(boundary_adaptation),
                refinement_basis='Resolved lattice FEA utilization; candidate still requires its own reanalysis')
        del refined
    level_shift = 0.
    domain = (envelope > 0) & (void_level < 0)
    envelope_count = int(np.count_nonzero(envelope > 0))
    skin_thickness = options.skin_thickness_voxels * float(np.mean(cell))
    fixed_count = 0
    if options.target_relative_density > 0 and member_plan is None and not is_graded_infill:
        # Fit a continuous offset of the cell level set against the actual
        # clipped geometry, excluding material prescribed by non-design and
        # skin constraints. One quantile replaces repeated raster builds.
        prescribed = solid_level > 0
        if skin_thickness > 0:
            prescribed |= envelope < skin_thickness
        adjustable = domain & ~prescribed
        desired = options.target_relative_density * envelope_count
        fixed_count = int(np.count_nonzero(domain & prescribed))
        required = desired - fixed_count
        available = int(np.count_nonzero(adjustable))
        if available and required >= available:
            # At full occupancy the clipped envelope is the limiting surface.
            np.maximum(lattice, envelope, out=lattice)
        elif available:
            fraction = float(np.clip(required / available, 0., 1.))
            values = lattice[adjustable]
            level_shift = -float(np.quantile(values, 1. - fraction))
            # Member minimum diameter is a physical constraint. Increasing
            # occupancy is possible; decreasing it must not erase that floor.
            if level_shift < 0:
                floor_level = _lattice_level(
                    axes, lower, pitch, thickness, options, None, None, cell,
                    upper=upper, envelope_sdf=envelope, spacing=spacing,
                )
                lattice += level_shift
                np.maximum(lattice, floor_level, out=lattice)
            else:
                lattice += level_shift
    cell_size_grading = family_report.pop("cell_size_grading", None)
    network = family_report.pop("_network", None)
    if network is not None:
        # The fitted offset moves every strut surface by level_shift; a
        # negative one stops at the member floor, as the level field does.
        radius = np.asarray(network["radius_mm"], dtype=float) + level_shift
        if level_shift < 0:
            radius = np.maximum(radius, 0.5 * thickness)
        network["radius_mm"] = np.maximum(radius, 1e-6)
    if family_report.get("mesh_lattice_strut_diameter_mm") is not None:
        family_report["mesh_lattice_strut_diameter_mm"] = max(
            0.0, float(family_report["mesh_lattice_strut_diameter_mm"]) + 2.0 * level_shift)
    if family_report.get("voronoi_strut_diameter_mm") is not None:
        # The fitted offset moves every strut surface outward by level_shift.
        family_report["voronoi_strut_diameter_mm"] = max(
            0.0, float(family_report["voronoi_strut_diameter_mm"]) + 2.0 * level_shift)
    # Only prescribed non-design geometry becomes fully solid. In particular,
    # density == 1 is a cell-sizing request, not an extra protected region.
    fillet_r = max(0.0, float(getattr(options, "smooth_blend_radius_mm", 0.0) or 0.0))
    if skin_thickness > 0:
        skin = skin_thickness - envelope
        if fillet_r > 0.0:
            lattice = smooth_max(lattice, skin, fillet_r).astype(np.float32)
        else:
            np.maximum(lattice, skin, out=lattice)
    if fillet_r > 0.0 and np.any(np.isfinite(solid_level)):
        lattice = smooth_max(lattice, solid_level, fillet_r).astype(np.float32)
    else:
        np.maximum(lattice, solid_level, out=lattice)
    np.minimum(lattice, -void_level, out=lattice)
    np.minimum(lattice, envelope, out=lattice)

    for region, packed_chunks in zip(prescribed_region_samples, prescribed_masks):
        retained_count = 0
        for selection, packed in packed_chunks:
            shape = envelope[selection].shape
            mask = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)
            mask &= envelope[selection] > contour_level
            mask &= void_level[selection] < -contour_level
            retained_count += int(np.count_nonzero(mask))
            if np.any(lattice[selection][mask] <= contour_level):
                raise ValueError("A prescribed solid region was lost during lattice composition.")
        region["samples_after_source_and_void_constraints"] = retained_count
        if not retained_count:
            raise ValueError("A prescribed solid region is entirely excluded by source CAD or void constraints. "
                             "Resolve the conflicting preserved regions; no region was silently discarded.")
    del prescribed_masks

    stage("Checking lattice connectivity")
    repair_attempts = 0
    addition = None
    if options.repair_connections:
        stage("Joining trimmed lattice fragments")
        occupied = lattice > contour_level
        repaired, repair_attempts = _connect_lattice_components(
            (envelope > contour_level) & (void_level < -contour_level),
            occupied, thickness / float(np.min(spacing)), require_face_connection=True,
        )
        addition = repaired & ~occupied
        # Blend the new material into the existing sampled surface and retain
        # the same CAD and void boundaries used by the unmodified cells.
        lattice[addition] = np.minimum(
            float(np.min(spacing)) * .5, np.minimum(envelope[addition], -void_level[addition])
        )
        del occupied, repaired
    from .lattice_connectivity import filter_anchored_lattice_material
    connectivity = filter_anchored_lattice_material(lattice, envelope, solid_level, void_level,
        threshold=contour_level, spacing=spacing, progress_callback=stage)
    occupied = lattice > contour_level
    repaired_samples = int(np.count_nonzero(addition & occupied)) if addition is not None else 0
    del addition
    built_count = int(np.count_nonzero(occupied))
    achieved = built_count / max(envelope_count, 1)
    stage("Meshing the lattice surface")
    # Internal CAD faces can also coincide with sample planes. A microscopic
    # positive level breaks exactly-zero contour ties without a voxel step or
    # a measurable change to the prescribed boundary.
    mesh = _contour_lattice_mesh(lattice, spacing, [axis[0] for axis in axes], contour_level)
    contour_report = dict(mesh.metadata['contour'])
    from .bore_constraints import enforce_bore_clearance
    vertices, bore_report = enforce_bore_clearance(np.asarray(mesh.vertices), np.asarray(mesh.faces), bore_records, spacing)
    mesh = trimesh.Trimesh(vertices, mesh.faces, process=False)
    if joint_pin_cylinders:
        from .cad_features import _payload_region_cylinders, _region_cylinder_to_solid
        pins = _payload_region_cylinders({"passive_regions": {"joint_pin_cylinders": list(joint_pin_cylinders)}}, "joint_pin_cylinders")
        bodies = [mesh]
        for pin in pins:
            raw = _region_cylinder_to_solid(pin, (lower, upper))
            if raw is not None:
                bodies.append(triangles(raw))
        mesh = trimesh.util.concatenate(bodies)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("Bore and preserved-geometry constraints produced an invalid lattice boundary.")
    remesh_report = None
    if bool(getattr(options, "surface_remesh", False)):
        stage("Remeshing the lattice surface")
        mesh, remesh_report = _remesh_lattice_surface(mesh, float(np.mean(spacing)))
    stage("Checking the lattice surface for intersections")
    from .mesh_screening import screen_mesh_intersections
    screening = screen_mesh_intersections(mesh.vertices, mesh.faces)
    if screening.get('screening_scope') != 'full' or screening.get('self_intersecting_faces') != 0:
        raise ValueError('The lattice surface intersects itself or could not be fully screened. '
                         'Review the geometry and lattice dimensions before export.')
    component_labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    shell_count = int(component_labels.max()) + 1 if len(mesh.faces) else 0
    shell_volumes = np.zeros(shell_count, dtype=float)
    if shell_count:
        for start in range(0, len(mesh.faces), 100000):
            end = min(start + 100000, len(mesh.faces))
            tri = mesh.vertices[mesh.faces[start:end]]
            values = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
            shell_volumes += np.bincount(component_labels[start:end], weights=values, minlength=shell_count)
    positive_shells = int(np.sum(shell_volumes > 1e-10))
    negative_shells = int(np.sum(shell_volumes < -1e-10))
    volume = abs(float(mesh.volume))
    sample_volume = float(np.prod(spacing))
    source_volume = abs(float(envelope_mesh.volume))
    # Use the closed source boundary when clipping and prescribed geometry
    # have not replaced part of the envelope. Measure modified domains on
    # the composed grid.
    original_envelope = (source_cad_shape is None or source_cad_shape is source_geometry) and not prescribed_region_samples
    envelope_volume = source_volume if original_envelope else envelope_count * sample_volume
    reference_volume = built_count * sample_volume
    sizing = {"achieved_relative_density": achieved, "mesh_relative_density": volume / max(envelope_volume, 1e-30),
              "boundary_adaptation": adaptation,
              "target_relative_density": options.target_relative_density,
              "fixed_material_fraction": fixed_count / max(envelope_count, 1),
              "built_member": _built_member(options, pitch, thickness, level_shift, contour_level)
              if member_plan is None and adaptation is None else {},
              "member_thickness_voxels": options.member_thickness_voxels,
              "member_thickness_model_units": thickness, "member_scale": options.member_scale,
              "cell_level_offset_model_units": level_shift,
              "grading": grading_report, "cell_size_grading": cell_size_grading,
              "stochastic_cell": family_report or None}
    report = {"method": "Continuous cell level sets intersected with CAD/STL signed distances",
              "contour": contour_report,
              "envelope_basis": "CAD/STL triangle boundary", "analysis_occupancy_used_for_boundary": False,
              "sampling_spacing": spacing.tolist(), "source_tessellation_tolerance": tolerance,
              "sampling_plan": sampling_report, "boundary_sampling": distance_reports,
              "envelope_accuracy": {"native_samples_at_requested_resolution": True,
                  "coarse_distance_interpolation": False,
                  "source_tessellation_tolerance": tolerance,
                  "contour_cell_half_diagonal": float(np.linalg.norm(spacing) * .5),
                  "scope": "Triangle-boundary distances at grid nodes; finite contour sampling, not an exact CAD surface"},
              "bore_clearance": bore_report, "precontour_bore_allowances": bore_allowances,
              "density_solid_transition_used": False,
              "reference_volume_method": "Sampled continuous CAD/STL CSG domain",
               "source_envelope_mesh_volume": source_volume,
              "contour_tie_offset_model_units": contour_level}
    from .lattice_diagnostics import analyze_lattice_diagnostics, analyze_tpms_dual_channels

    use_vol_diag = int(np.prod(dims)) <= 4_000_000
    lattice_diagnostics = analyze_lattice_diagnostics(
        mesh.vertices,
        mesh.faces,
        solid_volume=volume,
        envelope_volume=envelope_volume,
        build_direction=getattr(options, "build_direction", "+Z"),
        overhang_limit_deg=float(getattr(options, "overhang_limit_deg", 45.0)),
        occupancy_field=occupied if use_vol_diag else None,
        envelope_mask=(envelope > 0) if use_vol_diag else None,
        spacing=spacing if use_vol_diag else None,
    )
    dual_channel_report: dict[str, Any] = {}
    if (
        family is not None
        and family.is_tpms
        and family.wall_mode == "sheet"
        and raw_tpms_field is not None
        and raw_tpms_band is not None
        and use_vol_diag
    ):
        eff_band = raw_tpms_band + (
            level_shift if bool(getattr(options, "normalize_tpms_thickness", False))
            else level_shift * (2.0 * np.pi / max(pitch, 1e-9))
        )
        dual_channel_report = analyze_tpms_dual_channels(raw_tpms_field, envelope, eff_band, spacing)

    result = {"vertices": np.asarray(mesh.vertices), "faces": np.asarray(mesh.faces, dtype=np.int64),
              "lattice_diagnostics": lattice_diagnostics,
              "dual_channel_report": dual_channel_report,
              "source_lattice_geometry": {"vertices": np.asarray(envelope_mesh.vertices),
                                          "faces": np.asarray(envelope_mesh.faces, dtype=np.int64)},
              "preserved_lattice_geometry": {
                  key: [{"vertices": np.asarray(region_meshes[id(raw)].vertices),
                         "faces": np.asarray(region_meshes[id(raw)].faces, dtype=np.int64)} for raw in shapes]
                  for key, shapes in (("explicit_solid_shapes", explicit_solid_shapes),
                                      ("explicit_void_shapes", explicit_void_shapes))},
              "surface_backend": report["method"], "surface_quality_preset": "Geometry based",
              "manufacturing_structure": options.display_name, "volume": volume,
              "is_watertight": bool(mesh.is_watertight),
              "is_winding_consistent": bool(mesh.is_winding_consistent),
              "manufacturing_reference_volume": reference_volume, "manufacturing_reference_sample_count": built_count,
              "analyzed_reference_volume": envelope_volume, "recovery_target_volume": reference_volume,
              "lattice_sizing": sizing,
              "lattice_connectivity": {**connectivity, "component_count": positive_shells,
                                        "repair_attempts": repair_attempts,
                                        "repaired_samples": repaired_samples,
                                        "repaired_fraction": repaired_samples / max(built_count, 1),
                                       "prescribed_region_samples": prescribed_region_samples},
              "lattice_network": network,
              "surface_remesh": remesh_report,
              "resolved_structure_options": asdict(options), "effective_recovery_cutoff": .5,
              "structure_resolution_scale": float(np.mean(cell) / np.mean(spacing)),
              "recovery_grid_shape": [int(value) for value in intervals], "surface_recovery_report": report,
              "preserved_geometry": {"method": "Continuous original CAD/STL or analytic non-design boundaries",
                                     "solid_body_count": len(explicit_solid_shapes), "void_body_count": len(explicit_void_shapes),
                                     "mask_only_solid_sample_count": int(np.count_nonzero(residual_solid)) if residual_solid is not None else 0,
                                     "mask_only_void_sample_count": int(np.count_nonzero(residual_void)) if residual_void is not None else 0},
              "mesh_reduction": {"reduced": False, "reason": "Continuous geometry contour retained"},
              "surface_quality": {**screening,
                                   "faces": len(mesh.faces),
                                  "connected_components": shell_count, "boundary_shell_count": shell_count,
                                  "positive_outer_shell_count": positive_shells,
                                  "negative_cavity_shell_count": negative_shells,
                                  "is_watertight": True}}
    if include_manufacturing_field:
        # FEA receives independent occupancy samples at cell centres. Export
        # and preview use the continuous CAD/STL contour above.
        centres = tuple(lower[index] + (np.arange(intervals[index]) + .5) * spacing[index] for index in range(3))
        result["manufactured_density"] = (_sample_analysis(lattice, centres,
            np.asarray([axis[0] for axis in axes]) - .5 * spacing, spacing) > 0).astype(np.uint8)
    return result


__all__ = ["recover_geometry_lattice", "geometry_triangle_mesh", "mesh_signed_distance_grid"]
