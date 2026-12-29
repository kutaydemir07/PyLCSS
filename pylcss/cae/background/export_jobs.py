# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Write a topology or lattice result as a STEP, STL, 3MF or CalculiX file."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import cad_size, tessellate_cad_absolute
from pylcss.cae.design_studio.topology_optimization.geometry.part_boundary import (
    PartBoundary, mesh_from_solid, solid_from_mesh,
)

from .runner import JobCancelled, Question, run_job
from .stl_file import write_closed_stl

# Largest distance of the STL triangles from the CAD body, as a part of its size, and the limits in mm
# for very small and very large bodies.
_STL_DEVIATION = 1.0e-4
_STL_DEVIATION_LIMITS_MM = (5.0e-4, 0.25)
_STL_ANGLE_RAD = 0.3
_MOST_STL_TRIANGLES = 2_000_000

# OpenCASCADE writes AP214 and the part name "Open CASCADE STEP translator" on its own.
_STEP_SETTINGS = {"write.step.unit": "MM", "write.step.schema": "AP242DIS"}

# What an export does not need from a result.
_NOT_EXPORTED = frozenset({
    "cad_preview_mesh", "lattice_preview_mesh", "validation", "design_domain",
    "shape", "cad_shape", "recovered_shape",
})


@contextmanager
def _finished_file(path: str, cancelled: Question):
    """A temporary file beside *path* that takes its place when the block ends without an error."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=target.suffix, dir=target.parent)
    os.close(handle)
    try:
        yield temporary
        if cancelled():
            raise JobCancelled("Cancelled")
        if not os.path.isfile(temporary) or not os.path.getsize(temporary):
            raise RuntimeError("The export wrote no file or an empty one.")
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


# -- STEP ----------------------------------------------------------------------------------
def run_step_export(shape: Any, path: str, *, cancel_callback: Question) -> None:
    """Writing and checking a STEP file can take long, so it runs in a separate process."""
    with _finished_file(path, cancel_callback) as temporary:
        run_job(write_step, shape, temporary, Path(path).stem, cancel_callback=cancel_callback, keep_files=True)


def write_step(shape: Any, path: str, name: str) -> None:
    """Write a STEP file with units, schema and part name, and check it."""
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Writer

    from pylcss.cae.design_studio.topology_optimization.geometry.step_export import export_cad_model

    settings = {**_STEP_SETTINGS, "write.step.product.name": name}
    STEPControl_Writer()  # the settings exist only after the first writer
    previous = {key: Interface_Static.CVal_s(key) for key in settings}
    try:
        for key, value in settings.items():
            Interface_Static.SetCVal_s(key, value)
        export_cad_model(shape, export_path=path, product_name=name)
    finally:
        # They apply to every file of this process, and the next one has another name.
        for key, value in previous.items():
            Interface_Static.SetCVal_s(key, value)


# -- triangles and CalculiX meshes ---------------------------------------------------------
def run_mesh_export(
    path: str, file_format: str, result: dict[str, Any], *, cad_shape: Any = None, surface: Any = None,
    cancel_callback: Question,
) -> dict[str, Any]:
    """Write a result as "stl", "3mf", "inp" or "fstep" (a STEP solid of triangles). Returns what was written.

    STL and 3MF hold the CAD body if there is one, otherwise the recovered *surface*.
    """
    needed = {name: value for name, value in result.items() if name not in _NOT_EXPORTED}
    if surface is None and cad_shape is None and "recovered_shape" in result:
        needed["recovered_shape"] = result["recovered_shape"]
    with _finished_file(path, cancel_callback) as temporary:
        # Meshing in the program would block the window and delete the triangles that the view uses.
        details = run_job(write_mesh, temporary, file_format, needed, cad_shape, surface,
                          cancel_callback=cancel_callback)
    return {**details, "format": file_format, "path": path}


def write_mesh(path: str, file_format: str, result: dict[str, Any], cad_shape: Any, surface: Any) -> dict[str, Any]:
    if file_format == "inp":
        from pylcss.cae.design_studio.topology_optimization.geometry.calculix_mesh import write_infill_model

        return write_infill_model(result, path)
    if file_format == "fstep":
        from pylcss.cae.design_studio.topology_optimization.geometry.faceted_step import write_faceted_step

        return write_faceted_step(result, path)
    vertices, faces = _cad_triangles(cad_shape) if cad_shape is not None else _surface_triangles(surface, result)
    if file_format == "stl":
        return write_closed_stl(path, vertices, faces)
    if file_format == "3mf":
        from pylcss.io_manager.mesh_3mf import write_mesh_3mf

        write_mesh_3mf(path, vertices, faces)
        return {"triangles": len(faces)}
    raise ValueError(f"Unsupported topology export: {file_format}.")


def _cad_triangles(shape: Any) -> tuple[np.ndarray, np.ndarray]:
    """The surface of a closed CAD body as triangles."""
    from pylcss.cae.design_studio.topology_optimization.geometry.self_intersection import crossing_faces

    body = shape.val() if hasattr(shape, "val") else shape
    size = cad_size(body)
    try:
        if not np.isfinite(size) or size <= 0.0:
            raise ValueError("The CAD body has no measurable size, so it cannot be written as STL.")
        deviation = float(np.clip(size * _STL_DEVIATION, *_STL_DEVIATION_LIMITS_MM))
        # Where two faces meet at a small angle, their triangles can cross. Smaller ones often do not.
        # A crossing that stays below the deviation of the triangles is within the accuracy of the file.
        nearly_clean = None
        for refinement in (1, 2, 4):
            triangles = mesh_from_solid(solid_from_mesh(
                *tessellate_cad_absolute(body, deviation / refinement, _STL_ANGLE_RAD,
                                         max_triangles=_MOST_STL_TRIANGLES, max_vertices=_MOST_STL_TRIANGLES),
                "The surface mesh of the CAD body"))
            if not len(crossing_faces(*triangles, touching=False)):
                return triangles
            if nearly_clean is None and not len(crossing_faces(*triangles, touching=False, allowed_depth=deviation)):
                nearly_clean = triangles
        if nearly_clean is None:
            raise ValueError("The surface mesh of the CAD body cuts itself.")
        return nearly_clean
    except (ValueError, RuntimeError, MemoryError) as error:
        raise ValueError(f"The CAD body could not be written as STL: {error} Export it as STEP instead.") from error


def _surface_triangles(surface: Any, result: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The recovered surface with the original faces of the part."""
    if not isinstance(surface, dict):
        raise ValueError("The topology result has no recovered surface to export.")
    vertices = np.asarray(surface["vertices"], dtype=float)
    faces = np.asarray(surface["faces"], dtype=np.int64)
    part = result.get("source_cad_shape")
    if part is None or surface.get("has_part_faces"):
        return vertices, faces
    # A lattice follows the faces of the part only as closely as its grid.
    layers = (result.get("passive_regions") or {}).get("explicit_solid_shapes") or ()
    solid = solid_from_mesh(vertices, faces, "The recovered surface")
    return mesh_from_solid(PartBoundary(part, layers).restore(solid))
