# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""CAD jobs: import a file, build the body of a topology result, mesh a body for display."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import (
    cad_size,
    display_mesh_of,
    keep_display_mesh,
    tessellate_cad_absolute,
)

from .job_files import temporary_folder
from .runner import ProgressCallback, Question, run_job

_MOST_DISPLAY_TRIANGLES = 2_000_000
# What the view and the FEA made from a topology result, which can be large.
_NOT_FOR_THE_BODY = frozenset({"shape", "cad_shape", "cad_preview_mesh", "solver_result", "validation"})


# -- import of a CAD file ------------------------------------------------------------------
def run_cad_import(
    settings: dict[str, Any], project_dir: str | None = None, *, split_solids: bool = False,
    selections: list[dict[str, Any]] | None = None, cancel_callback: Question | None = None,
) -> dict[str, Any]:
    """Read the CAD file of a part. With *split_solids* every body of the file comes on its own."""
    payload = run_job(
        import_cad_part, settings, project_dir, split_solids, selections or [], cancel_callback=cancel_callback)
    for body in payload["bodies"] if payload["split"] else [payload]:
        keep_display_mesh(body["shape"], body["display_mesh"])
    return payload


def import_cad_part(
    settings: dict[str, Any], project_dir: str | None, split_solids: bool, selections: list[dict[str, Any]],
) -> dict[str, Any]:
    import cadquery as cq

    from pylcss.cae.studies.body_split import places_on_bodies
    from pylcss.cae.studies.geometry import GeometrySettings, body_names, build_part_geometry, cad_solids

    geometry = GeometrySettings("Part", settings)
    geometry._project_dir = project_dir
    shape = build_part_geometry(geometry)
    solids = cad_solids(shape)
    if not split_solids or len(solids) < 2:
        return {"split": False, "solid_count": len(solids), "shape": shape, "display_mesh": display_mesh_of(shape)}
    bodies = [cq.Workplane("XY").newObject([solid]) for solid in solids]
    return {
        "split": True,
        "solid_count": len(solids),
        "body_names": body_names(geometry, len(solids)),
        "bodies": [{"shape": body, "display_mesh": display_mesh_of(body)} for body in bodies],
        "places": places_on_bodies(shape, selections),
    }


# -- body of a topology result -------------------------------------------------------------
def run_topology_body(
    result: dict[str, Any], *, progress_callback: ProgressCallback | None = None,
    cancel_callback: Question | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """The CAD body of a topology result, the report about it and its display mesh."""
    import cadquery as cq

    needed = {name: value for name, value in result.items() if name not in _NOT_FOR_THE_BODY}
    with temporary_folder("pylcss_body_") as folder:
        path = str(folder / "body.brep")
        report = run_job(build_topology_body, needed, path, progress_callback=progress_callback,
                         cancel_callback=cancel_callback, keep_files=True)
        return cq.importers.importBrep(path), report, report.pop("_preview_mesh", None)


def build_topology_body(
    result: dict[str, Any], path: str, *, progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Write the CAD body of a topology result as BREP. Returns the report with the display mesh."""
    from OCP.BRepTools import BRepTools
    from OCP.TopTools import TopTools_FormatVersion_VERSION_1

    from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import build_topology_cad

    def stage(name: str) -> None:
        if progress_callback:
            progress_callback(
                {"type": "topopt_progress", "status_only": True, "stage": f"Building CAD: {name}"}, None, 0, 0)

    body, report = build_topology_cad(result, stage)
    stage("Preparing the display")
    # The display mesh goes beside the body, so that the BREP file holds no triangles.
    report["_preview_mesh"] = cad_display_triangles(body)
    if not BRepTools.Write_s(body.wrapped, str(path), False, False, TopTools_FormatVersion_VERSION_1):
        raise RuntimeError("The CAD body could not be passed to the program.")
    return report


def run_display_mesh(shape: Any, *, cancel_callback: Question | None = None) -> dict[str, Any]:
    """The display mesh of a CAD body. The view waits for it, so it does not wait for other jobs."""
    return run_job(cad_display_triangles, shape, cancel_callback=cancel_callback, own_process=True)


def cad_display_triangles(shape: Any) -> dict[str, Any]:
    """Triangles of all faces of a CAD body. Never those of only some faces."""
    body = shape.val() if hasattr(shape, "val") else shape
    face_count = len(body.Faces())
    if not face_count:
        raise ValueError("The CAD body has no faces to display")
    tolerance = max(cad_size(body) * 1e-3, 1e-7)
    # Small trimmed faces can stay without triangles at the usual deviation, so a finer one follows.
    levels = ((tolerance, 0.3), (tolerance / 5.0, 0.1))
    for deviation, angle in levels:
        vertices, faces, face_ranges, normals = tessellate_cad_absolute(
            body, deviation, angle, return_face_ranges=True, return_normals=True, max_triangles=_MOST_DISPLAY_TRIANGLES,
            max_vertices=_MOST_DISPLAY_TRIANGLES, missing_face_mesh_parameters=levels)
        ranges = np.asarray(face_ranges)
        if ranges.shape != (face_count, 4):
            raise RuntimeError("The display mesh does not match the faces of the CAD body")
        missing = np.flatnonzero((ranges[:, 1] <= ranges[:, 0]) | (ranges[:, 3] <= ranges[:, 2]))
        if not len(missing):
            return {"vertices": vertices, "faces": faces, "face_ranges": face_ranges, "normals": normals}
    numbers = ", ".join(map(str, missing[:8])) + (", ..." if len(missing) > 8 else "")
    raise RuntimeError(
        f"{len(missing)} of {face_count} CAD faces could not be meshed for display, also with a "
        f"finer mesh (face indices: {numbers}). The body is not shown.")


# -- non-design regions --------------------------------------------------------------------
def run_non_design_layers(
    regions: str, design_domain: Any, *, cancel_callback: Question | None = None,
) -> dict[str, Any]:
    """The layers below the chosen faces that the optimization keeps, and their triangles."""
    return run_job(build_non_design_layers, regions, design_domain, cancel_callback=cancel_callback, own_process=True)


def build_non_design_layers(regions: str, design_domain: Any) -> dict[str, Any]:
    from pylcss.cae.design_studio.topology_optimization.geometry import non_design

    layers = non_design.build_non_design_layers(regions, design_domain)
    return {"shapes": layers.shapes, "mesh": layers.mesh}
