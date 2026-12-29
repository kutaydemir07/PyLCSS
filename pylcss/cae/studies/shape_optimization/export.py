# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""STL and STEP files of the optimized design."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..settings import StudyError
from .dimensions import optimized_study
from .nurbs_morph import build_rbf_displacement_field, morph_brep_solid
from .surface import mesh_points_nx3, outer_surface
from .surface_distance import surface_deviation


def export_morphed_meshes_stl(
    meshes: Sequence[Any],
    filepath: str | Path,
) -> Path:
    """Write the surface of one or more meshes as a binary STL file."""
    import trimesh

    target = Path(filepath)
    if target.suffix.lower() != ".stl":
        target = target.with_suffix(".stl")
    target.parent.mkdir(parents=True, exist_ok=True)

    combined = trimesh.util.concatenate([
        trimesh.Trimesh(vertices=mesh_points_nx3(mesh), faces=outer_surface(mesh).triangles, process=False)
        for mesh in meshes
    ])
    combined.export(str(target), file_type="stl")
    return target


def _faceted_solid(name: str, mesh: Any) -> Any:
    """Build a solid from the analyzed mesh boundary, including Tet10 midside nodes."""
    import cadquery as cq
    import trimesh
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeVertex,
    )
    from OCP.BRepLib import BRepLib
    from OCP.TopoDS import TopoDS_Shell, TopoDS_Wire
    from OCP.gp import gp_Pnt

    points = mesh_points_nx3(mesh)
    triangles = outer_surface(mesh).triangles
    skin = trimesh.Trimesh(vertices=points, faces=triangles, process=False)
    if not skin.is_volume:
        raise StudyError(f"{name}: the surface of the mesh is not closed.")

    # The mesh already has exact shared topology. Preserve that topology without
    # building coincident duplicate edges and asking a tolerance-based sewer to merge them.
    vertices = {int(i): BRepBuilderAPI_MakeVertex(gp_Pnt(*points[i])).Vertex() for i in np.unique(triangles)}
    edges = {}
    topology = BRep_Builder()
    solid_builder = BRepBuilderAPI_MakeSolid()
    for group in trimesh.graph.connected_components(skin.face_adjacency, nodes=np.arange(len(triangles))):
        shell = TopoDS_Shell()
        topology.MakeShell(shell)
        for i, j, k in triangles[group].tolist():
            wire = TopoDS_Wire()
            topology.MakeWire(wire)
            for first, last in ((i, j), (j, k), (k, i)):
                a, b = min(first, last), max(first, last)
                edge = edges.get((a, b))
                if edge is None:
                    edge = edges[a, b] = BRepBuilderAPI_MakeEdge(vertices[a], vertices[b]).Edge()
                topology.Add(wire, edge if first == a else edge.Reversed())
            wire.Closed(True)
            topology.Add(shell, BRepBuilderAPI_MakeFace(wire, True).Face())
        shell.Closed(True)
        solid_builder.Add(shell)
    if not solid_builder.IsDone():
        raise StudyError(f"{name}: the surface of the mesh could not be turned into a solid.")
    solid = solid_builder.Solid()
    BRepLib.OrientClosedSolid_s(solid)
    body = cq.Shape.cast(solid)
    if not body.isValid() or not np.isclose(body.Volume(), skin.volume, rtol=1e-5, atol=1e-6):
        raise StudyError(f"{name}: the faceted solid is not valid.")
    return body


def export_optimized_study_step(
    study: Any, report: Mapping[str, Any], filepath: str | Path, *, details: dict[str, Any] | None = None,
) -> Path:
    """Write the optimized design as a STEP file with closed solids.

    CAD dimensions are built again with their best values. Morphed parts get the faces of their
    CAD solid, deformed like the mesh; if these faces do not close, the surface of the mesh is
    written as flat facets. *details* receives the distance between the file and the mesh.
    """
    target = Path(filepath)
    if target.suffix.lower() not in {".step", ".stp"}:
        target = target.with_suffix(".step")
    target.parent.mkdir(parents=True, exist_ok=True)

    best = optimized_study(study, report)
    solids = _named_solids(best)
    faceted: list[str] = []
    deviations: dict[str, dict[str, float]] = {}
    if report.get("has_morphed_meshes"):
        entries = report.get("morphed_component_meshes") or []
        if len(entries) != len(solids):
            raise StudyError(
                f"The result holds {len(entries)} optimized meshes for {len(solids)} CAD bodies. "
                "Export this design as STL instead.")
        element_size = float(best.mesh.get_property("element_size") or 5.0)
        for index, ((name, solid), entry) in enumerate(zip(solids, entries)):
            morphed, gap = _morphed_solid(name, solid, entry, element_size)
            solids[index] = (name, morphed or _faceted_solid(name, entry["mesh"]))
            if morphed is None:
                faceted.append(name)
            deviations[name] = {
                "max_mm": float(gap.max()), "mean_mm": float(gap.mean()), "p99_mm": float(np.percentile(gap, 99.0)),
                "tolerance_mm": _smooth_tolerance(element_size),
            }
    _write_step(solids, target)
    if details is not None:
        details["faceted_parts"] = faceted
        details["surface_deviation"] = deviations
        details["smooth_parts_outside_tolerance"] = [
            name for name, gap in deviations.items() if gap["max_mm"] > gap["tolerance_mm"]]
    return target


def _named_solids(study: Any) -> list[tuple[str, Any]]:
    """Name and shape of every solid, in the order of the meshed bodies."""
    from ..geometry import body_names, build_part_geometry, cad_solids

    named = []
    for part in study.parts:
        shape = build_part_geometry(part.geometry)
        solids = cad_solids(shape)
        if len(solids) <= 1:
            named.append((part.name, solids[0] if solids else shape.val()))
            continue
        named.extend(zip(body_names(part.geometry, len(solids)), solids))
    return named


def _smooth_tolerance(element_size: float) -> float:
    """Allowed distance of the smooth faces from the mesh: 2 % of an element, but at least 0.05 mm."""
    return max(0.05, 0.02 * element_size)


def _morphed_solid(name: str, solid: Any, entry: Mapping[str, Any], element_size: float) -> tuple[Any, np.ndarray]:
    """The CAD solid deformed like its mesh, or None, and its distance from the surface nodes."""
    import cadquery as cq

    after = mesh_points_nx3(entry["mesh"])
    before = np.asarray(entry.get("base_points"), dtype=float)
    if before.shape != after.shape:
        raise StudyError(f"The optimized mesh of {name} does not match its CAD body. Export this design as STL instead.")
    nodes = outer_surface(entry["mesh"]).nodes
    if np.array_equal(before, after):
        return solid, np.zeros(len(nodes))
    field = build_rbf_displacement_field(before, after, surface_nodes=nodes)
    best = None
    # Finer patches follow the mesh more closely, but neighbouring faces stop meeting when the
    # patches get too fine. The closest closed solid is kept.
    for span in (18.0, 12.0, 9.0, 7.0, 5.5, 4.5):
        if best is not None and span < 0.6 * element_size:
            break
        shape, closed = morph_brep_solid(solid, field, max_knot_span_mm=span)
        if not closed:
            if best is not None:
                break
            continue
        candidate = cq.Shape.cast(shape)
        gap = surface_deviation(candidate, after[nodes])
        if best is None or gap.max() < best[1].max():
            best = candidate, gap
        if gap.max() <= _smooth_tolerance(element_size):
            break
    return best or (None, np.zeros(len(nodes)))


def _write_step(solids: Sequence[tuple[str, Any]], target: Path) -> None:
    """Write the file next to *target*, read it back and move it into place."""
    from tempfile import TemporaryDirectory

    import cadquery as cq

    from ..geometry import cad_solids

    with TemporaryDirectory(prefix="pylcss-step-", dir=target.parent) as folder:
        staged = Path(folder) / target.name
        if len(solids) == 1:
            cq.exporters.export(solids[0][1], str(staged), exportType="STEP")
        else:
            assembly = cq.Assembly()
            for name, solid in solids:
                assembly.add(solid, name=name)
            assembly.export(str(staged), exportType="STEP")
        written = cad_solids(cq.importers.importStep(str(staged)))
        if len(written) != len(solids) or any(not solid.isValid() or solid.Volume() <= 0.0 for solid in written):
            raise StudyError("The written STEP file was read back and has no valid solid.")
        staged.replace(target)
