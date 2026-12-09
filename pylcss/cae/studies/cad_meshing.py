# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Mesh one STEP part, retaining the mesher's native quadratic geometry."""

from pathlib import Path

import numpy as np

from .settings import StudyError

# Gmsh Mesh.Algorithm3D codes of the volume mesher choices.
GMSH_ALGORITHM_3D = {"Delaunay": 1, "Frontal": 4, "HXT": 10}


def _point_distance_to_face(point: np.ndarray, face) -> float:
    """Exact 3-D Euclidean distance from *point* to an OpenCASCADE CAD face."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(float(point[0]), float(point[1]), float(point[2]))).Shape()
    dist = BRepExtrema_DistShapeShape(vertex, face.wrapped)
    return float(dist.Value()) if dist.IsDone() else float("inf")


def _match_split_face(face, area: float, imported) -> list[int]:
    """Match Gmsh sub-surfaces produced when multi-solid Coherence splits a CAD face."""
    bb = face.BoundingBox()
    tol = max(1e-4, float(np.sqrt(max(area, 0.0))) * 1e-4)
    is_plane = str(getattr(face, "geomType", lambda: "")() or "").upper() == "PLANE"
    candidates: list[tuple[int, float]] = []
    for key, mass, com in imported:
        if mass <= 0.0 or mass > area * (1.0 + 1e-4):
            continue
        if not (
            bb.xmin - tol <= com[0] <= bb.xmax + tol
            and bb.ymin - tol <= com[1] <= bb.ymax + tol
            and bb.zmin - tol <= com[2] <= bb.zmax + tol
        ):
            continue
        if is_plane:
            if _point_distance_to_face(com, face) > tol:
                continue
        else:
            # Curved patches (e.g. fillets) have centroids inside the radius; accept
            # only patches whose centroid stays well within the face's bounding scale.
            diag = float(np.linalg.norm([bb.xlen, bb.ylen, bb.zlen]))
            if _point_distance_to_face(com, face) > max(tol, 0.5 * diag):
                continue
        candidates.append((key, mass))
    if not candidates:
        return []
    total_mass = float(sum(mass for _, mass in candidates))
    if np.isclose(total_mass, area, rtol=1e-3, atol=1e-6):
        return [key for key, _ in candidates]
    return []


def _match_faces(selected, imported):
    """STEP import may renumber faces. Match area and centroid, rejecting ambiguity."""
    identifiers = []
    for face in selected:
        area = face.Area()
        centre = np.asarray(face.Center().toTuple())
        tolerance = max(1e-6, np.sqrt(area) * 1e-6)
        matches = [key for key, mass, com in imported
                   if np.isclose(mass, area, rtol=1e-6, atol=1e-12)
                   and np.linalg.norm(centre - com) <= tolerance]
        if len(matches) == 1:
            identifiers.append(matches[0])
            continue
        if not matches:
            split_matches = _match_split_face(face, area, imported)
            if split_matches:
                identifiers.extend(split_matches)
                continue
        raise StudyError("Cannot uniquely identify a refinement face after CAD import.")
    return identifiers


def mesh_with_gmsh(
    folder: Path,
    mesh_type,
    size,
    selected,
    local_size,
    *,
    extra_refinements=None,
    cancel_callback=None,
    curvature_elements=0,
    min_size=0.0,
    growth_rate=0.0,
    algorithm="Delaunay",
    quad_dominant=False,
):
    import meshio
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_gmsh_cli import resolve_gmsh_executable
    from pylcss.cae.solver_backends.execution import run_process

    executable = resolve_gmsh_executable()
    if not executable:
        raise StudyError(
            "Standalone Gmsh was not found. Install it with scripts/install_solvers.py "
            "--only gmsh or configure PYLCSS_GMSH_EXE."
        )
    script = folder / "part.geo"
    header = 'SetFactory("OpenCASCADE");\nGeneral.AbortOnError = 2;\nMerge "part.step";\n'
    if mesh_type != "Shell":
        # Merge coincident interfaces between touching solids in a single part so
        # Gmsh builds one conformal volume mesh instead of disconnected meshes.
        header += (
            "_pylcss_vols() = Volume{:};\n"
            "If (#_pylcss_vols() > 1)\n"
            "  Coherence;\n"
            "EndIf\n"
        )

    def run(contents, args):
        script.write_text(header + contents, encoding="utf-8")
        result = run_process(
            [executable, script.name, "-nopopup", *args],
            folder,
            3600.,
            cancel_callback=cancel_callback,
        )
        if result.returncode or "Error   :" in (result.stdout or ""):
            raise StudyError(f"Gmsh meshing failed.\n{(result.stdout or '')[-1500:]}")

    groups = []
    if selected and local_size > 0:
        groups.append((selected, float(local_size)))
    for grp_faces, grp_size in (extra_refinements or ()):
        if grp_faces and float(grp_size) > 0:
            groups.append((grp_faces, float(grp_size)))

    local_field = ""
    if groups:
        run('surfaces() = Surface{:};\nFor i In {0:#surfaces()-1}\n  s = surfaces(i);\n'
            '  c() = CenterOfMass Surface{s};\n  a = Mass Surface{s};\n'
            '  Printf("%g %.17g %.17g %.17g %.17g",s,a,c(0),c(1),c(2)) >> "faces.txt";\n'
            'EndFor\n', ["-parse_and_exit"])
        rows = np.loadtxt(folder / "faces.txt", ndmin=2)
        imported = [(int(r[0]), r[1], r[2:]) for r in rows]
        field_lines = []
        threshold_ids = []
        fid = 1
        for grp_faces, grp_size in groups:
            tags = _match_faces(grp_faces, imported)
            surfaces = ",".join(map(str, tags))
            dist_id, thr_id = fid, fid + 1
            fid += 2
            # A geometric size progression s, s*g, s*g^2, ... reaches the global size
            # after a distance of (size - s) / (g - 1); without a growth rate the
            # transition spans two global element sizes.
            dist_max = (grp_size + (size - grp_size) / (growth_rate - 1.0)
                        if growth_rate > 1.0 else 2 * size)
            field_lines.append(
                f"Field[{dist_id}] = Distance; Field[{dist_id}].SurfacesList = {{{surfaces}}};\n"
                f"Field[{thr_id}] = Threshold; Field[{thr_id}].InField = {dist_id};\n"
                f"Field[{thr_id}].SizeMin = {grp_size}; Field[{thr_id}].SizeMax = {size};\n"
                f"Field[{thr_id}].DistMin = {grp_size}; Field[{thr_id}].DistMax = {dist_max:.12g};\n"
            )
            threshold_ids.append(thr_id)
        if len(threshold_ids) == 1:
            field_lines.append(f"Background Field = {threshold_ids[0]};\n")
        else:
            joined = ",".join(map(str, threshold_ids))
            field_lines.append(
                f"Field[{fid}] = Min; Field[{fid}].FieldsList = {{{joined}}};\n"
                f"Background Field = {fid};\n"
            )
        local_field = "".join(field_lines)
    order = 2 if mesh_type == "Tet10" else 1
    # Controls left at zero keep the Gmsh defaults, so earlier meshes are unchanged.
    options = ""
    if min_size > 0:
        options += f"Mesh.MeshSizeMin = {min_size};\n"
    if curvature_elements > 0:
        options += f"Mesh.MeshSizeFromCurvature = {int(curvature_elements)};\n"
    if algorithm != "Delaunay":
        options += f"Mesh.Algorithm3D = {GMSH_ALGORITHM_3D[algorithm]};\n"
    if quad_dominant:
        # Frontal-Delaunay for quads, then Blossom recombination: the usual
        # quad-dominant sheet-metal mesh, with triangles only where needed.
        options += ("Mesh.Algorithm = 8;\nMesh.RecombineAll = 1;\n"
                    "Mesh.RecombinationAlgorithm = 1;\n")
    run(f"Mesh.MeshSizeMax = {size}; Mesh.ElementOrder = {order};\n"
        "Mesh.SecondOrderLinear = 0; Mesh.MshFileVersion = 2.2;\n" + options + local_field,
        ["-2" if mesh_type == "Shell" else "-3", "-o", "mesh.msh"])
    return meshio.read(folder / "mesh.msh")
