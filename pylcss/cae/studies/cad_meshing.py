# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Mesh one STEP part, retaining the mesher's native quadratic geometry."""

from pathlib import Path

import numpy as np

from .settings import StudyError

# Gmsh Mesh.Algorithm3D codes of the volume mesher choices.
GMSH_ALGORITHM_3D = {"Delaunay": 1, "Frontal": 4, "HXT": 10}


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
        if len(matches) != 1:
            raise StudyError("Cannot uniquely identify a refinement face after CAD import.")
        identifiers.append(matches[0])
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
        [{"Beam": "-1", "Shell": "-2"}.get(mesh_type, "-3"), "-o", "mesh.msh"])
    return meshio.read(folder / "mesh.msh")
