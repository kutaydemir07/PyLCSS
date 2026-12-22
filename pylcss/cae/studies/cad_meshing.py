# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Mesh CAD STEP parts via Gmsh (Tet4/Tet10/Tet10T, Hex/Hex20 Transfinite/Sweep, Shell/Shell2, Beam/Beam2/Truss, Compound)."""

from pathlib import Path
from typing import Any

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


def _match_edges(selected, imported):
    """Match CAD edges after STEP import by length and midpoint."""
    identifiers = []
    for edge in selected:
        length = edge.Length()
        centre = np.asarray(edge.Center().toTuple())
        tolerance = max(1e-5, length * 1e-5)
        matches = [key for key, mass, com in imported
                   if np.isclose(mass, length, rtol=1e-5, atol=1e-10)
                   and np.linalg.norm(centre - com) <= tolerance]
        if len(matches) != 1:
            raise StudyError("Cannot uniquely identify a refinement edge after CAD import.")
        identifiers.append(matches[0])
    return identifiers


def _match_vertices(selected, imported):
    """Match CAD vertices after STEP import by 3D coordinates."""
    identifiers = []
    for vertex in selected:
        pt = np.asarray(vertex.Center().toTuple() if hasattr(vertex, "Center") else (vertex.X, vertex.Y, vertex.Z))
        matches = [key for key, com in imported if np.linalg.norm(pt - com) <= 1e-5]
        if len(matches) != 1:
            raise StudyError("Cannot uniquely identify a refinement vertex after CAD import.")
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
    edge_refinements=None,
    vertex_refinements=None,
    transfinite_edges=None,
    cancel_callback=None,
    curvature_elements=0,
    min_size=0.0,
    growth_rate=0.0,
    algorithm="Delaunay",
    quad_dominant=False,
    optimize_high_order=False,
    sweep_layers=0,
    compound_coherence=False,
):
    """Invoke standalone Gmsh CLI to generate 1D/2D/3D linear or quadratic meshes."""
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
    coherence_line = "Coherence;\n" if compound_coherence else ""
    header = (
        'SetFactory("OpenCASCADE");\n'
        "General.AbortOnError = 2;\n"
        'Merge "part.step";\n'
        + coherence_line
    )

    def run(contents, args):
        script.write_text(header + contents, encoding="utf-8")
        result = run_process(
            [executable, script.name, "-nopopup", *args],
            folder,
            3600.0,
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

    field_lines: list[str] = []
    threshold_ids: list[int] = []
    fid = 1

    if groups:
        run('surfaces() = Surface{:};\nFor i In {0:#surfaces()-1}\n  s = surfaces(i);\n'
            '  c() = CenterOfMass Surface{s};\n  a = Mass Surface{s};\n'
            '  Printf("%g %.17g %.17g %.17g %.17g",s,a,c(0),c(1),c(2)) >> "faces.txt";\n'
            'EndFor\n', ["-parse_and_exit"])
        rows = np.loadtxt(folder / "faces.txt", ndmin=2)
        imported = [(int(r[0]), r[1], r[2:]) for r in rows]
        for grp_faces, grp_size in groups:
            tags = _match_faces(grp_faces, imported)
            surfaces = ",".join(map(str, tags))
            dist_id, thr_id = fid, fid + 1
            fid += 2
            dist_max = (grp_size + (size - grp_size) / (growth_rate - 1.0)
                        if growth_rate > 1.0 else 2 * size)
            field_lines.append(
                f"Field[{dist_id}] = Distance; Field[{dist_id}].SurfacesList = {{{surfaces}}};\n"
                f"Field[{thr_id}] = Threshold; Field[{thr_id}].InField = {dist_id};\n"
                f"Field[{thr_id}].SizeMin = {grp_size}; Field[{thr_id}].SizeMax = {size};\n"
                f"Field[{thr_id}].DistMin = {grp_size}; Field[{thr_id}].DistMax = {dist_max:.12g};\n"
            )
            threshold_ids.append(thr_id)

    transfinite_lines: list[str] = []
    if edge_refinements or transfinite_edges:
        run('curves() = Curve{:};\nFor i In {0:#curves()-1}\n  e = curves(i);\n'
            '  c() = CenterOfMass Curve{e};\n  l = Mass Curve{e};\n'
            '  Printf("%g %.17g %.17g %.17g %.17g",e,l,c(0),c(1),c(2)) >> "edges.txt";\n'
            'EndFor\n', ["-parse_and_exit"])
        erows = np.loadtxt(folder / "edges.txt", ndmin=2)
        imported_edges = [(int(r[0]), r[1], r[2:]) for r in erows]
        for grp_edges, grp_size in (edge_refinements or ()):
            if grp_edges and float(grp_size) > 0:
                etags = _match_edges(grp_edges, imported_edges)
                curves = ",".join(map(str, etags))
                dist_id, thr_id = fid, fid + 1
                fid += 2
                dist_max = (grp_size + (size - grp_size) / (growth_rate - 1.0)
                            if growth_rate > 1.0 else 2 * size)
                field_lines.append(
                    f"Field[{dist_id}] = Distance; Field[{dist_id}].CurvesList = {{{curves}}};\n"
                    f"Field[{thr_id}] = Threshold; Field[{thr_id}].InField = {dist_id};\n"
                    f"Field[{thr_id}].SizeMin = {grp_size}; Field[{thr_id}].SizeMax = {size};\n"
                    f"Field[{thr_id}].DistMin = {grp_size}; Field[{thr_id}].DistMax = {dist_max:.12g};\n"
                )
                threshold_ids.append(thr_id)
        for grp_edges, n_div in (transfinite_edges or ()):
            if grp_edges and int(n_div) >= 1:
                etags = _match_edges(grp_edges, imported_edges)
                curves = ",".join(map(str, etags))
                transfinite_lines.append(f"Transfinite Curve {{{curves}}} = {int(n_div) + 1};\n")

    if vertex_refinements:
        run('pts() = Point{:};\nFor i In {0:#pts()-1}\n  p = pts(i);\n'
            '  c() = Point{p};\n'
            '  Printf("%g %.17g %.17g %.17g",p,c(0),c(1),c(2)) >> "verts.txt";\n'
            'EndFor\n', ["-parse_and_exit"])
        vrows = np.loadtxt(folder / "verts.txt", ndmin=2)
        imported_verts = [(int(r[0]), r[1:4]) for r in vrows]
        for grp_verts, grp_size in vertex_refinements:
            if grp_verts and float(grp_size) > 0:
                vtags = _match_vertices(grp_verts, imported_verts)
                pts_str = ",".join(map(str, vtags))
                transfinite_lines.append(f"Characteristic Length {{{pts_str}}} = {float(grp_size):.12g};\n")

    local_field = ""
    if threshold_ids:
        if len(threshold_ids) == 1:
            field_lines.append(f"Background Field = {threshold_ids[0]};\n")
        else:
            joined = ",".join(map(str, threshold_ids))
            field_lines.append(
                f"Field[{fid}] = Min; Field[{fid}].FieldsList = {{{joined}}};\n"
                f"Background Field = {fid};\n"
            )
        local_field = "".join(field_lines)

    order = 2 if mesh_type in {"Tet10", "Tet10T", "Hex20", "Shell2", "Beam2"} else 1
    options = ""
    if min_size > 0:
        options += f"Mesh.MeshSizeMin = {min_size};\n"
    if curvature_elements > 0:
        options += f"Mesh.MeshSizeFromCurvature = {int(curvature_elements)};\n"
    if algorithm in GMSH_ALGORITHM_3D and algorithm != "Delaunay":
        options += f"Mesh.Algorithm3D = {GMSH_ALGORITHM_3D[algorithm]};\n"
    if quad_dominant:
        options += (
            "Mesh.Algorithm = 8;\n"
            "Mesh.RecombineAll = 1;\n"
            "Mesh.RecombinationAlgorithm = 1;\n"
        )
    if mesh_type in {"Hex", "Hex20"}:
        options += (
            "Mesh.Algorithm = 8;\n"
            "Mesh.RecombineAll = 1;\n"
            "Mesh.RecombinationAlgorithm = 1;\n"
            "Mesh.Recombine3DAll = 1;\n"
            "Mesh.Recombine3DLevel = 0;\n"
            "Mesh.Recombine3DConformity = 2;\n"
        )
        if algorithm == "Transfinite":
            transfinite_lines.append("Mesh.TransfiniteAutomatic = 1;\nTransfinite Volume {:};\nRecombine Volume {:};\n")
        elif algorithm == "Sweep":
            if int(sweep_layers or 0) > 0:
                transfinite_lines.append("Mesh.TransfiniteAutomatic = 1;\n")
            options += "Mesh.SubdivisionAlgorithm = 2;\n"
        else:
            # SubdivisionAlgorithm=2 guarantees conformal all-hex elements on arbitrary solids!
            options += "Mesh.SubdivisionAlgorithm = 2;\n"
    if order == 2:
        options += "Mesh.SecondOrderIncomplete = 1;\n"
        if optimize_high_order:
            options += "Mesh.HighOrderOptimize = 2;\n"
    if mesh_type not in {"Beam", "Beam2", "Truss"}:
        options += "Mesh.Optimize = 1;\n"

    dim_flag = {
        "Beam": "-1", "Beam2": "-1", "Truss": "-1",
        "Shell": "-2", "Shell2": "-2",
    }.get(mesh_type, "-3")
    run(
        f"Mesh.MeshSizeMax = {size}; Mesh.ElementOrder = {order};\n"
        "Mesh.SecondOrderLinear = 0; Mesh.MshFileVersion = 2.2;\n"
        + options
        + "".join(transfinite_lines)
        + local_field,
        [dim_flag, "-o", "mesh.msh"],
    )
    return meshio.read(folder / "mesh.msh")


def mesh_compound_parts_with_gmsh(
    shapes: list[tuple[str, Any]],
    *,
    mesh_type: str = "Tet10",
    size: float = 5.0,
    algorithm: str = "Delaunay",
    curvature_elements: int = 0,
    min_size: float = 0.0,
    optimize_high_order: bool = False,
    cancel_callback=None,
) -> dict[str, Any]:
    """Generate a single conformal shared-topology mesh across multiple CAD solids (Compound Parts).

    Uses OpenCASCADE ``BooleanFragments`` inside Gmsh so adjacent parts share
    identical interface nodes and triangles — eliminating the need for ``*TIE``.
    Returns ``{"points": (N, 3), "parts": {part_name: [(ctype, conn), ...]}, "cell_blocks": ...}``.
    """
    import tempfile
    import meshio
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_gmsh_cli import resolve_gmsh_executable
    from pylcss.cae.solver_backends.execution import run_process

    executable = resolve_gmsh_executable()
    if not executable:
        raise StudyError("Standalone Gmsh was not found.")
    if len(shapes) < 2:
        raise StudyError("Compound meshing requires at least two parts.")

    with tempfile.TemporaryDirectory(prefix="pylcss_compound_") as tmp:
        folder = Path(tmp)
        merge_lines: list[str] = [
            'SetFactory("OpenCASCADE");',
            "General.AbortOnError = 2;",
        ]
        original = []
        for idx, (_, shape) in enumerate(shapes, start=1):
            base = shape.val() if hasattr(shape, "val") else shape
            step_file = folder / f"part_{idx}.step"
            base.exportStep(str(step_file))
            merge_lines.append(f'v{idx}() = ShapeFromFile("part_{idx}.step");')
            original.append((base.Volume(), *base.Center().toTuple()))

        # Fragment all imported volumes together for conformal shared interfaces
        all_vols = ", ".join(f"v{i}()" for i in range(1, len(shapes) + 1))
        merge_lines.append(f"BooleanFragments{{ Volume{{{all_vols}}}; Delete; }}{{ }}")
        # A pin and its bore can have identical centres. Require a one-to-one
        # mapping of the original volumes, never guess material ownership.
        merge_lines.append(
            'vols() = Volume{:};\n'
            f'If (#vols() != {len(shapes)})\n'
            '  Error("Expected one unchanged volume per part");\nEndIf'
        )
        merge_lines.append(
            'For i In {0:#vols()-1}\n'
            '  v = vols(i);\n'
            '  m = Mass Volume{v};\n'
            '  c() = CenterOfMass Volume{v};\n'
            '  Printf("%.16g %.16g %.16g %.16g", m, c(0), c(1), c(2)) >> "volumes.txt";\n'
            '  Physical Volume(i + 1) = {v};\n'
            'EndFor'
        )
        order = 2 if mesh_type in {"Tet10", "Tet10T", "Hex20"} else 1
        merge_lines.append(f"Mesh.MeshSizeMax = {float(size):.12g};")
        merge_lines.append(f"Mesh.ElementOrder = {order};")
        merge_lines.append("Mesh.SecondOrderLinear = 0;")
        merge_lines.append("Mesh.SecondOrderIncomplete = 1;")
        if order == 2 and optimize_high_order:
            merge_lines.append("Mesh.HighOrderOptimize = 2;")
        merge_lines.append("Mesh.Optimize = 1;")
        merge_lines.append("Mesh.MshFileVersion = 2.2;")
        if min_size > 0:
            merge_lines.append(f"Mesh.MeshSizeMin = {float(min_size):.12g};")
        if curvature_elements > 0:
            merge_lines.append(f"Mesh.MeshSizeFromCurvature = {int(curvature_elements)};")
        if mesh_type in {"Hex", "Hex20"}:
            merge_lines.append("Mesh.RecombineAll = 1;")
            merge_lines.append("Mesh.Recombine3DAll = 1;")
            merge_lines.append("Mesh.SubdivisionAlgorithm = 2;")
        elif algorithm in GMSH_ALGORITHM_3D and algorithm != "Delaunay":
            merge_lines.append(f"Mesh.Algorithm3D = {GMSH_ALGORITHM_3D[algorithm]};")

        geo = folder / "compound.geo"
        geo.write_text("\n".join(merge_lines) + "\n", encoding="utf-8")
        res = run_process(
            [executable, geo.name, "-nopopup", "-3", "-o", "compound.msh"],
            folder,
            3600.0,
            cancel_callback=cancel_callback,
        )
        if res.returncode or "Error   :" in (res.stdout or ""):
            raise StudyError(f"Compound Gmsh meshing failed.\n{(res.stdout or '')[-1500:]}")
        try:
            msh = meshio.read(folder / "compound.msh")
            volumes = np.loadtxt(folder / "volumes.txt", ndmin=2)
        except (OSError, ValueError, meshio.ReadError) as exc:
            raise StudyError(f"Could not read the compound mesh. {exc}") from exc
        if volumes.shape != (len(shapes), 4):
            raise StudyError("Missing Gmsh volume properties.")

    # OCC integrates trimmed surfaces slightly differently after fragmentation.
    # Require unique volume and centroid matches, independent of Gmsh tag order.
    reference = np.asarray(original)
    part_names = []
    for mass, *center in volumes:
        matches = np.flatnonzero(
            np.isclose(reference[:, 0], mass, rtol=1e-3, atol=0.)
            & (np.linalg.norm(reference[:, 1:] - center, axis=1) <= 1e-3 * np.cbrt(mass))
        )
        if len(matches) != 1:
            raise StudyError("Cannot uniquely identify a part after CAD fragmentation.")
        part_names.append(shapes[matches[0]][0])
    pts = np.asarray(msh.points, dtype=float)

    phys_data = msh.cell_data.get("gmsh:physical") or []
    parts_blocks: dict[str, list[tuple[str, np.ndarray]]] = {name: [] for name in part_names}
    all_blocks: list[tuple[str, np.ndarray]] = []
    vol_types = {"tetra", "tetra10", "hexahedron", "hexahedron20", "wedge", "wedge15"}

    for b_idx, cell_block in enumerate(msh.cells):
        if cell_block.type not in vol_types or not len(cell_block.data):
            continue
        conn = np.asarray(cell_block.data, dtype=int)
        all_blocks.append((cell_block.type, conn))
        if b_idx >= len(phys_data):
            raise StudyError("Missing Gmsh part identifiers.")
        tags = np.asarray(phys_data[b_idx], dtype=int)
        for tag in np.unique(tags):
            if not 1 <= tag <= len(part_names):
                raise StudyError("Unexpected Gmsh part identifier.")
            parts_blocks[part_names[tag - 1]].append((cell_block.type, conn[tags == tag]))
    if len(parts_blocks) != len(shapes) or not all(parts_blocks.values()):
        raise StudyError("Could not identify every meshed part uniquely.")

    return {
        "points": pts,
        "parts": parts_blocks,
        "cell_blocks": all_blocks,
    }
