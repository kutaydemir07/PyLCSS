# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Mesh CAD shapes with Gmsh in a separate process."""

from pathlib import Path
from typing import Any

import numpy as np

from .meshing import SURFACE_MESH_TYPES
from .settings import StudyError

# Gmsh Mesh.Algorithm3D codes of the volume mesher choices.
GMSH_ALGORITHM_3D = {"Delaunay": 1, "Frontal": 4, "HXT": 10}


def _matches(face, imported) -> list[int]:
    """Gmsh numbers the faces itself: the numbers of the faces with this area and centroid."""
    area = face.Area()
    centre = np.asarray(face.Center().toTuple())
    tolerance = max(1e-6, np.sqrt(area) * 1e-6)
    return [key for key, mass, com in imported
            if np.isclose(mass, area, rtol=1e-6, atol=1e-12) and np.linalg.norm(centre - com) <= tolerance]


def _match_faces(selected, imported):
    """The Gmsh number of every selected face, rejecting ambiguity."""
    identifiers = []
    for face in selected:
        matches = _matches(face, imported)
        if len(matches) != 1:
            raise StudyError("A face with a local mesh size could not be found again in the meshed CAD body.")
        identifiers.append(matches[0])
    return identifiers


def _block_needed(reason: str) -> StudyError:
    return StudyError(
        f"Transfinite meshing needs a part made of six four-sided faces, like a box; {reason}. "
        "Choose the Sweep or Delaunay algorithm, or split the part into such blocks."
    )


def _transfinite_block(run, folder: Path, size: float) -> str:
    """Gmsh lines for a structured mesh of a part with six four-sided faces.

    Opposite edges of a face need the same number of elements, so an edge
    shares its number with every edge it reaches across the faces.
    """
    run('v() = Volume{:};\nFor i In {0:#v()-1}\n  b() = Boundary{ Volume{v(i)}; };\n'
        '  For j In {0:#b()-1}\n    Printf("%g %g",v(i),Fabs(b(j))) >> "blocks.txt";\n  EndFor\nEndFor\n'
        's() = Surface{:};\nFor i In {0:#s()-1}\n  b() = Boundary{ Surface{s(i)}; };\n'
        '  For j In {0:#b()-1}\n    Printf("%g %g",s(i),Fabs(b(j))) >> "sides.txt";\n  EndFor\nEndFor\n'
        'c() = Curve{:};\nFor i In {0:#c()-1}\n  p() = Boundary{ Curve{c(i)}; };\n  l = Mass Curve{c(i)};\n'
        '  a = 0; b = 0;\n  If (#p() == 2)\n    a = Fabs(p(0)); b = Fabs(p(1));\n  EndIf\n'
        '  Printf("%g %.17g %g %g",c(i),l,a,b) >> "ends.txt";\nEndFor\n', ["-parse_and_exit"])
    blocks = np.loadtxt(folder / "blocks.txt", ndmin=2).astype(int)
    if any(np.count_nonzero(blocks[:, 0] == volume) != 6 for volume in np.unique(blocks[:, 0])):
        raise _block_needed(f"this one has {np.count_nonzero(blocks[:, 0] == blocks[0, 0])} faces")
    sides = np.loadtxt(folder / "sides.txt", ndmin=2).astype(int)
    ends = {int(row[0]): (float(row[1]), {int(row[2]), int(row[3])}) for row in np.loadtxt(folder / "ends.txt", ndmin=2)}
    group = {curve: curve for curve in ends}

    def leader(curve: int) -> int:
        while group[curve] != curve:
            curve = group[curve]
        return curve

    for surface in np.unique(sides[:, 0]):
        curves = sides[sides[:, 0] == surface, 1]
        if len(set(curves.tolist())) != 4 or any(len(ends[int(curve)][1]) != 2 for curve in curves):
            raise _block_needed("one of its faces does not have four edges")
        first = int(curves[0])
        opposite = [int(curve) for curve in curves[1:] if not ends[int(curve)][1] & ends[first][1]]
        others = [int(curve) for curve in curves[1:] if int(curve) not in opposite]
        if len(opposite) != 1:
            raise _block_needed("one of its faces does not have four corners")
        group[leader(first)] = leader(opposite[0])
        group[leader(others[0])] = leader(others[1])
    longest: dict[int, float] = {}
    for curve, (length, _points) in ends.items():
        longest[leader(curve)] = max(longest.get(leader(curve), 0.0), length)
    lines = [
        f"Transfinite Curve {{{curve}}} = {max(1, int(np.ceil(longest[leader(curve)] / size - 1e-6))) + 1};\n"
        for curve in ends
    ]
    return "".join(lines) + "Transfinite Surface {:};\nRecombine Surface {:};\nTransfinite Volume {:};\n"


def glue_surfaces(shape):
    """Join the faces of a surface model where they touch, so that they share edges and nodes.

    Returns the joined shape and a function that gives the pieces of an original face.
    """
    import cadquery as cq
    from OCP.BOPAlgo import BOPAlgo_Builder

    builder = BOPAlgo_Builder()
    for face in shape.Faces():
        builder.AddArgument(face.wrapped)
    builder.Perform()
    if builder.HasErrors():
        raise StudyError("The faces of the surface model could not be joined. Repair the CAD geometry.")

    def pieces(face):
        return [cq.Shape.cast(piece) for piece in builder.Modified(face.wrapped)] or [face]

    return cq.Shape.cast(builder.Shape()), pieces


def _swept_prism(run, folder: Path, shape, layers: int, size: float) -> str:
    """Gmsh lines for *layers* element layers between the two end faces of a prism; 0 layers follow *size*.

    The sweep runs through the shortest direction in which the part is one
    planar face moved along its normal.
    """
    solids = shape.Solids()
    best = None
    if len(solids) == 1:
        volume, faces = solids[0].Volume(), solids[0].Faces()
        planar = [face for face in faces if face.geomType() == "PLANE"]
        for source in planar:
            normal = np.asarray(source.normalAt().toTuple())
            for target in planar:
                move = np.asarray((target.Center() - source.Center()).toTuple())
                height = float(-move @ normal)
                if (
                    height > 0.0
                    and np.linalg.norm(move + height * normal) <= 1e-6 * max(height, np.sqrt(source.Area()))
                    and np.isclose(source.Area(), target.Area(), rtol=1e-6)
                    and np.isclose(source.Area() * height, volume, rtol=1e-6)
                    and len(faces) == len(source.Edges()) + 2
                    and (best is None or height < best[2] * (1.0 - 1e-9))
                ):
                    best = (source, move, height)
    if best is None:
        raise StudyError(
            "Sweep needs one solid that is a planar face moved straight along its normal "
            "(a plate, bar, tube or extruded profile). Choose another algorithm."
        )
    source, move, height = best
    layers = layers or max(1, int(np.ceil(height / size - 1e-6)))
    tag = _match_faces([source], _imported_faces(run, folder))[0]
    vector = ", ".join(f"{value:.17g}" for value in move)
    # Only the source face stays; its extrusion is the part again, in layers.
    # Full-quad recombination of the source face leaves hardly any wedge. It needs an even
    # number of elements on every edge, and Gmsh gives an edge shorter than the size only one.
    return (
        "Mesh.Algorithm = 5;\nMesh.RecombineAll = 1;\nMesh.RecombinationAlgorithm = 3;\n"
        "Delete { Volume{:}; }\n"
        f"rest() = Surface{{:}};\nrest() -= {{{tag}}};\nRecursive Delete {{ Surface{{rest()}}; }}\n"
        "c() = Curve{:};\nFor i In {0:#c()-1}\n"
        f"  l = Mass Curve{{c(i)}};\n  If (l < {size})\n    Transfinite Curve{{c(i)}} = 3;\n  EndIf\nEndFor\n"
        f"Extrude {{{vector}}} {{ Surface{{{tag}}}; Layers{{{layers}}}; Recombine; }}\n"
    )


# Splits every tetrahedron into four hexahedra, which works for any solid. Their edges are half as
# long as those of the tetrahedra.
_SPLIT_INTO_HEXAHEDRA = "Mesh.SubdivisionAlgorithm = 2;\nMesh.MeshSizeFactor = 2;\n"


def _hexahedra(run, folder: Path, shape, size: float, algorithm: str, layers: int, local_sizes: bool) -> str:
    """Gmsh lines for hexahedra: a regular grid in a block, layers in a prism, else split tetrahedra."""
    chosen = algorithm in {"Transfinite", "Sweep"}
    if local_sizes:
        if chosen:
            raise StudyError(f"{algorithm} meshing takes no local sizes. "
                             "Remove the local refinement, or use another mesh algorithm.")
        return _SPLIT_INTO_HEXAHEDRA
    for name in (algorithm,) if chosen else ("Transfinite", "Sweep"):
        try:
            if name == "Transfinite":
                return _transfinite_block(run, folder, size)
            return _swept_prism(run, folder, shape, layers if chosen else 0, size)
        except StudyError:
            if chosen:
                raise
    return _SPLIT_INTO_HEXAHEDRA


def _imported_faces(run, folder: Path) -> list[tuple[int, float, np.ndarray]]:
    """Number, area and centroid of every face as Gmsh imported it."""
    run('surfaces() = Surface{:};\nFor i In {0:#surfaces()-1}\n  s = surfaces(i);\n'
        '  c() = CenterOfMass Surface{s};\n  a = Mass Surface{s};\n'
        '  Printf("%g %.17g %.17g %.17g %.17g",s,a,c(0),c(1),c(2)) >> "faces.txt";\n'
        'EndFor\n', ["-parse_and_exit"])
    return [(int(r[0]), r[1], r[2:]) for r in np.loadtxt(folder / "faces.txt", ndmin=2)]


def _is_bent_or_closed(face) -> bool:
    """Whether a face is a bend, or meets itself in a seam like the skin of a tube or a ball."""
    from OCP.BRep import BRep_Tool

    kind = face.geomType()
    return kind in {"CYLINDER", "CONE"} or kind != "PLANE" and any(
        BRep_Tool.IsClosed_s(edge.wrapped, face.wrapped) for edge in face.Edges())


def _quads_on_curved_faces(faces, imported) -> str:
    """Gmsh lines that give bent and closed faces their own mesher.

    Frontal-Delaunay for Quads (8) leaves the inside of a closed face empty and wedges
    triangles into bends. Frontal-Delaunay (6) with recombination meshes both with quads. Other
    faces keep 8, which gives more regular quads.
    """
    tags = sorted({key for face in faces for key in _matches(face, imported)})
    return f"MeshAlgorithm Surface {{{','.join(map(str, tags))}}} = 6;\n" if tags else ""


def _size_fields(imported, refinements, size: float, growth_rate: float) -> str:
    """Gmsh lines for the local sizes: each group of faces grades from its size to *size*."""
    lines, thresholds = [], []
    for index, (faces, local) in enumerate(refinements):
        distance, threshold = 2 * index + 1, 2 * index + 2
        tags = ",".join(map(str, _match_faces(faces, imported)))
        reach = local + (size - local) / (growth_rate - 1.0) if growth_rate > 1.0 else 2 * size
        lines.append(
            f"Field[{distance}] = Distance; Field[{distance}].SurfacesList = {{{tags}}};\n"
            f"Field[{threshold}] = Threshold; Field[{threshold}].InField = {distance};\n"
            f"Field[{threshold}].SizeMin = {local}; Field[{threshold}].SizeMax = {size};\n"
            f"Field[{threshold}].DistMin = {local}; Field[{threshold}].DistMax = {reach:.12g};\n"
        )
        thresholds.append(threshold)
    smallest = 2 * len(refinements) + 1
    lines.append(
        f"Field[{smallest}] = Min; Field[{smallest}].FieldsList = {{{','.join(map(str, thresholds))}}};\n"
        f"Background Field = {smallest};\n"
    )
    return "".join(lines)


def mesh_with_gmsh(
    folder: Path,
    shape,
    mesh_type,
    size,
    *,
    second_order,
    refinements=(),
    cancel_callback=None,
    curvature_elements=0,
    min_size=0.0,
    growth_rate=0.0,
    algorithm="Delaunay",
    quad_dominant=False,
    optimize_high_order=False,
    sweep_layers=0,
):
    """Run Gmsh in a separate process to create a beam, shell or volume mesh.

    *refinements* holds pairs of a face list and its element size.
    """
    import meshio
    from meshio._mesh import topological_dimension
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_gmsh_cli import resolve_gmsh_executable
    from pylcss.cae.solver_backends.execution import run_process

    executable = resolve_gmsh_executable()
    if not executable:
        raise StudyError(
            "Standalone Gmsh was not found. Install it with scripts/install_solvers.py "
            "--only gmsh or configure PYLCSS_GMSH_EXE."
        )
    if mesh_type in SURFACE_MESH_TYPES and not shape.Solids() and len(shape.Faces()) > 1:
        shape, pieces = glue_surfaces(shape)
        refinements = [([piece for face in faces for piece in pieces(face)], local) for faces, local in refinements]
    # STEP writes the faces of a surface model one by one and loses their common edges.
    shape.exportBrep(str(folder / "part.brep"))
    script = folder / "part.geo"
    header = (
        'SetFactory("OpenCASCADE");\n'
        "General.AbortOnError = 2;\n"
        'Merge "part.brep";\n'
    )

    def run(contents, args):
        script.write_text(header + contents, encoding="utf-8")
        result = run_process(
            [executable, script.name, "-nopopup", *args],
            folder,
            3600.0,
            cancel_callback=cancel_callback,
        )
        log = result.stdout or ""
        errors = [line.partition(":")[2].strip() for line in log.splitlines() if line.startswith("Error   :")]
        if result.returncode or errors:
            raise StudyError(f"Gmsh could not mesh the part: {errors[0] if errors else log[-1500:]}")

    curved = [face for face in shape.Faces() if _is_bent_or_closed(face)] if quad_dominant else []
    imported = _imported_faces(run, folder) if refinements or curved else []
    local_field = _size_fields(imported, refinements, size, growth_rate) if refinements else ""
    curved_faces = _quads_on_curved_faces(curved, imported) if curved else ""
    structured = ""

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
        structured = _hexahedra(run, folder, shape, size, algorithm, int(sweep_layers or 0), bool(local_field))
    if second_order:
        options += "Mesh.SecondOrderIncomplete = 1;\n"
        if optimize_high_order:
            options += "Mesh.HighOrderOptimize = 2;\n"
    if mesh_type not in {"Beam", "Truss"}:
        options += "Mesh.Optimize = 1;\n"
    if mesh_type == "Truss":
        # Truss elements are hinged at both ends: a member of several elements is a chain.
        structured = "Transfinite Curve {:} = 2;\n"

    dim_flag = "-2" if mesh_type in SURFACE_MESH_TYPES else "-1" if mesh_type in {"Beam", "Truss"} else "-3"
    run(
        f"Mesh.MeshSizeMax = {size}; Mesh.ElementOrder = {2 if second_order else 1};\n"
        "Mesh.SecondOrderLinear = 0; Mesh.MshFileVersion = 2.2;\n"
        + options
        + curved_faces
        + structured
        + local_field,
        [dim_flag, "-o", "mesh.msh"],
    )
    # meshio reads 15-node wedges but does not list their dimension.
    topological_dimension.setdefault("wedge15", 3)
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
    """Create one conformal mesh for several CAD solids. ``BooleanFragments`` of OpenCASCADE makes
    touching parts share nodes, so no ``*TIE`` is needed.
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
        raise StudyError("A common mesh needs at least two parts.")

    with tempfile.TemporaryDirectory(prefix="pylcss_compound_") as tmp:
        folder = Path(tmp)
        merge_lines: list[str] = [
            'SetFactory("OpenCASCADE");',
            "General.AbortOnError = 2;",
        ]
        original = []
        for idx, (_, shape) in enumerate(shapes, start=1):
            base = shape.val() if hasattr(shape, "val") else shape
            base.exportBrep(str(folder / f"part_{idx}.brep"))
            merge_lines.append(f'v{idx}() = ShapeFromFile("part_{idx}.brep");')
            original.append((base.Volume(), *base.Center().toTuple()))

        # Split all volumes along their contact faces
        all_vols = ", ".join(f"v{i}()" for i in range(1, len(shapes) + 1))
        merge_lines.append(f"BooleanFragments{{ Volume{{{all_vols}}}; Delete; }}{{ }}")
        # A pin and its bore can have identical centers. So each original volume must be found
        # exactly once, or the materials could be swapped.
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
        order = 2 if mesh_type in {"Tet10", "Hex20"} else 1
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
            merge_lines.append(_SPLIT_INTO_HEXAHEDRA)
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
            raise StudyError(f"Gmsh could not mesh the parts together.\n{(res.stdout or '')[-1500:]}")
        try:
            msh = meshio.read(folder / "compound.msh")
            volumes = np.loadtxt(folder / "volumes.txt", ndmin=2)
        except (OSError, ValueError, meshio.ReadError) as exc:
            raise StudyError(f"Could not read the common mesh of the parts. {exc}") from exc
        if volumes.shape != (len(shapes), 4):
            raise StudyError("Gmsh wrote no volume data for the parts.")

    # OCC integrates trimmed surfaces slightly differently after fragmentation.
    # So solids are matched by volume and centroid; the tags of Gmsh may be in another order.
    reference = np.asarray(original)
    part_names = []
    for mass, *center in volumes:
        matches = np.flatnonzero(
            np.isclose(reference[:, 0], mass, rtol=1e-3, atol=0.)
            & (np.linalg.norm(reference[:, 1:] - center, axis=1) <= 1e-3 * np.cbrt(mass))
        )
        if len(matches) != 1:
            raise StudyError("A part could not be found again in the common mesh.")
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
            raise StudyError("The common mesh has no part numbers.")
        tags = np.asarray(phys_data[b_idx], dtype=int)
        for tag in np.unique(tags):
            if not 1 <= tag <= len(part_names):
                raise StudyError("The common mesh has an unknown part number.")
            parts_blocks[part_names[tag - 1]].append((cell_block.type, conn[tags == tag]))
    if len(parts_blocks) != len(shapes) or not all(parts_blocks.values()):
        raise StudyError("Not every part could be found in the common mesh.")

    return {
        "points": pts,
        "parts": parts_blocks,
        "cell_blocks": all_blocks,
    }
