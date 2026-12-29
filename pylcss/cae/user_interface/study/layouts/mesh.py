# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The mesh, and the section of shells and beams."""

from __future__ import annotations

from pylcss.cae.studies.elasticity import DIRECTIONAL_ELASTICITY_MODELS
from pylcss.cae.solver_backends.plane_section import AXISYMMETRIC, PLANE_MODELS, PLANE_STRAIN, PLANE_STRESS
from pylcss.cae.studies.meshing import BEAM_PROFILES, CRASH_MESH_TYPES, SECTION_MESH_TYPES, SURFACE_MESH_TYPES
from pylcss.cae.studies.model import Part, Study
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr

from ..forms import Field, Section
from ..layup_editor import LayupEditor, layup_text
from .rules import both, none_of, one_of


def mesh_layout(study: Study) -> list:
    crash = study.kind == "crash"
    items = {"crash": list(CRASH_MESH_TYPES),
             "fea": ["Tet10", "Tet", "Hex20", "Hex", "Shell", "Beam", "Truss", *PLANE_MODELS]}.get(study.kind, ["Tet10", "Tet"])
    volume = one_of("mesh_type", "Tet10", "Tet", "Hex", "Hex20")
    hex_mesh = one_of("mesh_type", "Hex", "Hex20")
    shell_mesh = one_of("mesh_type", "Shell")
    surface_mesh = one_of("mesh_type", *SURFACE_MESH_TYPES)
    face_mesh = none_of("mesh_type", "Beam", "Truss")
    return [
        Field("mesh_type", tr("Element type"), items=items, wide=True, labels={
            "Tet": tr("Linear tetrahedron (Tet4 / C3D4)"),
            "Tet10": tr("Quadratic tetrahedron (Tet10 / C3D10)"),
            "Hex": tr("Linear hexahedron (Hex8 / C3D8I)"),
            "Hex20": tr("Quadratic hexahedron (Hex20 / C3D20)"),
            "Shell": tr("Shell") if crash else tr("Shell (S6 / S8R)"),
            "Beam": tr("Beam (B32 / B32R)"),
            "Truss": tr("Truss (T3D2)"),
            PLANE_STRESS: tr("2D plane stress (CPS6 / CPS8R)"),
            PLANE_STRAIN: tr("2D plane strain (CPE6 / CPE8R)"),
            AXISYMMETRIC: tr("2D axisymmetric about Y (CAX6 / CAX8R)"),
        }),
        *([
            Field("shell_elements", tr("Element shape"), surface_mesh,
                  labels={"Quad-dominant": tr("Quad-dominant"), "Triangles": tr("Triangles only")},
                  tooltip=tr("Triangles are too stiff in folds.") if crash else None),
            Field("shell_surface", tr("Shells of a solid"), shell_mesh,
                  labels={"Automatic": tr("On the midsurface"), "Outer skin": tr("On every face")},
                  tooltip=tr("On the midsurface: for a thin wall of constant thickness, which is measured. On every "
                             "face: the part is a closed hollow shell.")),
        ] if crash or study.kind == "fea" else []),
        Field("element_size", tr("Element size (mm)"), minimum=0.0),
        Section(tr("Sizing and algorithm"), [
            Field("curvature_elements", tr("Elements per circle"), face_mesh, minimum=0, maximum=360,
                  special_zero=tr("Off"),
                  tooltip=tr("Refines curved faces so that a full circle has at least this many "
                             "elements. 12 to 36 is usual for fillets and holes. Off: curved faces "
                             "get the element size.")),
            Field("min_element_size", tr("Minimum size (mm)"), minimum=0.0, special_zero=tr("Automatic"),
                  tooltip=tr("Smallest element the curvature sizing may create. Automatic: 1/20 of the "
                             "element size. It must not exceed any local face size.")),
            *([Field("growth_rate", tr("Growth rate"), face_mesh, minimum=0.0, maximum=5.0,
                     special_zero=tr("Default"),
                     tooltip=tr("Size ratio of neighboring elements between a local face size and "
                                "the element size, for example 1.2. Default: the transition is two "
                                "elements wide."))]
              if study.uses_calculix else []),
            Field("mesh_algorithm", tr("Volume mesher"), one_of("mesh_type", "Tet", "Tet10"),
                  items=["Delaunay", "Frontal", "HXT"], labels={"HXT": tr("HXT (parallel Delaunay)")},
                  tooltip=tr("Gmsh 3D algorithm. Delaunay works for most parts, Frontal often gives "
                             "better shaped elements, and HXT is a parallel Delaunay for large parts.")),
            *([
                Field("mesh_algorithm", tr("Volume mesher"), hex_mesh, items=["Delaunay", "Transfinite", "Sweep"],
                      labels={"Delaunay": tr("Automatic"), "Transfinite": tr("Transfinite (six-sided block)"),
                              "Sweep": tr("Sweep (straight profile)")},
                      tooltip=tr("Automatic fills a six-sided block with a regular grid and a straight profile with "
                                 "layers. Any other part gets tetrahedra split into hexahedra, for which quadratic "
                                 "tetrahedra are the better choice.")),
                Field("optimize_high_order", tr("Optimize high-order nodes"),
                      one_of("mesh_type", "Tet10", "Hex20", *SURFACE_MESH_TYPES)),
                Field("compound_parts", tr("Conformal mesh across bodies"), volume),
                Field("sweep_layers", tr("Sweep layers"), both(hex_mesh, one_of("mesh_algorithm", "Sweep")),
                      minimum=0, special_zero=tr("Automatic"),
                      tooltip=tr("Element layers between the two end faces. Automatic: from the element size.")),
            ] if study.kind == "fea" else []),
        ], collapsed=True),
    ]


def shell_section_layout(material: SettingsBlock | None = None, *, for_crash: bool) -> list:
    """The wall of a shell. A *material* with directions can be stacked in plies."""
    def one_wall(block) -> bool:
        return for_crash or not block.get_property("composite_plies")

    def has_plies(block) -> bool:
        return not one_wall(block) or material.get_property("elasticity_model") in DIRECTIONAL_ELASTICITY_MODELS

    return [
        *([] if for_crash else [Field("composite_plies", tr("Layup"), has_plies, titled=False, wide=True,
                                      editor=LayupEditor, text=layup_text)]),
        Field("shell_thickness", tr("Thickness (mm)"), one_wall, minimum=0.0, special_zero=tr("From geometry"),
              tooltip=tr("From geometry: the measured wall thickness of a solid.")),
        *([Field("shell_nip", tr("Through-thickness points"), minimum=1, maximum=10,
                 tooltip=tr("Integration points through the thickness (NIP)."))] if for_crash else [
            Field("shell_offset", tr("Offset (× thickness)"),
                  tooltip=tr("0: the mesh is the middle of the wall. 0.5: the mesh is its top side.")),
            Field("membrane", tr("Membrane, without bending stiffness"),
                  lambda block: one_wall(block) or block.get_property("membrane")),
        ]),
    ]


def section_of(study: Study, part: Part) -> tuple[str, SettingsBlock, list] | None:
    """Title, settings and fields of the section of *part*; solids and bodies of revolution have none."""
    elements = study.mesh.get_property("mesh_type")
    if study.is_plane:
        return None if elements == AXISYMMETRIC else (
            tr("2D section"), part.section, [Field("shell_thickness", tr("Thickness (mm)"), minimum=0.0)])
    if study.kind not in {"fea", "crash"} or elements not in SECTION_MESH_TYPES:
        return None
    if elements == "Shell":
        return tr("Shell section"), part.section, shell_section_layout(part.material, for_crash=study.kind == "crash")
    return tr("Beam section"), part.beam_section, beam_section_layout(truss=elements == "Truss")


def beam_section_layout(*, truss: bool) -> list:
    def profile(*names: str):
        return one_of("profile", *names)

    items = [name for name in BEAM_PROFILES if truss or name != "General"]
    return [
        Field("profile", tr("Cross-section"), items=items, labels={
            "Rect": tr("Rectangle"), "Circ": tr("Circle"), "Pipe": tr("Pipe"), "Box": tr("Box"),
            "General": tr("Any, by its area")}),
        Field("width", tr("Width (mm)"), profile("Rect", "Box"), minimum=0.0),
        Field("height", tr("Height (mm)"), profile("Rect", "Box"), minimum=0.0),
        Field("radius", tr("Outer radius (mm)"), profile("Circ", "Pipe"), minimum=0.0),
        Field("wall_thickness", tr("Wall thickness (mm)"), profile("Pipe", "Box"), minimum=0.0),
        Field("area", tr("Area (mm²)"), profile("General"), minimum=0.0),
        Field("orientation", tr("Width direction"),
              tooltip=tr("Global reference axis projected onto the cross-section.")),
    ]
