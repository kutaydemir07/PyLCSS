# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The geometry of a part."""

from __future__ import annotations

from pylcss.cae.studies.geometry import sources_for
from pylcss.cae.studies.model import Study
from pylcss.translation import tr

from ..forms import Field, Section
from .rules import one_of

_CAD_FILES = tr("CAD files (*.step *.stp *.iges *.igs *.brep *.brp);;All files (*)")
_MESH_FILES = tr("Mesh files (*.stl *.obj *.3mf *.ply);;All files (*)")
_FEA_MESH_FILES = tr("FEA meshes (*.inp *.msh *.unv *.bdf *.nas *.vtk *.vtu);;All files (*)")
_SHELL_MESH_FILES = tr("Shell mesh (*.npz);;All files (*)")
_FREECAD_FILES = tr("FreeCAD documents (*.FCStd *.fcstd);;All files (*)")

_PLACEMENT = ("translate_x", "translate_y", "translate_z", "rotation_angle_deg")


def _is_one_body(block) -> bool:
    index = block.get_property("solid_index")
    return block.source == "CAD File" and index is not None and int(index) >= 0


def geometry_layout(study: Study) -> list:
    def source(*names: str):
        return one_of("source", *names)

    return [
        Field("source", tr("Source"), items=sources_for(study)),
        Field("length_x", tr("Length X (mm)"), source("Box", "Plate Surface"), minimum=0.0),
        Field("width_y", tr("Width Y (mm)"), source("Box", "Plate Surface"), minimum=0.0),
        Field("height_z", tr("Height Z (mm)"), source("Box"), minimum=0.0),
        Field("diameter", tr("Diameter (mm)"), source("Cylinder"), minimum=0.0),
        Field("tube_width", tr("Width (mm)"), source("Tube"), minimum=0.0),
        Field("tube_height", tr("Height (mm)"), source("Tube"), minimum=0.0),
        Field("wall_thickness", tr("Wall thickness (mm)"), source("Tube"), minimum=0.0),
        Field("corner_radius", tr("Corner radius (mm)"), source("Tube"), minimum=0.0,
              tooltip=tr("Outer radius. Half of the width makes a round tube.")),
        Field("length", tr("Length (mm)"), source("Cylinder", "Tube", "Beam Centerline"), minimum=0.0),
        Field("axis", tr("Axis"), source("Cylinder", "Tube", "Beam Centerline")),
        Field("centered", tr("Center on origin"),
              source("Box", "Cylinder", "Tube", "Plate Surface", "Beam Centerline")),
        Field("code", tr("Script"), source("CadQuery Script"),
              tooltip=tr("CadQuery script. Assign the solid to `result`; every parameter below is a variable.")),
        Field("filepath", tr("CAD file"), source("CAD File"), file_filter=_CAD_FILES),
        Field("solid_index", tr("Body index"), _is_one_body, minimum=-1, special_zero=tr("All bodies"),
              tooltip=tr("Index of the body in a file with several bodies, starting at 0. -1 imports all of them.")),
        Field("filepath", tr("Surface mesh file"), source("Mesh File"), file_filter=_MESH_FILES),
        Field("filepath", tr("FEA mesh file"), source("FEA Mesh File"), file_filter=_FEA_MESH_FILES),
        Field("filepath", tr("Shell mesh"), source("Shell Mesh (NPZ)"), file_filter=_SHELL_MESH_FILES),
        Field("filepath", tr("FreeCAD file"), source("FreeCAD Part"), file_filter=_FREECAD_FILES),
        Field("parameters", tr("Parameters"), source("CadQuery Script", "FreeCAD Part"),
              multiline=True,
              tooltip=tr("One parameter per line as name = value (mm). MDAO can use them as design variables.")),
        Field("parameter_timeout_s", tr("Recompute timeout (s)"), source("FreeCAD Part"),
              minimum=1.0),
        Section(tr("Placement"), [
            Field("translate_x", tr("Move X (mm)")),
            Field("translate_y", tr("Move Y (mm)")),
            Field("translate_z", tr("Move Z (mm)")),
            Field("rotation_axis", tr("Rotation axis")),
            Field("rotation_angle_deg", tr("Rotation (°)")),
        ], visible=lambda block: not block.is_mesh_source(),
            collapsed=lambda block: not any(block.get_property(key) for key in _PLACEMENT)),
    ]
