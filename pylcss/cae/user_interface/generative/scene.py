# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The shape and the FEA of a design as VTK actors, for the small pictures and for the comparison."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import vtk

from pylcss.cae.user_interface.cad.color_legend import color_scale
from pylcss.cae.user_interface.cad.result_colors import CONTOUR_BANDS, result_colors
from pylcss.cae.user_interface.cad.viewer_quality import CAD_COLOR
from pylcss.cae.user_interface.cad.viewer_topology import design_surface
from pylcss.cae.user_interface.cad.vtk_mesh import mesh_skin, vtk_scalar_array
from pylcss.translation import tr

SHAPE, STRESS, DISPLACEMENT = LOOKS = ("Shape", "Von Mises stress", "Displacement")
_VIEW = (1.0, -1.25, 0.8)
# Room around the design space
_MARGIN = 1.04


def new_renderer(background: tuple[float, float, float] | None = None) -> vtk.vtkRenderer:
    """A renderer with three lights. Without a *background* it is transparent."""
    renderer = vtk.vtkRenderer()
    if background is None:
        renderer.SetBackgroundAlpha(0.0)
    else:
        renderer.SetBackground(*background)
    lights = vtk.vtkLightKit()
    lights.SetKeyLightIntensity(0.95)
    lights.SetKeyLightElevation(50)
    lights.SetKeyLightAzimuth(20)
    lights.SetKeyToFillRatio(2.6)
    lights.AddLightsToRenderer(renderer)
    return renderer


def look_at(renderer: vtk.vtkRenderer, bounds: Mapping[str, Any]) -> None:
    """Show the design space from the usual side, so that every design has the same size and direction."""
    camera = renderer.GetActiveCamera()
    low, high = (np.asarray(bounds[key], dtype=float) for key in ("min", "max"))
    corners = np.array([np.where(side, high, low) for side in np.ndindex(2, 2, 2)]) - 0.5 * (low + high)
    back = np.array(_VIEW) / np.linalg.norm(_VIEW)
    across = np.cross((0.0, 0.0, 1.0), back)
    across /= np.linalg.norm(across)
    width, height = (max(side, 1) for side in renderer.GetSize())
    slope = np.tan(np.radians(0.5 * camera.GetViewAngle()))
    # Far enough back that every corner of the design space is inside the picture
    distance = _MARGIN * max((corners @ back + np.abs(corners @ across) / (slope * width / height)).max(),
                              (corners @ back + np.abs(corners @ np.cross(back, across)) / slope).max())
    middle = 0.5 * (low + high)
    camera.SetFocalPoint(*middle)
    camera.SetPosition(*(middle + distance * back))
    camera.SetViewUp(0.0, 0.0, 1.0)
    renderer.ResetCameraClippingRange(low[0], high[0], low[1], high[1], low[2], high[2])


def shape_actor(triangles: Mapping[str, Any]) -> vtk.vtkActor | None:
    """The triangles of a design, or None if there are none."""
    drawn = design_surface(triangles)
    if drawn is None:
        return None
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(drawn[0])
    mapper.ScalarVisibilityOff()
    return _shaded(mapper)


def _shaded(mapper: vtk.vtkMapper) -> vtk.vtkActor:
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    look = actor.GetProperty()
    look.SetColor(*CAD_COLOR)
    look.SetAmbient(0.18)
    look.SetDiffuse(0.85)
    look.SetSpecular(0.18)
    look.SetSpecularPower(24.0)
    return actor


def _nodal_values(analysis: Mapping[str, Any], look: str) -> np.ndarray:
    if look == STRESS:
        return np.asarray(analysis["stress"], dtype=float).reshape(-1)
    return np.linalg.norm(np.asarray(analysis["displacement_xyz"], dtype=float).reshape(-1, 3), axis=1)


def field_actor(analysis: Mapping[str, Any], look: str, highest: float) -> vtk.vtkActor | None:
    """The FEA mesh of a design with the colors of a field between 0 and *highest*."""
    mesh = analysis.get("mesh")
    skin = mesh_skin(mesh) if mesh is not None else None
    if skin is None:
        return None
    surface = skin.surface(np.asarray(mesh.p, dtype=float))
    surface.GetPointData().SetScalars(vtk_scalar_array(_nodal_values(analysis, look)[skin.nodes], look))
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(surface)
    mapper.InterpolateScalarsBeforeMappingOn()
    mapper.SetScalarRange(0.0, highest)
    mapper.SetLookupTable(field_colors())
    return _shaded(mapper)


def field_colors() -> vtk.vtkLookupTable:
    return result_colors(CONTOUR_BANDS, above=True)


def common_range(rows: Iterable[Mapping[str, Any]], look: str) -> float:
    """The end of a scale for several designs. The stress ends at the highest one that counts for the limit."""
    key = "stress_mpa" if look == STRESS else "displacement_mm"
    return max((row[key] for row in rows if row.get(key)), default=0.0)


def field_legend(look: str, highest: float):
    title = tr("Von Mises stress (MPa)") if look == STRESS else tr("Displacement (mm)")
    return color_scale(title, 0.0, highest, field_colors())


def design_actor(output: Mapping[str, Any], look: str, highest: float) -> vtk.vtkActor | None:
    """A finished design with its shape or a field. A design without an FEA shows its shape."""
    if look != SHAPE and output.get("validation") and highest > 0.0:
        analysis = output["validation"]
        if look == DISPLACEMENT:
            analysis = analysis.get("displacement_case_field") or analysis
        actor = field_actor(analysis, look, highest)
        if actor is not None:
            return actor
    return shape_actor(output.get("cad_preview_mesh") or output.get("recovered_shape") or {})


LOOK_NAMES = {SHAPE: tr("Shape"), STRESS: tr("Von Mises stress"), DISPLACEMENT: tr("Displacement")}

__all__ = ["DISPLACEMENT", "LOOKS", "LOOK_NAMES", "SHAPE", "STRESS", "common_range", "design_actor", "field_legend",
           "look_at", "new_renderer", "shape_actor"]
