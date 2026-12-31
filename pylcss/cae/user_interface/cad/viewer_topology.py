# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Draw results of topology optimization: density, recovered surface, lattice, CAD body and FEA check."""

from __future__ import annotations

import logging

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk

from pylcss.cae.design_studio.topology_optimization.geometry.lattice_display import displayed_surface, lattice_cell_result
from pylcss.cae.design_studio.topology_optimization.geometry.non_design import layer_mesh

from .result_colors import density_colors
from .result_fields import topopt_view_mode, topopt_view_result
from .viewer_prepared import cad_body, cad_display_mesh
from .viewer_quality import CAD_COLOR
from .viewer_scene import REGION_COLOR
from .vtk_mesh import build_surface_polydata, surface_with_normals

logger = logging.getLogger(__name__)

_FEA_PREFIXES = ("FEA Solid ", "FEA Lattice ", "FEA ")


def _grid_geometry(data, shape):
    """Origin and edge lengths of the voxels of a density field."""
    bounds = data.get("bounds") or {}
    if "min" in bounds and "max" in bounds:
        low, high = np.asarray(bounds["min"], dtype=float)[:3], np.asarray(bounds["max"], dtype=float)[:3]
        if np.all(high > low):
            return low, (high - low) / shape
    return -0.5 * np.asarray(shape, dtype=float), np.ones(3)


def _with_separate_cad_faces(triangles):
    """The surface with normals of their own for its CAD faces; None if these are not marked.

    With the normals of the design next to them, the long triangles of a flat face would show. The design has
    normals from its density field, because its triangles are too large for smooth normals.
    """
    on_cad = triangles.get("cad_triangles")
    if on_cad is None or len(on_cad) != len(triangles["faces"]):
        return None
    vertices, faces = np.asarray(triangles["vertices"]), np.asarray(triangles["faces"])
    on_cad, normals, joined = np.asarray(on_cad, dtype=bool), triangles.get("normals"), vtk.vtkAppendPolyData()
    if on_cad.any():
        part = build_surface_polydata(vertices, faces[on_cad])
        joined.AddInputData(surface_with_normals(part, 25.0, outward=False, consistent=False))
    if not on_cad.all():
        design = build_surface_polydata(vertices, faces[~on_cad])
        if normals is None or len(normals) != len(vertices):
            design = surface_with_normals(design, 50.0, outward=False, consistent=False)
        else:
            array = numpy_to_vtk(np.asarray(normals, dtype=np.float32), deep=True)
            array.SetName("Normals")
            design.GetPointData().SetNormals(array)
        joined.AddInputData(design)
    joined.Update()
    return joined.GetOutput()


def design_surface(triangles, *, consistent=True):
    """The surface of a design ready to draw, and the same triangles as they are for picking; None without triangles.

    The surface is oriented: shells that point inward bound pores, and turning them outward would fill the pores in a
    section. *consistent* turns triangles like their neighbors.
    """
    boundary = build_surface_polydata(triangles.get("vertices"), triangles.get("faces"))
    if boundary is None:
        return None
    surface = _with_separate_cad_faces(triangles)
    if surface is None:
        _color_non_design(boundary, triangles.get("non_design"))
        surface = surface_with_normals(boundary, 50.0, outward=False, consistent=consistent)
    return surface, boundary


def _color_non_design(surface, share):
    """Give the non-design regions their color. *share* is between 0 and 1 at each vertex."""
    if share is None or len(share) != surface.GetNumberOfPoints():
        return
    share = np.asarray(share, dtype=float)[:, None]
    colors = numpy_to_vtk(
        np.round(255.0 * (np.multiply(1.0 - share, CAD_COLOR) + share * REGION_COLOR)).astype(np.uint8), deep=True)
    colors.SetName("Colors")
    surface.GetPointData().SetScalars(colors)


class TopologyRenderingMixin:
    """Topology results in the 3D view."""

    def _draw_topology(self, data):
        """Draw a topology result as its visualization mode says."""
        mode = topopt_view_mode(data, data.get("visualization_mode") or "Recovered Surface")
        body = topopt_view_result(data, mode)
        check = body.get("validation")
        prefix = next((prefix for prefix in _FEA_PREFIXES if mode.startswith(prefix)), None)
        self._shown_deformation_scale = None
        if prefix and isinstance(check, dict) and check.get("type") in {"fea", "external_solver"}:
            self._draw_result({**check, "visualization_mode": mode[len(prefix):]})
        elif mode == "Density":
            self._draw_density(body, data.get("_density_preview_cutoff"))
        elif not (mode == "CAD" and self._draw_cad_body(body, data)) and not self._draw_design_surface(body):
            self._draw_density(body)
        # The FEA of the design has shorter names for its fields.
        self._active_result_mode = mode

    def _draw_density(self, body, cutoff=None):
        """Color the voxels above the cutoff by the density that the finite element analysis used.

        Values between 0 and 1 show whether the design is clear or still gray.
        """
        if body.get("density") is None:
            return
        density = np.clip(np.nan_to_num(np.asarray(body["density"], dtype=np.float32)), 0.0, 1.0)
        if density.ndim == 1:
            density = density.reshape(tuple(body["grid_shape"]))
        origin, spacing = _grid_geometry(body, density.shape)
        image = vtk.vtkImageData()
        image.SetDimensions(*(count + 1 for count in density.shape))
        image.SetSpacing(*spacing)
        image.SetOrigin(*origin)
        values = numpy_to_vtk(density.ravel(order="F"), deep=True)
        values.SetName("Density")
        image.GetCellData().SetScalars(values)

        if cutoff is None:
            # The density of a lattice is its material fraction, which can be below the cutoff of the
            # body, so such a result has a level of its own.
            cutoff = body.get("display_density_cutoff", body.get("density_cutoff", 0.30))
        shown = vtk.vtkThreshold()
        shown.SetInputData(image)
        shown.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS, "Density")
        shown.SetThresholdFunction(vtk.vtkThreshold.THRESHOLD_UPPER)
        shown.SetUpperThreshold(float(np.float32(np.clip(cutoff, 1e-3, 0.95))))
        shown.Update()
        if not shown.GetOutput().GetNumberOfCells():
            self._request_render()
            return

        colors = density_colors(self._contour_bands, uniform=self._uniform_colors)
        colors.SetTableRange(0.0, 1.0)
        mapper = vtk.vtkDataSetMapper()
        mapper.SetInputConnection(shown.GetOutputPort())
        mapper.SetScalarModeToUseCellData()
        mapper.SelectColorArray("Density")
        mapper.SetScalarRange(0.0, 1.0)
        mapper.SetLookupTable(colors)
        look = self._add_model(mapper).GetProperty()
        look.SetEdgeVisibility(self._show_edges)
        look.SetEdgeColor(0.10, 0.13, 0.18)
        self._render_topopt_non_design_overlays(body)
        self._show_legend("Density", 0.0, 1.0, colors)
        self._show_new_model()

    def _draw_design_surface(self, body):
        """Draw the recovered surface; False if the result has none."""
        if not isinstance(body.get("recovered_shape"), dict):
            return False
        is_lattice = lattice_cell_result(body)
        triangles = displayed_surface(body) if is_lattice else body["recovered_shape"]
        drawn = design_surface(triangles, consistent=not is_lattice)
        if drawn is None:
            return False
        surface, boundary = drawn
        self._draw_smooth_body(surface, body)
        self.register_section_surface(self.current_actor, boundary)
        if not is_lattice and not body.get("_preview"):
            self._pickable_surface_dataset = boundary
        self._show_new_model()
        return True

    def _draw_cad_body(self, body, view):
        """Draw the CAD body; False if there is none or its display mesh is not ready."""
        from pylcss.cae.design_studio.topology_optimization.geometry.export_formats import topopt_export_formats

        if "STEP" not in topopt_export_formats(body):
            return False
        shape = cad_body(body)
        if shape is None:
            return False
        mesh = cad_display_mesh(body, shape)
        if mesh is None:
            # A reopened project can contain the CAD body without its display mesh, which must not be
            # made in the window's thread.
            self._wait_for_display(body, view)
            self._prepare_topopt_cad_display(body, shape)
            return False
        # Each triangle keeps its CAD face for picking.
        self._draw_shape(shape, smooth_across_faces=True, display_mesh=mesh)
        self._render_topopt_non_design_overlays(body)
        self._request_render()
        return True

    def _draw_smooth_body(self, surface, body):
        """Add a body with the look of a CAD part, and the outlines of its non-design regions."""
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface)
        self.apply_cad_material(self._add_model(mapper))
        self._render_topopt_non_design_overlays(body)

    def _render_topopt_non_design_overlays(self, data):
        """Draw the outlines of the non-design regions."""
        regions = data.get("passive_regions") or {}
        layers = regions.get("explicit_solid_shapes")
        part = regions.get("part") or data.get("source_cad_shape")
        if not layers or part is None:
            return
        if self._layers_shown is None or self._layers_shown[0] is not layers:
            try:
                self._layers_shown = layers, layer_mesh(part, layers)
            except ValueError:
                logger.warning("The non-design regions cannot be shown.", exc_info=True)
                return
        self.render_regions([self._layers_shown[1]], fade_base=False, render=False)
