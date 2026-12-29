# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The model that CalculiX solves: meshed bodies with material and section, their supports and loads."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .condition_payloads import Body, ConditionPayloads
from .coordinate_systems import structural_material
from .geometry import body_names, cad_solids
from .meshing import SURFACE_MESH_TYPES
from .plane_model import plane_mesh
from .run_control import CancelCallback, ProgressCallback, check_cancel, stage
from .settings import StudyError
from .shell_mesh import ShellSurfaceMesh, apply_shell_section, second_order_shells, shell_thickness_warning

if TYPE_CHECKING:
    from .geometry_cache import GeometryCache
    from .model import Study
    from .study_items import Part


@dataclass
class AnalysisModel:
    components: list[dict[str, Any]] = field(default_factory=list)
    supports: list[dict[str, Any]] = field(default_factory=list)
    # The records of each load, by its name.
    loads: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # The places of the bodies of each part in *components*.
    part_bodies: dict[str, list[int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def build_analysis_model(
    study: Study, cache: GeometryCache, progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> AnalysisModel:
    """Mesh the parts and place the supports and loads. A part with several solids gives several bodies."""
    cache = cache.for_contact(study, progress_callback, cancel_callback)
    model = AnalysisModel()
    builder = _Components(study, cache, model, progress_callback, cancel_callback)
    for part in study.parts:
        check_cancel(cancel_callback)
        first = len(model.components)
        model.components += builder.of_part(part)
        model.part_bodies[part.name] = list(range(first, len(model.components)))
    stage(progress_callback, "Applying supports and loads" if study.loads_act else "Applying supports")
    bodies = {
        name: [Body(one["name"], one.get("shape"), one["mesh"]) for one in (model.components[i] for i in places)]
        for name, places in model.part_bodies.items()}
    payloads = ConditionPayloads(study, cache, bodies)
    model.supports = payloads.supports()
    if study.loads_act:
        model.loads = payloads.loads()
    return model


def _check_imported_elements(part: Part, mesh: Any, mesh_type: str) -> None:
    """Refuse a file whose elements are of another kind than those of the study."""
    if isinstance(mesh, ShellSurfaceMesh) != (mesh_type in SURFACE_MESH_TYPES):
        if isinstance(mesh, ShellSurfaceMesh):
            raise StudyError(f"{part.name}: the mesh file holds a flat or curved sheet. "
                             "Set the element type of the mesh to Shell or a 2D model.")
        raise StudyError(f"{part.name}: the mesh file holds solid elements. "
                         "Set the element type of the mesh to a tetrahedron or a hexahedron.")


class _Components:
    """Meshes the bodies of the parts, one after the other."""

    def __init__(
        self, study: Study, cache: GeometryCache, model: AnalysisModel,
        progress_callback: ProgressCallback | None, cancel_callback: CancelCallback | None,
    ) -> None:
        self.study, self.cache, self.model = study, cache, model
        self.progress_callback, self.cancel_callback = progress_callback, cancel_callback

    def of_part(self, part: Part) -> list[dict[str, Any]]:
        if part.geometry.is_mesh_source():
            _check_imported_elements(part, self._mesh(part), self.study.mesh.get_property("mesh_type"))
        if self.study.has_sections:
            return [self._with_section(part)]
        if self.study.is_plane:
            mesh = plane_mesh(self._mesh(part), self.study.mesh.get_property("mesh_type"), part)
            return [self._component(part, mesh, shape=self.cache.shape(part, self.study.mesh))]
        if part.geometry.is_mesh_source():
            return [self._component(part, self._mesh(part))]
        shape = self.cache.shape(part)
        solids = cad_solids(shape)
        if len(solids) > 1:
            return self._solids(part, shape, solids)
        return [self._component(part, self._mesh(part), shape=shape)]

    def _component(self, part: Part, mesh: Any, name: str = "", **values: Any) -> dict[str, Any]:
        material = structural_material(self.study, part)
        return {"type": "fea_component", "name": name or part.name, "mesh": mesh, "material": material, **values}

    def _mesh(self, part: Part) -> Any:
        stage(self.progress_callback, f"Meshing {part.name}")
        return self.cache.mesh(part, self.study.mesh, controls=self.study.part_mesh_controls(part),
                               cancel_callback=self.cancel_callback)

    def _with_section(self, part: Part) -> dict[str, Any]:
        """Shells or beams. The section goes on a copy, so that the stored mesh keeps none."""
        mesh_type = self.study.mesh.get_property("mesh_type")
        mesh = copy(self._mesh(part))
        shape = self.cache.shape(part, self.study.mesh)
        if mesh_type != "Shell":
            section = part.beam_section.section_payload(truss=mesh_type == "Truss")
            return self._component(part, mesh, shape=shape, beam_section=section)
        mesh = second_order_shells(mesh)
        apply_shell_section(mesh, part.section, for_crash=False)
        if warning := shell_thickness_warning(mesh):
            self.model.notes.append(warning)
        return self._component(part, mesh, shape=shape)

    def _solids(self, part: Part, shape: Any, solids: list[Any]) -> list[dict[str, Any]]:
        """A component for each solid of a CAD file, joined like separate parts."""
        import cadquery as cq

        from .cad_selection import entities_on_body

        controls = self.study.part_mesh_controls(part)
        sizes = self.cache.face_sizes(shape, controls)
        used = {component["name"] for component in self.model.components}
        components = []
        for number, (solid, name) in enumerate(zip(solids, body_names(part.geometry, len(solids)))):
            check_cancel(self.cancel_callback)
            name = self.study.unique_name(name, used)
            used.add(name)
            stage(self.progress_callback, f"Meshing {name}")
            body = cq.Workplane("XY").newObject([solid])
            own_sizes = [(own, size) for faces, size in sizes if (own := entities_on_body(faces, body, "Face"))]
            mesh = self.cache.solid_mesh(part, number, body, self.study.mesh, controls=controls,
                                         face_sizes=own_sizes, cancel_callback=self.cancel_callback)
            components.append(self._component(part, mesh, name, shape=body))
        connection = self.study.fea_solver.get_property("assembly_connection")
        self.model.notes.append(
            f"{part.name} holds {len(solids)} separate bodies, which were solved as an assembly "
            f"({connection}). To give each its own material or contact, use Split bodies."
        )
        return components
