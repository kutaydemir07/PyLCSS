# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Geometry and meshes that stay valid while their settings are unchanged."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .fea_checks import has_frictional_contact
from .geometry import BUILT_SOURCES, build_part_geometry, cad_solids
from .meshing import generate_contact_meshes, generate_mesh
from .run_control import CancelCallback, ProgressCallback, check_cancel, stage
from .settings import SettingsBlock, StudyError

if TYPE_CHECKING:
    from .model import Study
    from .study_items import MeshControl, Part


def _key(block: SettingsBlock, *extra: Any) -> str:
    return json.dumps([block.execution_properties(), *extra], sort_keys=True, default=str)


def _body_key(part_key: str, number: int) -> str:
    """The key of one body of a part that has several."""
    return f"{part_key}::solid:{number}"


class GeometryCache:
    """Reuse built part geometry and meshes while their settings are unchanged."""

    def __init__(self) -> None:
        self._shapes: dict[str, Any] = {}
        self._meshes: dict[str, Any] = {}
        self._contact_meshes: dict[tuple[str, ...], list[Any]] = {}

    def clear(self) -> None:
        self._shapes.clear()
        self._meshes.clear()
        self._contact_meshes.clear()

    def fork(self) -> GeometryCache:
        """A copy that uses the stored entries but adds none to the original."""
        branch = GeometryCache()
        branch._shapes.update(self._shapes)
        branch._meshes.update(self._meshes)
        branch._contact_meshes.update(self._contact_meshes)
        return branch

    def for_contact(
        self, study: Study, progress_callback: ProgressCallback | None = None,
        cancel_callback: CancelCallback | None = None,
    ) -> GeometryCache:
        """A cache with matching meshes at the frictional contacts of an assembly, where that is possible."""
        bodies = self._contact_bodies(study, cancel_callback)
        if len(bodies) < 2:
            return self
        assembly = tuple(bodies)
        if assembly not in self._contact_meshes:
            stage(progress_callback, "Matching the meshes at frictional contacts")
            try:
                self._contact_meshes[assembly] = generate_contact_meshes(
                    list(bodies.values()), study.mesh, cancel_callback)
            except StudyError as exc:
                check_cancel(cancel_callback)
                raise StudyError(
                    f"The meshes at the frictional contact could not be matched: {exc} Change the element "
                    "size, or set a local mesh size on the contact faces to mesh the parts "
                    "separately. Then check the initial contact gaps."
                ) from exc
        # The previews and other assemblies keep their own meshes.
        branch = self.fork()
        branch._meshes.update(zip(assembly, self._contact_meshes[assembly]))
        return branch

    def _contact_bodies(self, study: Study, cancel_callback: CancelCallback | None) -> dict[str, Any]:
        """The bodies to mesh together, by the keys of their meshes; none when every part is meshed alone."""
        solver = study.fea_solver
        if (study.mesh.get_property("mesh_type") not in {"Tet", "Tet10"}
                or solver.get_property("analysis_type") != "Static Structural"
                or solver.get_property("contact_formulation") != "Surface-to-Surface"
                or not has_frictional_contact(solver)
                or study.mesh_controls  # a matching mesh would have to drop the local sizes
                or any(part.geometry.is_mesh_source() for part in study.parts)):
            return {}
        bodies: dict[str, Any] = {}
        for part in study.parts:
            check_cancel(cancel_callback)
            solids = cad_solids(self.shape(part))
            key = self._mesh_key(part, study.mesh)
            keys = [key] if len(solids) == 1 else [_body_key(key, number) for number in range(len(solids))]
            if not solids or bodies.keys() & set(keys):
                return {}
            bodies.update(zip(keys, solids))
        is_flat = all(face.geomType() == "PLANE" for solid in bodies.values() for face in solid.Faces())
        return {} if is_flat and not study.mesh.get_property("compound_parts") else bodies

    @staticmethod
    def _file_stamp(part: Part) -> tuple[str, int, int] | None:
        if part.geometry.source in BUILT_SOURCES:
            return None
        resolved = part.geometry.resolved_path()
        if resolved is None:
            return None
        try:
            stat = resolved.stat()
        except OSError:
            return (str(resolved), 0, 0)
        return (str(resolved), int(stat.st_mtime_ns), int(stat.st_size))

    @classmethod
    def _shape_key(cls, part: Part, mesh_settings: SettingsBlock | None) -> str:
        return _key(
            part.geometry,
            part.geometry._project_dir,
            cls._file_stamp(part),
            mesh_settings.execution_properties() if part.geometry.is_mesh_source() and mesh_settings else None,
        )

    @staticmethod
    def _controls_key(controls: Sequence[MeshControl] | None) -> list[Any] | None:
        if not controls:
            return None
        entries = []
        for control in controls:
            selection = control.selection.to_dict()["settings"]
            selection.pop("part", None)
            entries.append([float(control.size_mm), selection])
        return entries

    @classmethod
    def _mesh_key(
        cls,
        part: Part,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
    ) -> str:
        return _key(
            part.geometry,
            part.geometry._project_dir,
            cls._file_stamp(part),
            _key(mesh_settings),
            cls._controls_key(controls),
        )

    def shape(self, part: Part, mesh_settings: SettingsBlock | None = None) -> Any:
        key = self._shape_key(part, mesh_settings)
        if key not in self._shapes:
            self._shapes[key] = build_part_geometry(part.geometry)
        return self._shapes[key]

    def peek_shape(self, part: Part, mesh_settings: SettingsBlock | None = None) -> Any:
        """The cached geometry of *part*, or None; never builds."""
        return self._shapes.get(self._shape_key(part, mesh_settings))

    def put_shape(self, part: Part, shape: Any, mesh_settings: SettingsBlock | None = None) -> None:
        """Store a shape that was built elsewhere, for example in the CAD process."""
        self._shapes[self._shape_key(part, mesh_settings)] = shape

    @staticmethod
    def face_sizes(shape: Any, controls: Sequence[MeshControl] | None) -> list[tuple[list[Any], float]]:
        """The faces of a part with a local element size, and the size."""
        sizes = []
        for control in controls or ():
            selection = control.selection
            if selection.is_condition() or selection.entity() != "Face":
                raise StudyError(f"Mesh, {control.name}: a face size needs CAD faces.")
            faces = list(selection.resolve(shape).get("entities") or [])
            if not faces:
                raise StudyError(f"Mesh, {control.name}: the selection finds no faces.")
            if (selection.get_property("selector_type") == "Picked"
                    and len(faces) != len(set(selection.picked_indices()))):
                raise StudyError(f"Mesh, {control.name}: a selected face no longer exists. Pick the faces again.")
            sizes.append((faces, float(control.size_mm)))
        return sizes

    def mesh(
        self,
        part: Part,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
        cancel_callback: CancelCallback | None = None,
    ) -> Any:
        shape = self.shape(part, mesh_settings)
        if part.geometry.is_mesh_source():
            if not hasattr(shape, "p") and isinstance(shape, dict):
                raise StudyError(
                    f"{part.name}: an imported triangle mesh cannot be analyzed with FEA. "
                    "Import a CAD file (STEP/IGES/BREP) instead."
                )
            return shape
        key = self._mesh_key(part, mesh_settings, controls=controls)
        if key not in self._meshes:
            self._meshes[key] = generate_mesh(
                shape, mesh_settings, face_sizes=self.face_sizes(shape, controls), cancel_callback=cancel_callback)
        return self._meshes[key]

    def solid_mesh(
        self,
        part: Part,
        solid_index: int,
        solid_shape: Any,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
        *,
        face_sizes: Sequence[tuple[list[Any], float]] = (),
        cancel_callback: CancelCallback | None = None,
    ) -> Any:
        """Mesh one solid extracted from a multi-solid CAD part, cached per solid."""
        key = _body_key(self._mesh_key(part, mesh_settings, controls=controls), solid_index)
        if key not in self._meshes:
            self._meshes[key] = generate_mesh(
                solid_shape, mesh_settings, face_sizes=face_sizes, cancel_callback=cancel_callback)
        return self._meshes[key]

    def peek_mesh(
        self,
        part: Part,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
    ) -> Any:
        """The cached mesh of *part*, or None; never meshes."""
        if part.geometry.is_mesh_source():
            return self.peek_shape(part, mesh_settings)
        return self._meshes.get(self._mesh_key(part, mesh_settings, controls=controls))
