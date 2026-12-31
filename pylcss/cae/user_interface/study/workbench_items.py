# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Parts, supports, loads and named selections of the shown study."""

from __future__ import annotations

from PySide6 import QtWidgets

from pylcss.cae.studies.conditions import FlowBoundarySettings, LoadSettings, SupportSettings
from pylcss.cae.studies.coordinate_systems import system_users
from pylcss.cae.studies.model import Part
from pylcss.cae.studies.selection import SelectionSettings
from pylcss.cae.studies.settings import StudyError
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.code_question import bullets


class ItemsMixin:
    """Adds, renames, duplicates and removes the items of a study."""

    def add_part(self) -> None:
        study = self.study
        try:
            part = study.add_part("Body" if study.kind == "generative" else "Part")
        except StudyError as exc:
            QtWidgets.QMessageBox.information(self, tr("Add part"), tr_message(exc))
            return
        self.mark_dirty("parts")
        self._select(("part", part))

    def add_support(self) -> None:
        self._start_condition_placement("support")

    def add_load(self) -> None:
        self._start_condition_placement("load")

    def add_boundary(self, kind: str = "") -> None:
        """Add a boundary condition of a flow on the face that is clicked next."""
        self._new_boundary_type = kind or self._likely_boundary_type()
        self._start_condition_placement("boundary")

    def add_selection_set(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, tr("Add selection set"), tr("Name"))
        if not ok or not name.strip():
            return
        name = self.study.unique_name(name.strip(), self.study.selection_sets)
        scope = SelectionSettings(name)
        scope._project_dir = self.study.project_dir
        owner = self._condition_target_part()
        if owner is not None:
            scope.set_property("part", owner.name)
        self.study.selection_sets[name] = scope
        self.mark_dirty("selection_sets")
        self._select(("selection_set", name))

    def rename_selection_set(self, old: str) -> None:
        text, ok = QtWidgets.QInputDialog.getText(self, tr("Rename selection"), tr("Name"), text=old)
        if not ok or not text.strip() or text.strip() == old:
            return
        study = self.study
        name = study.unique_name(text.strip(), study.selection_sets)
        scope = study.selection_sets.pop(old)
        scope.set_name(name)
        study.selection_sets[name] = scope
        solver = study.solver
        for key, field in (("contact_pairs", "selection_sets"), ("response_limits", "scope")):
            rows = solver.get_property(key) or []
            updated = []
            for row in rows:
                value = row.get(field) if isinstance(row, dict) else None
                if isinstance(value, (list, tuple)) and old in value:
                    row = dict(row, **{field: [name if label == old else label for label in value]})
                elif value == old:
                    row = dict(row, **{field: name})
                updated.append(row)
            if updated != rows:
                solver.set_property(key, updated)
        protected = solver.get_property("protected_selection_sets") or []
        if old in protected:
            solver.set_property("protected_selection_sets", [name if label == old else label for label in protected])
        verification = study.info.get("optimization_verification") or {}
        responses = verification.get("response_limits") or []
        if any(row.get("scope") == old for row in responses):
            study.info["optimization_verification"] = dict(verification, response_limits=[
                dict(row, scope=name) if row.get("scope") == old else row for row in responses
            ])
        self.mark_dirty("selection_sets")
        self._select(("selection_set", name))

    def remove_selection_set(self, name: str) -> None:
        study = self.study
        solver = study.solver
        verification = study.info.get("optimization_verification") or {}
        if (any(name in (pair.get("selection_sets") or []) for pair in solver.get_property("contact_pairs") or [])
                or name in (solver.get_property("protected_selection_sets") or [])
                or any(row.get("scope") == name for row in solver.get_property("response_limits") or [])
                or any(row.get("scope") == name for row in verification.get("response_limits") or [])):
            QtWidgets.QMessageBox.information(self, tr("Selection in use"),
                tr("A connection, a protected face or a limit still uses this selection. Remove it there first."))
            return
        del study.selection_sets[name]
        self.mark_dirty("selection_sets")
        self._select(("selection_sets", None))

    def add_coordinate_system(self, block=None, name: str = "csys_name") -> None:
        """Add a system and open its page. *block* is what uses it, by its property *name*."""
        entry = self.study.add_coordinate_system("Coordinate system")
        if block is not None:
            if block.has_property("vector_frame"):
                block.set_property("vector_frame", "Global")
            block.set_property(name, entry["name"])
        self.mark_dirty("coordinate_systems")
        self._select(("coordinate_system", entry["name"]))

    def remove_coordinate_system(self, name: str) -> None:
        users = system_users(self.study, name)
        if users:
            QtWidgets.QMessageBox.information(
                self, tr("Coordinate system in use"),
                tr("Choose other axes there first:") + "\n\n" + bullets([tr_name(user) for user in users]))
            return
        self.study.coordinate_systems = [
            entry for entry in self.study.coordinate_systems if entry["name"] != name]
        self.mark_dirty("coordinate_systems")
        self._select(("parts", None) if len(self.study.parts) > 1 else ("part", self.study.parts[0]))

    def _condition_target_part(self) -> Part | None:
        if self.study is None:
            return None
        parts = self._visible_geometry_parts()
        if self._displayed_part_name:
            return next((part for part in parts if part.name == self._displayed_part_name), None)
        return parts[0] if len(parts) == 1 else None

    def _start_condition_placement(self, kind: str) -> None:
        if self.study is None or self._execution_is_active():
            return
        self._end_pick_session()
        if self._first_entity(kind) != "Face":
            self._create_condition(kind, self._condition_target_part())
            return
        ownership: dict[int, tuple[str, int]] = {}
        placement = (kind, ownership)
        self._condition_placement = placement

        def ready() -> None:
            if self._condition_placement is not placement:
                return
            if not self.viewer._all_occ_faces:
                self.viewer.ensure_mesh_face_picking()
            ownership.update(self._viewport_entity_owners("Face"))
            if not ownership:
                self._end_condition_placement()
                self.statusBar().showMessage(tr("Show a part with faces first."), 8000)
                return
            self.statusBar().clearMessage()
            self.viewer.enable_face_placement({
                "support": tr("Add support"), "load": tr("Add load")}.get(kind) or tr("Add boundary condition"))

        self._prepare_selection_view(ready)

    def _place_condition_on_face(self, face_index: int) -> None:
        if self._selection_part_picker is not None and self.viewer.face_placement_active:
            use, ownership = self._selection_part_picker
            part = ownership.get(face_index)
            if part is not None:
                self._end_condition_placement()
                use(part, self.viewer._all_occ_faces[face_index])
            return
        placement = self._condition_placement
        if placement is not None and self.viewer.face_placement_active:
            kind, ownership = placement
            match = ownership.get(face_index)
            if match is not None:
                part_name, local_index = match
                self._create_condition(kind, self.study.part(part_name), local_index)

    def _end_condition_placement(self) -> None:
        if self._condition_placement is not None or self._selection_part_picker is not None:
            self._condition_placement = None
            self._selection_part_picker = None
            self.viewer.disable_face_placement()
            self.statusBar().clearMessage()

    def _add_condition_without_face(self, kind: str) -> None:
        if self.study is None or self._execution_is_active():
            return
        self._end_pick_session()
        self._create_condition(kind, self._condition_target_part())

    def _first_entity(self, kind: str) -> str:
        """What a new support or load most likely acts on."""
        study = self.study
        family = study.mesh.get_property("mesh_type") if study.kind == "fea" else ""
        if family in {"Beam", "Truss"}:
            return "Vertex"
        return "Edge" if study.is_plane or (family == "Shell" and kind == "support") else "Face"

    def _create_condition(self, kind: str, part: Part | None, face_index: int | None = None) -> None:
        study = self.study
        if kind == "boundary":
            condition = study.add_boundary(self._new_boundary_type, self._new_boundary_type)
            if part is not None:
                condition.selection.set_property("part", part.name)
            if face_index is not None:
                condition.selection.set_picked_entities([face_index])
            self.mark_dirty("condition")
            self._select((kind, condition), keep_placement=face_index is not None)
            return
        if kind == "support":
            conditions, settings, default_name = study.supports, SupportSettings, "Fixed support"
        else:
            conditions, settings, default_name = study.loads, LoadSettings, "Force"
        condition = settings(study.unique_name(default_name, (item.name() for item in conditions)))
        condition.selection.set_property("part", part.name if part is not None else "")
        if face_index is None:
            condition.selection.set_property("entity_type", self._first_entity(kind))
        condition._project_dir = condition.selection._project_dir = study.project_dir
        if face_index is not None:
            condition.selection.set_picked_entities([face_index])
        conditions.append(condition)
        if kind == "load":
            condition.set_property("force_y", 0.0, push_undo=False)
            for case in study.load_cases:
                case.loads.append(condition.name())
        self.mark_dirty("condition")
        self._select((kind, condition), keep_placement=face_index is not None)

    def duplicate_condition(self, condition) -> None:
        study = self.study
        copy = condition.copy()
        if isinstance(condition, FlowBoundarySettings):
            copy.set_name(study.unique_name(condition.name(), (item.name() for item in study.boundaries)))
            copy.selection.set_picked_entities([])  # a face takes one condition
            study.boundaries.append(copy)
            key = ("boundary", copy)
        elif isinstance(condition, SupportSettings):
            copy.set_name(study.unique_name(condition.name(), (s.name() for s in study.supports)))
            study.supports.append(copy)
            key = ("support", copy)
        else:
            copy.set_name(study.unique_name(condition.name(), (l.name() for l in study.loads)))
            study.loads.append(copy)
            for case in study.load_cases:
                case.loads.append(copy.name())
            key = ("load", copy)
        copy._project_dir = copy.selection._project_dir = study.project_dir
        self.mark_dirty("condition")
        self._select(key)

    def remove_item(self, obj) -> None:
        study = self.study
        if isinstance(obj, Part):
            if len(study.parts) <= 1:
                return
            study.parts.remove(obj)
            self._session.hidden_geometry_parts.discard(obj.name)
            for condition in study.conditions():
                if condition.selection.get_property("part") == obj.name:
                    condition.selection.set_property("part", "")
                    condition.selection.set_picked_entities([])
            if callable(getattr(study.solver, "remove_contact_part", None)):
                study.solver.remove_contact_part(obj.name)
            self.mark_dirty("parts")
            self._select(("parts", None))
        elif isinstance(obj, FlowBoundarySettings):
            study.boundaries.remove(obj)
            self.mark_dirty("condition")
            self._select(("boundaries", None))
        elif isinstance(obj, SupportSettings):
            study.supports.remove(obj)
            self.mark_dirty("condition")
            self._select(("supports", None))
        elif isinstance(obj, LoadSettings):
            study.loads.remove(obj)
            for case in study.load_cases:
                case.loads = [name for name in case.loads if name != obj.name()]
            self.mark_dirty("condition")
            self._select(("loads", None))

    def rename_part(self, part: Part, text: str) -> None:
        study = self.study
        name = text.strip()
        if not name or name == part.name:
            return
        name = study.unique_name(name, (p.name for p in study.parts if p is not part))
        for selection in study.selections():
            if selection.get_property("part") == part.name:
                selection.set_property("part", name)
        for control in study.mesh_controls:
            if control.part == part.name:
                control.part = name
        if part.name in self._session.hidden_geometry_parts:
            self._session.hidden_geometry_parts.remove(part.name)
            self._session.hidden_geometry_parts.add(name)
        if callable(getattr(study.solver, "rename_contact_part", None)):
            study.solver.rename_contact_part(part.name, name)
        part.name = name
        part.geometry.set_name(name)
        self._set_modified()
        self.refresh_outline()

    def _rename_condition_dialog(self, condition) -> None:
        text, ok = QtWidgets.QInputDialog.getText(self, tr("Rename"), tr("Name:"), text=condition.name())
        if ok:
            self.rename_condition(condition, text)

    def set_condition_suppressed(self, condition, suppressed: bool) -> None:
        """Leave a support or load out of the analysis without deleting it."""
        if condition.has_property("enabled"):
            condition.set_property("enabled", not suppressed)
            self.mark_dirty("condition")
            self.refresh_outline()

    def rename_condition(self, condition, text: str) -> None:
        study = self.study
        name = text.strip()
        if not name or name == condition.name():
            return
        siblings = (study.boundaries if isinstance(condition, FlowBoundarySettings)
                    else study.loads if isinstance(condition, LoadSettings) else study.supports)
        name = study.unique_name(name, (c.name() for c in siblings if c is not condition))
        if isinstance(condition, LoadSettings):
            for case in study.load_cases:
                case.loads = [name if n == condition.name() else n for n in case.loads]
        condition.set_name(name)
        self._set_modified()
        self.refresh_outline()
