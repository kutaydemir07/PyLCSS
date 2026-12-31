# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Selections in the 3D view: symbols of the conditions, highlights and picking."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6 import QtWidgets

from pylcss.cae.studies.cad_selection import cad_entities
from pylcss.cae.studies.geometry import is_cad_shape
from pylcss.cae.studies.model import Part
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.user_interface.entities import (
    entity_count,
    entity_indices,
    entity_plural,
    viewer_entities,
)
from pylcss.translation import tr, tr_name

from .entries import flush_pending_edits

logger = logging.getLogger(__name__)


class SelectionMixin:
    """Shows what a selection contains and lets the person pick it."""

    def _overlay_applies(self) -> bool:
        obj = self._last_rendered_geom
        if obj is None or self.study is None:
            return False
        # Crash frames are redrawn many times a second; the wall is drawn by the result.
        return not (isinstance(obj, dict) and str(obj.get("type", "")).startswith("crash"))

    def _push_overlay(self) -> None:
        """Draw every support, load and the impact on the shown model."""
        if not self._overlay_applies():
            return
        if self.study.kind == "cfd" and isinstance(self._last_rendered_geom, dict):
            # Arrows on the openings would cover the colors of a result or the cells of a mesh.
            self.viewer.set_bc_overlay_data()
            self.viewer.render_bc_overlays()
            return
        if self._overlay is None:
            self._compute_overlay()
            return
        overlay = self._overlay
        shown_part = (
            self._displayed_part_name
            if self.study is not None and len(self.study.parts) > 1
            else None
        )

        def _matches_part(entry) -> bool:
            if not isinstance(entry, dict):
                return True
            owner = entry.get("part")
            if owner in self._session.hidden_geometry_parts and self._current_key != ("results", None):
                return False
            if shown_part is None:
                return True
            return owner is None or owner == shown_part

        constraints = [c for c in overlay.constraints if _matches_part(c)]
        load_faces = [entry for entry in overlay.load_faces if _matches_part(entry)]
        load_vectors = [v for v in overlay.load_vectors if _matches_part(v)]
        result = self._last_rendered_geom
        if self.study.uses_calculix and isinstance(result, dict):
            if result.get("is_envelope"):
                load_faces, load_vectors = [], []
            elif result.get("load_case"):
                from .overlay import load_entry_for_case

                case = next((c for c in self.study.load_case_list() if c.name == result["load_case"]), None)
                if case is not None:
                    load_faces = [scoped for entry in load_faces if (scoped := load_entry_for_case(entry, case))]
                    load_vectors = [scoped for entry in load_vectors if (scoped := load_entry_for_case(entry, case))]
        args = dict(constraint_faces=constraints or None,
                    load_faces=load_faces or None,
                    load_vectors=load_vectors or None)
        try:
            self.viewer.show_turning_axis(overlay.turning_axis)
            self.viewer.set_bc_overlay_data(**args)
            self.viewer.render_bc_overlays(**args)
        except Exception:
            logger.debug("Drawing the condition symbols failed.", exc_info=True)

    def _compute_overlay(self) -> None:
        if self._overlay_pending or self.study is None or self._execution_is_active():
            return
        from .overlay import collect_overlay

        study = self.study
        revision = self._overlay_revision
        self._overlay_pending = True

        def done(overlay):
            self._overlay_pending = False
            if study is not self.study:
                return
            if revision == self._overlay_revision:
                self._overlay = overlay
                self._refresh_outline_labels()
            self._push_overlay()

        def task():
            try:
                return collect_overlay(study, self.cache)
            except Exception:
                self._overlay_pending = False
                raise

        self._run_task(task, done, tr("Drawing supports and loads"))

    def show_spot_welds(self) -> None:
        """Mark the spot welds of the crash study on the mesh of its parts."""
        from pylcss.cae.studies.crash_spot_welds import spot_weld_groups
        from pylcss.cae.studies.crash_run import crash_part_meshes

        study = self.study
        flush_pending_edits(self)
        names = [part.name for part in study.parts]

        def task():
            meshes = crash_part_meshes(study, self.cache, cancel_callback=lambda: (
                self._task is not None and self._task.isInterruptionRequested()))
            groups = spot_weld_groups(study.solver.get_property("spot_welds"), names, meshes)
            return meshes, np.vstack([group.ends.mean(axis=1) for group in groups])

        def done(found):
            meshes, places = found
            self._render_object({"type": "mesh", "mesh": self._combine_meshes_for_preview(list(zip(names, meshes)))})
            self.viewer.show_spot_welds(places)
            self.statusBar().showMessage(tr("{count} spot welds", count=len(places)), 6000)

        self._run_task(task, done, tr("Placing spot welds"))

    def show_selection(self, selection, *, include_solver: bool = False, focus_part: bool = False) -> None:
        """Highlight a saved selection in the current view."""
        study = self.study
        if study is None or not study.parts:
            return
        part_name = str(selection.get_property("part") or "")
        if not part_name and len(study.parts) > 1:
            self._prepare_selection_view(lambda: self._highlight_selection(selection, None))
            return
        try:
            part = study.part(part_name or None)
        except StudyError as exc:
            self.selection_resolved.emit(selection, -1, "", str(exc))
            return
        if part.name in self._session.hidden_geometry_parts:
            self.selection_resolved.emit(selection, -1, "", tr("{name} is hidden. Show it in the Parts menu.",
                name=tr_name(part.name)))
            return
        mesh_settings = self._shape_mesh_settings(part)
        pages_with_selection = {"support", "load", "impact", "boundary", "mesh", "selection_set"}
        if include_solver:
            pages_with_selection.add("solver")

        def highlight(shape):
            if (self.study is not study or self._current_key is None
                    or self._current_key[0] not in pages_with_selection
                    or str(selection.get_property("part") or "") != part_name
                    or part.name in self._session.hidden_geometry_parts):
                return
            kind, condition = self._current_key
            if kind in {"support", "load", "impact", "boundary"} and condition.selection is not selection:
                return
            if kind == "selection_set" and study.selection_sets.get(condition) is not selection:
                return
            displayed = self._condition_target_part()
            if not self._shows_selectable_geometry() or (focus_part and displayed and displayed is not part):
                self._render_object(shape, part_name=part.name)
            self._highlight_selection(selection, part)

        shape = self._cached_shape(part)
        if shape is not None:
            highlight(shape)
        else:
            self._run_task(lambda: self.cache.shape(part, mesh_settings), highlight, tr("Building {name}",
                name=tr_name(part.name)))

    def pick_selection_part(self, editor) -> None:
        """Pick the owner of the selection by clicking a visible assembly face."""
        self._pick_owned_face(tr("Choose part"), lambda name, _face: editor.select_part(name))

    def pick_face(self, title: str, use: Callable[[Any], None]) -> None:
        """Call *use* with the CAD face that is clicked next."""
        self._pick_owned_face(title, lambda _name, face: use(face))

    def _pick_owned_face(self, title: str, use: Callable[[str, Any], None]) -> None:
        self._end_pick_session()
        parts = self._visible_geometry_parts()
        ownership: dict[int, str] = {}
        request = (use, ownership)
        self._selection_part_picker = request

        def ready():
            if self._selection_part_picker is not request:
                return
            shapes = [self._cached_shape(part) for part in parts]
            if any(map(is_cad_shape, shapes)) and (
                    not self._shows_selectable_geometry() or self._displayed_part_name):
                self._render_geometry_parts(parts)
            ownership.update((index, name) for index, (name, _) in self._viewport_entity_owners("Face").items())
            if ownership:
                self.viewer.enable_face_placement(title, once=True)
            else:
                self._end_condition_placement()
                self.statusBar().showMessage(tr("No visible part has faces to pick."), 6000)

        self.build_geometry(then=ready, parts=parts)

    def rule_from_picked(self, selection) -> str | None:
        """Return the Direction selector that selects exactly the picked faces, if any."""
        picked = set(selection.picked_indices())
        if not picked or str(selection.get_property("entity_type") or "Face").title() != "Face":
            return None
        study = self.study
        try:
            part = study.part(str(selection.get_property("part") or "") or None)
        except StudyError:
            return None
        shape = self._cached_shape(part)
        if not is_cad_shape(shape):
            return None
        faces = cad_entities(shape, "Face")
        for direction in (">X", "<X", ">Y", "<Y", ">Z", "<Z"):
            probe = selection.copy()
            probe.set_property("selector_type", "Direction", push_undo=False)
            probe.set_property("direction", direction, push_undo=False)
            try:
                payload = probe.resolve(shape)
            except StudyError:
                continue
            resolved = {idx for idx, face in enumerate(faces)
                        if any(face.isSame(item) for item in payload["entities"])}
            if resolved == picked:
                return direction
        return None

    def _highlight_selection(self, selection, part: Part | None) -> None:
        entity = str(selection.get_property("entity_type") or "Face").title()
        method = str(selection.get_property("selector_type") or "Picked")
        show = {"Edge": self.viewer.highlight_edges,
                "Vertex": self.viewer.highlight_vertices}.get(entity, self.viewer.highlight_faces)
        if part is None:
            show([])
            self.selection_resolved.emit(selection, -1, "", tr("Choose a part, or select geometry in the viewer."))
            return
        if method == "Mesh Condition":
            show([])
            self.selection_resolved.emit(selection, -1, "", "")
            return
        if method == "Picked":
            stored = set(selection.picked_indices())
            indices = [index for index, (name, local) in self._viewport_entity_owners(entity).items()
                       if name == part.name and local in stored]
            count = len(stored)
        else:
            try:
                payload = selection.resolve(self._cached_shape(part))
            except StudyError as exc:
                show([])
                self.selection_resolved.emit(selection, -1, "", str(exc))
                return
            on_mesh = [item for item in payload["entities"] if isinstance(item, dict)]
            if on_mesh:  # shown by the symbols
                show([])
                self.selection_resolved.emit(selection, sum(len(item["node_ids"]) for item in on_mesh), "mesh node", "")
                return
            indices = entity_indices(self.viewer, payload["entities"], entity)
            count = len(payload["entities"])
        show(indices)
        self.selection_resolved.emit(selection, count, entity.lower(), "")

    def start_pick(self, editor) -> None:
        """Pick from the displayed geometry and store indices local to the clicked part."""
        self._end_pick_session()
        self._prepare_selection_view(lambda: self._start_viewport_pick(editor))

    def _start_viewport_pick(self, editor) -> None:
        try:
            if not editor.isVisible() or self._pick_session is not None:
                return
            selection = editor.selection
        except RuntimeError:
            return
        part_name = str(selection.get_property("part") or "")
        viewer = self.viewer
        entity = str(selection.get_property("entity_type") or "Face").title()
        if entity == "Face" and not viewer._all_occ_faces:
            viewer.ensure_mesh_face_picking()
        ownership = self._viewport_entity_owners(entity)
        if not ownership:
            self.statusBar().showMessage(tr("Show the geometry you want to select {entities} on.", entities=entity_plural(entity)), 8000)
            return

        if entity == "Edge":
            signal = viewer.edge_picked
            ok = viewer.enable_edge_picking_mode()
        elif entity == "Vertex":
            signal = viewer.vertex_picked
            ok = viewer.enable_vertex_picking_mode()
        else:
            signal = viewer.face_picked
            viewer.enable_picking_mode()
            ok = True
        if not ok:
            QtWidgets.QMessageBox.information(
                self, tr("Pick"), tr("The geometry shown has no {entities} to pick.", entities=entity_plural(entity))
            )
            return
        by_identity = {id(item): ownership[index] for index, item in enumerate(viewer_entities(viewer, entity))
                       if index in ownership}

        def done(picked):
            self._end_pick_session()
            matched = [by_identity[id(item)] for item in picked if id(item) in by_identity]
            name = matched[-1][0] if matched else part_name
            indices = [local for owner, local in matched if owner == name]
            editor.set_picked(indices, part_name=name)
            self.show_selection(selection)
            self.statusBar().showMessage(tr("{entities} selected.", entities=entity_count(len(set(indices)), entity)), 6000)

        def cancel():
            self._end_pick_session()
            self.show_selection(selection)

        def live(indices):
            valid = [index for index in indices if index in ownership]
            if valid:
                active_owner = ownership[valid[-1]][0]
                valid = [index for index in valid if ownership[index][0] == active_owner]
            if valid != indices:
                viewer.preset_picked(valid)
            else:
                editor.show_live_count(valid)

        signal.connect(done)
        viewer.picking_cancelled.connect(cancel)
        viewer.pick_selection_changed.connect(live)
        self._pick_session = (signal, done, cancel, live, editor)
        editor.set_picking(True)
        if editor.is_pick_mode():
            saved = set(selection.picked_indices())
            viewer.preset_picked([index for index, (name, local) in ownership.items()
                                  if name == part_name and local in saved])
        self.statusBar().showMessage(
            tr("Select {entities} in the viewer. Ctrl+click adds or removes on the same part. Press Done to apply.",
               entities=entity_plural(entity))
        )

    def pick_design_space_faces(self, owner, chosen: list[int], done: Callable[[list[int]], None]) -> None:
        """Pick faces of the design space, starting with the *chosen* ones.

        *owner* is the widget that asks. *done* gets the numbers of the faces in the part, or an empty
        list after Cancel.
        """
        self._end_pick_session()
        start = lambda: self._start_design_space_pick(owner, chosen, done)  # noqa: E731
        if self._has_body_roles():
            self._show_design_space(start)
        else:
            self._prepare_selection_view(start)

    def _start_design_space_pick(self, owner, chosen, done) -> None:
        try:
            if not owner.isVisible() or self._pick_session is not None:
                return
        except RuntimeError:  # the page was closed
            return
        viewer = self.viewer
        owners = self._viewport_entity_owners("Face")
        if not owners:
            return
        faces = {id(face): owners[index][1] for index, face in enumerate(viewer_entities(viewer, "Face"))
                 if index in owners}

        def finished(picked) -> None:
            self._end_pick_session()
            self._show_all_bodies()
            done(sorted({faces[id(face)] for face in picked if id(face) in faces}))

        def cancelled() -> None:
            self._end_pick_session()
            self._show_all_bodies()
            done([])

        def changed(_indices) -> None:
            """The count is in the bar above the 3D view."""

        viewer.render_regions([])
        viewer.enable_picking_mode()
        viewer.face_picked.connect(finished)
        viewer.picking_cancelled.connect(cancelled)
        viewer.pick_selection_changed.connect(changed)
        self._pick_session = (viewer.face_picked, finished, cancelled, changed, owner)
        owner.set_picking(True)
        viewer.preset_picked([index for index, (_part, local) in owners.items() if local in chosen])

    def is_picking(self) -> bool:
        return self._pick_session is not None

    def finish_pick(self) -> None:
        """Confirm the open picking session (the panel's Done button)."""
        if self._pick_session is not None:
            self.viewer.finish_picking()

    def cancel_pick(self) -> None:
        self._end_pick_session()

    def _end_pick_session(self) -> None:
        if self._condition_placement is not None or self._selection_part_picker is not None:
            self._end_condition_placement()
        session = self._pick_session
        if session is None:
            return
        signal, done, cancel, live, editor = session
        self._pick_session = None
        self.statusBar().clearMessage()
        for sig, handler in ((signal, done), (self.viewer.picking_cancelled, cancel),
                             (self.viewer.pick_selection_changed, live)):
            try:
                sig.disconnect(handler)
            except (RuntimeError, TypeError):
                pass
        try:
            editor.set_picking(False)
        except RuntimeError:
            pass  # the page was already closed
        for name in ("disable_picking_mode", "disable_edge_picking_mode", "disable_vertex_picking_mode"):
            try:
                getattr(self.viewer, name)()
            except Exception:
                logger.debug("Could not leave picking mode.", exc_info=True)
