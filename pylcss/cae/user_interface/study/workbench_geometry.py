# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Builds the parts of a study and shows them in the 3D view."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import display_mesh_of
from pylcss.cae.studies.body_split import selections_to_split, split_part
from pylcss.cae.studies.cad_selection import cad_entities
from pylcss.cae.studies.generative_design.bodies import design_part
from pylcss.cae.studies.geometry import cad_solids, is_cad_shape
from pylcss.cae.studies.meshing import suggested_element_size
from pylcss.cae.studies.model import Part, Study
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.study_items import DESIGN_SPACE, PRESERVED
from pylcss.cae.user_interface.cad.viewer_mesh_faces import MeshFace
from pylcss.cae.user_interface.entities import viewer_entities
from pylcss.translation import tr, tr_message, tr_n, tr_name
from pylcss.user_interface.background_shutdown import stop_widget_workers

from .page_base import Page
from .part_page import PartPage
from .workers import TaskWorker

logger = logging.getLogger(__name__)


class GeometryMixin:
    """Builds, splits, imports and shows the geometry."""

    def _shape_mesh_settings(self, part: Part):
        return self.study.mesh if part.geometry.is_mesh_source() else None

    def _cached_shape(self, part: Part):
        return self.cache.peek_shape(part, self._shape_mesh_settings(part))

    def _run_task(self, task: Callable[[], Any], done: Callable[[Any], None], label: str) -> None:
        """Run *task* in the background; tasks run one after another."""
        generation = self._study_generation

        def apply(value):
            if generation == self._study_generation:
                done(value)

        self._task_queue.append((task, apply, label))
        self._next_task()

    def _next_task(self) -> None:
        if self._task is not None or self._execution_is_active():
            return
        if not self._task_queue:
            if self._run_when_idle:
                self._run_when_idle = False
                self.run_study()
            return
        task, done, label = self._task_queue.pop(0)
        worker = TaskWorker(task, self)
        self._task = worker
        self._set_progress(label)

        def finished_ok(value):
            try:
                done(value)
            except Exception:
                logger.exception("Applying a background result failed.")

        def failed(message):
            self.statusBar().showMessage(tr_message(message), 10000)
            self.timeline.add_event(tr_message(message))

        def cleanup():
            self._task = None
            self._clear_progress()
            self._update_actions()
            worker.deleteLater()
            QtCore.QTimer.singleShot(0, self, self._next_task)

        worker.succeeded.connect(finished_ok, QtCore.Qt.QueuedConnection)
        worker.failed.connect(failed, QtCore.Qt.QueuedConnection)
        worker.finished.connect(cleanup, QtCore.Qt.QueuedConnection)
        worker.start()
        self._update_actions()

    def drop_tasks(self) -> None:
        """Start no further task; one that runs ends by itself, because deleting its thread would abort Qt."""
        if hasattr(self, "_preview_timer"):
            self._preview_timer.stop()
        self._task_queue.clear()
        stop_widget_workers(self)

    def _schedule_preview(self, part: Part) -> None:
        timer = getattr(self, "_preview_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            self._preview_timer = timer
            timer.timeout.connect(lambda: self.preview_part(self._pending_preview_part))
        self._pending_preview_part = part
        timer.start(400)

    def _build_part_isolated(
        self,
        part: Part,
        *,
        split_solids: bool = False,
        selections: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build *part* in the background, split it into its bodies and mesh it for display. CAD
        files are read in a separate process with low priority, so that the window stays responsive.
        """
        mesh_settings = self._shape_mesh_settings(part)
        if part.geometry.source == "CAD File":
            from pylcss.cae.background.cad_jobs import run_cad_import

            def _cancelled() -> bool:
                return self._task is not None and self._task.isInterruptionRequested()

            payload = run_cad_import(
                part.geometry.values(),
                part.geometry._project_dir,
                split_solids=split_solids,
                selections=selections,
                cancel_callback=_cancelled,
            )
            if not payload.get("split") and payload.get("shape") is not None:
                shape = payload["shape"]
                try:
                    shape._pylcss_solid_count = int(payload.get("solid_count") or 0)
                except Exception:
                    pass
                self.cache.put_shape(part, shape, mesh_settings)
            return payload

        built = self.cache.shape(part, mesh_settings)
        if is_cad_shape(built):
            display_mesh_of(built)
        solids = cad_solids(built)
        try:
            built._pylcss_solid_count = len(solids)
        except Exception:
            pass
        return {
            "split": False,
            "solid_count": len(solids),
            "shape": built,
        }

    def build_geometry(self, *, then: Callable[[], None] | None = None, parts=None) -> None:
        """Build every part's geometry in the background, then call *then*."""
        study = self.study
        if study is None or not study.parts:
            return
        missing = [p for p in (study.parts if parts is None else parts) if self._cached_shape(p) is None]
        if not missing:
            self._geometry_ready()
            if then:
                then()
            return

        def task():
            for part in missing:
                self._build_part_isolated(part, split_solids=False)
            return True

        def done(_value):
            self._geometry_ready()
            if then:
                then()

        self._run_task(task, done, tr("Building geometry"))

    def _suggest_element_size(self) -> None:
        """Fit the element size of a new study to its parts, as long as the user has not set one."""
        study, session = self.study, self._session
        if session is None or session.suggested_size is None:
            return
        if study.mesh.get_property("element_size") != session.suggested_size:
            session.suggested_size = None
            return
        shapes = [self._cached_shape(part) for part in study.parts]
        size = None if any(shape is None or not is_cad_shape(shape) for shape in shapes) else (
            suggested_element_size(shapes))
        if size is None or size == session.suggested_size:
            return
        study.mesh.set_property("element_size", size, push_undo=False)
        session.suggested_size = size
        self._refresh_outline_labels()
        if self._current_key == ("mesh", None):
            self.refresh_current_page()

    def _geometry_ready(self) -> None:
        """What waits for the shapes: the element size of a new study, and the design space of a density study."""
        self._suggest_element_size()
        study = self.study
        if study is None or study.kind not in {"topopt", "generative", "lattice"} or not study.parts:
            return
        if study.solver.inputs.get("design_domain") is None:
            shape = self.design_domain()
            if shape is not None:
                study.solver.inputs = {"design_domain": shape}

    def design_domain(self):
        study = self.study
        if study is None or not study.parts:
            return None
        return self._cached_shape(design_part(study))

    def request_multibody_split(self, part: Part) -> None:
        """Mark *part* to split into one Part per solid once its CAD file loads."""
        if self.study is None or self.study.single_part:
            return
        if part.geometry.source == "CAD File":
            self._pending_multibody_split.add(id(part))

    def cached_part_solid_count(self, part: Part) -> int:
        shape = self._cached_shape(part)
        if shape is None:
            return 0
        cached = getattr(shape, "_pylcss_solid_count", None)
        if cached is not None:
            return int(cached)
        return len(cad_solids(shape))

    def _part_has_picked_conditions(self, part: Part) -> bool:
        if self.study is None:
            return False
        for condition in self.study.conditions():
            sel = condition.selection
            if sel.get_property("part") == part.name and sel.picked_indices():
                return True
        for ctrl in getattr(self.study, "mesh_controls", ()) or ():
            if (ctrl.part or (self.study.parts[0].name if self.study.parts else "")) == part.name:
                return True
        return False

    def apply_multibody_split_payload(
        self,
        part: Part,
        payload: dict[str, Any],
        *,
        only_if_unreferenced: bool = False,
    ) -> list[Part]:
        """Take over the bodies that the separate process found."""
        study = self.study
        if study is None or study.single_part or part not in study.parts:
            return []
        if only_if_unreferenced and self._part_has_picked_conditions(part):
            return []
        bodies = list(payload.get("bodies") or [])
        solid_count = int(payload.get("solid_count") or len(bodies))
        if solid_count <= 1:
            return []
        old_name = part.name
        resolved = part.geometry.resolved_path()
        created = split_part(study, part, solid_count, names=payload.get("body_names"), places=payload.get("places"))
        if not created:
            return []
        for new_part, body in zip(created, bodies):
            body_shape = body.get("shape")
            if body_shape is not None:
                try:
                    body_shape._pylcss_solid_count = 1
                except Exception:
                    pass
                self.cache.put_shape(new_part, body_shape, self._shape_mesh_settings(new_part))

        if study.kind == "generative" and part.role == DESIGN_SPACE:
            _largest_is_design_space(created, [body.get("shape") for body in bodies])
        source_label = resolved.name if resolved is not None else old_name
        note = tr_n("Split {source} into {count} part.", "Split {source} into {count} parts.", len(created),
                    source=tr_name(source_label))
        self.timeline.add_event(note)
        self.statusBar().showMessage(note, 8000)
        self.mark_dirty("parts")
        self._select(("parts", None))
        return created

    def split_part_into_bodies(self, part: Part) -> None:
        """Split *part* into its bodies in the separate process."""
        if self.study is None or self.study.single_part or part not in self.study.parts:
            return
        selections = selections_to_split(self.study, part)

        def task():
            return self._build_part_isolated(part, split_solids=True, selections=selections)

        def done(payload):
            if payload.get("split"):
                self.apply_multibody_split_payload(part, payload, only_if_unreferenced=False)

        self._run_task(task, done, tr("Splitting {name}", name=tr_name(part.name)))

    def _refresh_part_page_split_button(self, part: Part) -> None:
        page = self.page_scroll.widget()
        if isinstance(page, PartPage) and page.part is part:
            page.refresh_split_bodies_button()

    def smallest_size(self, part: Part) -> float:
        """The smallest side of the box around *part* in mm, from which new variables take their range."""
        shape = self._cached_shape(part)
        if shape is None:
            return 20.0
        box = shape.val().BoundingBox()
        return min(box.xlen, box.ylen, box.zlen)

    def preview_optimization_bound(self, variable: dict, bound: str, feedback) -> None:
        """Show the part at one bound of a variable, on a copy of the study."""
        study = self.study
        if study is None or self._execution_is_active():
            return
        from pylcss.cae.studies.shape_optimization import preview_design_variable
        from pylcss.cae.user_interface.cad.result_fields import SHAPE_CHANGE_FIELD

        model = Study.from_dict(study.to_dict(), study.project_dir)
        cache = self.cache.fork()
        value = float(variable[bound])
        allowed = variable.get("allowed_values")
        if allowed:
            try:
                sizes = [float(item.strip()) for item in allowed.split(",")]
                value = (min if bound == "min" else max)(sizes)
            except ValueError:
                feedback(tr("Enter numbers separated by commas first."))
                return
        label = f"{variable['name']} · {value:g}"

        def task():
            try:
                return preview_design_variable(
                    model, cache, variable, value,
                    cancel_callback=lambda: QtCore.QThread.currentThread().isInterruptionRequested(),
                )
            except (StudyError, ValueError, RuntimeError) as exc:
                return {"message": str(exc)}

        def done(payload):
            if payload.get("meshes"):
                mesh = self._combine_meshes_for_preview(payload["meshes"])
                movement = payload["movement"]
                self._render_object({
                    "type": "fea", "mesh": mesh, "displacement": np.zeros(3 * len(movement)), "shape_change_mm": movement,
                    "visualization_mode": SHAPE_CHANGE_FIELD, "deformation_scale": 0.0, "_preview": True,
                } if len(movement) == np.asarray(mesh.p).shape[1] and movement.any() else mesh)
            elif payload.get("shapes"):
                self._render_object(_compound(payload["shapes"]))
            message = tr_message(payload["message"])
            feedback(message)
            self.statusBar().showMessage(f"{label}. {message}" if message else label, 15000)

        self._end_pick_session()
        self._run_task(task, done, tr("Previewing {label}", label=label))

    def reload_part_file(self, part: Part) -> None:
        """Read a CAD or mesh file again that another program has saved."""
        if self._cached_shape(part) is None:
            self.mark_dirty("geometry", part=part)
        else:
            self.statusBar().showMessage(tr("The file has not changed."), 6000)

    def preview_part(self, part: Part) -> None:
        if self.study is None or part not in self.study.parts or self._execution_is_active():
            return
        if part.name in self._session.hidden_geometry_parts:
            self.statusBar().showMessage(tr("{name} is hidden. Show it in the Parts menu.", name=tr_name(part.name)), 6000)
            return
        if part.geometry.source == "CAD File" and not str(part.geometry.get_property("filepath") or "").strip():
            return
        should_split = id(part) in self._pending_multibody_split
        if should_split:
            self._pending_multibody_split.discard(id(part))
        can_auto_split = bool(
            should_split
            and not self.study.single_part
            and part.geometry.source == "CAD File"
            and not self._part_has_picked_conditions(part)
        )
        shape = self._cached_shape(part)
        if shape is not None:
            if can_auto_split and self.cached_part_solid_count(part) > 1:
                self.split_part_into_bodies(part)
                return
            self._suggest_element_size()
            self._refresh_part_page_split_button(part)
            self._render_object(shape, part_name=part.name)
            return

        def done(payload):
            if payload.get("split"):
                if self.apply_multibody_split_payload(part, payload, only_if_unreferenced=True):
                    return
            value = payload.get("shape")
            self._suggest_element_size()
            self._refresh_part_page_split_button(part)
            if (value is not None and part.name not in self._session.hidden_geometry_parts
                    and self._current_key == ("part", part)):
                self._render_object(value, part_name=part.name)

        def build():
            return self._build_part_isolated(part, split_solids=can_auto_split)

        self._run_task(build, done, tr("Building {name}", name=tr_name(part.name)))

    def _visible_geometry_parts(self):
        return [part for part in self.study.parts if part.name not in self._session.hidden_geometry_parts]

    def _populate_parts_menu(self) -> None:
        self._parts_menu.clear()
        if self.study is None:
            return
        self._parts_menu.addAction(tr("Show all parts"), self._show_all_geometry_parts)
        self._parts_menu.addSeparator()
        hidden = self._session.hidden_geometry_parts
        for part in self.study.parts:
            action = self._parts_menu.addAction(part.name)
            action.setCheckable(True)
            action.setChecked(part.name not in hidden)
            action.triggered.connect(lambda checked, target=part: self._set_part_visible(target, checked))

    def _set_part_visible(self, part: Part, visible: bool) -> None:
        hidden = self._session.hidden_geometry_parts
        if visible:
            hidden.discard(part.name)
        else:
            hidden.add(part.name)
        self._refresh_geometry_visibility()

    def _isolate_geometry_part(self, part: Part) -> None:
        self._session.hidden_geometry_parts = {item.name for item in self.study.parts if item is not part}
        self._refresh_geometry_visibility()

    def _show_all_geometry_parts(self) -> None:
        self._session.hidden_geometry_parts.clear()
        self._refresh_geometry_visibility()

    def _refresh_geometry_visibility(self) -> None:
        self._end_pick_session()
        self._current_key = ("parts", None) if not self.study.single_part else ("study", None)
        self.refresh_outline()

    def _shows_selectable_geometry(self) -> bool:
        if is_cad_shape(self._last_rendered_geom):
            return True
        part = self._condition_target_part()
        return bool(part and part.geometry.is_mesh_source() and self._last_rendered_geom is self._cached_shape(part)
                    and self._last_rendered_geom is not None)

    def _render_geometry_parts(self, parts: list[Part]) -> None:
        if self._has_body_roles():
            parts = self._pickable_parts(parts)
        shapes = [self._cached_shape(part) for part in parts]
        if any(shape is None for shape in shapes):
            return
        if len(parts) == 1:
            self._render_object(shapes[0], part_name=parts[0].name)
        else:
            cad = [shape for shape in shapes if is_cad_shape(shape)]
            if cad:
                self._render_object(_compound(cad))

    def _prepare_selection_view(self, ready: Callable[[], None]) -> None:
        """Use the current CAD view, or restore visible geometry from a mesh/result view."""
        if self.study is None:
            return
        if self._shows_selectable_geometry():
            ready()
            return
        parts = self._visible_geometry_parts()
        if not parts:
            ready()
            return
        study, key = self.study, self._current_key

        def display():
            if self.study is study and self._current_key == key and parts == self._visible_geometry_parts():
                if not self._shows_selectable_geometry():
                    self._render_geometry_parts(parts)
                ready()

        self.build_geometry(then=display, parts=parts)

    def _viewport_entity_owners(self, entity: str) -> dict[int, tuple[str, int]]:
        """Map visible entity indices to each owning part's stored selection indices."""
        candidates = viewer_entities(self.viewer, entity)
        if not candidates or not self._shows_selectable_geometry():
            return {}
        displayed = self._condition_target_part()
        if displayed and displayed.geometry.is_mesh_source():
            return {
                index: (displayed.name, face.number)
                for index, face in enumerate(candidates) if isinstance(face, MeshFace)
            }
        parts = [displayed] if displayed else self._visible_geometry_parts()
        by_shape: dict[int, list[tuple[Any, str, int]]] = {}
        for part in parts:
            shape = self._cached_shape(part)
            if is_cad_shape(shape):
                for i, subshape in enumerate(cad_entities(shape, entity)):
                    by_shape.setdefault(subshape.hashCode(), []).append((subshape, part.name, i))
        owners = {}
        for i, candidate in enumerate(candidates):
            if isinstance(candidate, MeshFace):
                continue
            matches = [(name, index) for local, name, index in by_shape.get(candidate.hashCode(), ())
                       if local.isSame(candidate)]
            if len(matches) == 1:
                owners[i] = matches[0]
        return owners

    def show_all_parts(self, *, include_conditions: bool = False) -> None:
        study = self.study
        if study is None or not study.parts or self._execution_is_active():
            return
        if self.result is not None and self._current_key and self._current_key[0] == "results":
            return
        if include_conditions:
            self._end_condition_placement()

        parts = self._visible_geometry_parts()
        if not parts:
            self._displayed_part_name = None
            self._last_rendered_geom = None
            self.viewer.clear()
            return

        def render():
            if study is not self.study or parts != self._visible_geometry_parts():
                return
            if self._condition_placement is not None or self._pick_session is not None or self._selection_part_picker is not None:
                return
            if self._current_key is None or self._current_key[0] == "part":
                return
            if not include_conditions and self._current_key[0] in {
                    "support", "load", "impact", "boundary", "selection_set"}:
                return
            self._render_geometry_parts(parts)
            page = self.page_scroll.widget()
            if isinstance(page, Page):
                page.geometry_shown()

        self.build_geometry(then=render, parts=parts)

    def _render_object(self, obj, *, part_name: str | None = None) -> None:
        """Draw geometry, a mesh or a solver result in the viewer."""
        if obj is None:
            return
        if self.viewer.face_placement_active:
            if obj is self._last_rendered_geom and part_name == self._displayed_part_name:
                return
            self._end_condition_placement()
        self._displayed_part_name = part_name
        self.viewer._section_show_interior = False
        if isinstance(obj, dict) and obj.get("type") == "topopt_voxel":
            from pylcss.cae.user_interface.cad.result_fields import topopt_view_mode, topopt_view_result

            field = topopt_view_mode(obj, obj.get("visualization_mode") or "Recovered Surface")
            obj["visualization_mode"] = field
            options = topopt_view_result(obj, field).get("structure_options")
            mode = options.get("mode", "solid") if isinstance(options, dict) else getattr(options, "mode", "solid")
            self.viewer._section_show_interior = mode != "solid"
        if _is_simulation_result(obj):
            self.viewer.render_simulation(obj)
        elif is_cad_shape(obj):
            self.viewer.render_shape(obj)
        self._last_rendered_geom = obj
        if not (isinstance(obj, dict) and obj.get("type") == "topopt_voxel"):
            self.viewer.render_regions([])
        if self._has_body_roles():
            if is_cad_shape(obj):
                self._show_body_roles([self.study.part(part_name)] if part_name else
                                      self._pickable_parts(self._visible_geometry_parts()))
            else:
                self._draw_obstacles()
        self._push_overlay()

    def import_geometry(self, path: str = "") -> None:
        """Start a study from a CAD or mesh file, asking for one if *path* is not given."""
        from pylcss.io_manager.cad_io import CADImporter

        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, tr("Import geometry"), "", CADImporter.get_filter_string())
        if not path:
            return
        if self.study is None:
            self.new_study("fea")
        study = self.study
        part = study.parts[0] if study.single_part or len(study.parts) == 1 and study.parts[0].geometry.source == "Box" else None
        if part is None:
            part = study.add_part(Path(path).stem)
        source = "CAD File" if Path(path).suffix.lower() in {".step", ".stp", ".iges", ".igs", ".brep", ".brp"} else "Mesh File"
        part.geometry.update({"source": source, "filepath": path, "solid_index": -1})
        if source == "CAD File":
            self.request_multibody_split(part)
        self.mark_dirty("geometry", part=part)
        self._select(("part", part))


def _is_simulation_result(obj) -> bool:
    if obj is None:
        return False
    if hasattr(obj, "p") and hasattr(obj, "t"):
        return True
    if isinstance(obj, dict):
        return (
            obj.get("mesh") is not None
            or (obj.get("vertices") is not None and obj.get("faces") is not None)
            or obj.get("type") in ("topopt_voxel", "fea_component")
            or (obj.get("type") == "crash" and bool(obj.get("frames")))
        )
    return False


def _largest_is_design_space(parts: list[Part], shapes: list[Any]) -> None:
    """Of the bodies of a file, the largest is the space around the others."""
    sizes = [sum(solid.Volume() for solid in cad_solids(shape)) if shape is not None else 0.0 for shape in shapes]
    for part, size in zip(parts, sizes):
        part.role = DESIGN_SPACE if size == max(sizes) else PRESERVED


def _compound(shapes):
    import cadquery as cq

    items = []
    for shape in shapes:
        value = shape
        if hasattr(value, "toCompound"):
            value = value.toCompound()
        elif hasattr(value, "val"):
            value = value.val()
        items.append(value)
    return cq.Compound.makeCompound(items)
