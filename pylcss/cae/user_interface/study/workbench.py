# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The CAE workbench: choose FEA, Crash, Topology Optimization or Lattice Infill.

The left column holds the study outline and the editor of the selected item;
the center is the 3D viewer; the right column summarizes results. Each study
type lists only the items it needs, in the order they are filled in.

This file opens, switches and changes studies. What is done with the items, the geometry, the
mesh, a run and its result is in the ``workbench_*`` files beside it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.model import STUDY_FILE_FILTER, Part, Study
from pylcss.cae.studies.project import derive_study
from pylcss.cae.studies.geometry_cache import GeometryCache
from pylcss.cae.studies.study_result import StudyResult
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.study_file import STUDY_SUFFIX
from pylcss.cae.user_interface.cad.panels import EventLog
from pylcss.cae.user_interface.flow.pages import FLOW_PAGES, BoundaryPage
from pylcss.cae.user_interface.flow.results_page import FlowResultsPage
from pylcss.cae.user_interface.flow.texts import flow_status
from pylcss.cae.user_interface.generative.criteria_page import CriteriaPage
from pylcss.cae.user_interface.generative.results_page import DesignResultsPage
from pylcss.cae.user_interface.lattice.infill_page import LatticeInfillPage
from pylcss.cae.user_interface.topology.jobs import TopologyJobs
from pylcss.cae.user_interface.topology.non_design import NonDesignPreview
from pylcss.cae.user_interface.topology.results_page import TopologyResultsPage
from pylcss.cae.user_interface.topology.settings_page import TopologyPage
from pylcss.project import sanitize_project_name
from pylcss.translation import stored, tr, tr_message, tr_name
from pylcss.user_interface.background_shutdown import prepare_window_close
from pylcss.user_interface.common.file_saving import say_saved, show_save_error
from pylcss.user_interface.common.language import listed

from .axes_choice import AxesChoice
from .condition_page import ConditionPage
from .coordinate_system_page import CoordinateSystemPage
from .entries import flush_pending_edits
from .load_cases_page import LoadCasesPage
from .mesh_page import MeshPage
from .page_base import Page
from .part_page import PartPage
from .results_page import ResultsPage
from .selection_editor import SelectionSetPage
from .sessions import StudySession, make_paths_absolute, read_session, unapproved_scripts
from .solver_page import ConnectionsPage, SolverPage
from .study_page import CollectionPage, StudyPage
from .workbench_flow import FlowMixin
from .workbench_frame import WorkbenchFrameMixin
from .workbench_freecad import FreeCadMixin
from .workbench_generative import GenerativeMixin
from .workbench_geometry import GeometryMixin
from .workbench_items import ItemsMixin
from .workbench_mesh import MeshMixin
from .workbench_results import ResultsMixin
from .workbench_runs import RunsMixin
from .workbench_selection import SelectionMixin
from .workbench_shape import ShapeResultMixin
from .workbench_topology import TopologyMixin
from .workers import StudyRunWorker, TaskWorker

if TYPE_CHECKING:
    from pylcss.user_interface.project_session import ProjectSession

logger = logging.getLogger(__name__)

__all__ = ["StudyWorkbench"]


class StudyWorkbench(
    ItemsMixin,
    GeometryMixin,
    FreeCadMixin,
    SelectionMixin,
    MeshMixin,
    FlowMixin,
    RunsMixin,
    TopologyMixin,
    GenerativeMixin,
    ShapeResultMixin,
    ResultsMixin,
    WorkbenchFrameMixin,
    QtWidgets.QMainWindow,
):
    """Mode-based CAE workbench; the studies of one project, one shown at a time."""

    mesh_status_changed = QtCore.Signal(str)
    task_progress = QtCore.Signal(str)  # what the background task does now
    # (selection, matched count or -1, what was counted, problem text) after a selection is shown.
    selection_resolved = QtCore.Signal(object, int, str, str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("PyLCSS CAE"))
        self.study: Study | None = None
        self.result: StudyResult | None = None
        self.active_case: str | None = None
        self.cache = GeometryCache()
        self.worker: StudyRunWorker | None = None
        self._task: TaskWorker | None = None
        self._task_queue: list[tuple[Callable[[], Any], Callable[[Any], None], str]] = []
        self._run_when_idle = False
        self._modified = False
        self._current_key: tuple | None = None
        self._pick_session = None
        self._condition_placement: tuple[str, dict[int, tuple[str, int]]] | None = None
        self._freecad: dict[str, tuple[Any, Any]] = {}
        self._last_render_data = None
        self._last_rendered_geom = None
        self._displayed_part_name: str | None = None
        # Support/load/impact symbols, resolved in the background and cached
        # until a condition, selection or the geometry changes.
        self._overlay = None
        self._overlay_pending = False
        self._overlay_revision = 0
        # The project: every open study keeps its result while another is shown.
        self.sessions: list[StudySession] = []
        self._session: StudySession | None = None
        self.project: ProjectSession | None = None  # set by the window
        self.removed_study = False  # since the project was saved
        self.studies_of_mdao: set[str] = set()  # files of the project that MDAO blocks use
        # Background results of a study that is no longer shown are dropped.
        self._study_generation = 0
        self._pending_multibody_split: set[int] = set()
        self.timeline = EventLog()
        self.topology_jobs = TopologyJobs(self)
        self.non_design_preview = NonDesignPreview(self)
        self._build_ui()
        self.task_progress.connect(lambda text: self._set_progress(tr_message(text)))
        self._show_study_layout(False)
        self._update_title()
        self._update_actions()

    # ======================================================================
    # Study lifecycle
    # ======================================================================
    @staticmethod
    def _blank_study(kind: str) -> Study:
        study = Study(kind)
        part = study.add_part("Design space" if kind in {"topopt", "generative"} else "Part")
        if kind in {"topopt", "generative", "lattice"}:
            part.geometry.update({"source": "Box", "length_x": 120.0, "width_y": 40.0, "height_z": 30.0})
        elif kind == "crash":  # folds a third of the tube and stops within the run
            study.impact.set_property("impactor_mass_kg", 100.0)
            study.solver.set_property("end_time", 20.0)
        elif kind in {"fea", "shape_opt", "size_opt"}:
            study.mesh.set_property("curvature_elements", 16)
        return study

    def new_study(self, kind: str) -> None:
        """Add an empty study to the project."""
        study = self._blank_study(kind)
        # Closing an empty first study right away needs no question.
        suggested = study.mesh.get_property("element_size") if kind in {"fea", "shape_opt", "size_opt"} else None
        self._add_session(StudySession(study, modified=bool(self.sessions), suggested_size=suggested))
        self.statusBar().showMessage(tr("{name} added.", name=tr_name(study.name)))

    def open_studies(self, sessions: list[StudySession], active: StudySession | None = None) -> None:
        """Replace all open studies by those of another project."""
        self._stop_running_study()
        self.sessions = list(sessions)
        self.removed_study = False
        self._activate(active or next(iter(sessions), None))

    def add_study_in_background(self, session: StudySession) -> None:
        """Take in a study without leaving the one on display."""
        if self.sessions:
            self.sessions.append(session)
            self.refresh_outline()
        else:
            self.open_studies([session])

    def is_study_modified(self, session: StudySession) -> bool:
        return self._modified if session is self._session else session.modified

    def study_result(self, session: StudySession) -> StudyResult | None:
        return self.result if session is self._session else session.result

    def studies_saved(self) -> None:
        """Everything that is open now is in the project."""
        self._stash_session()
        for session in self.sessions:
            session.mark_saved()
        self._modified = self.removed_study = False
        self._update_title()

    def _stash_session(self) -> None:
        """Keep the shown study's result and state in its session."""
        session = self._session
        if session is None:
            return
        session.result = self.result
        session.active_case = self.active_case
        session.modified = self._modified
        session.cache = self.cache
        session.key = self._current_key

    def _activate(self, session: StudySession | None) -> None:
        """Show *session*'s study with the result and outline item it had."""
        if hasattr(self, "_preview_timer"):
            self._preview_timer.stop()
        self._end_pick_session()
        self.topology_jobs.cancel_background()
        self._study_generation += 1
        self._task_queue.clear()
        self._pending_multibody_split.clear()
        self._run_when_idle = False
        self._overlay_pending = False
        self._session = session
        study = session.study if session is not None else None
        self.study = study
        self.result = session.result if session is not None else None
        if study is not None and study.kind in {"topopt", "generative", "lattice"} and self.result and self.result.primary:
            study.solver._last_result = self.result.case(session.active_case)
        self._running_designs, self.design_in_view = None, False
        if self._is_generative:
            from pylcss.cae.studies.generative_design.exploration import remember

            remember(study.solver, self.result)
        self.active_case = session.active_case if session is not None else None
        self.cache = session.cache if session is not None else GeometryCache()
        self._modified = bool(session.modified) if session is not None else False
        self._last_render_data = self._last_rendered_geom = None
        self._displayed_part_name = None
        self._overlay = None
        self._forget_flow_views()
        self.results.clear_results()
        self.results.setVisible(False)
        self.viewer.set_hidden_result_parts((), rerender=False)
        self.viewer.clear()
        self.viewer.clear_probes()
        self.viewer.forget_view()
        self.viewer.face_plane(self.faced_axis())
        self.viewer.show_turning_axis(None)
        self.viewer.render_regions([])
        if study is None:
            self._show_study_layout(False)
        else:
            self._show_study_layout(True)
            self._current_key = session.key or self._first_open_key()
            self.refresh_outline()
        self._update_title()
        self._update_actions()
        self._prepare_solver()

    def _prepare_solver(self) -> None:
        """Start the process of a topology optimization early, so that a run begins at once."""
        def start() -> None:
            if self.study is not None and self.study.kind in {"topopt", "generative", "lattice"}:
                from pylcss.cae.background.job_process import prepare_shared_process

                prepare_shared_process()

        QtCore.QTimer.singleShot(1000, self, start)

    def switch_study(self, session: StudySession) -> None:
        if session is self._session or session not in self.sessions:
            return
        self._stop_running_study()
        self._stash_session()
        self._activate(session)
        self.statusBar().showMessage(tr("{title} study {name}.",
                                        title=tr(session.study.title), name=tr_name(session.study.name)), 6000)

    def _add_session(self, session: StudySession, notes: list[str] | tuple = ()) -> None:
        self._stop_running_study()
        self._stash_session()
        self.sessions.append(session)
        self._activate(session)
        for note in notes:
            self.timeline.add_event(note)
        if notes:
            self.statusBar().showMessage(" ".join(notes), 15000)

    def derive_study(self, kind: str, source: StudySession | None = None) -> None:
        """Add a *kind* study with the parts and conditions of *source*."""
        source = source or self._session
        if source is None:
            return
        if source is self._session:
            self._stash_session()
        study, notes = derive_study(source.study, kind)
        self._add_session(StudySession(study, modified=True), notes)

    def add_existing_study(self) -> None:
        """Copy a study file from outside into the project."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, tr("Add a study to the project"), self._start_folder(), STUDY_FILE_FILTER
        )
        if not path:
            return
        try:
            session, notes = read_session(Path(path).resolve())
        except (OSError, StudyError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, tr("Add study"), tr("Could not open {name}:\n{exc}",
                name=Path(path).name, exc=tr_message(exc)))
            return
        if self.confirm_code(session.study, Path(path)):
            session.modified = True
            session.saved_revision = session.saved_result = None
            self._add_session(session, notes)

    def remove_from_project(self, session: StudySession) -> None:
        """Take a study out of the project; its file goes with the next save."""
        if session not in self.sessions:
            return
        name = session.study.name
        text = tr("Remove {name} from the project?", name=tr_name(name))
        if session.entry is not None:
            text += " " + tr("Its file, with its results, is deleted when you save the project.")
            if session.entry.file in self.studies_of_mdao:
                text += "\n\n" + tr("An MDAO block uses this study and will no longer run.")
        elif self.study_result(session) is not None or self.is_study_modified(session):
            text += " " + tr("It was never saved, so it is lost.")
        answer = QtWidgets.QMessageBox.question(
            self, tr("Remove study"), text,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        index = self.sessions.index(session)
        self.removed_study |= session.entry is not None
        if session is not self._session:
            self.sessions.remove(session)
            self.refresh_outline()
            return
        self._stop_running_study()
        self.sessions.remove(session)
        self._activate(self.sessions[min(index, len(self.sessions) - 1)] if self.sessions else None)

    def confirm_code(self, study: Study, path: Path) -> bool:
        """A study file can carry a CadQuery script; ask before running one from elsewhere."""
        scripts = unapproved_scripts(study, path)
        if not scripts:
            return True
        answer = QtWidgets.QMessageBox.question(
            self, tr("Run Python code?"),
            tr("{file} builds {parts} with a Python script. Open it and allow the script to run?",
               file=path.name, parts=listed(map(tr_name, scripts))),
        )
        return answer == QtWidgets.QMessageBox.Yes

    def _start_folder(self) -> str:
        """Folder for file dialogs: beside the project, never the program's own."""
        session = self._session
        if session is not None and session.source is not None:
            return str(session.source.parent)
        if session is not None and session.entry is not None:
            return str(Path(session.study.project_dir).parents[1])
        return QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)

    def choose_example(self) -> None:
        from pylcss.user_interface.example_browser import choose_bundled_example

        path = choose_bundled_example("design", self)
        if path is not None:
            self.window().open_project(path)

    def export_study(self) -> bool:
        """Save the shown study to a file of its own, outside the project."""
        if self.study is None:
            return False
        flush_pending_edits(self)
        start = Path(self._start_folder()) / f"{sanitize_project_name(self.study.name)}{STUDY_SUFFIX}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, tr("Export study"), str(start), STUDY_FILE_FILTER)
        if not path:
            return False
        copy = Study.from_dict(self.study.to_dict(), self.study.project_dir)
        make_paths_absolute(copy)
        try:
            target = copy.save(path, result=self.result, active_case=self.active_case)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            show_save_error(self, path, exc)
            return False
        say_saved(self, target)
        self.timeline.add_event(tr("Exported {path}", path=target))
        return True

    def undo(self) -> None:
        self._move_history(redo=False)

    def redo(self) -> None:
        self._move_history(redo=True)

    def _move_history(self, *, redo: bool) -> None:
        session = self._session
        if session is None or self.worker is not None or self.topology_jobs.blocking():
            return
        self.topology_jobs.cancel_background()
        flush_pending_edits(self)
        source, target = session.undo_stack, session.redo_stack
        if redo:
            source, target = target, source
        if not source:
            return
        revision = source[-1]
        study = Study.from_dict(json.loads(revision.setup), self.study.project_dir)
        # Outline keys refer to the old model's objects. Show the same item of the new model, or its
        # group if it is gone.
        kind, obj = self._current_key or ("study", None)
        groups = {"part": "parts", "support": "supports", "load": "loads", "boundary": "boundaries"}
        if kind in groups:
            old = getattr(self.study, groups[kind])
            new = getattr(study, groups[kind])
            index = next((i for i, item in enumerate(old) if item is obj), len(new))
            if index < len(new):
                obj = new[index]
            else:
                kind, obj = groups[kind], None
        elif kind == "impact":
            obj = study.impact
        elif kind == "coordinate_system" and all(entry["name"] != obj for entry in study.coordinate_systems):
            kind, obj = "parts", None
        target.append(session.revision)
        source.pop()
        if study.kind == "generative":  # designs of the earlier criteria need no second run
            study.solver.finished = self.study.solver.finished
        session.study = study
        session.key = (kind, obj)
        session.result = session.last_solution if revision.solution == session.solution_number else None
        session.active_case = session.last_case if session.result is not None else None
        if study.kind == "crash" and session.result is not None:
            try:
                self._apply_crash_filters(study, session.result)
            except ValueError as exc:
                session.result.warnings.append(
                    stored("The stored crash histories keep their filter classes: {problem}", problem=str(exc)))
        session.revision = session.snapshot(session.result)
        session.modified = session.revision != session.saved_revision
        session.cache = GeometryCache()
        session.finer_runs = []
        session.hidden_geometry_parts.intersection_update(part.name for part in study.parts)
        self._activate(session)

    def _update_history_actions(self) -> None:
        session = self._session
        self.undo_action.setEnabled(self.worker is None and bool(session and session.undo_stack))
        self.redo_action.setEnabled(self.worker is None and bool(session and session.redo_stack))

    def _set_modified(self) -> None:
        if self._session is not None:
            self._session.record_edit(self.result)
            self._update_history_actions()
        if not self._modified:
            self._modified = True
            self._update_title()

    def project_dir(self) -> str | None:
        return self.study.project_dir if self.study else None

    # ======================================================================
    # Pages
    # ======================================================================
    def faced_axis(self) -> int | None:
        """The axis across a two-dimensional model, which is looked at straight on."""
        study = self.study
        if study is None:
            return None
        if study.kind == "cfd":
            return study.solver.flat_axis()
        return 2 if study.is_plane else None

    def shows_page(self, kind: str) -> bool:
        return self._current_key is not None and self._current_key[0] == kind

    def _show_page(self, key: tuple | None) -> None:
        if self.study is None or key is None:
            return
        kind, obj = key
        self._show_center()
        self.viewer.hide_axes()
        if kind != "region":
            self.viewer.show_region_box(None)
        shows_result = kind == "results" and self.result is not None
        self._parts_menu.menuAction().setVisible(kind != "results" and bool(self.study.parts))
        self.viewer.show_result_field_combo(shows_result and self.study.kind != "cfd")
        self.viewer.set_fea_result_display(self._hides_symbols_on_results() and kind == "results"
                                           and (self.result is not None or self.live_run is not None))
        if kind == "results":
            self._show_results_column()
            return
        page = self._make_page(kind, obj)
        for choice in page.findChildren(AxesChoice):
            choice.make_system = self.add_coordinate_system
        old = self.page_scroll.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()
        self.page_scroll.setWidget(page)
        page.align_label_columns()
        self.editor_stack.setCurrentWidget(self.page_scroll)
        page.shown()
        if kind in {"study", "parts", "mesh", "supports", "loads", "load_cases", "selection_sets", "solver",
                    "connections", "coordinate_system", "region", "fluid", "boundaries"}:
            picking_page = kind in {"mesh", "supports", "loads", "selection_sets", "boundaries"}
            if not (picking_page and self._shows_selectable_geometry()):
                self.show_all_parts()

    def _show_results_column(self) -> None:
        layout = self.results_column.layout()
        old = self._results_header
        if old is not None:
            # The result panel is kept; only the page around it is rebuilt.
            old.body.removeWidget(self.results)
            layout.insertWidget(0, self.results)
            layout.removeWidget(old)
            old.hide()
            old.deleteLater()
        kind = self.study.kind
        page = (FlowResultsPage if kind == "cfd" else TopologyResultsPage if kind in {"topopt", "lattice"}
                else DesignResultsPage if kind == "generative" else ResultsPage)(self)
        layout.removeWidget(self.results)
        page.body.insertWidget(page.display_index, self.results)
        layout.insertWidget(0, page)
        self._results_header = page
        self.results.setVisible(self.result is not None and kind != "cfd")  # a flow has view settings of its own
        self.editor_stack.setCurrentWidget(self.results_scroll)
        if kind == "generative":
            self._show_designs()
        elif self.result is None:
            self.show_all_parts()
        elif kind == "cfd":
            page.align_label_columns()
            page.shown()
        else:
            self.show_case(self.active_case)

    def _make_page(self, kind: str, obj) -> Page:
        if kind == "part":
            return PartPage(self, obj)
        if self.study.kind == "cfd":
            if kind == "boundary":
                return BoundaryPage(self, obj)
            if kind in FLOW_PAGES:
                return FLOW_PAGES[kind](self)
        if kind == "mesh":
            return MeshPage(self)
        if kind in {"support", "load", "impact"}:
            return ConditionPage(self, obj)
        if kind == "load_cases":
            return LoadCasesPage(self)
        if kind == "selection_set":
            return SelectionSetPage(self, obj)
        if kind == "coordinate_system":
            return CoordinateSystemPage(self, obj)
        if kind == "solver":
            if self.study.kind == "generative":
                return CriteriaPage(self)
            if self.study.kind == "topopt":
                return TopologyPage(self)
            if self.study.kind == "lattice":
                return LatticeInfillPage(self)
            return SolverPage(self)
        if kind == "connections":
            return ConnectionsPage(self)
        collections = {
            "supports": (tr("Supports"), tr("Add support"), self.add_support),
            "loads": (tr("Loads"), tr("Add load"), self.add_load),
            "parts": (tr("Bodies"), tr("Add body"), self.add_part) if self.study.kind == "generative" else (
                tr("Parts"), tr("Add part"), self.add_part),
            "selection_sets": (tr("Named selections"), tr("Name a selection…"), self.add_selection_set),
        }
        if kind in collections:
            return CollectionPage(self, kind, *collections[kind])
        return StudyPage(self)

    def refresh_current_page(self) -> None:
        self._show_page(self._current_key)

    def _select(self, key: tuple, *, keep_placement: bool = False) -> None:
        if not keep_placement:
            self._end_condition_placement()
        self._current_key = key
        self.refresh_outline()

    # -- changes ----------------------------------------------------------------
    def mark_dirty(self, what: str, part: Part | None = None) -> None:
        """A setting changed: the shown result no longer matches the study."""
        if what not in {"display"}:
            self._last_render_data = None
        if self.result is not None and what not in {"display"}:
            self.topology_jobs.cancel_background()
            self.result = None
            self.active_case = None
            self._session.finer_runs = []
            self.results.clear_results()
            self.results.setVisible(False)
            self.viewer.set_hidden_result_parts((), rerender=False)
            if self.study is not None and self.study.kind in {"topopt", "generative", "lattice"}:
                self.study.solver._last_result = None
        self._set_modified()
        # The marks follow the pitch while the user looks at them.
        if self.viewer.clear_spot_welds() and what == "solver" and self.study.solver.get_property("spot_welds"):
            self.show_spot_welds()
        if self.study is not None and self.study.kind == "cfd":
            self._flow_setup_changed(what)
        if what in {"geometry", "parts"} and self.study is not None:
            if self.study.kind in {"topopt", "generative", "lattice"}:
                self.study.solver.inputs = {}
            if what == "geometry" and part is not None:
                self._schedule_preview(part)
        # "analysis": the analysis type changed which conditions take part. In FEA the names of the steps
        # and what a time curve applies to are settings of the solver.
        if what in {"condition", "selection", "mesh", "parts", "geometry", "load_cases", "analysis",
                    "coordinate_systems"} or (
                what == "solver" and self.study is not None and self.study.kind == "fea"):
            self._overlay = None
            self._overlay_revision += 1
            QtCore.QTimer.singleShot(0, self._push_overlay)
        if what in {"condition", "selection", "mesh", "parts", "geometry", "solver", "load_cases", "analysis",
                    "coordinate_systems"}:
            QtCore.QTimer.singleShot(0, self, self._refresh_outline_labels)

    def _results_note(self) -> tuple[str, bool]:
        """What the Results step says besides the numbers, and whether to look at it."""
        if self.result is None:
            return "", False
        primary = self.result.case(self.active_case) or {}
        if self.study.kind == "generative":
            return self._designs_note()
        if self.study.kind == "cfd":
            return (tr("See the checks"), True) if flow_status(primary) != "good" else ("", False)
        if primary.get("stopped"):
            return tr("Stopped early"), True
        gate = primary.get("quality_gate") or {}
        if self.study.kind == "lattice" and gate.get("failed_checks"):
            return tr("Some checks failed"), True
        if any((case.get("tie_diagnostics") or {}).get("missed_node_count")
               for case in self.result.results.values()):
            return tr("Check the part interfaces"), True
        if self.study.kind == "crash":
            from pylcss.cae.user_interface.cad.crash_tables import crash_status

            status = crash_status(primary)
            if status != "pass":
                return tr("A check failed") if status == "fail" else tr("See the warnings"), True
        verification = primary.get("cad_verification") or {}
        if verification and verification.get("status") != "Passed":
            return tr("Check the verification"), True
        if self.study.kind in {"shape_opt", "size_opt"}:
            opt = primary.get("shape_opt") or {}
            if opt and (not opt.get("feasible", True) or opt.get("valid_evaluations") == 0):
                return tr("No design meets the limits"), True
            status = (opt.get("verification") or {}).get("status")
            if status == "Passed":
                return tr("STEP file verified"), False
            if status in {"Failed", "Setup changed", "Review scopes"}:
                return tr("Check the verification"), True
        return "", False

    def edit_code(self, block, name: str) -> None:
        from pylcss.cae.user_interface.cad.code_editor import CadCodeEditorDialog

        current = str(block.get_property(name) or "")
        dialog = CadCodeEditorDialog(current, node=block, parent=self)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            code = dialog.get_code()
            if code != current:
                block.set_property(name, code)
                part = next((p for p in self.study.parts if p.geometry is block), None)
                self.mark_dirty("geometry", part=part)

    # ======================================================================
    # Window
    # ======================================================================
    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._end_condition_placement()
        prepare_window_close(self)
        super().closeEvent(event)
        if event.isAccepted():
            self.viewer.shutdown()
            if self.explorer is not None:
                self.explorer.shutdown()


