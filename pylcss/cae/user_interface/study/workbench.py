# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The CAE workbench: choose FEA, Crash, Topology Optimization or Lattice Infill.

The left column holds the study outline and the editor of the selected item;
the centre is the 3D viewer; the right column summarises results. Each study
type lists only the items it needs, in the order they are filled in.
"""

from __future__ import annotations

import json
import logging
import os
from tempfile import TemporaryDirectory
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.conditions import ImpactSettings, LoadSettings, SupportSettings
from pylcss.cae.studies.geometry import (
    cad_solid_names,
    cad_solids,
    freecad_document_path,
    is_cad_shape,
)
from pylcss.cae.studies.model import (
    STUDY_FILE_FILTER,
    STUDY_KINDS,
    STUDY_SHORT_NAMES,
    STUDY_SUFFIX,
    Part,
    Study,
    read_study_file,
)
from pylcss.cae.studies.project import (
    OPEN_FILE_FILTER,
    PROJECT_FILE_FILTER,
    PROJECT_SUFFIX,
    derive_study,
    read_project,
    save_project,
)
from pylcss.cae.studies.runner import (
    GeometryCache, StudyResult, part_mesh_controls, prepare_density_settings, run_study,
)
from pylcss.cae.studies.selection import SelectionSettings
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.solvers import FEASolverSettings
from pylcss.cae.user_interface.cad.cad_viewer import CQ3DViewer
from pylcss.cae.user_interface.cad.panels import EventLog, ResultsPanel
from pylcss.user_interface.background_shutdown import prepare_window_close

from . import pages
from .forms import flush_pending_edits
from .labels import PANEL_QSS
from .topopt_panel import TopOptPanel
from .workers import StudyRunWorker, TaskWorker

logger = logging.getLogger(__name__)

__all__ = ["StudyWorkbench"]

_KIND_DESCRIPTIONS = {
    "fea": ("FEA", "Static stress, deformation and safety factor, or natural frequencies "
                   "(modal). Single parts and bonded assemblies."),
    "crash": ("Crash", "Explicit impact: a moving body against a wall, or an impactor "
                       "hitting a fixed part."),
    "topopt": ("Topology Optimization", "Find the stiffest material layout inside a design "
                                        "space for a target volume."),
    "shape_opt": ("Shape Optimization", "Smoothly reshape part contours to reduce peak stress "
                                        "or save weight."),
    "size_opt": ("Size Optimization", "Optimize part dimensions, cross-sections and wall "
                                      "thicknesses for stress or mass targets."),
    "lattice": ("Lattice Infill", "Fill a body with trimmed lattice cells for additive "
                                  "manufacturing."),
}


def _icon(name: str, color: str = "#d6dae1") -> QtGui.QIcon:
    try:
        import qtawesome as qta

        return qta.icon(name, color=color)
    except Exception:
        return QtGui.QIcon()


_KIND_SHORT = STUDY_SHORT_NAMES
_KIND_ICON = {"fea": "fa5s.clipboard-list", "crash": "fa5s.car-crash",
              "topopt": "fa5s.shapes", "shape_opt": "fa5s.draw-polygon",
              "size_opt": "fa5s.sliders-h", "lattice": "fa5s.border-all"}


@dataclass(frozen=True)
class _Revision:
    setup: str
    solution: int | None


@dataclass(eq=False)
class _Session:
    """One open study of the project and what the workbench holds for it."""

    study: Study
    path: str | None = None
    result: StudyResult | None = None
    active_case: str | None = None
    modified: bool = False
    cache: GeometryCache = field(default_factory=GeometryCache)
    key: tuple | None = None
    mesh_reference: dict[str, Any] | None = None
    verification_report: dict[str, Any] | None = None
    hidden_geometry_parts: set[str] = field(default_factory=set)
    undo_stack: list[_Revision] = field(default_factory=list)
    redo_stack: list[_Revision] = field(default_factory=list)
    revision: _Revision = field(init=False)
    saved_revision: _Revision | None = field(init=False)
    solution_number: int = field(init=False, default=0)
    last_solution: StudyResult | None = field(init=False)
    last_case: str | None = field(init=False)

    def __post_init__(self):
        self.last_solution = self.result
        self.last_case = self.active_case
        self.revision = self.snapshot(self.result)
        self.saved_revision = None if self.modified else self.revision

    def snapshot(self, result: StudyResult | None) -> _Revision:
        # Deep snapshot of the setup only. Retain at most one solve per session,
        # even when undoing many edits to a model with a large crash history.
        return _Revision(json.dumps(self.study.to_dict()), self.solution_number if result is not None else None)

    def record_edit(self, result: StudyResult | None) -> None:
        revision = self.snapshot(result)
        if revision != self.revision:
            self.undo_stack.append(self.revision)
            del self.undo_stack[:-50]
            self.redo_stack.clear()
            self.revision = revision

    def solved(self, result: StudyResult, case: str | None) -> None:
        self.solution_number += 1
        self.last_solution = self.result = result
        self.last_case = self.active_case = case
        # A run can resolve automatic solver settings. These are part of
        # the current setup, not another user edit.
        self.revision = self.snapshot(result)
        self.redo_stack.clear()


class StudyWorkbench(QtWidgets.QMainWindow):
    """Mode-based CAE workbench; the studies of one project, one shown at a time."""

    mesh_status_changed = QtCore.Signal(str)
    # (selection, matched count or -1, what was counted, problem text) after a selection is shown.
    selection_resolved = QtCore.Signal(object, int, str, str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("PyLCSS CAE")
        self.study: Study | None = None
        self.current_file: str | None = None
        self.result: StudyResult | None = None
        self.active_case: str | None = None
        self.cache = GeometryCache()
        self.worker: StudyRunWorker | None = None
        self._task: TaskWorker | None = None
        self._task_queue: list[tuple[Callable[[], Any], Callable[[Any], None], str]] = []
        self._run_when_idle = False
        self._modified = False
        self._current_key: tuple | None = None
        self._crash_curves_dialog = None
        self._crash_curves_viewer = None
        self._pick_session = None
        self._condition_placement: tuple[str, dict[int, tuple[str, int]]] | None = None
        self._freecad: dict[str, tuple[Any, Any]] = {}
        # Read by the TopOpt result tools (CAD build, export, lattice).
        self._last_render_data = None
        self._last_rendered_node = None
        self._last_rendered_geom = None
        self._displayed_part_name: str | None = None
        # Support/load/impact symbols, resolved in the background and cached
        # until a condition, selection or the geometry changes.
        self._overlay = None
        self._overlay_pending = False
        self._overlay_revision = 0
        # The project: every open study keeps its result while another is shown.
        self.sessions: list[_Session] = []
        self._session: _Session | None = None
        self.project_file: str | None = None
        self._project_modified = False
        # Background results of a study that is no longer shown are dropped.
        self._study_generation = 0
        self._pending_multibody_split: set[int] = set()
        self.timeline = EventLog()
        self._build_ui()
        self._update_actions()

    # ======================================================================
    # Layout
    # ======================================================================
    def _build_ui(self) -> None:
        self._build_toolbar()
        # Result display and key values live under the outline's Results item.
        self.results = ResultsPanel()
        self.results.setVisible(False)
        self.results.view_mode_requested.connect(self._on_results_view_mode_requested)
        self.results.undeformed_requested.connect(self._on_results_undeformed_requested)
        self.results.extrema_requested.connect(self._on_results_extrema_requested)
        self.results.deform_scale_requested.connect(self._on_results_deform_scale_requested)
        self.results.hidden_parts_requested.connect(self._on_results_hidden_parts_requested)
        self.left_stack = QtWidgets.QStackedWidget()
        self.left_stack.setMinimumWidth(540)
        self.left_stack.addWidget(self._build_welcome())
        self.left_stack.addWidget(self._build_study_column())

        self.viewer = CQ3DViewer()
        self.viewer.placement_face_clicked.connect(self._place_condition_on_face)
        self.viewer.picking_cancelled.connect(self._end_condition_placement)
        self._selection_part_picker = None
        self._parts_menu = QtWidgets.QMenu(self.viewer)
        self._parts_menu.aboutToShow.connect(self._populate_parts_menu)
        self._parts_button = QtWidgets.QToolButton(self.viewer)
        self._parts_button.setText("Parts")
        self._parts_button.setToolTip("Show, hide or isolate geometry in the setup view.")
        self._parts_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self._parts_button.setMenu(self._parts_menu)
        self.viewer._add_toolbar_widget(self._parts_button)
        self.viewer._set_toolbar_widget_visible(self._parts_button, False)
        self.viewer.setMinimumWidth(420)
        self.viewer.result_field_changed.connect(self._on_viewer_result_field_changed)

        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.main_splitter.addWidget(self.left_stack)
        self.main_splitter.addWidget(self.viewer)
        for index in range(2):
            self.main_splitter.setCollapsible(index, False)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        # Outline about 250 px and the editor about 400 px; the 3D view takes the rest.
        self.main_splitter.setSizes([650, 950])
        self.setCentralWidget(self.main_splitter)

        status = self.statusBar()
        self._progress_label = QtWidgets.QLabel("")
        self._progress_label.setVisible(False)
        self._progress_bar = QtWidgets.QProgressBar()
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setFixedWidth(140)
        self._progress_bar.setVisible(False)
        status.addPermanentWidget(self._progress_label)
        status.addPermanentWidget(self._progress_bar)
        status.showMessage("Choose a study type to begin.")

    def _build_toolbar(self) -> None:
        bar = QtWidgets.QToolBar("Study", self)
        bar.setMovable(False)
        bar.setIconSize(QtCore.QSize(16, 16))
        bar.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.addToolBar(bar)
        self.toolbar = bar
        new_button = QtWidgets.QToolButton()
        new_button.setText("New")
        new_button.setIcon(_icon("fa5s.file"))
        new_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        new_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(new_button)
        for kind, (label, tip) in _KIND_DESCRIPTIONS.items():
            action = menu.addAction(label, lambda k=kind: self.new_study(k))
            action.setToolTip(tip)
        new_button.setMenu(menu)
        bar.addWidget(new_button)
        bar.addAction(_icon("fa5s.folder-open"), "Open", self._open_project)
        bar.addAction(_icon("fa5s.book-open"), "Examples", self._open_example)
        self.save_action = bar.addAction(_icon("fa5s.save"), "Save", self._save_project)
        self.undo_action = bar.addAction(_icon("fa5s.undo"), "Undo", self.undo)
        self.undo_action.setShortcut("Ctrl+Z")
        self.redo_action = bar.addAction(_icon("fa5s.redo"), "Redo", self.redo)
        self.redo_action.setShortcut("Ctrl+Y")
        bar.addSeparator()
        self.run_action = bar.addAction(_icon("fa5s.play", "#4caf50"), "Run", self.run_study)
        self.run_action.setShortcut("F5")
        self.stop_action = bar.addAction(_icon("fa5s.stop", "#ef5350"), "Stop", self.stop_study)
        self.stop_action.setShortcut("Shift+F5")
        bar.addSeparator()
        bar.addAction(_icon("fa5s.expand"), "Fit View", lambda: self.viewer._fit_visible_geometry())

    def _build_welcome(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        title = QtWidgets.QLabel("New Study")
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(title)
        for kind, (label, tip) in _KIND_DESCRIPTIONS.items():
            button = QtWidgets.QPushButton(label)
            button.setMinimumHeight(38)
            button.setStyleSheet("text-align: left; padding: 6px 12px; font-size: 13px; font-weight: 600;")
            button.clicked.connect(lambda _checked=False, k=kind: self.new_study(k))
            layout.addWidget(button)
            hint = QtWidgets.QLabel(tip)
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #8f98a5; font-size: 11px; margin: 0 4px 6px 4px;")
            layout.addWidget(hint)
        layout.addSpacing(8)
        row = QtWidgets.QHBoxLayout()
        open_button = QtWidgets.QPushButton("Open Study…")
        open_button.clicked.connect(self._open_project)
        examples = QtWidgets.QPushButton("Examples…")
        examples.clicked.connect(self._open_example)
        row.addWidget(open_button)
        row.addWidget(examples)
        layout.addLayout(row)
        layout.addStretch(1)
        return page

    def _build_study_column(self) -> QtWidgets.QWidget:
        column = QtWidgets.QWidget()
        column.setObjectName("InspectorPanel")
        column.setStyleSheet(PANEL_QSS)
        layout = QtWidgets.QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QtWidgets.QWidget()
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(8, 4, 6, 4)
        self.study_label = QtWidgets.QLabel("")
        self.study_label.setWordWrap(True)
        self.study_label.setStyleSheet("font-weight: 600;")
        header_layout.addWidget(self.study_label, 1)
        # The setup-issue link sits in the header row: it comes and goes as
        # fields are edited, and a row of its own would shift the tree and the
        # editor below it under the pointer.
        self.setup_checks = QtWidgets.QLabel()
        self.setup_checks.setTextFormat(QtCore.Qt.RichText)
        self.setup_checks.linkActivated.connect(lambda _link: self._select(("study", None)))
        self.setup_checks.hide()
        header_layout.addWidget(self.setup_checks)
        self.add_button = QtWidgets.QToolButton()
        self.add_button.setText("Add")
        self.add_button.setIcon(_icon("fa5s.plus"))
        self.add_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.add_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.add_menu = QtWidgets.QMenu(self.add_button)
        self.add_button.setMenu(self.add_menu)
        header_layout.addWidget(self.add_button)

        # The outline and the editor of its selected item stand side by side, each the full
        # height of the window, as the model tree and settings window of most CAE programs.
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        outline = QtWidgets.QWidget()
        outline_layout = QtWidgets.QVBoxLayout(outline)
        outline_layout.setContentsMargins(0, 0, 0, 0)
        outline_layout.setSpacing(0)
        outline_layout.addWidget(header)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.currentItemChanged.connect(self._on_item_changed)
        outline_layout.addWidget(self.tree, 1)
        outline.setMinimumWidth(190)
        splitter.addWidget(outline)

        self.editor_stack = QtWidgets.QStackedWidget()
        self.page_scroll = QtWidgets.QScrollArea()
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.page_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.editor_stack.addWidget(self.page_scroll)
        self.topopt_scroll = QtWidgets.QScrollArea()
        self.topopt_scroll.setWidgetResizable(True)
        self.topopt_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.topopt_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        topopt_page = QtWidgets.QWidget()
        topopt_layout = QtWidgets.QVBoxLayout(topopt_page)
        topopt_layout.setContentsMargins(10, 8, 10, 10)
        self.topopt_title = pages._title("Optimization")
        topopt_layout.addWidget(self.topopt_title)
        self.topopt_panel = TopOptPanel(self, topopt_page)
        self.topopt_panel.invalidated.connect(lambda: self.mark_dirty("solver"))
        self.topopt_panel.property_changed.connect(self._on_topopt_property_changed)
        topopt_layout.addWidget(self.topopt_panel)
        topopt_layout.addStretch(1)
        self.topopt_scroll.setWidget(topopt_page)
        self.editor_stack.addWidget(self.topopt_scroll)
        # Results: a summary page and display controls inside a scroll area so
        # long warnings never push Tables & Graphs / Export off screen.
        self.results_scroll = QtWidgets.QScrollArea()
        self.results_scroll.setWidgetResizable(True)
        self.results_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.results_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.results_column = QtWidgets.QWidget()
        results_layout = QtWidgets.QVBoxLayout(self.results_column)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(0)
        results_layout.addWidget(self.results)
        results_layout.addStretch(1)
        self._results_header = None
        self.results_scroll.setWidget(self.results_column)
        self.editor_stack.addWidget(self.results_scroll)
        self.editor_stack.setMinimumWidth(330)
        splitter.addWidget(self.editor_stack)
        for index in range(2):
            splitter.setCollapsible(index, False)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 400])
        self.tree_splitter = splitter
        layout.addWidget(splitter, 1)
        # Kept for the TopOpt result tools, which look for the panel by this name.
        self.properties = self.topopt_panel
        return column

    # ======================================================================
    # Study lifecycle
    # ======================================================================
    @staticmethod
    def _blank_study(kind: str) -> Study:
        study = Study(kind)
        part = study.add_part("Design Space" if kind == "topopt" else "Part")
        if kind in {"topopt", "lattice"}:
            part.geometry.update({"source": "Box", "length_x": 120.0, "width_y": 40.0, "height_z": 30.0})
        return study

    def new_study(self, kind: str) -> None:
        if not self._confirm_discard():
            return
        study = self._blank_study(kind)
        self._set_study(study, None)
        self.statusBar().showMessage(f"New {study.title} study.")

    def _set_study(self, study: Study | None, path: str | None) -> None:
        """Replace the open project by *study* alone (or by nothing)."""
        self._replace_project(_Session(study, path) if study is not None else None)

    def _replace_project(self, session: _Session | None) -> None:
        self.sessions = [] if session is None else [session]
        self.project_file = None
        self._project_modified = False
        self._activate(session)

    def _stash_session(self) -> None:
        """Keep the shown study's result and state in its session."""
        session = self._session
        if session is None:
            return
        session.path = self.current_file
        session.result = self.result
        session.active_case = self.active_case
        session.modified = self._modified
        session.cache = self.cache
        session.key = self._current_key

    def _activate(self, session: _Session | None) -> None:
        """Show *session*'s study with the result and outline item it had."""
        if hasattr(self, "_preview_timer"):
            self._preview_timer.stop()
        self._end_pick_session()
        self._close_crash_curves()
        self._study_generation += 1
        self._task_queue.clear()
        self._pending_multibody_split.clear()
        self._run_when_idle = False
        self._overlay_pending = False
        self._session = session
        study = session.study if session is not None else None
        self.study = study
        self.current_file = session.path if session is not None else None
        self.result = session.result if session is not None else None
        if study is not None and study.kind in {"topopt", "lattice"} and self.result and self.result.primary:
            study.solver._last_result = self.result.primary
            study.solver._last_structure_options = self.result.primary.get("structure_options")
        self.active_case = session.active_case if session is not None else None
        self.cache = session.cache if session is not None else GeometryCache()
        self._modified = bool(session.modified) if session is not None else False
        self._last_render_data = self._last_rendered_node = self._last_rendered_geom = None
        self._displayed_part_name = None
        self._overlay = None
        self.results.clear_results()
        self.results.setVisible(False)
        self.viewer.set_hidden_result_parts((), rerender=False)
        self.viewer.clear()
        self.viewer.render_non_design_layers([])
        if study is None:
            self.viewer._set_toolbar_widget_visible(self._parts_button, False)
            self.left_stack.setCurrentIndex(0)
        else:
            self.left_stack.setCurrentIndex(1)
            self.topopt_panel.current_node = None
            self._current_key = session.key or ("study", None)
            self.refresh_outline()
        self._update_title()
        self._update_actions()

    def switch_study(self, session: _Session) -> None:
        if session is self._session or session not in self.sessions:
            return
        self._stop_running_study()
        self._stash_session()
        self._activate(session)
        self.statusBar().showMessage(f"{session.study.title} study {session.study.name}.", 6000)

    def _add_session(self, session: _Session, notes: list[str] | tuple = ()) -> None:
        self._stop_running_study()
        self._stash_session()
        self.sessions.append(session)
        self._project_modified = True
        self._activate(session)
        for note in notes:
            self.timeline.add_event(note)
        if notes:
            self.statusBar().showMessage(" ".join(notes), 15000)

    def derive_study(self, kind: str, source: _Session | None = None) -> None:
        """Add a *kind* study with the parts and conditions of *source*."""
        source = source or self._session
        if source is None:
            return
        if source is self._session:
            self._stash_session()
        study, notes = derive_study(source.study, kind)
        self._add_session(_Session(study, None, modified=True), notes)

    def new_study_in_project(self, kind: str) -> None:
        if self.study is None:
            self.new_study(kind)
            return
        self._add_session(_Session(self._blank_study(kind), None, modified=True))

    def add_existing_study(self) -> None:
        start = self.study.project_dir if self.study and self.study.project_dir else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Add Study to Project", start, STUDY_FILE_FILTER)
        if not path:
            return
        resolved = str(Path(path).resolve())
        open_session = next((s for s in self.sessions if s.path and Path(s.path) == Path(resolved)), None)
        if open_session is not None:
            self.switch_study(open_session)
            return
        try:
            session = self._read_session(resolved)
        except (OSError, StudyError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Add Study", f"Could not open {Path(path).name}:\n{exc}")
            return
        if session is None:
            return
        if self.study is None:
            self._replace_project(session)
        else:
            self._add_session(session)

    def remove_from_project(self, session: _Session) -> None:
        if session not in self.sessions or len(self.sessions) < 2:
            return
        self._stash_session()
        if session.modified and not self._ask_save(session):
            return
        if session is self._session:
            self._stop_running_study()
        index = self.sessions.index(session)
        self.sessions.remove(session)
        self._project_modified = True
        if session is self._session:
            self._activate(self.sessions[min(index, len(self.sessions) - 1)])
        else:
            self.refresh_outline()

    def _ask_save(self, session: _Session) -> bool:
        """Ask whether to save *session*'s changes; False means cancel."""
        answer = QtWidgets.QMessageBox.question(
            self, "Unsaved Changes", f"Save changes to {session.study.name}?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
        )
        if answer == QtWidgets.QMessageBox.Cancel:
            return False
        if answer == QtWidgets.QMessageBox.Save:
            return self._save_session(session)
        return True

    def _confirm_discard(self) -> bool:
        self._stash_session()
        for session in list(self.sessions):
            if session.modified and not self._ask_save(session):
                return False
        if self._project_modified and len(self.sessions) > 1:
            answer = QtWidgets.QMessageBox.question(
                self, "Unsaved Project", "Save the project, the list of its studies?",
                QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            )
            if answer == QtWidgets.QMessageBox.Cancel:
                return False
            if answer == QtWidgets.QMessageBox.Save and not self.save_project_file():
                return False
        self._stop_running_study()
        return True

    def _new_project(self) -> None:
        if self._confirm_discard():
            self._set_study(None, None)

    def _open_project(self, *, path: str | None = None) -> None:
        if not self._confirm_discard():
            return
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open Study or Project", "", OPEN_FILE_FILTER)
        if not path:
            return
        if path.lower().endswith(PROJECT_SUFFIX):
            self.load_project_file(path)
        else:
            self.load_study_file(path)

    def load_project_file(self, path: str) -> bool:
        try:
            _name, study_paths = read_project(path)
        except (OSError, StudyError) as exc:
            QtWidgets.QMessageBox.warning(self, "Open Project", f"Could not open {Path(path).name}:\n{exc}")
            return False
        sessions, problems = [], []
        for study_path in study_paths:
            try:
                session = self._read_session(study_path)
            except (OSError, StudyError, ValueError) as exc:
                problems.append(f"{study_path.name}: {exc}")
                continue
            if session is not None:
                sessions.append(session)
        if not sessions:
            QtWidgets.QMessageBox.warning(self, "Open Project", "The project has no study that could be opened.\n\n"
                                          + "\n".join(problems))
            return False
        self.sessions = sessions
        self.project_file = str(Path(path).resolve())
        self._project_modified = bool(problems)
        self._activate(sessions[0])
        if problems:
            QtWidgets.QMessageBox.warning(self, "Open Project", "Some studies could not be opened:\n\n"
                                          + "\n".join(problems))
        self.timeline.add_event(f"Opened project {path}")
        self.statusBar().showMessage(f"Opened {Path(path).name} with {len(sessions)} studies.")
        return True

    def _open_example(self) -> None:
        if not self._confirm_discard():
            return
        from pylcss.user_interface.example_browser import choose_bundled_example

        path = choose_bundled_example("design", self)
        if path is not None:
            self.load_study_file(str(path))

    def _read_session(self, path: str | Path) -> _Session | None:
        source = Path(path).resolve()
        data = read_study_file(source)
        study = Study.from_dict(data, str(source.parent))
        if not self._confirm_code(study, str(source)):
            return None
        if "result" in data:
            from pylcss.cae.studies.result_storage import decode_result

            try:
                result, case = decode_result(data["result"], study.kind)
                return _Session(study, str(source), result, case, key=("results", None))
            except Exception as exc:
                logger.warning("Cannot restore results from %s", source, exc_info=True)
                QtWidgets.QMessageBox.warning(
                    self, "Open Study", f"{source.name} opened without its saved results.\n{exc}",
                )
        return _Session(study, str(source))

    def load_study_file(self, path: str) -> bool:
        try:
            session = self._read_session(path)
        except (OSError, StudyError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Open Study", f"Could not open {Path(path).name}:\n{exc}")
            return False
        if session is None:
            return False
        study = session.study
        self._replace_project(session)
        self.timeline.add_event(f"Opened {path}")
        self.statusBar().showMessage(f"Opened {Path(path).name}")
        notes = list(getattr(study, "load_notes", []) or [])
        if notes:
            for note in notes:
                self.timeline.add_event(note)
            QtWidgets.QMessageBox.information(
                self, "Study Updated", f"{Path(path).name} was saved by an older PyLCSS.\n\n" + "\n\n".join(notes),
            )
        return True

    def _confirm_code(self, study: Study, path: str) -> bool:
        """A study file can carry a CadQuery script; ask before running one from elsewhere."""
        scripts = [p.name for p in study.parts if p.geometry.source == "CadQuery Script"]
        if not scripts:
            return True
        try:
            from pylcss.user_interface.example_browser import _REPO_ROOT

            Path(path).resolve().relative_to(_REPO_ROOT / "data")
            return True
        except (ValueError, ImportError):
            pass
        answer = QtWidgets.QMessageBox.question(
            self, "Run Python Code?",
            f"{Path(path).name} builds {', '.join(scripts)} with a Python script. "
            "Open it and allow the script to run?",
        )
        return answer == QtWidgets.QMessageBox.Yes

    def _save_project(self) -> bool:
        if self.study is None:
            return False
        flush_pending_edits(self)
        if not self.current_file:
            return self._save_as_project()
        return self._write(self.current_file)

    def _save_as_project(self) -> bool:
        if self.study is None:
            return False
        flush_pending_edits(self)
        start = self.current_file or f"{self.study.name}{STUDY_SUFFIX}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Study", start, STUDY_FILE_FILTER)
        if not path:
            return False
        return self._write(path)

    def _write(self, path: str) -> bool:
        old_dir = self.study.project_dir
        try:
            target = self.study.save(path, result=self.result, active_case=self.active_case)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            QtWidgets.QMessageBox.critical(self, "Save Study", f"Could not save:\n{exc}")
            return False
        self.current_file = str(target.resolve())
        if old_dir != self.study.project_dir:
            # Relative file paths now resolve against the new folder.
            self.cache.clear()
        self._modified = False
        self._stash_session()
        self._session.saved_revision = self._session.revision
        if self.project_file and all(session.path for session in self.sessions):
            self._write_project_file(self.project_file)
        self._update_title()
        self.statusBar().showMessage(f"Saved {target.name}")
        self.timeline.add_event(f"Saved {target}")
        return True

    def _save_session(self, session: _Session) -> bool:
        """Save one study of the project, asking for a file name if it has none."""
        if session is self._session:
            return self._save_project()
        path = session.path
        if not path:
            folder = self.study.project_dir if self.study and self.study.project_dir else ""
            start = str(Path(folder) / f"{session.study.name}{STUDY_SUFFIX}") if folder else session.study.name
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, f"Save {session.study.name}", start, STUDY_FILE_FILTER
            )
            if not path:
                return False
        try:
            target = session.study.save(path, result=session.result, active_case=session.active_case)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            QtWidgets.QMessageBox.critical(self, "Save Study", f"Could not save:\n{exc}")
            return False
        session.path = str(target.resolve())
        session.modified = False
        session.saved_revision = session.revision
        return True

    def save_project_file(self) -> bool:
        """Save every study of the project and the project file listing them."""
        if not self.sessions:
            return False
        flush_pending_edits(self)
        self._stash_session()
        for session in self.sessions:
            if (session.modified or not session.path) and not self._save_session(session):
                return False
        path = self.project_file
        if not path:
            folder = Path(self.sessions[0].path).parent
            start = str(folder / f"{self.sessions[0].study.name}{PROJECT_SUFFIX}")
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Project", start, PROJECT_FILE_FILTER)
            if not path:
                return False
        return self._write_project_file(path)

    def save_project_file_as(self) -> bool:
        previous = self.project_file
        self.project_file = None
        if not self.save_project_file():
            self.project_file = previous
            return False
        return True

    def _write_project_file(self, path: str) -> bool:
        name = Path(path).stem
        try:
            target = save_project(path, name, [session.path for session in self.sessions])
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "Save Project", f"Could not save:\n{exc}")
            return False
        self.project_file = str(target.resolve())
        self._project_modified = False
        self._update_title()
        self.refresh_outline()
        self.statusBar().showMessage(f"Saved project {target.name}")
        return True

    def save_project(self) -> None:
        self._save_project()

    def load_project(self) -> None:
        self._open_project()

    def undo(self) -> None:
        self._move_history(redo=False)

    def redo(self) -> None:
        self._move_history(redo=True)

    def _move_history(self, *, redo: bool) -> None:
        session = self._session
        if session is None or self.worker is not None or self._active_topopt_subworkers():
            return
        flush_pending_edits(self)
        source, target = session.undo_stack, session.redo_stack
        if redo:
            source, target = target, source
        if not source:
            return
        revision = source[-1]
        study = Study.from_dict(json.loads(revision.setup), self.study.project_dir)
        # Outline keys refer to the old model's objects. Rebind the current
        # editor to the replacement, or its group if the item disappeared.
        kind, obj = self._current_key or ("study", None)
        if kind in {"part", "support", "load"}:
            old = getattr(self.study, kind + "s")
            new = getattr(study, kind + "s")
            index = next((i for i, item in enumerate(old) if item is obj), len(new))
            if index < len(new):
                obj = new[index]
            else:
                kind, obj = kind + "s", None
        elif kind == "impact":
            obj = study.impact
        target.append(session.revision)
        source.pop()
        session.study = study
        session.key = (kind, obj)
        session.result = session.last_solution if revision.solution == session.solution_number else None
        session.active_case = session.last_case if session.result is not None else None
        if study.kind == "crash" and session.result is not None:
            self._apply_crash_filters(study, session.result)
        session.revision = session.snapshot(session.result)
        session.modified = session.revision != session.saved_revision
        session.cache = GeometryCache()
        session.mesh_reference = None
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

    def _update_title(self) -> None:
        if self.study is None:
            self.study_label.setText("")
            self.study_label.setToolTip("")
            return
        name = Path(self.current_file).name if self.current_file else "unsaved"
        project = f"{Path(self.project_file).stem} · " if self.project_file else ""
        self.study_label.setText(f"{project}{self.study.title} · {self.study.name}")
        self.study_label.setToolTip(self.study_label.text())
        self.setWindowTitle(f"{project}{self.study.name} ({name}){' *' if self._modified else ''} — PyLCSS CAE")

    def project_dir(self) -> str | None:
        return self.study.project_dir if self.study else None

    # ======================================================================
    # Outline
    # ======================================================================
    def refresh_outline(self) -> None:
        study = self.study
        if study is None:
            return
        tree = self.tree
        blocker = QtCore.QSignalBlocker(tree)
        tree.clear()
        selected = None

        def add(parent, text: str, key: tuple, *, warn: bool = False, icon: str | None = None):
            nonlocal selected
            item = QtWidgets.QTreeWidgetItem([text])
            item.setData(0, QtCore.Qt.UserRole, key)
            item.setToolTip(0, text)
            if icon:
                item.setIcon(0, _icon(icon, "#ffb35c" if warn else "#9aa4b2"))
            if warn:
                item.setForeground(0, QtGui.QBrush(QtGui.QColor("#ffb35c")))
            (parent.addChild(item) if parent is not None else tree.addTopLevelItem(item))
            if key == self._current_key:
                selected = item
            return item

        modal = study.kind == "fea" and getattr(study.solver, "is_modal", False)
        several = len(self.sessions) > 1
        others_after = []
        for session in self.sessions:
            if session is self._session:
                continue
            other = session.study
            item = QtWidgets.QTreeWidgetItem(
                [f"{_KIND_SHORT[other.kind]} · {other.name}{' *' if session.modified else ''}"]
            )
            item.setData(0, QtCore.Qt.UserRole, ("session", session))
            item.setIcon(0, _icon(_KIND_ICON[other.kind], "#6f7884"))
            item.setForeground(0, QtGui.QBrush(QtGui.QColor("#8f98a5")))
            item.setToolTip(0, "Click to show this study.")
            if self.sessions.index(session) < self.sessions.index(self._session):
                tree.addTopLevelItem(item)
            else:
                others_after.append(item)
        root_text = f"{_KIND_SHORT[study.kind]} · {study.name}" if several else study.name
        root = add(None, root_text, ("study", None), icon=_KIND_ICON[study.kind] if several else "fa5s.clipboard-list")
        if several:
            font = root.font(0)
            font.setBold(True)
            root.setFont(0, font)
        if study.single_part:
            label = "Design Space" if study.kind == "topopt" else "Part"
            for part in study.parts:
                text = part.name if part.name.strip().lower() == label.lower() else f"{label}: {part.name}"
                add(root, text, ("part", part), icon="fa5s.cube")
            if not study.parts:
                add(root, f"{label} (missing)", ("study", None), warn=True, icon="fa5s.cube")
        else:
            parts = add(root, "Parts", ("parts", None), icon="fa5s.cubes")
            for part in study.parts:
                hidden = part.name in self._session.hidden_geometry_parts
                label = f"{part.name} (hidden)" if hidden else part.name
                add(parts, label, ("part", part), icon="fa5s.eye-slash" if hidden else "fa5s.cube")
        if self._has_connections():
            add(root, self._connections_label(), ("connections", None), icon="fa5s.link")
        if study.uses_mesh:
            mesh = study.mesh
            text = f"Mesh · {mesh.get_property('mesh_type')} {mesh.get_property('element_size'):g} mm"
            add(root, text, ("mesh", None), icon="fa5s.th")
        if study.kind in {"fea", "shape_opt", "size_opt"} or study.selection_sets:
            group = add(root, "Selection Sets", ("selection_sets", None), icon="fa5s.object-group")
            for name in study.selection_sets:
                add(group, name, ("selection_set", name))
        if study.uses_supports:
            group = add(root, "Supports", ("supports", None), icon="fa5s.anchor")
            for support in study.supports:
                item = add(group, self._condition_label(support), ("support", support),
                           warn=self._needs_pick(support))
                if not support.is_enabled():
                    item.setForeground(0, QtGui.QBrush(QtGui.QColor("#6f7884")))
        if study.uses_loads and (not modal or study.solver.get_property("prestressed_modal")):
            group = add(root, "Loads", ("loads", None), icon="fa5s.arrow-down")
            for load in study.loads:
                item = add(group, self._condition_label(load), ("load", load), warn=self._needs_pick(load))
                if not load.is_enabled():
                    item.setForeground(0, QtGui.QBrush(QtGui.QColor("#6f7884")))
        if study.impact is not None:
            add(root, "Impact", ("impact", study.impact), warn=self._needs_pick(study.impact),
                icon="fa5s.car-crash")
        if study.kind in {"fea", "topopt", "shape_opt", "size_opt"} and not modal:
            count = len(study.load_cases)
            add(root, f"Load Cases ({count})" if count else "Load Cases", ("load_cases", None),
                icon="fa5s.layer-group")
        solver_label = {
            "fea": "Solver",
            "crash": "Solver",
            "topopt": "Optimization",
            "shape_opt": "Optimization",
            "size_opt": "Optimization",
            "lattice": "Lattice",
        }[study.kind]
        add(root, solver_label, ("solver", None), icon="fa5s.cogs")
        results_label, geometry_warning = self._results_outline_status()
        add(root, results_label, ("results", None), warn=geometry_warning, icon="fa5s.chart-bar")
        tree.addTopLevelItems(others_after)
        tree.expandAll()
        if selected is None:
            selected = root
            self._current_key = ("study", None)
        tree.setCurrentItem(selected)
        del blocker
        self._update_add_menu()
        self._refresh_setup_checks()
        self._show_page(self._current_key)

    def _has_connections(self) -> bool:
        """Whether the study joins several parts: static FEA and size or shape optimization."""
        study = self.study
        if study is None or len(study.parts) < 2 or study.kind not in {"fea", "shape_opt", "size_opt"}:
            return False
        return not (study.kind == "fea" and getattr(study.solver, "is_modal", False))

    def _connections_label(self) -> str:
        solver = self.study.solver
        kind = str(solver.get_property("assembly_connection") or "")
        kind = kind.replace("Automatic ", "").replace(" (Disconnected)", "")
        pairs = len(solver.get_property("contact_pairs") or [])
        text = f"Connections · {kind}" if kind else "Connections"
        return f"{text} + {pairs} pair{'s' if pairs != 1 else ''}" if pairs else text

    @staticmethod
    def _condition_label(condition) -> str:
        detail = condition.type_name() if isinstance(condition, (SupportSettings, LoadSettings)) else ""
        name = condition.name()
        # A default name already says the type ("Force 2", "Fixed Support").
        if detail and not condition.has_default_name():
            name = f"{name} · {detail}"
        if not condition.is_enabled():
            name += " (suppressed)"
        return name

    @staticmethod
    def _needs_pick(condition) -> bool:
        needs = getattr(condition, "needs_selection", lambda: True)()
        selection = condition.selection
        return bool(needs and not selection.is_condition()
                    and str(selection.get_property("selector_type")) == "Picked"
                    and not selection.picked_indices())

    def _update_add_menu(self) -> None:
        menu = self.add_menu
        menu.clear()
        study = self.study
        if study is None:
            self.add_button.setEnabled(False)
            return
        if not study.single_part:
            menu.addAction("Part", self.add_part)
        if study.uses_supports:
            menu.addAction("Support", self.add_support)
            menu.addAction("Support without Face…", lambda: self._add_condition_without_face("support"))
        modal = (study.kind == "fea" and getattr(study.solver, "is_modal", False)
                 and not study.solver.get_property("prestressed_modal"))
        if study.uses_loads and not modal:
            menu.addAction("Load", self.add_load)
            menu.addAction("Load without Face…", lambda: self._add_condition_without_face("load"))
        menu.addSeparator()
        self._add_study_actions(menu, self._session)
        self.add_button.setEnabled(True)

    def _add_study_actions(self, menu: QtWidgets.QMenu, source: _Session | None) -> None:
        """Project actions: studies derived from *source*, new and existing studies."""
        derived = menu.addMenu("Study from This")
        for kind, title in STUDY_KINDS.items():
            derived.addAction(f"{title} Study", lambda k=kind: self.derive_study(k, source))
        new = menu.addMenu("New Study in Project")
        for kind, title in STUDY_KINDS.items():
            new.addAction(f"{title} Study", lambda k=kind: self.new_study_in_project(k))
        menu.addAction("Existing Study…", self.add_existing_study)

    def _tree_menu(self, point: QtCore.QPoint) -> None:
        item = self.tree.itemAt(point)
        if item is None or self.study is None:
            return
        kind, obj = item.data(0, QtCore.Qt.UserRole)
        menu = QtWidgets.QMenu(self.tree)
        if kind in {"study", "session"}:
            session = obj if kind == "session" else self._session
            if kind == "session":
                menu.addAction("Show", lambda: self.switch_study(session))
            self._add_study_actions(menu, session)
            menu.addSeparator()
            if len(self.sessions) > 1:
                menu.addAction("Remove from Project", lambda: self.remove_from_project(session))
            menu.addAction("Save Project…", self.save_project_file)
        elif kind == "parts":
            menu.addAction("Add Part", self.add_part)
        elif kind == "supports":
            menu.addAction("Add Support", self.add_support)
        elif kind == "loads":
            menu.addAction("Add Load", self.add_load)
        elif kind in {"support", "load"}:
            menu.addAction("Rename…", lambda: self._rename_condition_dialog(obj))
            menu.addAction("Duplicate", lambda: self.duplicate_condition(obj))
            menu.addAction("Unsuppress" if not obj.is_enabled() else "Suppress",
                           lambda: self.set_condition_suppressed(obj, obj.is_enabled()))
            menu.addSeparator()
            menu.addAction("Delete", lambda: self.remove_item(obj))
        elif kind == "part":
            hidden = obj.name in self._session.hidden_geometry_parts
            menu.addAction("Show Part" if hidden else "Hide Part", lambda: self._set_part_visible(obj, hidden))
            menu.addAction("Isolate Part", lambda: self._isolate_geometry_part(obj))
            menu.addAction("Show All Parts", self._show_all_geometry_parts)
            if not self.study.single_part and len(self.study.parts) > 1:
                menu.addSeparator()
                menu.addAction("Delete", lambda: self.remove_item(obj))
        if not menu.isEmpty():
            menu.exec(self.tree.viewport().mapToGlobal(point))

    def _on_item_changed(self, current, _previous) -> None:
        if current is None:
            return
        self._end_pick_session()
        key = current.data(0, QtCore.Qt.UserRole)
        if key and key[0] == "session":
            # Rebuilding the outline inside its own selection signal is not safe.
            QtCore.QTimer.singleShot(0, lambda session=key[1]: self.switch_study(session))
            return
        self._current_key = key
        self._show_page(key)

    def _show_page(self, key: tuple | None) -> None:
        if self.study is None or key is None:
            return
        kind, obj = key
        self.viewer._set_toolbar_widget_visible(self._parts_button, kind != "results" and bool(self.study.parts))
        self.viewer.set_fea_result_display(self.study.kind in {"fea", "shape_opt", "size_opt"} and kind == "results"
                                           and self.result is not None)
        if kind == "solver" and self.study.kind in {"topopt", "lattice"}:
            self.topopt_title.setText("Optimization" if self.study.kind == "topopt" else "Lattice Infill")
            self._prepare_topopt_panel()
            self.editor_stack.setCurrentWidget(self.topopt_scroll)
            self._show_topopt_view()
            return
        if kind == "results":
            self._show_results_column()
            return
        page = self._make_page(kind, obj)
        old = self.page_scroll.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()
        self.page_scroll.setWidget(page)
        page.align_label_columns()
        self.editor_stack.setCurrentWidget(self.page_scroll)
        page.shown()
        if kind in {"study", "parts", "mesh", "supports", "loads", "load_cases", "selection_sets", "solver",
                    "connections"}:
            picking_page = kind in {"mesh", "supports", "loads", "selection_sets"}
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
        page = pages.ResultsPage(self)
        layout.removeWidget(self.results)
        page.body.insertWidget(page.display_index, self.results)
        layout.insertWidget(0, page)
        self._results_header = page
        self.results.setVisible(self.result is not None)
        self.editor_stack.setCurrentWidget(self.results_scroll)
        if self.result is None:
            self.show_all_parts()
        else:
            self.show_case(self.active_case)

    def _make_page(self, kind: str, obj) -> pages.Page:
        if kind == "part":
            return pages.PartPage(self, obj)
        if kind == "mesh":
            return pages.MeshPage(self)
        if kind in {"support", "load", "impact"}:
            return pages.ConditionPage(self, obj)
        if kind == "load_cases":
            return pages.LoadCasesPage(self)
        if kind == "selection_set":
            return pages.SelectionSetPage(self, obj)
        if kind == "solver":
            return pages.SolverPage(self)
        if kind == "connections":
            return pages.ConnectionsPage(self)
        collections = {
            "supports": ("Supports", "Add Support", self.add_support),
            "loads": ("Loads", "Add Load", self.add_load),
            "parts": ("Parts", "Add Part", self.add_part),
            "selection_sets": ("Selection Sets", "Add Selection Set…", self.add_selection_set),
        }
        if kind in collections:
            title, label, action = collections[kind]
            page = pages.Page(self, title)
            add = QtWidgets.QPushButton(label)
            add.clicked.connect(action)
            page.body.addWidget(add)
            return page
        return pages.StudyPage(self)

    def refresh_current_page(self) -> None:
        self._show_page(self._current_key)

    def _select(self, key: tuple, *, keep_placement: bool = False) -> None:
        if not keep_placement:
            self._end_condition_placement()
        self._current_key = key
        self.refresh_outline()

    # -- adding and removing items --------------------------------------------
    def add_part(self) -> None:
        study = self.study
        try:
            part = study.add_part("Part")
        except StudyError as exc:
            QtWidgets.QMessageBox.information(self, "Add Part", str(exc))
            return
        self.mark_dirty("parts")
        self._select(("part", part))

    def add_support(self) -> None:
        self._start_condition_placement("support")

    def add_load(self) -> None:
        self._start_condition_placement("load")

    def add_selection_set(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, "Add Selection Set", "Name")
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
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename Selection Set", "Name", text=old)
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
            QtWidgets.QMessageBox.information(self, "Selection Set in Use",
                "Remove this selection set from connections, protected faces, or response limits before deleting it.")
            return
        del study.selection_sets[name]
        self.mark_dirty("selection_sets")
        self._select(("selection_sets", None))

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
        if self.study.kind == "fea" and (
            self.study.mesh.get_property("mesh_type") == "Beam"
            or (self.study.mesh.get_property("mesh_type") == "Shell" and kind == "support")
        ):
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
                self.statusBar().showMessage("Show a part with pickable faces first.", 8000)
                return
            self.statusBar().clearMessage()
            self.viewer.enable_face_placement(f"Add {kind.title()}")

        self._prepare_selection_view(ready)

    def _place_condition_on_face(self, face_index: int) -> None:
        if self._selection_part_picker is not None and self.viewer.face_placement_active:
            editor, ownership = self._selection_part_picker
            part = ownership.get(face_index)
            if part is not None:
                self._end_condition_placement()
                editor.select_part(part)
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

    def _create_condition(self, kind: str, part: Part | None, face_index: int | None = None) -> None:
        study = self.study
        if kind == "support":
            conditions, settings, default_name = study.supports, SupportSettings, "Fixed Support"
        else:
            conditions, settings, default_name = study.loads, LoadSettings, "Force"
        condition = settings(study.unique_name(default_name, (item.name() for item in conditions)))
        condition.selection.set_property("part", part.name if part is not None else "")
        if study.kind == "fea" and face_index is None:
            family = study.mesh.get_property("mesh_type")
            if family == "Beam" or (family == "Shell" and kind == "support"):
                condition.selection.set_property("entity_type", "Vertex" if family == "Beam" else "Edge")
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
        if isinstance(condition, SupportSettings):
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
        part.refinement.set_property("part", name)
        self._set_modified()
        self.refresh_outline()

    def _rename_condition_dialog(self, condition) -> None:
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename", "Name:", text=condition.name())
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
        siblings = study.loads if isinstance(condition, LoadSettings) else study.supports
        name = study.unique_name(name, (c.name() for c in siblings if c is not condition))
        if isinstance(condition, LoadSettings):
            for case in study.load_cases:
                case.loads = [name if n == condition.name() else n for n in case.loads]
        condition.set_name(name)
        self._set_modified()
        self.refresh_outline()

    # -- changes ----------------------------------------------------------------
    def mark_dirty(self, what: str, part: Part | None = None) -> None:
        """A setting changed: the shown result no longer matches the study."""
        if what not in {"display"}:
            self._last_render_data = None
        if self.result is not None and what not in {"display"}:
            self._close_crash_curves()
            self.result = None
            self.active_case = None
            self.results.clear_results()
            self.results.setVisible(False)
            self.viewer.set_hidden_result_parts((), rerender=False)
            if self.study is not None and self.study.kind in {"topopt", "lattice"}:
                self.study.solver._last_result = None
        self._set_modified()
        if what in {"geometry", "parts"} and self.study is not None:
            if self.study.kind in {"topopt", "lattice"}:
                self.study.solver.inputs = {}
            if what == "geometry" and part is not None:
                self._schedule_preview(part)
        # "analysis": the analysis type changed which conditions take part.
        if what in {"condition", "selection", "mesh", "parts", "geometry", "load_cases", "analysis"}:
            self._overlay = None
            self._overlay_revision += 1
            QtCore.QTimer.singleShot(0, self._push_overlay)
        if what in {"condition", "selection", "mesh", "parts", "geometry", "solver", "load_cases", "analysis"}:
            QtCore.QTimer.singleShot(0, self._refresh_outline_labels)

    def _refresh_setup_checks(self) -> None:
        issues = self.study.issues() if self.study is not None and self.study.kind in {"fea", "shape_opt", "size_opt"} else []
        self.setup_checks.setVisible(bool(issues))
        if issues:
            count = len(issues)
            self.setup_checks.setText(f'<a href="study">{count} setup {"issue" if count == 1 else "issues"}</a>')
            self.setup_checks.setToolTip(issues[0])

    def open_setup_issue(self, issue: str) -> None:
        """Show the editor most directly related to a study check."""
        study = self.study
        for kind, conditions in (("support", study.supports), ("load", study.loads)):
            for condition in conditions:
                if issue.startswith(f"{condition.name()}:"):
                    self._select((kind, condition))
                    return
        if issue.startswith("Add a part"):
            target = "parts"
        elif issue.startswith("Add a support"):
            target = "supports"
        elif issue.startswith(("Add a load", "Add at least one load")):
            target = "loads"
        elif issue.startswith("Load case"):
            target = "load_cases"
        elif issue.startswith("Connections:") and self._has_connections():
            target = "connections"
        elif issue.startswith(("Connections:", "Solver:", "Modal", "Optimization:")):
            target = "solver"
        elif issue.startswith("Mesh"):
            target = "mesh"
        else:
            part = next((p for p in study.parts if issue.startswith(f"{p.name}:")), None)
            if part is not None:
                self._select(("part", part))
            return
        self._select((target, None))

    def _results_outline_status(self) -> tuple[str, bool]:
        if self.result is None:
            return "Results", False
        primary = self.result.primary or {}
        gate = primary.get("quality_gate") or {}
        if self.study.kind == "lattice" and gate.get("failed_checks"):
            return "Results · Review", True
        if any((case.get("tie_diagnostics") or {}).get("missed_node_count")
               for case in self.result.results.values()):
            return "Results · Review interfaces", True
        verification = primary.get("cad_verification") or {}
        if verification and verification.get("status") != "Passed":
            return "Results · Review verification", True
        if self.study.kind in {"shape_opt", "size_opt"}:
            opt = primary.get("shape_opt") or {}
            if opt and (not opt.get("feasible", True) or opt.get("valid_evaluations") == 0):
                return "Results · Review", True
            status = (opt.get("verification") or {}).get("status")
            if status == "Passed":
                return "Results · STEP verified", False
            if status in {"Failed", "Setup changed", "Review scopes"}:
                return "Results · Review verification", True
            if opt:
                return "Results · Candidate", False
        return "Results ✓", False

    def _refresh_outline_labels(self) -> None:
        """Update item texts and warnings without rebuilding the page."""
        study = self.study
        if study is None:
            return
        self._refresh_setup_checks()
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while iterator.value() is not None:
            item = iterator.value()
            kind, obj = item.data(0, QtCore.Qt.UserRole)
            warn = None
            if kind in {"support", "load"}:
                item.setText(0, self._condition_label(obj))
                warn = self._needs_pick(obj)
            elif kind == "impact":
                warn = self._needs_pick(obj)
            elif kind == "mesh":
                mesh = study.mesh
                item.setText(0, f"Mesh · {mesh.get_property('mesh_type')} {mesh.get_property('element_size'):g} mm")
            elif kind == "load_cases":
                count = len(study.load_cases)
                item.setText(0, f"Load Cases ({count})" if count else "Load Cases")
            elif kind == "connections":
                item.setText(0, self._connections_label())
            elif kind == "results":
                label, warn = self._results_outline_status()
                item.setText(0, label)
            if warn is not None:
                if warn:
                    item.setForeground(0, QtGui.QBrush(QtGui.QColor("#ffb35c")))
                else:
                    item.setData(0, QtCore.Qt.ForegroundRole, None)
                if kind == "impact":
                    item.setIcon(0, _icon("fa5s.car-crash", "#ffb35c" if warn else "#9aa4b2"))
            iterator += 1

    def apply_display_settings(self) -> None:
        """Re-show the result with the current display settings (no new solve)."""
        self._set_modified()
        if self.result is None:
            return
        self.show_case(self.active_case)
        if self.study.kind in {"fea", "shape_opt", "size_opt"}:
            try:
                self.viewer.set_deformation_scale(str(self.study.solver.get_property("deformation_scale")))
            except Exception:
                logger.debug("Could not apply the deformation scale.", exc_info=True)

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
    # Geometry, mesh and picking
    # ======================================================================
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
            self.statusBar().showMessage(message, 10000)
            self.timeline.add_event(message)

        def cleanup():
            self._task = None
            self._clear_progress()
            self._update_actions()
            worker.deleteLater()
            QtCore.QTimer.singleShot(0, self._next_task)

        worker.succeeded.connect(finished_ok, QtCore.Qt.QueuedConnection)
        worker.failed.connect(failed, QtCore.Qt.QueuedConnection)
        worker.finished.connect(cleanup, QtCore.Qt.QueuedConnection)
        worker.start()
        self._update_actions()

    def _schedule_preview(self, part: Part) -> None:
        timer = getattr(self, "_preview_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            self._preview_timer = timer
            timer.timeout.connect(lambda: self.preview_part(self._pending_preview_part))
        self._pending_preview_part = part
        timer.start(400)

    @staticmethod
    def _pre_tessellate_cad(shape) -> None:
        """Compute display tessellation off the GUI thread so render_shape stays fast."""
        if shape is None or not is_cad_shape(shape):
            return
        try:
            topo_shape = shape.toCompound() if hasattr(shape, "toCompound") else (
                shape.val() if hasattr(shape, "val") else shape
            )
            if getattr(topo_shape, "_pylcss_display_mesh", None) is not None:
                return
            if not hasattr(topo_shape, "Faces"):
                return
            occ_faces = topo_shape.Faces()
            if not occ_faces:
                return
            from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import (
                tessellate_cad_absolute,
            )
            box = topo_shape.BoundingBox()
            diagonal = (box.xlen ** 2 + box.ylen ** 2 + box.zlen ** 2) ** 0.5
            verts, tris, ranges = tessellate_cad_absolute(
                topo_shape, max(1e-4, min(0.1, diagonal * 1e-3)), 0.5, return_face_ranges=True,
            )
            if len(ranges) == len(occ_faces):
                cached = {
                    "vertices": np.ascontiguousarray(verts, dtype=np.float64),
                    "faces": np.ascontiguousarray(tris, dtype=np.int64),
                    "face_ranges": tuple(ranges),
                }
                topo_shape._pylcss_display_mesh = cached
                if shape is not topo_shape:
                    shape._pylcss_display_mesh = cached
        except Exception:
            logger.debug("Optional background CAD pre-tessellation skipped.", exc_info=True)

    def _build_part_isolated(
        self,
        part: Part,
        *,
        split_solids: bool = False,
        remap_specs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build (and optionally split + pre-tessellate) *part* off the GUI GIL.

        CAD File imports run inside an isolated worker subprocess on another CPU
        core (below-normal priority) so OpenCASCADE parsing and tessellation
        cannot stall the Qt event loop.
        """
        mesh_settings = self._shape_mesh_settings(part)
        if part.geometry.source == "CAD File":
            from pylcss.cae.user_interface.cad.execution_workers import run_cad_import_job

            def _cancelled() -> bool:
                return self._task is not None and self._task.isInterruptionRequested()

            payload = run_cad_import_job(
                part.geometry.values(),
                part.geometry._project_dir,
                split_solids=split_solids,
                remap_specs=remap_specs,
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
        self._pre_tessellate_cad(built)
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

        self._run_task(task, done, "Building geometry")

    def _geometry_ready(self) -> None:
        """Give the TopOpt panel its design domain for mesh estimates and face picking."""
        study = self.study
        if study is None or study.kind not in {"topopt", "lattice"} or not study.parts:
            return
        if study.solver.inputs.get("design_domain") is None:
            shape = self._cached_shape(study.part())
            if shape is not None:
                study.solver.inputs = {"design_domain": shape}

    def design_domain(self):
        study = self.study
        if study is None or not study.parts:
            return None
        return self._cached_shape(study.part())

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
        """Apply a worker-computed multi-solid split on the GUI thread (no OCCT work)."""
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
        created = study.apply_multibody_split(
            part,
            solid_count,
            body_names=payload.get("body_names"),
            remapped=payload.get("remapped"),
        )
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

        source_label = resolved.name if resolved is not None else old_name
        note = f"Split {source_label} into {len(created)} separate parts."
        self.timeline.add_event(note)
        self.statusBar().showMessage(note, 8000)
        self.mark_dirty("parts")
        self._select(("parts", None))
        return created

    def split_multibody_part(
        self,
        part: Part,
        shape: Any,
        *,
        body_names: list[str] | None = None,
        only_if_unreferenced: bool = False,
    ) -> list[Part]:
        """Split a multi-solid CAD *part* into one Part per solid body."""
        study = self.study
        if study is None or study.single_part or part not in study.parts:
            return []
        if only_if_unreferenced and self._part_has_picked_conditions(part):
            return []
        old_name = part.name
        resolved = part.geometry.resolved_path()
        created = study.split_multibody_part(part, shape, body_names=body_names)
        if not created:
            return []

        source_label = resolved.name if resolved is not None else old_name
        note = f"Split {source_label} into {len(created)} separate parts."
        self.timeline.add_event(note)
        self.statusBar().showMessage(note, 8000)
        self.mark_dirty("parts")
        self._select(("parts", None))
        return created

    def split_part_into_bodies(self, part: Part) -> None:
        """Split *part* on user request inside the isolated CAD worker process."""
        if self.study is None or self.study.single_part or part not in self.study.parts:
            return
        remap_specs = self.study.multibody_remap_specs(part)

        def task():
            return self._build_part_isolated(part, split_solids=True, remap_specs=remap_specs)

        def done(payload):
            if payload.get("split"):
                self.apply_multibody_split_payload(part, payload, only_if_unreferenced=False)

        self._run_task(task, done, f"Splitting {part.name}")

    def _refresh_part_page_split_button(self, part: Part) -> None:
        page = self.page_scroll.widget()
        if isinstance(page, pages.PartPage) and page.part is part:
            page.refresh_split_bodies_button()

    def preview_optimization_bound(self, variable: dict, bound: str, feedback) -> None:
        """Preview a single bound using a scratch copy of the active study."""
        study = self.study
        if study is None or self._execution_is_active():
            return
        from pylcss.cae.studies.shape_optimization import preview_design_variable

        model = Study.from_dict(study.to_dict(), study.project_dir)
        cache = self.cache.fork()
        value = float(variable[bound])
        allowed = variable.get("allowed_values")
        if allowed:
            try:
                sizes = [float(item.strip()) for item in allowed.split(",")]
                value = (min if bound == "min" else max)(sizes)
            except ValueError:
                feedback("Enter comma-separated numeric values before previewing.")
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
                self._render_object(self._combine_meshes_for_preview(payload["meshes"]))
            elif payload.get("shapes"):
                self._render_object(_compound(payload["shapes"]))
            message = f"{label} · {payload['message']}"
            feedback(message)
            self.statusBar().showMessage(message, 15000)

        self._end_pick_session()
        self._run_task(task, done, f"Previewing {label}")

    def preview_part(self, part: Part, force: bool = False) -> None:
        if self.study is None or part not in self.study.parts or self._execution_is_active():
            return
        if part.name in self._session.hidden_geometry_parts:
            self.statusBar().showMessage(f"{part.name} is hidden. Show it from the Parts menu.", 6000)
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
            self._refresh_part_page_split_button(part)
            self._render_object(shape, part_name=part.name)
            return

        def done(payload):
            if payload.get("split"):
                if self.apply_multibody_split_payload(part, payload, only_if_unreferenced=True):
                    return
            value = payload.get("shape")
            self._refresh_part_page_split_button(part)
            if (value is not None and part.name not in self._session.hidden_geometry_parts
                    and (self._current_key == ("part", part) or force)):
                self._render_object(value, part_name=part.name)

        def build():
            return self._build_part_isolated(part, split_solids=can_auto_split)

        self._run_task(build, done, f"Building {part.name}")

    def _visible_geometry_parts(self):
        return [part for part in self.study.parts if part.name not in self._session.hidden_geometry_parts]

    def _populate_parts_menu(self) -> None:
        self._parts_menu.clear()
        if self.study is None:
            return
        self._parts_menu.addAction("Show All Parts", self._show_all_geometry_parts)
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
        candidates = _viewer_entities(self.viewer, entity)
        if not candidates or not self._shows_selectable_geometry():
            return {}
        displayed = self._condition_target_part()
        if displayed and displayed.geometry.is_mesh_source():
            return {
                index: (displayed.name, int(item.get("stored_index", index)))
                for index, item in enumerate(candidates) if isinstance(item, dict)
            }
        parts = [displayed] if displayed else self._visible_geometry_parts()
        by_shape: dict[int, list[tuple[Any, str, int]]] = {}
        for part in parts:
            shape = self._cached_shape(part)
            if is_cad_shape(shape):
                for i, subshape in enumerate(_part_entities(shape, entity)):
                    by_shape.setdefault(subshape.hashCode(), []).append((subshape, part.name, i))
        owners = {}
        for i, candidate in enumerate(candidates):
            if isinstance(candidate, dict):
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
            if not include_conditions and self._current_key[0] in {"support", "load", "impact", "selection_set"}:
                return
            self._render_geometry_parts(parts)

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
        else:
            self.viewer.render_shape(obj)
        self._last_rendered_geom = obj
        if not (isinstance(obj, dict) and obj.get("type") == "topopt_voxel"):
            self.viewer.render_non_design_layers([])
        self._push_overlay()

    # -- support / load symbols -------------------------------------------------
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
        if self.study.kind in {"fea", "shape_opt", "size_opt"} and isinstance(result, dict):
            if result.get("is_envelope"):
                load_faces, load_vectors = [], []
            elif result.get("load_case"):
                from .overlay import load_entry_for_case

                case = next((c for c in self.study.load_case_list() if c.name == result["load_case"]), None)
                if case is not None:
                    load_faces = [scoped for entry in load_faces if (scoped := load_entry_for_case(entry, case))]
                    load_vectors = [scoped for entry in load_vectors if (scoped := load_entry_for_case(entry, case))]
        load_faces = [
            entry["face"] if isinstance(entry, dict) and set(entry).issubset({"face", "part", "load_name", "load_case"})
            else entry for entry in load_faces
        ]
        args = dict(constraint_faces=constraints or None,
                    load_faces=load_faces or None,
                    load_vectors=load_vectors or None)
        try:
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
            self._push_overlay()

        def task():
            try:
                return collect_overlay(study, self.cache)
            except Exception:
                self._overlay_pending = False
                raise

        self._run_task(task, done, "Drawing supports and loads")

    # The TopOpt result tools call the workbench by these names.
    _render_result_in_viewer = _render_object

    @staticmethod
    def _format_mesh_summary(meshes: list[tuple[str, Any]]) -> str:
        counts = []
        for name, mesh in meshes:
            elements = int(getattr(getattr(mesh, "t", None), "shape", (0, 0))[1]) if hasattr(mesh, "t") else 0
            nodes = int(getattr(getattr(mesh, "p", None), "shape", (0, 0))[1]) if hasattr(mesh, "p") else 0
            quality = getattr(mesh, "quality_report", None) or {}
            if quality.get("shell_quad_count"):
                share = float(quality.get("shell_triangle_share", 0.0))
                lines = [
                    f"{name}: {nodes:,} nodes, {int(quality['shell_element_count']):,} shells "
                    f"({int(quality['shell_quad_count']):,} quads, "
                    f"{int(quality['shell_triangle_count']):,} triangles = {share:.1%})"
                ]
                if share > 0.05:
                    lines.append("Triangle share is above the usual 5 % crash-mesh limit.")
            else:
                lines = [f"{name}: {nodes:,} nodes, {elements:,} elements"]
            if "min_mean_ratio" in quality:
                # Mean-ratio shape quality: 1 for a regular element, 0 for a flat one.
                # Quads are rated on the two triangles they split into.
                label = "Triangle-split quality" if quality.get("shell_quad_count") else "Element quality"
                lines.append(
                    f"{label} (1 = ideal): minimum {quality['min_mean_ratio']:.2f}, "
                    f"5th percentile {quality['p05_mean_ratio']:.2f}, "
                    f"average {quality['mean_mean_ratio']:.2f}"
                )
                shape = f"Largest edge ratio {quality['max_edge_ratio']:.3g}"
                if "min_jacobian_ratio_bound" in quality:
                    shape += f" · Jacobian ratio ≥ {quality['min_jacobian_ratio_bound']:.3g}"
                lines.append(shape)
            if "min_quad_jacobian_ratio" in quality:
                lines.append(
                    f"Quads: Jacobian ratio ≥ {quality['min_quad_jacobian_ratio']:.2f}, "
                    f"warpage ≤ {quality['max_quad_warpage_deg']:.1f}°, corner angles "
                    f"{quality['min_quad_angle_deg']:.0f}–{quality['max_quad_angle_deg']:.0f}°"
                )
            if quality.get("assessment"):
                lines.append(str(quality["assessment"]))
            if getattr(mesh, "midsurface_thickness_mm", 0.0):
                sheets = int(getattr(mesh, "midsurface_sheet_count", 1) or 1)
                lines.append(
                    f"Midsurface of a {mesh.midsurface_thickness_mm:.3g} mm wall"
                    + (f" ({sheets} separate sheets)" if sheets > 1 else "")
                    + f"; area × thickness is {mesh.midsurface_mass_ratio:.1%} of the solid volume"
                )
            elif getattr(mesh, "shell_outer_skin", False):
                lines.append("Outer skin of the solid: a closed hollow shell on every face.")
            elif getattr(mesh, "shell_source_solid_volume_mm3", 0.0):
                reason = getattr(mesh, "midsurface_refusal", None)
                lines.append("Warning: this shell mesh is the outer skin of the solid (a closed "
                             "hollow shell), not a midsurface."
                             + (f" No midsurface: {reason}" if reason else ""))
            counts.append("\n".join(lines))
        return "\n\n".join(counts)

    def cached_mesh_summary(self) -> str:
        """Return stats for already-cached meshes so MeshPage preserves status."""
        study = self.study
        if study is None or not study.parts:
            return ""
        cached = []
        for part in study.parts:
            mesh = self.cache.peek_mesh(part, study.mesh, controls=part_mesh_controls(study, part))
            if mesh is not None:
                cached.append((part.name, mesh))
        return self._format_mesh_summary(cached)

    @staticmethod
    def _combine_meshes_for_preview(meshes: list[tuple[str, Any]]) -> Any:
        if len(meshes) == 1:
            return meshes[0][1]
        from pylcss.cae.solver_backends.calculix_assembly import CombinedMesh
        from pylcss.cae.solver_backends.mesh import tet10_connectivity

        point_blocks = []
        cell_blocks = []
        offset = 0
        expected_rows = None
        for _name, mesh in meshes:
            if not (hasattr(mesh, "p") and hasattr(mesh, "t")):
                return meshes[0][1]
            pts = np.asarray(mesh.p, dtype=float)
            quad = tet10_connectivity(mesh)
            conn = np.asarray(quad if quad is not None else mesh.t, dtype=int)
            if pts.ndim != 2 or pts.shape[0] != 3 or conn.ndim != 2:
                return meshes[0][1]
            if expected_rows is None:
                expected_rows = conn.shape[0]
            elif conn.shape[0] != expected_rows:
                return meshes[0][1]
            point_blocks.append(pts)
            cell_blocks.append(conn + offset)
            offset += pts.shape[1]
        return CombinedMesh(np.hstack(point_blocks), np.hstack(cell_blocks))

    def generate_mesh(self, *, highlight_worst: bool = False) -> None:
        study = self.study
        if study is None or not study.parts:
            return
        flush_pending_edits(self)
        mesh_settings = study.mesh

        def task():
            active = lambda: (self._task is not None and self._task.isInterruptionRequested())
            return [
                (part.name, self.cache.mesh(
                    part, mesh_settings, controls=part_mesh_controls(study, part), cancel_callback=active,
                ))
                for part in study.parts
            ]

        def done(meshes):
            self.mesh_status_changed.emit(self._format_mesh_summary(meshes))
            visible_meshes = [(name, mesh) for name, mesh in meshes if name not in self._session.hidden_geometry_parts]
            if visible_meshes:
                display_mesh = self._combine_meshes_for_preview(visible_meshes)
                self._render_object({"type": "mesh", "mesh": display_mesh}, part_name=None)
                if highlight_worst:
                    layers = []
                    faces = np.array(((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)))
                    for _name, mesh in visible_meshes:
                        worst = (getattr(mesh, "quality_report", None) or {}).get("worst_element_indices", [])
                        corners = np.asarray(mesh.t)[:4, worst].T
                        if corners.shape[1] == 4 and len(corners):
                            layers.append({"vertices": mesh.p.T, "triangles": corners[:, faces].reshape(-1, 3)})
                        elif corners.shape[1] == 3 and len(corners):
                            layers.append({"vertices": mesh.p.T, "triangles": corners})
                    self.viewer.render_non_design_layers(layers)
            self.statusBar().showMessage("Mesh generated.", 6000)

        self._run_task(task, done, "Meshing")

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
            self.selection_resolved.emit(selection, -1, "", f"Show {part.name} from the Parts menu to inspect it.")
            return
        mesh_settings = self._shape_mesh_settings(part)
        pages_with_selection = {"support", "load", "impact", "mesh", "selection_set"}
        if include_solver:
            pages_with_selection.add("solver")

        def highlight(shape):
            if (self.study is not study or self._current_key is None
                    or self._current_key[0] not in pages_with_selection
                    or str(selection.get_property("part") or "") != part_name
                    or part.name in self._session.hidden_geometry_parts):
                return
            kind, condition = self._current_key
            if kind in {"support", "load", "impact"} and condition.selection is not selection:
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
            self._run_task(lambda: self.cache.shape(part, mesh_settings), highlight, f"Building {part.name}")

    def pick_selection_part(self, editor) -> None:
        """Pick the owner of the selection by clicking a visible assembly face."""
        self._end_pick_session()
        parts = self._visible_geometry_parts()
        ownership: dict[int, str] = {}
        request = (editor, ownership)
        self._selection_part_picker = request

        def ready():
            if self._selection_part_picker is not request:
                return
            shapes = {part.name: self._cached_shape(part) for part in parts}
            shapes = {name: shape for name, shape in shapes.items() if is_cad_shape(shape)}
            if not shapes:
                self._end_condition_placement()
                self.statusBar().showMessage("No visible CAD parts with pickable faces.", 6000)
                return
            if not self._shows_selectable_geometry() or self._displayed_part_name:
                self._render_geometry_parts(parts)
            ownership.update((index, name) for index, (name, _) in self._viewport_entity_owners("Face").items())
            if ownership:
                self.viewer.enable_face_placement("Choose Part · Click a face")
            else:
                self._end_condition_placement()
                self.statusBar().showMessage("Choose the part from the Part field for line geometry.", 6000)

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
        faces = _part_entities(shape, "Face")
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
            self.selection_resolved.emit(selection, -1, "", "Choose a part or select geometry in the viewer.")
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
            mesh_items = [item for item in (payload.get("entities") or [])
                          if isinstance(item, dict) and item.get("mesh_selection")]                 if isinstance(payload, dict) else []
            if mesh_items or (isinstance(payload, dict) and payload.get("mesh_selection")):
                # A mesh part is selected by its nodes; the symbols show the region.
                nodes = int(payload.get("node_count") or 0) or sum(
                    int(item.get("node_count") or 0) for item in mesh_items)
                show([])
                self.selection_resolved.emit(selection, nodes, "mesh node", "")
                return
            indices = _entity_indices(self.viewer, payload, entity)
            count = len(payload.get("entities") or [])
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
        if not editor.allow_change_part:
            ownership = {index: pair for index, pair in ownership.items() if pair[0] == part_name}
        if not ownership:
            self.statusBar().showMessage(f"Show the geometry you want to select {entity.lower()}s on.", 8000)
            return

        if entity == "Edge":
            signal = viewer.edge_picked
            ok = viewer.enable_edge_picking_mode(multi_select=True)
        elif entity == "Vertex":
            signal = viewer.vertex_picked
            ok = viewer.enable_vertex_picking_mode(multi_select=True)
        else:
            signal = viewer.face_picked
            viewer.enable_picking_mode(multi_select=True)
            ok = True
        if not ok:
            QtWidgets.QMessageBox.information(
                self, "Pick", f"The displayed geometry has no pickable {entity.lower()}s."
            )
            return
        by_identity = {id(item): ownership[index] for index, item in enumerate(_viewer_entities(viewer, entity))
                       if index in ownership}

        def done(picked):
            self._end_pick_session()
            matched = [by_identity[id(item)] for item in picked if id(item) in by_identity]
            name = matched[-1][0] if matched else part_name
            indices = [local for owner, local in matched if owner == name]
            editor.set_picked(indices, part_name=name)
            self.show_selection(selection)
            self.statusBar().showMessage(f"{len(set(indices))} {entity.lower()}(s) selected.", 6000)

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
            f"Select {entity.lower()}s in the viewer. Ctrl+click adds or removes on the same part. Press Done to apply."
        )

    def finish_pick(self) -> None:
        """Confirm the open picking session (the panel's Done button)."""
        if self._pick_session is not None:
            self.viewer.finish_picking()

    def cancel_pick(self) -> None:
        self._end_pick_session()

    def _end_pick_session(self) -> None:
        if self._condition_placement is not None or self._selection_part_picker is not None:
            self._end_condition_placement()
        panel = getattr(self, "topopt_panel", None)
        nd_active = getattr(panel, "_active_pick_connections", None) if panel is not None else None
        if nd_active is not None:
            nd_viewer, nd_done, nd_cancel = nd_active
            panel._active_pick_connections = None
            for sig_name, handler in (("face_picked", nd_done), ("picking_cancelled", nd_cancel)):
                try:
                    getattr(nd_viewer, sig_name).disconnect(handler)
                except (RuntimeError, TypeError, AttributeError):
                    pass
            try:
                nd_viewer.disable_picking_mode()
            except Exception:
                logger.debug("Could not leave non-design picking mode.", exc_info=True)
        session = self._pick_session
        if session is None:
            return
        signal, done, cancel, live, editor = session
        self._pick_session = None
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

    # -- FreeCAD -------------------------------------------------------------------
    def open_in_freecad(self, part: Part) -> None:
        try:
            from pylcss.cae.design_studio.freecad_bridge.launcher import (
                FreeCadLauncher,
                prepare_document,
            )
            from pylcss.cae.design_studio.freecad_bridge.watcher import FCStdWatcher
        except ImportError as exc:
            QtWidgets.QMessageBox.warning(self, "FreeCAD", f"FreeCAD bridge unavailable: {exc}")
            return
        path = freecad_document_path(part.geometry, part.name)
        launcher, watcher = self._freecad.get(part.name, (None, None))
        if launcher is None:
            launcher = FreeCadLauncher(parent=self)
            launcher.error_occurred.connect(lambda _p, msg: self.timeline.add_event(f"FreeCAD: {msg}"))
        if not launcher.is_available():
            QtWidgets.QMessageBox.information(
                self, "FreeCAD", "FreeCAD is not installed. Run "
                "`python scripts/install_solvers.py --only freecad`."
            )
            return
        if watcher is None or str(watcher.fcstd_path) != str(path):
            if watcher is not None:
                watcher.stop()
            watcher = FCStdWatcher(path, parent=self)
            watcher.saved.connect(lambda _p, name=part.name: self._freecad_saved(name))
        self._freecad[part.name] = (launcher, watcher)

        if launcher.is_open(path):
            launcher.open(path, prepared=True, wait_for_started=False)
            self.statusBar().showMessage(f"FreeCAD is already open on {Path(path).name}.")
            return

        pending = getattr(self, "_freecad_prepare_workers", None)
        if pending is None:
            pending = self._freecad_prepare_workers = {}
        key = str(Path(path).resolve())
        existing_worker = pending.get(key)
        if existing_worker is not None and existing_worker.isRunning():
            self.statusBar().showMessage(f"Preparing {Path(path).name} for FreeCAD…")
            return

        self.statusBar().showMessage(f"Preparing {Path(path).name} for FreeCAD…")
        prep_worker = TaskWorker(lambda p=path: prepare_document(p), self)
        pending[key] = prep_worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _ready(warning_msg):
            if pending.get(key) is prep_worker:
                pending.pop(key, None)
            if warning_msg:
                self.timeline.add_event(f"FreeCAD: {warning_msg}")
            if launcher.open(path, prepared=True, wait_for_started=False):
                self.statusBar().showMessage(
                    f"Opening {Path(path).name} in FreeCAD; save there to update {part.name}."
                )

        def _failed(message):
            if pending.get(key) is prep_worker:
                pending.pop(key, None)
            self.timeline.add_event(f"FreeCAD: {message}")
            self.statusBar().showMessage(f"Could not prepare FreeCAD document: {message}", 10000)

        prep_worker.succeeded.connect(_ready, queued)
        prep_worker.failed.connect(_failed, queued)
        prep_worker.finished.connect(prep_worker.deleteLater)
        prep_worker.start()

    def _freecad_saved(self, part_name: str) -> None:
        if self.study is None:
            return
        try:
            part = self.study.part(part_name)
        except StudyError:
            return
        self.cache.clear()
        self.mark_dirty("geometry", part=part)
        self.timeline.add_event(f"FreeCAD saved: rebuilding {part_name}")

    # ======================================================================
    # Running
    # ======================================================================
    def _active_topopt_subworkers(self) -> list[Any]:
        panel = getattr(self, "topopt_panel", None)
        if panel is None:
            return []
        active = []
        for attr in (
            "_topopt_fea_worker",
            "_topopt_lattice_worker",
            "_topopt_cad_preview_worker",
            "_topopt_mesh_export_worker",
            "_topopt_step_export_worker",
        ):
            worker = getattr(panel, attr, None)
            if worker is not None and worker.isRunning():
                active.append(worker)
        return active

    def _execution_is_active(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_actions(self) -> None:
        self._update_history_actions()
        running = self._execution_is_active()
        sub_running = bool(self._active_topopt_subworkers())
        task_running = self._task is not None and self._task.isRunning()
        has_study = self.study is not None
        is_lattice = has_study and self.study.kind == "lattice"
        self.run_action.setText("Generate Lattice" if is_lattice else "Run")
        self.run_action.setEnabled(has_study and not running and not sub_running)
        self.stop_action.setEnabled(running or sub_running or task_running)
        self.save_action.setEnabled(has_study)
        if self._results_header is not None and self.editor_stack.currentWidget() is self.results_scroll and has_study:
            self._results_header.refresh_topology_actions()

    def cached_crash_impact_issue(self) -> str | None:
        """Use an available mesh to check a picked or oblique impact before Run."""
        study = self.study
        impact = study.impact if study is not None else None
        if impact is None or not impact.needs_selection() or not study.parts:
            return None
        from pylcss.cae.solver_backends.base import SolverBackendError
        from pylcss.cae.solver_backends.opencourant_impact import validate_crash_impact

        try:
            part = study.part(impact.selection.get_property("part") or None)
            mesh = self.cache.peek_mesh(part, study.mesh)
            shape = self._cached_shape(part)
            if mesh is None or shape is None:
                return None
            validate_crash_impact(mesh, impact.payload(impact.selection.resolve(shape)))
        except (StudyError, SolverBackendError) as exc:
            return str(exc)
        return None

    def run_study(self) -> None:
        study = self.study
        if study is None or self._execution_is_active():
            return
        self._end_condition_placement()
        flush_pending_edits(self)
        issues = study.issues()
        if not issues and (issue := self.cached_crash_impact_issue()):
            issues.append(issue)
        if issues:
            if study.kind in {"fea", "shape_opt", "size_opt"}:
                self._select(("study", None))
                self.statusBar().showMessage("Resolve the setup issues to run the study.")
                return
            QtWidgets.QMessageBox.information(
                self, "Study Incomplete", "Complete the study before running:\n\n• " + "\n• ".join(issues)
            )
            return
        if self._task is not None or self._task_queue:
            # Start once the queued geometry tasks are done; see _next_task.
            self._run_when_idle = True
            self.statusBar().showMessage("Finishing geometry preparation, then running…")
            return
        self._end_pick_session()
        self._close_crash_curves()
        if study.kind == "crash" and self.result is not None:
            self.viewer.stop_crash_playback()
            self.results.clear_results()
            self.viewer.set_hidden_result_parts((), rerender=False)
        self.result = None
        self.active_case = None
        self._last_render_data = None
        if study.kind in {"topopt", "lattice"}:
            study.solver._last_result = None
        worker = StudyRunWorker(study, self.cache, self)
        self.worker = worker
        self._connect_study_worker(worker, self._on_succeeded)
        progress = "Generating lattice" if study.kind == "lattice" else f"Running {study.title}"
        self._set_progress(progress)
        self.statusBar().showMessage(f"{progress}…")
        self.timeline.add_event(f"Run {study.title}: {study.name}")
        worker.start()
        self._update_actions()

    def write_input_file(self) -> None:
        """Write the solver input of the FEA or crash study without solving."""
        study = self.study
        if study is None or study.kind not in {"fea", "crash"} or self._execution_is_active():
            return
        flush_pending_edits(self)
        issues = study.issues()
        if issues:
            QtWidgets.QMessageBox.information(
                self, "Study Incomplete", "Complete the study first:\n\n• " + "\n• ".join(issues)
            )
            return
        if self._task is not None or self._task_queue:
            self.statusBar().showMessage("Wait for the geometry preparation to finish.", 8000)
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Write Input File", str(study.project_dir or Path.home())
        )
        if not folder:
            return
        worker = StudyRunWorker(study, self.cache, self, input_file_dir=folder)
        self.worker = worker
        self._connect_study_worker(worker, self._on_input_written)
        self._set_progress("Writing input file")
        self.statusBar().showMessage("Writing input file…")
        worker.start()
        self._update_actions()

    def _connect_study_worker(self, worker, succeeded) -> None:
        generation = self._study_generation
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def guarded(callback):
            def deliver(*args):
                if self.worker is worker and generation == self._study_generation:
                    callback(*args)
            return deliver

        worker.progress.connect(guarded(self._on_progress), queued)
        worker.succeeded.connect(guarded(succeeded), queued)
        worker.failed.connect(guarded(self._on_failed), queued)
        worker.cancelled.connect(guarded(self._on_cancelled), queued)
        worker.finished.connect(lambda: self._on_worker_finished(worker), queued)

    def check_calculix_model(self) -> None:
        """Check each load case using CalculiX's no-analysis procedure."""
        study = self.study
        if study is None or self._execution_is_active():
            return
        flush_pending_edits(self)
        from pylcss.cae.solver_backends.calculix import check_calculix_deck

        model = Study.from_dict(study.to_dict(), study.project_dir)
        if model.kind != "fea":
            model, _ = derive_study(model, "fea")
        cache = self.cache.fork()

        def prepare():
            cancelled = QtCore.QThread.currentThread().isInterruptionRequested
            with TemporaryDirectory(prefix="pylcss-data-check-") as folder:
                prepared = run_study(model, cache=cache, input_file_dir=folder, cancel_callback=cancelled)
                return {
                    name: check_calculix_deck(
                        Path(payload.get("input_file") or payload["input_deck"]),
                        executable=payload.get("solver_executable"),
                        timeout_s=min(120.0, float(model.solver.get_property("external_timeout_s"))),
                        cancel_callback=cancelled,
                    )
                    for name, payload in prepared.results.items()
                }

        def show(reports):
            dialog = QtWidgets.QMessageBox(self)
            dialog.setWindowTitle("CalculiX Model Check")
            summary = [f"{name} · {'Passed' if item['passed'] else 'Review required'}" for name, item in reports.items()]
            dialog.setText("\n".join(summary))
            dialog.setDetailedText("\n\n".join(f"{name}\n{item['log']}" for name, item in reports.items()))
            self.timeline.add_event("Model check · " + " · ".join(summary))
            dialog.exec()

        self._run_task(prepare, show, "Checking the CalculiX model")

    def show_job_monitor(self) -> None:
        """Show live study progress and the solver diagnostics for each completed load case."""
        monitor = QtWidgets.QDialog(self)
        monitor.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        monitor.setWindowTitle("CAE Job Monitor")
        monitor.resize(680, 460)
        layout = QtWidgets.QVBoxLayout(monitor)
        status = QtWidgets.QLabel()
        layout.addWidget(status)
        output = QtWidgets.QPlainTextEdit(readOnly=True)
        layout.addWidget(output)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(monitor.close)
        layout.addWidget(close)

        def refresh():
            if self._execution_is_active() or self._task is not None:
                state = self._progress_label.text()
            else:
                state = "Complete" if self.result else "Idle"
            status.setText(f"{self.study.name} · {state}" if self.study else state)
            lines = self.timeline.events()
            if self.result:
                for case, payload in self.result.results.items():
                    if payload.get("is_envelope"):
                        continue
                    diagnostics = [*payload.get("warnings", ())]
                    if payload.get("solver_log"):
                        diagnostics.append(str(payload["solver_log"]))
                    if diagnostics:
                        lines.extend(("", case, *diagnostics))
            text = "\n".join(lines)
            if output.toPlainText() != text:
                output.setPlainText(text)
                output.verticalScrollBar().setValue(output.verticalScrollBar().maximum())

        timer = QtCore.QTimer(monitor)
        timer.timeout.connect(refresh)
        timer.start(500)
        refresh()
        monitor.show()

    def preview_connections(self) -> None:
        if self.study is None or self._execution_is_active():
            return
        flush_pending_edits(self)
        source = self.study
        model = Study.from_dict(source.to_dict(), source.project_dir)
        if model.kind != "fea":
            model, _ = derive_study(model, "fea")
        cache = self.cache

        def prepare():
            with TemporaryDirectory(prefix="pylcss_connections_") as folder:
                result = run_study(model, cache=cache, input_file_dir=folder)
                return (result.primary or {}).get("connections") or []

        def show(connections):
            dialog = QtWidgets.QMessageBox(self)
            dialog.setWindowTitle("Assembly Connections")
            dialog.setText("Interfaces detected in the prepared CalculiX model.")
            if connections:
                descriptions = []
                for pair in connections:
                    summary = (f"{pair['component_a']} ↔ {pair['component_b']} · {pair['label']}\n"
                               f"{pair['faces_a']} / {pair['faces_b']} faces")
                    count = pair.get("nearby_sample_count", 0)
                    if count:
                        summary += (f"\n{count:,} nearby mesh samples · Max gap "
                                    f"{pair['sampled_max_gap_mm']:.3g} mm · Max penetration "
                                    f"{pair['sampled_max_penetration_mm']:.3g} mm")
                    else:
                        summary += "\nNo nearby corner-node samples within twice the search tolerance."
                    descriptions.append(summary)
                dialog.setInformativeText("\n\n".join(descriptions))
            else:
                dialog.setInformativeText("No interfaces in this model.")
            dialog.exec()

        self._run_task(prepare, show, "Preparing assembly connections")

    def _on_input_written(self, result) -> None:
        files = []
        for payload in result.results.values():
            for key in ("input_file", "engine_file"):
                if payload.get(key):
                    files.append(str(payload[key]))
        message = "Input written:\n" + "\n".join(files) if files else "No input file was written."
        self.timeline.add_event(message.replace("\n", " "))
        self.statusBar().showMessage("Input file written.", 8000)
        QtWidgets.QMessageBox.information(self, "Write Input File", message)

    def stop_study(self) -> None:
        self._run_when_idle = False
        stopped_any = False
        if self._execution_is_active():
            self.worker.requestInterruption()
            solver = getattr(self.study, "solver", None)
            request_stop = getattr(solver, "request_stop", None)
            if callable(request_stop):
                request_stop()
            stopped_any = True
        for sub in self._active_topopt_subworkers():
            cancel = getattr(sub, "cancel", None)
            if callable(cancel):
                cancel()
            sub.requestInterruption()
            stopped_any = True
        if self._task is not None and self._task.isRunning():
            self._task.requestInterruption()
            self._task_queue.clear()
            stopped_any = True
        nd_worker = getattr(self, "_non_design_worker", None)
        if nd_worker is not None and nd_worker.isRunning():
            nd_worker.requestInterruption()
            stopped_any = True
        if stopped_any:
            self.statusBar().showMessage("Stopping…")

    def _stop_running_study(self) -> None:
        """Stop the running study at once so another action can go ahead.

        Its thread ends in the background; its late results are discarded.
        """
        self._run_when_idle = False
        worker = self.worker
        if worker is None:
            return
        self.worker = None
        if not worker.isRunning():
            worker.deleteLater()
            return
        from pylcss.user_interface.background_shutdown import stop_detached_workers

        stop_detached_workers([worker])
        self._clear_progress()
        self._update_actions()
        message = f"{self.study.title} stopped." if self.study is not None else "Study stopped."
        self.statusBar().showMessage(message, 8000)
        self.timeline.add_event(message)

    def _on_worker_finished(self, worker) -> None:
        if self.worker is not worker:
            return
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self._clear_progress()
        self._update_actions()
        QtCore.QTimer.singleShot(0, self._next_task)

    def _on_progress(self, info, density, step, total) -> None:
        if isinstance(info, dict) and info.get("status_only"):
            stage = str(info.get("stage") or "").strip()
            if stage:
                self._set_progress(stage, step, total if total > 0 else None)
                self.statusBar().showMessage(stage)
                return
            details = []
            if info.get("objective") is not None:
                details.append(f"objective {float(info['objective']):.4g}")
            if info.get("design_change") is not None:
                details.append(f"change {float(info['design_change']):.3g}")
            suffix = f" — {', '.join(details)}" if details else ""
            self._set_progress(f"Iteration {step + 1} of {total}", step + 1, total)
            self.statusBar().showMessage(f"Iteration {step + 1} of {total}{suffix}")
            return
        if isinstance(info, dict) and info.get("type") == "topopt_voxel":
            stage = info.get("stage")
            if stage:
                self._set_progress(str(stage))
            else:
                fraction = float(np.mean(density)) if density is not None and np.asarray(density).size else 0.0
                self._set_progress(f"Iteration {step + 1} of {total}", step + 1, total)
                self.statusBar().showMessage(f"Iteration {step + 1} of {total} · material {fraction:.1%}")
            preview = dict(info)
            preview["_preview"] = True
            if preview.get("preview_kind") == "design_domain":
                domain = self.design_domain()
                if domain is not None:
                    self._render_object(domain)
                    return
            self.viewer.render_simulation(preview)

    def _on_succeeded(self, result: StudyResult, message: str | None = None) -> None:
        study = self.study
        reference = self._session.mesh_reference if self._session else None
        if reference:
            case = result.case(reference["case"])
            if case and case.get("stress") is not None:
                case["mesh_comparison"] = reference | self._mesh_probe(
                    case, reference["point_mm"], reference["component"],
                )
        verification = (result.primary or {}).get("cad_verification")
        previous_verification = self._session.verification_report if self._session else None
        if verification is not None and previous_verification is not None:
            previous_verification.clear()
            previous_verification.update(verification, study=study.name, elapsed_s=result.elapsed_s)
        self.result = result
        reference_case = reference.get("case") if reference else None
        self.active_case = reference_case if reference_case in result.results else next(iter(result.results), None)
        if self._session is not None:
            self._session.solved(result, self.active_case)
        self._set_modified()
        message = message or (
            f"Lattice generated in {result.elapsed_s:.1f} s."
            if study.kind == "lattice" else f"{study.title} finished in {result.elapsed_s:.1f} s."
        )
        display_error = (result.primary or {}).get("_lattice_display_error")
        if display_error:
            message += f" Lattice preview unavailable; the mesh remains available for STL export ({display_error})."
        if verification is not None:
            message += f" STEP verification · {verification['status']}."
        self.statusBar().showMessage(message, 15000)
        self.timeline.add_event(message)
        self.results.setVisible(True)
        self._current_key = ("results", None)
        self.refresh_outline()

    @staticmethod
    def _mesh_probe(payload, point=None, component=None) -> dict[str, Any]:
        stress = np.asarray(payload["stress"], dtype=float)
        mesh = payload["mesh"]
        coords = np.asarray(mesh.p, dtype=float).T
        parts = payload.get("components") or []
        if point is None:
            index = int(np.nanargmax(stress))
            point = coords[index]
            component = next(
                (part["name"] for part, end in zip(parts, np.cumsum([p["nodes"] for p in parts]))
                 if index < end), None,
            )
        start = 0
        stop = len(coords)
        for part in parts:
            stop = start + int(part["nodes"])
            if part["name"] == component:
                break
            start = stop
        if start >= stop:
            start, stop = 0, len(coords)
        distances = np.linalg.norm(coords[start:stop] - point, axis=1)
        index = start + int(np.argmin(distances))
        return {
            "point_mm": [float(x) for x in point], "component": component,
            "sampled_point_mm": coords[index].tolist(), "distance_mm": float(distances[index - start]),
            "stress_mpa": float(stress[index]), "elements": int(mesh.t.shape[1]),
            "peak_displacement_mm": payload.get("peak_displacement"),
        }

    def refine_fea_result(self) -> None:
        if self.study is None or self.study.kind != "fea" or self.result is None or self._execution_is_active():
            return
        payload = self.result.case(self.active_case)
        if not payload or payload.get("stress") is None or payload.get("is_envelope"):
            return
        size = float(self.study.mesh.get_property("element_size"))
        refined, ok = QtWidgets.QInputDialog.getDouble(
            self, "Refine FEA Mesh", "Global element size (mm)", size * 0.7,
            max(1e-6, size / 1000), size * 0.999999, 6,
        )
        if not ok or not 0 < refined < size:
            return
        model = Study.from_dict(self.study.to_dict(), self.study.project_dir)
        model.name = f"{model.name} ({refined:g} mm)"
        model.mesh.set_property("element_size", refined)
        for key in ("min_element_size", "refinement_size"):
            value = float(model.mesh.get_property(key) or 0)
            if value:
                model.mesh.set_property(key, value * refined / size)
        for control in model.mesh_controls:
            control.size_mm *= refined / size
        previous = payload.get("mesh_comparison") or {}
        probe = self._mesh_probe(payload, previous.get("point_mm"), previous.get("component"))
        reference = {"case": self.active_case, "point_mm": probe["point_mm"],
                     "component": probe["component"], "baseline": probe}
        self._add_session(_Session(model, None, modified=True, mesh_reference=reference))
        self.run_study()

    def run_mesh_convergence(self) -> None:
        study = self.study
        case_name = self.active_case
        baseline = self.result.case(case_name) if self.result else None
        if study is None or study.kind != "fea" or not baseline or baseline.get("is_envelope"):
            return
        from pylcss.cae.studies.runner import FEA_CONVERGENCE_RESPONSES, refine_fea_response
        from .forms import NumberEdit

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Mesh Convergence")
        form = QtWidgets.QFormLayout(dialog)
        responses = QtWidgets.QComboBox()
        responses.addItems([
            name for name, (key, _) in FEA_CONVERGENCE_RESPONSES.items() if baseline.get(key) is not None
        ])
        tolerance = NumberEdit(5.0, minimum=0.01, maximum=100.0)
        levels = QtWidgets.QSpinBox()
        levels.setRange(1, 4)
        levels.setValue(2)
        form.addRow("Load case", QtWidgets.QLabel(str(case_name)))
        form.addRow("Response", responses)
        form.addRow("Allowable change (%)", tolerance)
        form.addRow("Maximum refinements", levels)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        flush_pending_edits(dialog)
        model = Study.from_dict(study.to_dict(), study.project_dir)
        values = (responses.currentText(), tolerance.value(), levels.value())
        cache = self.cache.fork()

        def task():
            return refine_fea_response(
                model, baseline, case_name, *values, cache=cache,
                cancel_callback=QtCore.QThread.currentThread().isInterruptionRequested,
            )

        def done(refinement):
            final_model, result = refinement
            status = result.results[case_name]["mesh_convergence"]["status"]
            self.timeline.add_event(f"Mesh convergence · {case_name} · {status}")
            self._add_session(_Session(final_model, result=result, active_case=case_name, modified=True,
                                       key=("results", None)))

        self._run_task(task, done, "Checking mesh convergence")

    def _on_failed(self, message: str) -> None:
        if self._session and self._session.verification_report is not None:
            self._session.verification_report.update(status="Reanalysis failed", error=message)
        self.statusBar().showMessage("Study failed.", 10000)
        self.timeline.add_event(f"Study failed: {message}")
        QtWidgets.QMessageBox.warning(self, f"{self.study.title} Failed", message)

    def _on_cancelled(self) -> None:
        if self._session and self._session.verification_report is not None:
            self._session.verification_report["status"] = "Reanalysis cancelled"
        self.statusBar().showMessage("Study stopped.", 8000)
        self.timeline.add_event("Study stopped.")

    def _set_progress(self, text: str, value=None, maximum=None) -> None:
        self._progress_label.setText(str(text))
        self._progress_label.setVisible(True)
        if maximum is None or int(maximum) <= 0:
            self._progress_bar.setRange(0, 0)
        else:
            self._progress_bar.setRange(0, int(maximum))
            self._progress_bar.setValue(max(0, min(int(value or 0), int(maximum))))
        self._progress_bar.setVisible(True)

    def _clear_progress(self) -> None:
        if self._execution_is_active() or self._task is not None:
            return
        self._progress_label.setVisible(False)
        self._progress_bar.setVisible(False)

    # The TopOpt result tools report through these names.
    _set_solve_progress = _set_progress

    def _clear_solve_progress(self) -> None:
        self._clear_progress()

    # ======================================================================
    # Results
    # ======================================================================
    def run_topology_result_action(self, action: str) -> None:
        if self.study is None or self.study.kind != "topopt" or self.result is None:
            return
        if self._execution_is_active() or self._active_topopt_subworkers():
            return
        node = self.study.solver
        if action == "fea" and not node.inputs.get("material"):
            # A reopened result has the fields and geometry, but no live
            # selection objects. Resolve them before the verification starts.
            if self.study.parts and self._cached_shape(self.study.part()) is None:
                self.build_geometry(then=lambda: self.run_topology_result_action(action))
                return
            try:
                prepare_density_settings(self.study, self.cache)
            except StudyError as exc:
                QtWidgets.QMessageBox.warning(self, "Verify with FEA", str(exc))
                return
        if self.topopt_panel.current_node is not node:
            self._prepare_topopt_panel()
        if action == "cad":
            self.topopt_panel._preview_topopt_cad(node)
        elif action == "lattice":
            self.topopt_panel._generate_topopt_lattice(node)
        elif action == "fea":
            self.topopt_panel._analyse_topopt_fea(node)
        elif action == "export":
            self._export_topology_geometry(node)

    def _export_topology_geometry(self, node) -> None:
        """Save the result geometry in one of the formats the result supports."""
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import topopt_export_formats

        result = getattr(node, "_last_result", None)
        formats = topopt_export_formats(result) if isinstance(result, dict) else ()
        if not formats:
            return
        filters = {"STEP": "STEP Files (*.step *.stp)", "STL": "STL Files (*.stl)", "3MF": "3MF Lattice (*.3mf)",
                   "INP": "CalculiX beam/shell mesh (*.inp)", "FSTEP": "Faceted STEP solid (*.step *.stp)"}
        suffixes = {"STEP": (".step", ".stp"), "STL": (".stl",), "3MF": (".3mf",), "INP": (".inp",),
                    "FSTEP": (".step", ".stp")}
        current = str(node.get_property("cad_export_format") or formats[0]).upper()
        if current not in formats:
            current = formats[0]
        name = str(node.get_property("cad_export_filename") or "") or f"{self.study.name or 'topology_optimized'}"
        name = str(Path(name).with_suffix(suffixes[current][0]))
        ordered = [current, *(fmt for fmt in formats if fmt != current)]
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Geometry", name, ";;".join(filters[fmt] for fmt in ordered), filters[current],
        )
        if not path:
            return
        fmt = next((f for f in formats if path.lower().endswith(suffixes[f])), None)
        if fmt is None:
            fmt = next((f for f in formats if filters[f] == chosen), current)
            path += suffixes[fmt][0]
        node.set_property("cad_export_format", fmt)
        node.set_property("cad_export_filename", path)
        self._set_modified()
        self.topopt_panel._export_topopt_unified(node, export_format=fmt)

    def apply_retained_threshold(self, cutoff: float) -> None:
        """Rebuild the result geometry at *cutoff* from the solved densities.

        The optimization is not repeated. Built CAD and FEA verification
        belong to the old geometry and go with the result it replaces.
        """
        study = self.study
        if study is None or study.kind != "topopt" or self.result is None:
            return
        if self._execution_is_active() or self._active_topopt_subworkers():
            return
        solved = (self.result.primary or {}).get("solver_result")
        if solved is None:
            return
        if self._task is not None or self._task_queue:
            self.statusBar().showMessage("Wait for the geometry preparation to finish.", 8000)
            return
        study.solver.set_property("density_cutoff", float(cutoff))
        self._set_modified()
        solve_time = self.result.elapsed_s
        worker = StudyRunWorker(study, self.cache, self, solved_result=solved)
        self.worker = worker
        worker.progress.connect(self._on_progress, QtCore.Qt.QueuedConnection)
        worker.succeeded.connect(
            lambda result: self._on_threshold_applied(result, cutoff, solve_time), QtCore.Qt.QueuedConnection
        )
        worker.failed.connect(self._on_failed, QtCore.Qt.QueuedConnection)
        worker.cancelled.connect(self._on_cancelled, QtCore.Qt.QueuedConnection)
        worker.finished.connect(self._on_worker_finished, QtCore.Qt.QueuedConnection)
        self._set_progress("Rebuilding the result geometry")
        self.statusBar().showMessage(f"Rebuilding the result geometry at retained threshold {cutoff:.2f}…")
        worker.start()
        self._update_actions()

    def _on_threshold_applied(self, result: StudyResult, cutoff: float, solve_time: float) -> None:
        rebuild_time = result.elapsed_s
        # The page reports the solve this geometry comes from.
        result.elapsed_s = solve_time
        self._on_succeeded(
            result, f"Result geometry rebuilt at retained threshold {cutoff:.2f} in {rebuild_time:.1f} s."
        )

    def preview_topology_density(self, cutoff: float) -> None:
        if self.study is None or self.study.kind != "topopt" or self.result is None:
            return
        payload = self.result.case(self.active_case)
        if payload is not None:
            payload["_density_preview_cutoff"] = cutoff
            payload["visualization_mode"] = "Density"
            self._last_render_data = payload
            self._render_object(payload)
            # Sync the header combo without emitting result_received so hidden
            # DetailedResultsWidget tables/charts are not rebuilt on every drag tick.
            self.results.show_result(payload, notify=False)

    def show_optimization_stress(self, baseline: bool) -> None:
        """Switch between the baseline and selected design on one stress scale."""
        payload = self.result.case(self.active_case) if self.result else None
        reference = (payload or {}).get("_baseline_contour")
        if not reference or reference.get("stress") is None:
            return
        maximum = max(float(np.nanmax(reference["stress"])), float(np.nanmax(payload["stress"])), 1e-12)
        comparison = dict(reference if baseline else payload)
        comparison.update(
            type="fea", visualization_mode="Von Mises Stress", deformation_scale=0.0,
            _scale_choice="Undeformed", _scalar_range=(0.0, maximum),
        )
        self._render_object(comparison)
        label = "Baseline stress" if baseline else "Selected design stress"
        self.statusBar().showMessage(f"{label} · Undeformed geometry · 0 to {maximum:.4g} MPa")

    def probe_structural_result(self) -> None:
        """Evaluate stress and displacement at a point or along a straight path."""
        payload = self.result.case(self.active_case) if self.result else None
        if not payload or payload.get("stress") is None or payload.get("is_envelope"):
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Probe Structural Result")
        form = QtWidgets.QFormLayout(dialog)
        start = QtWidgets.QLineEdit()
        start.setPlaceholderText("X, Y, Z")
        end = QtWidgets.QLineEdit()
        end.setPlaceholderText("Leave blank for a single point")
        count = QtWidgets.QSpinBox()
        count.setRange(2, 1000)
        count.setValue(31)
        form.addRow("Start in undeformed model (mm)", start)
        form.addRow("End in undeformed model (mm)", end)
        form.addRow("Path samples", count)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        coordinates = None

        def accept():
            nonlocal coordinates
            try:
                first = np.asarray([float(value.strip()) for value in start.text().split(",")])
                stop = np.asarray([float(value.strip()) for value in end.text().split(",")]) if end.text().strip() else first
                if first.shape != (3,) or stop.shape != (3,) or not np.isfinite([first, stop]).all():
                    raise ValueError
            except ValueError:
                QtWidgets.QMessageBox.warning(dialog, dialog.windowTitle(), "Enter three finite coordinates per point.")
                return
            coordinates = np.linspace(first, stop, count.value() if end.text().strip() else 1)
            dialog.accept()

        buttons.accepted.connect(accept)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        from pylcss.cae.user_interface.cad.fea_probe import sample_fea_path

        def show(result):
            output = QtWidgets.QDialog(self)
            output.setWindowTitle(f"Structural Probe · {payload.get('load_case', 'Active case')}")
            output.resize(710, 380)
            layout = QtWidgets.QVBoxLayout(output)
            table = QtWidgets.QTableWidget(len(coordinates), 6, output)
            table.setHorizontalHeaderLabels([
                "Distance (mm)", "X (mm)", "Y (mm)", "Z (mm)", "von Mises (MPa)", "Displacement (mm)",
            ])
            table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
            stress, displacement = result
            for row, (position, stress_value, displacement_value) in enumerate(zip(coordinates, stress, displacement)):
                entry = [float(np.linalg.norm(position - coordinates[0])), *position, stress_value, displacement_value]
                for col, value in enumerate(entry):
                    table.setItem(row, col, QtWidgets.QTableWidgetItem(
                        f"{value:.6g}" if np.isfinite(value) else "Outside mesh",
                    ))
            note = QtWidgets.QLabel(
                "Values are interpolated from nodal fields on the undeformed mesh. "
                "A point outside the model has no result.", output,
            )
            note.setWordWrap(True)
            layout.addWidget(note)
            layout.addWidget(table)
            output.exec()

        self._run_task(lambda: sample_fea_path(payload, coordinates), show, "Sampling structural results")

    def show_case(self, case: str | None = None, *, render_viewer: bool = True) -> None:
        result = self.result
        if result is None:
            return
        payload = result.case(case) if case else result.primary
        if payload is None:
            return
        self.active_case = case or next(iter(result.results))
        if self._session is not None:
            self._session.last_case = self.active_case
        study = self.study
        if study.kind == "crash" or (
            study.kind in {"fea", "shape_opt", "size_opt"} and not getattr(study.solver, "is_modal", False)
        ):
            mode = study.solver.get_property("visualization")
            if mode:
                payload["visualization_mode"] = mode
        self._last_render_data = payload
        if render_viewer:
            self._render_object(payload, part_name=None)
        self.results.setVisible(True)
        self.results.show_result(payload)
        if self._results_header is not None and hasattr(self._results_header, "update_summary"):
            try:
                self._results_header.update_summary(payload)
            except RuntimeError:
                pass

    def _on_topopt_property_changed(self, node, name: str, _old, _value) -> None:
        self._set_modified()
        if name == "visualization" and self.study is not None and self.study.solver is node:
            result = getattr(node, "_last_result", None)
            if isinstance(result, dict):
                self._last_render_data = result
                self._render_object(result)
                self.results.show_result(result)
                if self._results_header is not None and hasattr(self._results_header, "update_summary"):
                    try:
                        self._results_header.update_summary(result)
                    except RuntimeError:
                        pass

    def _prepare_topopt_panel(self) -> None:
        study = self.study
        settings = study.solver
        if study.parts and settings.inputs.get("design_domain") is None:
            self.build_geometry(then=self._refresh_topopt_panel)
        try:
            if settings.inputs.get("design_domain") is not None and study.kind == "topopt":
                # Material, supports and loads feed the result's FEA verification.
                prepare_density_settings(study, self.cache)
        except StudyError as exc:
            logger.debug("Conditions not ready for the TopOpt panel: %s", exc)
        self.topopt_panel.display_node(settings)
        self._last_rendered_node = settings

    def _refresh_topopt_panel(self) -> None:
        if self._current_key == ("solver", None) and self.study and self.study.kind in {"topopt", "lattice"}:
            self.topopt_panel.display_node(self.study.solver)
            self._show_topopt_view()

    def _show_topopt_view(self) -> None:
        settings = self.study.solver
        result = getattr(settings, "_last_result", None)
        if isinstance(result, dict):
            self._last_render_data = result
            self._render_object(result)
            self.results.setVisible(True)
            self.results.show_result(result)
        else:
            domain = self.design_domain()
            if domain is not None:
                self._render_object(domain)
                self._preview_topopt_non_design(settings)

    def _cached_topopt_design_domain(self, node):
        return node.get_cached_input_value("design_domain") or self.design_domain()

    def _apply_non_design_preview(self, node, payloads, *, render_domain: bool = False, geometry=None, message: str | None = None) -> None:
        if self.topopt_panel.current_node is not node:
            return
        if self._execution_is_active() or getattr(self.viewer, "_picking_mode", False):
            return
        status = getattr(self.topopt_panel, "_non_design_status", None)
        if payloads is not None:
            if render_domain and payloads and geometry is not None:
                from pylcss.cae.design_studio.topology_optimization.geometry.non_design import (
                    design_domain_shape,
                )
                self._render_object(design_domain_shape(geometry))
            displayed = self._last_rendered_geom
            if isinstance(displayed, dict) and displayed.get("type") == "topopt_voxel":
                self.viewer._render_topopt_non_design_overlays(displayed)
                self.viewer._request_render()
            else:
                self.viewer.render_non_design_layers([payload["geometry"] for payload in payloads])
            if message is None:
                message = f"{len(payloads)} preserved region(s)" if payloads else "No non-design faces selected."
        else:
            self.viewer.render_non_design_layers([])
        if status is not None and message is not None:
            try:
                status.setText(message)
            except RuntimeError:
                pass

    def _preview_topopt_non_design(self, node, *, render_domain: bool = False, cached_only: bool = False) -> None:
        from pylcss.cae.design_studio.topology_optimization.geometry.non_design import (
            cached_non_design_payloads,
            design_domain_shape,
            read_non_design_regions,
        )

        if self.topopt_panel.current_node is not node or not node.has_property("non_design_regions"):
            return
        if self._execution_is_active() or getattr(self.viewer, "_picking_mode", False):
            return
        geometry = self._cached_topopt_design_domain(node)
        if geometry is None:
            self.viewer.render_non_design_layers([])
            return
        if not node.get_property("non_design_enabled"):
            self._non_design_preview_gen = getattr(self, "_non_design_preview_gen", 0) + 1
            self._apply_non_design_preview(node, [], render_domain=False, geometry=geometry)
            return
        raw = str(node.get_property("non_design_regions") or "[]")
        try:
            regions = read_non_design_regions(raw)
        except (ValueError, RuntimeError) as exc:
            self._apply_non_design_preview(node, None, message=str(exc))
            return
        if not regions:
            self._non_design_preview_gen = getattr(self, "_non_design_preview_gen", 0) + 1
            self._apply_non_design_preview(node, [], render_domain=False, geometry=geometry)
            return

        payloads = cached_non_design_payloads(node, geometry)
        if payloads is not None:
            self._apply_non_design_preview(node, payloads, render_domain=render_domain, geometry=geometry)
            return
        if cached_only:
            self.viewer.render_non_design_layers([])
            return

        # Coalesce duplicate requests for the same (node, raw, geometry) state
        # (e.g., when face-pick updates properties and also calls preview directly).
        domain = design_domain_shape(geometry)
        req_key = (id(node), raw, id(geometry))
        prev_worker = getattr(self, "_non_design_worker", None)
        if (
            prev_worker is not None
            and prev_worker.isRunning()
            and getattr(self, "_non_design_worker_key", None) == req_key
        ):
            return
        if prev_worker is not None and prev_worker.isRunning():
            prev_worker.requestInterruption()

        gen = getattr(self, "_non_design_preview_gen", 0) + 1
        self._non_design_preview_gen = gen
        self._non_design_worker_key = req_key
        status = getattr(self.topopt_panel, "_non_design_status", None)
        if status is not None:
            try:
                status.setText("Updating non-design preview…")
            except RuntimeError:
                pass

        from pylcss.cae.user_interface.cad.execution_workers import run_non_design_job

        worker = TaskWorker(lambda: None, self)

        def _build_off_thread():
            return run_non_design_job(
                True, raw, geometry, cancel_callback=worker.isInterruptionRequested
            )

        worker._task = _build_off_thread
        self._non_design_worker = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _done(transfer):
            if self._non_design_worker is worker:
                self._non_design_worker = None
                self._non_design_worker_key = None
            if gen != getattr(self, "_non_design_preview_gen", 0):
                return
            built_payloads = list(transfer.get("payloads") or [])
            meshes = list(transfer.get("meshes") or [])
            for entry, tri in zip(built_payloads, meshes):
                layer = entry.get("geometry")
                if layer is not None and isinstance(tri, dict):
                    try:
                        layer._pylcss_non_design_tri = (tri["vertices"], tri["triangles"])
                    except Exception:
                        pass
            node._non_design_cache = (raw, domain, built_payloads)
            self._apply_non_design_preview(
                node, built_payloads, render_domain=render_domain, geometry=geometry
            )

        def _failed(message):
            if self._non_design_worker is worker:
                self._non_design_worker = None
                self._non_design_worker_key = None
            if worker.isInterruptionRequested() or gen != getattr(self, "_non_design_preview_gen", 0):
                return
            self._apply_non_design_preview(node, None, message=str(message))

        worker.succeeded.connect(_done, queued)
        worker.failed.connect(_failed, queued)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_viewer_result_field_changed(self, field_name, *, notify: bool = True) -> None:
        result = self._last_render_data
        if not isinstance(result, dict):
            return
        from pylcss.cae.user_interface.cad.result_fields import activate_modal_mode

        activate_modal_mode(result, str(field_name))
        result["visualization_mode"] = str(field_name)
        try:
            if notify:
                self.results.show_result(result)
            else:
                self.results.show_result(result, notify=False)
            if self._results_header is not None and hasattr(self._results_header, "update_summary"):
                self._results_header.update_summary(result)
        except Exception:
            logger.debug("Could not refresh the result summary.", exc_info=True)

    def _on_results_view_mode_requested(self, field_name: str) -> None:
        self.viewer.set_result_field(field_name)

    def _on_results_undeformed_requested(self, visible: bool) -> None:
        self.viewer.set_undeformed_overlay(visible)

    def _on_results_extrema_requested(self, visible: bool) -> None:
        self.viewer.set_result_extrema(visible)

    def _on_results_deform_scale_requested(self, scale: str) -> None:
        self.viewer.set_deformation_scale(scale)

    def _on_results_hidden_parts_requested(self, hidden_parts) -> None:
        self.viewer.set_hidden_result_parts(hidden_parts)

    def show_crash_playback(self) -> None:
        payload = self._last_render_data
        if isinstance(payload, dict) and payload.get("frames") and not self.viewer.has_crash_playback(payload):
            self.viewer.start_crash_playback(payload)

    def show_crash_curves(self, *, viewer=None) -> None:
        payload = self._last_render_data
        if isinstance(payload, dict):
            from pylcss.cae.user_interface.cad.crash_plot_dialog import CrashPlotDialog

            if self._crash_curves_dialog is None:
                dialog = CrashPlotDialog(payload, parent=self)
                dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
                dialog.finished.connect(self._crash_curves_closed)
                dialog.time_requested.connect(self._seek_crash_time)
                self._crash_curves_dialog = dialog
            self.link_crash_curves_to_viewer(viewer if viewer is not None else self.viewer)
            dialog = self._crash_curves_dialog
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()

    def _seek_crash_time(self, time_ms: float) -> None:
        payload = self._last_render_data
        viewer = self._crash_curves_viewer
        if viewer is not None and isinstance(payload, dict) and payload.get("frames"):
            if not viewer.has_crash_playback(payload):
                viewer.start_crash_playback(payload)
            viewer.seek_crash_time(time_ms)

    def link_crash_curves_to_viewer(self, viewer) -> None:
        dialog = self._crash_curves_dialog
        if dialog is None:
            return
        if viewer is not self._crash_curves_viewer:
            if self._crash_curves_viewer is not None:
                self._crash_curves_viewer.crash_time_changed.disconnect(dialog.set_playback_time)
            self._crash_curves_viewer = viewer
            viewer.crash_time_changed.connect(dialog.set_playback_time)
        time_ms = viewer.crash_playback_time()
        if time_ms is not None:
            dialog.set_playback_time(time_ms)

    def _crash_curves_closed(self, _result: int) -> None:
        if self._crash_curves_viewer is not None:
            self._crash_curves_viewer.crash_time_changed.disconnect(self._crash_curves_dialog.set_playback_time)
        self._crash_curves_viewer = None
        self._crash_curves_dialog = None

    @staticmethod
    def _apply_crash_filters(study: Study, result: StudyResult) -> bool:
        from pylcss.cae.solver_backends.opencourant_results import refilter_crash_result
        from pylcss.cae.studies.solvers import parse_cfc
        try:
            acceleration_cfc = parse_cfc(study.solver.get_property("acceleration_cfc"), 60)
            force_cfc = parse_cfc(study.solver.get_property("force_cfc"), 600)
        except (TypeError, ValueError):
            return False
        changed = False
        for payload in result.results.values():
            changed |= refilter_crash_result(
                payload, acceleration_cfc=acceleration_cfc, force_cfc=force_cfc
            )
        if changed:
            result.warnings = [str(w) for p in result.results.values() for w in p.get("warnings") or []]
        return changed

    def refilter_crash_results(self) -> None:
        """Process the crash result again with the CFC classes set on the Results page."""
        study, result = self.study, self.result
        if study is None or study.kind != "crash" or result is None:
            return
        self._set_modified()
        if not self._apply_crash_filters(study, result):
            return
        curves_open = self._crash_curves_dialog is not None
        self._close_crash_curves()
        self.timeline.add_event(f"Crash histories filtered: force {study.solver.get_property('force_cfc')}, "
                                f"acceleration {study.solver.get_property('acceleration_cfc')}")

        def rebuild() -> None:
            # The page that sent the change is replaced once its signal returns.
            if self.result is result:
                self._show_results_column()
                if curves_open:
                    self.show_crash_curves()

        QtCore.QTimer.singleShot(0, rebuild)

    def _close_crash_curves(self) -> None:
        if self._crash_curves_dialog is not None:
            self._crash_curves_dialog.close()

    def export_lattice_stl(self) -> None:
        """Export the infill: STL, or a choice with its beam/shell INP and faceted STEP."""
        if self.study is not None and self.study.kind == "lattice" and self.result is not None:
            from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import topopt_export_formats

            node = self.study.solver
            result = getattr(node, "_last_result", None)
            if isinstance(result, dict) and len(topopt_export_formats(result)) > 1:
                self._export_topology_geometry(node)
                return
            self.topopt_panel._export_topopt_unified(node, export_format="STL", prompt=True)

    def export_shape_opt_stl(self) -> None:
        """Export the morphed watertight surface mesh(es) of a Shape & Size Optimization run."""
        if self.study is None or self.study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        opt = (payload or {}).get("shape_opt") if isinstance(payload, dict) else None
        comp_meshes = (opt or {}).get("morphed_component_meshes") or []
        meshes = [entry["mesh"] for entry in comp_meshes if entry.get("mesh") is not None]
        if not meshes and isinstance(payload, dict) and payload.get("mesh") is not None:
            meshes = [payload["mesh"]]
        if not meshes:
            QtWidgets.QMessageBox.information(self, "Export Optimized STL", "No morphed mesh is available to export.")
            return
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.study.name).strip("_") or "optimized"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Optimized STL", f"{safe}_optimized.stl", "STL Files (*.stl)"
        )
        if not path:
            return
        from pylcss.cae.studies.shape_morphing import export_morphed_meshes_stl

        try:
            saved = export_morphed_meshes_stl(meshes, path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Export Optimized STL", str(exc))
            return
        self.statusBar().showMessage(f"Exported optimized STL to {saved.name}.")
        self.timeline.add_event(f"Exported optimized STL: {saved}")

    def apply_shape_opt_parameters(self) -> None:
        """Apply optimal parametric CAD values from a Shape & Size Optimization run back to the study."""
        if self.study is None or self.study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        opt = (payload or {}).get("shape_opt") if isinstance(payload, dict) else None
        best_vars = [v for v in (opt or {}).get("best_variables") or [] if v.get("kind") == "cad_param"]
        if not best_vars:
            QtWidgets.QMessageBox.information(
                self, "Apply CAD Parameters", "This optimization did not vary parametric CAD dimensions."
            )
            return
        from pylcss.cae.studies.shape_optimization import _apply_cad_param_values

        try:
            _apply_cad_param_values(self.study, best_vars, [float(v["optimal"]) for v in best_vars])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Apply CAD Parameters", str(exc))
            return
        self._set_modified()
        self.cache.clear()
        self.statusBar().showMessage(f"Applied {len(best_vars)} optimized CAD parameter(s) to the study.")
        self.timeline.add_event(f"Applied optimized CAD parameters ({len(best_vars)}).")

    def export_shape_opt_step(self) -> None:
        """Export optimized Shape or Size Optimization solid geometry as a watertight STEP file."""
        if self.study is None or self.study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        opt = (payload or {}).get("shape_opt") if isinstance(payload, dict) else None
        if not isinstance(opt, dict):
            QtWidgets.QMessageBox.information(self, "Export STEP", "Run the optimization first.")
            return
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.study.name).strip("_") or "optimized"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Optimized STEP", f"{safe}_optimized.step", "STEP Files (*.step *.stp)"
        )
        if not path:
            return
        from pylcss.cae.studies.shape_morphing import export_optimized_study_step

        study = self.study

        details = {}

        def _do_export():
            return export_optimized_study_step(study, opt, path, details=details)

        def _done(saved: Path) -> None:
            faceted = details.get("faceted_parts") or []
            note = f" Faceted surfaces for {', '.join(faceted)}." if faceted else ""
            self.statusBar().showMessage(f"Exported optimized STEP to {saved.name}.{note}")
            self.timeline.add_event(f"Exported optimized STEP: {saved}.{note}")
            opt["step_export"] = dict(details)
            self.refresh_current_page()

        self._run_task(_do_export, _done, "Exporting optimized STEP")

    def verify_shape_opt_step(self) -> None:
        """Create a fresh static analysis from the selected design's exported solid."""
        study = self.study
        if study is None or study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case)
        opt = (payload or {}).get("shape_opt")
        if not isinstance(opt, dict):
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Geometry for FEA Verification",
            "verification.step", "STEP Files (*.step *.stp)",
        )
        if not path:
            return
        from pylcss.cae.studies.shape_morphing import export_optimized_study_step
        from pylcss.cae.studies.shape_optimization import (
            export_verification_signature,
            map_verification_selections,
        )

        case_names = list(self.result.results)
        model, notes = derive_study(study, "fea", name=f"{study.name} (FEA Verification)")
        model.description = (
            f"Independent analysis of the exported selection from {study.name}. "
            f"Optimization status: {opt.get('status') or 'Completed'}."
        )

        def prepare():
            import cadquery as cq

            exported = export_optimized_study_step(study, opt, path, details=details)
            solids = cad_solids(cq.importers.importStep(str(exported)))
            if len(model.parts) > 1 and len(solids) != len(model.parts):
                raise StudyError("Split each source body into its own part before verifying this assembly.")
            for index, part in enumerate(model.parts):
                part.geometry.update({
                    "source": "CAD File", "filepath": str(exported.resolve()),
                    "solid_index": index if len(model.parts) > 1 else -1,
                    "translate_x": 0.0, "translate_y": 0.0, "translate_z": 0.0,
                    "rotation_angle_deg": 0.0,
                })
            unmapped, gap = map_verification_selections(study, opt, model)
            reselect_geometry = bool(unmapped)
            if unmapped:
                notes.append("Pick these selections on the exported CAD before solving: " + ", ".join(unmapped) + ".")
            else:
                notes.append(f"Supports and loads were moved to the matching exported faces (largest gap {gap:.2g} mm).")
            if details.get("faceted_parts"):
                notes.append("STEP contains faceted faces on " + ", ".join(details["faceted_parts"]) + ".")
            for name, deviation in (details.get("surface_deviation") or {}).items():
                if name not in (details.get("faceted_parts") or []):
                    notes.append(
                        f"{name}: the smooth STEP surface lies within {deviation['max_mm']:.2g} mm "
                        f"(mean {deviation['mean_mm']:.2g} mm) of the analysed mesh."
                    )
            model.info["optimization_verification"] = {
                **{key: opt.get(key) for key in ("stress_metric", "stress_limit_mpa",
                                               "displacement_limit_mm", "mass_limit_kg",
                                               "response_limits", "bonded_pairs")},
                "cases": case_names,
                "faceted_parts": details.get("faceted_parts", []),
                "signature_includes_scopes": True,
                "manual_scope_review": reselect_geometry,
                "model_signature": export_verification_signature(model),
                "setup_signature": export_verification_signature(model, include_scopes=True),
            }
            return model

        details = {}

        def complete(verified_model):
            specification = verified_model.info["optimization_verification"]
            requires_review = specification["manual_scope_review"] or bool(verified_model.issues())
            report = {
                "status": "Review verification setup" if requires_review else "Reanalysis pending",
                "study": verified_model.name,
                "faceted_parts": details.get("faceted_parts", []),
            }
            opt["verification"] = report
            opt["step_export"] = dict(details)
            self._add_session(_Session(verified_model, None, modified=True, verification_report=report),
                              list(dict.fromkeys(notes)))
            if not requires_review:
                self.run_study()

        self._run_task(prepare, complete, "Preparing independent FEA verification")

    def confirm_verification_scopes(self) -> None:
        study = self.study
        if study is None or self._execution_is_active():
            return
        verification = study.info.get("optimization_verification")
        if not verification:
            return
        flush_pending_edits(self)
        if issues := study.issues():
            QtWidgets.QMessageBox.warning(self, "Verification Scopes", "\n".join(issues))
            return
        from pylcss.cae.studies.shape_optimization import export_verification_signature

        model_signature = export_verification_signature(study)
        if model_signature != verification.get("model_signature"):
            QtWidgets.QMessageBox.warning(
                self, "Verification Scopes",
                "Geometry, materials, loads, and analysis settings must match the export verification study.",
            )
            return
        verification["setup_signature"] = export_verification_signature(study, include_scopes=True)
        verification["manual_scope_review"] = False
        if self._session and self._session.verification_report is not None:
            report = self._session.verification_report
            report.clear()
            report.update(status="Reanalysis pending", study=study.name)
        self.mark_dirty("solver")
        self.refresh_current_page()

    def export_results(self) -> None:
        self._export_simulation_results()

    def _export_simulation_results(self) -> None:
        payload = self._last_render_data
        if self.study is None or not isinstance(payload, dict):
            QtWidgets.QMessageBox.information(self, "Export Results", "Run the study first.")
            return
        active_export = getattr(self, "_result_export_worker", None)
        if active_export is not None and active_export.isRunning():
            self.statusBar().showMessage("A result export is already running.")
            return
        from .result_export import simulation_export_payload, validate_exportable_result

        try:
            validate_exportable_result(payload)
        except (ValueError, TypeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Export Results", str(exc))
            return

        has_multi_case = (
            self.active_case
            and self.result is not None
            and len(self.result.results) > 1
        )
        name = self.study.name + (f" {self.active_case}" if has_multi_case else "")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_") or "results"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Results", f"{safe}.json", "JSON Files (*.json);;HDF5 Files (*.h5)"
        )
        if not path:
            return
        is_h5 = path.lower().endswith(".h5")
        if not is_h5 and not path.lower().endswith(".json"):
            path += ".json"

        payload_snapshot = dict(payload)
        self.statusBar().showMessage(f"Exporting {Path(path).name}…")

        def _do_export() -> str:
            from pylcss.io_manager.data_io import DataExporter

            json_payload, datasets, metadata = simulation_export_payload(
                name, payload_snapshot, include_json=not is_h5
            )
            if is_h5:
                attrs = {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}
                for key, value in json_payload.get("summary", {}).items():
                    attrs[f"summary_{key}"] = value
                DataExporter.to_hdf5(path, datasets, attrs=attrs)
            else:
                DataExporter.to_json(path, json_payload)
            return path

        worker = TaskWorker(_do_export, self)
        self._result_export_worker = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _done(out_path: str) -> None:
            if self._result_export_worker is worker:
                self._result_export_worker = None
            self.statusBar().showMessage(f"Exported {out_path}", 10000)

        def _failed(message: str) -> None:
            if self._result_export_worker is worker:
                self._result_export_worker = None
            QtWidgets.QMessageBox.critical(self, "Export Results", message)

        worker.succeeded.connect(_done, queued)
        worker.failed.connect(_failed, queued)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def export_report_pdf(self, *, viewer=None) -> None:
        """Export a complete PDF engineering report (3-D views, setup, tables and charts)."""
        payload = None
        if self.result is not None:
            payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        if not isinstance(payload, dict):
            payload = self._last_render_data
        if self.study is None or not isinstance(payload, dict) or not payload:
            QtWidgets.QMessageBox.information(self, "Export Report (PDF)", "Run the study first.")
            return
        active_export = getattr(self, "_pdf_report_worker", None)
        if active_export is not None and active_export.isRunning():
            self.statusBar().showMessage("A PDF report export is already running.")
            return

        has_multi_case = (
            self.active_case
            and self.result is not None
            and len(self.result.results) > 1
        )
        name = self.study.name + (f" {self.active_case}" if has_multi_case else "")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_") or "simulation"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Report (PDF)", f"{safe}_report.pdf", "PDF Report (*.pdf)"
        )
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"

        from datetime import datetime
        from .report_export import (
            build_report_html,
            capture_viewer_snapshots,
            render_html_to_pdf,
            render_offscreen_snapshots,
            render_report_charts,
        )
        from pylcss.cae.user_interface.cad.result_presentation import analysis_label

        payload_snapshot = dict(payload)
        study_snapshot = self.study
        result_snapshot = self.result
        active_case = str(self.active_case or "")
        measurements = list(getattr(self.results, "_measurements", []) or [])
        target_viewer = viewer if viewer is not None else self.viewer

        self.statusBar().showMessage(f"Capturing 3-D views and building {Path(path).name}…")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            snapshots = capture_viewer_snapshots(target_viewer, payload_snapshot, study=study_snapshot)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        now = datetime.now()

        def _build_report_payload():
            snaps = snapshots or render_offscreen_snapshots(payload_snapshot, study=study_snapshot)
            charts = render_report_charts(payload_snapshot, study=study_snapshot)
            return build_report_html(
                study_snapshot,
                payload_snapshot,
                study_result=result_snapshot,
                active_case=active_case,
                measurements=measurements,
                snapshots=snaps,
                charts=charts,
                generated_at=now,
            )

        worker = TaskWorker(_build_report_payload, self)
        self._pdf_report_worker = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _done(built) -> None:
            if self._pdf_report_worker is worker:
                self._pdf_report_worker = None
            html_text, image_resources = built
            try:
                kind_label = analysis_label(payload_snapshot)
                if getattr(study_snapshot, "kind", "") == "shape_opt":
                    kind_label = "Shape Optimization"
                elif getattr(study_snapshot, "kind", "") == "size_opt":
                    kind_label = "Size Optimization"
                out_path = render_html_to_pdf(
                    path,
                    html_text,
                    image_resources,
                    header_left=str(study_snapshot.name or "PyLCSS Simulation"),
                    header_right=kind_label,
                    footer_left=f"PyLCSS CAE Engineering Report · {now.strftime('%Y-%m-%d %H:%M')}",
                )
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, "Export Report (PDF)", str(exc))
                return
            self.statusBar().showMessage(f"Exported PDF report: {out_path}", 10000)

        def _failed(message: str) -> None:
            if self._pdf_report_worker is worker:
                self._pdf_report_worker = None
            QtWidgets.QMessageBox.critical(self, "Export Report (PDF)", message)

        worker.succeeded.connect(_done, queued)
        worker.failed.connect(_failed, queued)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _import_cad(self) -> None:
        """Start a study from a CAD or mesh file."""
        from pylcss.io_manager.cad_io import CADImporter

        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import Geometry", "", CADImporter.get_filter_string())
        if not path:
            return
        if self.study is None:
            self.new_study("fea")
            if self.study is None:
                return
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

    # ======================================================================
    # Window
    # ======================================================================
    def apply_theme(self, theme_name: str) -> None:
        try:
            self.viewer.apply_theme(theme_name)
        except Exception:
            logger.debug("Viewer theme failed.", exc_info=True)
        self.results.apply_theme(theme_name)
        try:
            from pylcss.user_interface.common.theme_manager import retheme_widget_styles

            retheme_widget_styles(self, theme_name)
        except Exception:
            logger.debug("Widget theme failed.", exc_info=True)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        self._end_condition_placement()
        self._close_crash_curves()
        prepare_window_close(self)
        super().closeEvent(event)
        if event.isAccepted():
            self.viewer.shutdown()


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


def _entity_indices(viewer, payload, entity: str) -> list[int]:
    """Indices of the viewer's entities that a resolved selection contains."""
    if not isinstance(payload, dict):
        return []
    entities = payload.get("entities") or []
    candidates = _viewer_entities(viewer, entity)
    indices = []
    for item in entities:
        for index, candidate in enumerate(candidates):
            try:
                if not isinstance(candidate, dict) and hasattr(item, "isSame") and item.isSame(candidate):
                    indices.append(index)
                    break
            except Exception:
                continue
    return indices


def _viewer_entities(viewer, entity: str) -> list:
    return getattr(viewer, {"Face": "_all_occ_faces", "Edge": "_all_occ_edges",
                            "Vertex": "_all_occ_vertices"}[entity])


def _part_entities(shape, entity: str) -> list:
    import cadquery as cq

    if hasattr(shape, "toCompound"):
        shape = shape.toCompound()
    obj = shape if isinstance(shape, cq.Workplane) else cq.Workplane("XY").newObject([shape])
    return getattr(obj, {"Face": "faces", "Edge": "edges", "Vertex": "vertices"}[entity])().vals()
