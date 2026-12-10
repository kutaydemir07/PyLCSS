# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The CAE workbench: choose FEA, Crash, Topology Optimization or Lattice Infill.

The left column holds the study outline and the editor of the selected item;
the centre is the 3D viewer; the right column summarises results. Each study
type lists only the items it needs, in the order they are filled in.
"""

from __future__ import annotations

import logging
import os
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
)
from pylcss.cae.studies.project import (
    OPEN_FILE_FILTER,
    PROJECT_FILE_FILTER,
    PROJECT_SUFFIX,
    derive_study,
    read_project,
    save_project,
)
from pylcss.cae.studies.runner import GeometryCache, StudyResult, prepare_density_settings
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
                                      "thicknesses for stress or weight targets."),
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
        self.left_stack.setMinimumWidth(320)
        self.left_stack.addWidget(self._build_welcome())
        self.left_stack.addWidget(self._build_study_column())

        self.viewer = CQ3DViewer()
        self.viewer.setMinimumWidth(420)
        self.viewer.result_field_changed.connect(self._on_viewer_result_field_changed)

        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.main_splitter.addWidget(self.left_stack)
        self.main_splitter.addWidget(self.viewer)
        for index in range(2):
            self.main_splitter.setCollapsible(index, False)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([400, 1200])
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
        layout.addWidget(header)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.currentItemChanged.connect(self._on_item_changed)
        splitter.addWidget(self.tree)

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
        splitter.addWidget(self.editor_stack)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([230, 600])
        self.tree_splitter = splitter
        self._tree_sized_by_user = False
        splitter.splitterMoved.connect(lambda *_: setattr(self, "_tree_sized_by_user", True))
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
        self.sessions = [] if study is None else [_Session(study, path)]
        self.project_file = None
        self._project_modified = False
        self._activate(self.sessions[0] if self.sessions else None)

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
        self.active_case = session.active_case if session is not None else None
        self.cache = session.cache if session is not None else GeometryCache()
        self._modified = bool(session.modified) if session is not None else False
        self._last_render_data = self._last_rendered_node = self._last_rendered_geom = None
        self._displayed_part_name = None
        self._overlay = None
        self._tree_sized_by_user = False
        self.results.clear_results()
        self.results.setVisible(False)
        self.viewer.set_hidden_result_parts((), rerender=False)
        self.viewer.clear()
        self.viewer.render_non_design_layers([])
        if study is None:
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
            study = Study.load(resolved)
        except (OSError, StudyError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Add Study", f"Could not open {Path(path).name}:\n{exc}")
            return
        if not self._confirm_code(study, resolved):
            return
        if self.study is None:
            self._set_study(study, resolved)
        else:
            self._add_session(_Session(study, resolved))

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

    def _open_project(self) -> None:
        if not self._confirm_discard():
            return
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
                study = Study.load(study_path)
            except (OSError, StudyError, ValueError) as exc:
                problems.append(f"{study_path.name}: {exc}")
                continue
            if self._confirm_code(study, str(study_path)):
                sessions.append(_Session(study, str(study_path)))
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

    def load_study_file(self, path: str) -> bool:
        try:
            study = Study.load(path)
        except (OSError, StudyError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Open Study", f"Could not open {Path(path).name}:\n{exc}")
            return False
        if not self._confirm_code(study, path):
            return False
        self._set_study(study, str(Path(path).resolve()))
        self.timeline.add_event(f"Opened {path}")
        self.statusBar().showMessage(f"Opened {Path(path).name}")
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
            target = self.study.save(path)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "Save Study", f"Could not save:\n{exc}")
            return False
        self.current_file = str(target.resolve())
        if old_dir != self.study.project_dir:
            # Relative file paths now resolve against the new folder.
            self.cache.clear()
        self._modified = False
        self._stash_session()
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
            target = session.study.save(path)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "Save Study", f"Could not save:\n{exc}")
            return False
        session.path = str(target.resolve())
        session.modified = False
        return True

    def save_project_file(self) -> bool:
        """Save every study of the project and the project file listing them."""
        if not self.sessions:
            return False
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

    def _set_modified(self) -> None:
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
    def _fit_tree_height(self) -> None:
        """Give the outline the height of its rows, up to half the column."""
        if self._tree_sized_by_user:
            return
        total = sum(self.tree_splitter.sizes())
        if total <= 0:
            return
        rows, index = 0, self.tree.model().index(0, 0)
        while index.isValid():
            rows += 1
            index = self.tree.indexBelow(index)
        row_height = max(self.tree.sizeHintForRow(0), 18)
        wanted = rows * row_height + 2 * self.tree.frameWidth() + 8
        height = max(min(wanted, total // 2), min(160, total // 3))
        self.tree_splitter.setSizes([height, total - height])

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
                add(parts, part.name, ("part", part), icon="fa5s.cube")
        if study.uses_mesh:
            mesh = study.mesh
            text = f"Mesh · {mesh.get_property('mesh_type')} {mesh.get_property('element_size'):g} mm"
            add(root, text, ("mesh", None), icon="fa5s.th")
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
        QtCore.QTimer.singleShot(0, self._fit_tree_height)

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
        modal = (study.kind == "fea" and getattr(study.solver, "is_modal", False)
                 and not study.solver.get_property("prestressed_modal"))
        if study.uses_loads and not modal:
            menu.addAction("Load", self.add_load)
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
        elif kind == "part" and not self.study.single_part and len(self.study.parts) > 1:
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
        if kind in {"study", "parts", "mesh", "supports", "loads", "load_cases", "solver"}:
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
        if kind == "solver":
            return pages.SolverPage(self)
        if kind in {"supports", "loads", "parts"}:
            page = pages.Page(self, {"supports": "Supports", "loads": "Loads", "parts": "Parts"}[kind])
            add = QtWidgets.QPushButton({"supports": "Add Support", "loads": "Add Load", "parts": "Add Part"}[kind])
            add.clicked.connect({"supports": self.add_support, "loads": self.add_load, "parts": self.add_part}[kind])
            page.body.addWidget(add)
            return page
        return pages.StudyPage(self)

    def refresh_current_page(self) -> None:
        self._show_page(self._current_key)

    def _select(self, key: tuple) -> None:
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
        study = self.study
        support = SupportSettings(study.unique_name("Fixed Support", (s.name() for s in study.supports)))
        support.selection.set_property("part", study.parts[0].name if study.parts else "")
        support._project_dir = support.selection._project_dir = study.project_dir
        study.supports.append(support)
        self.mark_dirty("condition")
        self._select(("support", support))
        QtCore.QTimer.singleShot(0, self._pick_on_current_page)

    def add_load(self) -> None:
        study = self.study
        load = LoadSettings(study.unique_name("Force", (l.name() for l in study.loads)))
        load.selection.set_property("part", study.parts[0].name if study.parts else "")
        load._project_dir = load.selection._project_dir = study.project_dir
        study.loads.append(load)
        for case in study.load_cases:
            case.loads.append(load.name())
        self.mark_dirty("condition")
        self._select(("load", load))
        QtCore.QTimer.singleShot(0, self._pick_on_current_page)

    def _pick_on_current_page(self) -> None:
        """A new support or load opens in picking mode: the first click selects."""
        page = self.page_scroll.widget()
        editor = getattr(page, "selection_editor", None)
        if editor is None or not editor.isVisibleTo(page) or not editor.is_pick_mode():
            return
        self.start_pick(editor)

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
            for condition in study.conditions():
                if condition.selection.get_property("part") == obj.name:
                    condition.selection.set_property("part", study.parts[0].name)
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
        for condition in study.conditions():
            if condition.selection.get_property("part") == part.name:
                condition.selection.set_property("part", name)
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
        self._set_modified()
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
        if what in {"geometry", "parts"} and self.study is not None:
            if self.study.kind in {"topopt", "lattice"}:
                self.study.solver.inputs = {}
            if what == "geometry" and part is not None:
                self._schedule_preview(part)
        # "analysis": the analysis type changed which conditions take part.
        if what in {"condition", "selection", "mesh", "parts", "geometry", "load_cases", "analysis"}:
            self._overlay = None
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
        if self.study.kind in {"shape_opt", "size_opt"}:
            opt = primary.get("shape_opt") or {}
            if opt and not opt.get("feasible", True):
                return "Results · Review", True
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
        try:
            timer.timeout.disconnect()
        except (RuntimeError, TypeError):
            pass
        timer.timeout.connect(lambda p=part: self.preview_part(p))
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

    def build_geometry(self, *, then: Callable[[], None] | None = None) -> None:
        """Build every part's geometry in the background, then call *then*."""
        study = self.study
        if study is None or not study.parts:
            return
        missing = [p for p in study.parts if self._cached_shape(p) is None]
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

    def preview_part(self, part: Part, force: bool = False) -> None:
        if self.study is None or part not in self.study.parts or self._execution_is_active():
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
            if value is not None and (self._current_key == ("part", part) or force):
                self._render_object(value, part_name=part.name)

        def build():
            return self._build_part_isolated(part, split_solids=can_auto_split)

        self._run_task(build, done, f"Building {part.name}")

    def show_all_parts(self) -> None:
        study = self.study
        if study is None or not study.parts or self._execution_is_active():
            return
        if self.result is not None and self._current_key and self._current_key[0] == "results":
            return

        def render():
            if self._current_key is None or self._current_key[0] in {"part", "support", "load", "impact"}:
                return
            shapes = [self._cached_shape(part) for part in study.parts]
            if any(shape is None for shape in shapes):
                return
            if len(shapes) == 1:
                self._render_object(shapes[0], part_name=None)
                return
            cad = [shape for shape in shapes if is_cad_shape(shape)]
            if cad:
                self._render_object(_compound(cad), part_name=None)

        self.build_geometry(then=render)

    def _render_object(self, obj, *, part_name: str | None = None) -> None:
        """Draw geometry, a mesh or a solver result in the viewer."""
        if obj is None:
            return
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
            if shown_part is None or not isinstance(entry, dict):
                return True
            owner = entry.get("part")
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
        self._overlay_pending = True

        def done(overlay):
            self._overlay_pending = False
            if study is not self.study:
                return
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
            mesh = self.cache.peek_mesh(part, study.mesh)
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

    def generate_mesh(self) -> None:
        study = self.study
        if study is None or not study.parts:
            return
        flush_pending_edits(self)
        mesh_settings = study.mesh

        def task():
            active = lambda: (self._task is not None and self._task.isInterruptionRequested())
            return [
                (part.name, self.cache.mesh(part, mesh_settings, cancel_callback=active))
                for part in study.parts
            ]

        def done(meshes):
            self.mesh_status_changed.emit(self._format_mesh_summary(meshes))
            if meshes:
                display_mesh = self._combine_meshes_for_preview(meshes)
                self._render_object({"type": "mesh", "mesh": display_mesh}, part_name=None)
            self.statusBar().showMessage("Mesh generated.", 6000)

        self._run_task(task, done, "Meshing")

    def show_selection(self, selection) -> None:
        """Show the selection's part and highlight what the selection picks."""
        study = self.study
        if study is None or not study.parts:
            return
        try:
            part = study.part(str(selection.get_property("part") or "") or None)
        except StudyError:
            part = study.parts[0]
        mesh_settings = self._shape_mesh_settings(part)

        def highlight(shape):
            if self._current_key is None or self._current_key[0] not in {"support", "load", "impact", "mesh"}:
                return
            # Redrawing the part would reframe the camera on every click in the tree.
            if self._last_rendered_geom is not shape:
                self._render_object(shape, part_name=part.name)
            self._highlight_selection(selection, shape)

        shape = self._cached_shape(part)
        if shape is not None:
            highlight(shape)
        else:
            self._run_task(lambda: self.cache.shape(part, mesh_settings), highlight, f"Building {part.name}")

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
        if shape is None:
            return None
        for direction in (">X", "<X", ">Y", "<Y", ">Z", "<Z"):
            probe = selection.copy()
            probe.set_property("selector_type", "Direction", push_undo=False)
            probe.set_property("direction", direction, push_undo=False)
            try:
                payload = probe.resolve(shape)
            except StudyError:
                continue
            if set(_entity_indices(self.viewer, payload, "Face")) == picked:
                return direction
        return None

    def _highlight_selection(self, selection, shape) -> None:
        entity = str(selection.get_property("entity_type") or "Face").title()
        method = str(selection.get_property("selector_type") or "Picked")
        show = {"Edge": self.viewer.highlight_edges,
                "Vertex": self.viewer.highlight_vertices}.get(entity, self.viewer.highlight_faces)
        if method == "Mesh Condition":
            show([])
            self.selection_resolved.emit(selection, -1, "", "")
            return
        if method == "Picked":
            indices = selection.picked_indices()
        else:
            try:
                payload = selection.resolve(shape)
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
        show(indices)
        self.selection_resolved.emit(selection, len(set(indices)), entity.lower(), "")

    def start_pick(self, editor, *, _retried: bool = False) -> None:
        """Pick entities of the selection's part in the viewer."""
        try:
            if editor.isHidden():
                return
            selection = editor.selection
        except RuntimeError:
            return
        study = self.study
        if study is None:
            return
        try:
            part = study.part(str(selection.get_property("part") or "") or None)
        except StudyError as exc:
            QtWidgets.QMessageBox.information(self, "Pick", str(exc))
            return
        shape = self._cached_shape(part)
        if shape is None:
            if _retried:
                self.statusBar().showMessage(
                    f"Could not build geometry for {part.name}; fix the part before picking.", 8000
                )
                return
            self.preview_part(part, force=True)
            self._run_task(
                lambda: True,
                lambda _v: self.start_pick(editor, _retried=True),
                "Preparing picker",
            )
            return
        self._end_pick_session()
        self._render_object(shape, part_name=part.name)
        viewer = self.viewer
        entity = str(selection.get_property("entity_type") or "Face").title()
        if entity == "Edge":
            signal = viewer.edge_picked
            ok = viewer.enable_edge_picking_mode(multi_select=True)
        elif entity == "Vertex":
            signal = viewer.vertex_picked
            ok = viewer.enable_vertex_picking_mode(multi_select=True)
        else:
            signal = viewer.face_picked
            has_faces = bool(getattr(viewer, "_all_occ_faces", None))
            if not has_faces and hasattr(viewer, "ensure_mesh_face_picking"):
                has_faces = bool(viewer.ensure_mesh_face_picking())
            ok = has_faces
            if ok:
                viewer.enable_picking_mode(multi_select=True)
        if not ok:
            QtWidgets.QMessageBox.information(
                self, "Pick", f"The displayed geometry has no pickable {entity.lower()}s."
            )
            return
        # Start from what is already picked: a click replaces it, Ctrl adds, Shift removes.
        if editor.is_pick_mode():
            viewer.preset_picked(selection.picked_indices())
        all_entities = getattr(viewer, {"Face": "_all_occ_faces", "Edge": "_all_occ_edges",
                                        "Vertex": "_all_occ_vertices"}[entity], [])

        def done(picked):
            self._end_pick_session()
            indices = []
            for item in picked:
                if isinstance(item, dict):
                    stored = item.get("stored_index", item.get("face_index", item.get("entity_index")))
                    if stored is not None:
                        indices.append(int(stored))
                    continue
                for index, candidate in enumerate(all_entities):
                    try:
                        if item.isSame(candidate) if hasattr(item, "isSame") else item is candidate:
                            indices.append(index)
                            break
                    except Exception:
                        if item is candidate:
                            indices.append(index)
                            break
            editor.set_picked(indices)
            self._highlight_selection(selection, shape)
            self.statusBar().showMessage(f"{len(set(indices))} {entity.lower()}(s) selected.", 6000)

        def cancel():
            self._end_pick_session()
            self._highlight_selection(selection, shape)

        live = editor.show_live_count
        signal.connect(done)
        viewer.picking_cancelled.connect(cancel)
        viewer.pick_selection_changed.connect(live)
        self._pick_session = (signal, done, cancel, live, editor)
        editor.set_picking(True)
        self.statusBar().showMessage(
            f"Select {entity.lower()}s on {part.name}: click selects, Ctrl+click adds or removes, "
            "Shift+click removes. Press Done when finished."
        )

    def finish_pick(self) -> None:
        """Confirm the open picking session (the panel's Done button)."""
        if self._pick_session is not None:
            self.viewer.finish_picking()

    def cancel_pick(self) -> None:
        self._end_pick_session()

    def _end_pick_session(self) -> None:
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
        running = self._execution_is_active()
        sub_running = bool(self._active_topopt_subworkers())
        task_running = self._task is not None and self._task.isRunning()
        has_study = self.study is not None
        is_lattice = has_study and self.study.kind == "lattice"
        self.run_action.setText("Generate Lattice" if is_lattice else "Run")
        self.run_action.setEnabled(has_study and not running and not sub_running)
        self.stop_action.setEnabled(running or sub_running or task_running)
        self.save_action.setEnabled(has_study)
        if self._results_header is not None:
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
        worker.progress.connect(self._on_progress, QtCore.Qt.QueuedConnection)
        worker.succeeded.connect(self._on_succeeded, QtCore.Qt.QueuedConnection)
        worker.failed.connect(self._on_failed, QtCore.Qt.QueuedConnection)
        worker.cancelled.connect(self._on_cancelled, QtCore.Qt.QueuedConnection)
        worker.finished.connect(self._on_worker_finished, QtCore.Qt.QueuedConnection)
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
        worker.progress.connect(self._on_progress, QtCore.Qt.QueuedConnection)
        worker.succeeded.connect(self._on_input_written, QtCore.Qt.QueuedConnection)
        worker.failed.connect(self._on_failed, QtCore.Qt.QueuedConnection)
        worker.cancelled.connect(self._on_cancelled, QtCore.Qt.QueuedConnection)
        worker.finished.connect(self._on_worker_finished, QtCore.Qt.QueuedConnection)
        self._set_progress("Writing input file")
        self.statusBar().showMessage("Writing input file…")
        worker.start()
        self._update_actions()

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
        if worker is None or not worker.isRunning():
            return
        from pylcss.user_interface.background_shutdown import stop_detached_workers

        stop_detached_workers([worker])
        self.worker = None
        self._clear_progress()
        self._update_actions()
        message = f"{self.study.title} stopped." if self.study is not None else "Study stopped."
        self.statusBar().showMessage(message, 8000)
        self.timeline.add_event(message)

    def _on_worker_finished(self) -> None:
        worker = self.worker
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
        self.result = result
        self.active_case = next(iter(result.results), None)
        message = message or (
            f"Lattice generated in {result.elapsed_s:.1f} s."
            if study.kind == "lattice" else f"{study.title} finished in {result.elapsed_s:.1f} s."
        )
        display_error = (result.primary or {}).get("_lattice_display_error")
        if display_error:
            message += f" Lattice preview unavailable; the mesh remains available for STL export ({display_error})."
        self.statusBar().showMessage(message, 15000)
        self.timeline.add_event(message)
        self.results.setVisible(True)
        self._current_key = ("results", None)
        self.refresh_outline()

    def _on_failed(self, message: str) -> None:
        self.statusBar().showMessage("Study failed.", 10000)
        self.timeline.add_event(f"Study failed: {message}")
        QtWidgets.QMessageBox.warning(self, f"{self.study.title} Failed", message)

    def _on_cancelled(self) -> None:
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
        filters = {"STEP": "STEP Files (*.step *.stp)", "STL": "STL Files (*.stl)", "3MF": "3MF Lattice (*.3mf)"}
        suffixes = {"STEP": (".step", ".stp"), "STL": (".stl",), "3MF": (".3mf",)}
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

    def show_case(self, case: str | None = None, *, render_viewer: bool = True) -> None:
        result = self.result
        if result is None:
            return
        payload = result.case(case) if case else result.primary
        if payload is None:
            return
        self.active_case = case or next(iter(result.results))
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

    def refilter_crash_results(self) -> None:
        """Process the crash result again with the CFC classes set on the Results page."""
        from pylcss.cae.solver_backends.opencourant_results import refilter_crash_result
        from pylcss.cae.studies.solvers import parse_cfc

        study, result = self.study, self.result
        if study is None or study.kind != "crash" or result is None:
            return
        self._set_modified()
        try:
            acceleration_cfc = parse_cfc(study.solver.get_property("acceleration_cfc"), 60)
            force_cfc = parse_cfc(study.solver.get_property("force_cfc"), 600)
        except (TypeError, ValueError):
            return
        changed = False
        for payload in result.results.values():
            changed |= refilter_crash_result(
                payload, acceleration_cfc=acceleration_cfc, force_cfc=force_cfc
            )
        if not changed:
            return
        result.warnings = [str(w) for p in result.results.values() for w in p.get("warnings") or []]
        curves_open = self._crash_curves_dialog is not None
        self._close_crash_curves()
        self.timeline.add_event(f"Crash histories filtered: force CFC {force_cfc}, acceleration CFC {acceleration_cfc}")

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
        if self.study is not None and self.study.kind == "lattice" and self.result is not None:
            self.topopt_panel._export_topopt_unified(
                self.study.solver, export_format="STL", prompt=True,
            )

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

        def _do_export():
            return export_optimized_study_step(study, opt, path)

        def _done(saved: Path) -> None:
            self.statusBar().showMessage(f"Exported optimized STEP to {saved.name}.")
            self.timeline.add_event(f"Exported optimized STEP: {saved}")

        self._run_task(_do_export, _done, "Exporting optimized STEP")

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
    candidates = getattr(viewer, {"Face": "_all_occ_faces", "Edge": "_all_occ_edges",
                                  "Vertex": "_all_occ_vertices"}.get(entity, "_all_occ_faces"), [])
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
