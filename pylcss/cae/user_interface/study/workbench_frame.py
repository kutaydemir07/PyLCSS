# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How the study workbench is laid out: top bar, steps, model view and settings."""

from __future__ import annotations

import logging
from collections.abc import Iterator

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.shell_mesh import element_count
from pylcss.cae.user_interface.cad.cad_viewer import CQ3DViewer
from pylcss.cae.user_interface.cad.panels import ResultsPanel
from pylcss.translation import tr, tr_c, tr_name
from pylcss.user_interface.shell import (
    Command,
    CommandPalette,
    WorkspaceFrame,
    menu_commands,
    refresh_icons,
    set_icon,
)
from pylcss.user_interface.common.ui_kit import TwoLineButton, field_hint
from pylcss.user_interface.study_kinds import STUDY_GROUPS, STUDY_NAMES, add_study_kinds

from . import layouts
from .forms import Field, Section, SettingsForm
from .study_steps import condition_label, issue_key, needs_pick, study_steps

logger = logging.getLogger(__name__)

__all__ = ["WorkbenchFrameMixin"]


def _scroll_area() -> QtWidgets.QScrollArea:
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    return area


class WorkbenchFrameMixin:
    """Layout, step list, title menu and command search of the study workbench."""

    # ======================================================================
    # Layout
    # ======================================================================
    def _build_ui(self) -> None:
        self.frame = WorkspaceFrame()
        self.top_bar = self.frame.top_bar
        self.tree = self.frame.steps
        self._build_actions()
        self._build_results_panel()
        self._build_settings_column()

        self.viewer = CQ3DViewer()
        self.viewer.placement_face_clicked.connect(self._place_condition_on_face)
        self.viewer.picking_cancelled.connect(self._end_condition_placement)
        self.viewer.probes_changed.connect(lambda: self._refresh_result_tables(self._result_for_tables()))
        self.viewer.probe_table_requested.connect(lambda: self.show_result_tables("probe"))
        self.viewer.setMinimumWidth(320)
        self.viewer.result_field_changed.connect(self._on_viewer_result_field_changed)
        self.viewer.add_result_field_combo(self.results.field_combo)
        self.viewer.show_result_field_combo(False)
        self._selection_part_picker = None
        self._parts_menu = self.viewer.display_menu.addMenu(tr("Parts"))
        self._parts_menu.aboutToShow.connect(self._populate_parts_menu)
        self.viewer.display_menu.aboutToShow.connect(self._refresh_display_menu)

        # The model and, below it, the tables of a result.
        self.view_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.view_splitter.setHandleWidth(1)
        self.view_splitter.addWidget(self.viewer)
        self.view_splitter.setCollapsible(0, False)
        self.center_stack = QtWidgets.QStackedWidget()
        self.center_stack.addWidget(self._build_welcome())
        self.center_stack.addWidget(self.view_splitter)
        self.frame.center_layout.addWidget(self.center_stack)
        self.setCentralWidget(self.frame)

        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.currentItemChanged.connect(self._on_item_changed)
        self.tree.add_requested.connect(self._add_item)
        self.frame.next_clicked.connect(self._open_next_step)
        self.top_bar.attention_clicked.connect(self._open_first_issue)
        self.top_bar.search_requested.connect(self.open_command_palette)

        status = self.statusBar()
        status.setSizeGripEnabled(False)
        self.facts_label = QtWidgets.QLabel()
        status.addPermanentWidget(self.facts_label)
        status.addPermanentWidget(self.frame.steps_toggle)
        status.addPermanentWidget(self.frame.settings_toggle)

    def _build_actions(self) -> None:
        """Actions of the top bar; the window has them too, so their keys always work."""
        def action(text: str, slot, keys: str = "", tip: str = "", icon: str = "") -> QtGui.QAction:
            made = QtGui.QAction(text, self)
            made.triggered.connect(lambda _checked=False: slot())
            if keys:
                made.setShortcut(keys)
            if tip:
                made.setStatusTip(tip)
                made.setToolTip(tip)
            if icon:
                set_icon(made, icon)
            self.addAction(made)
            return made

        self.undo_action = action(tr("Undo"), self.undo, "Ctrl+Z", icon="ph.arrow-u-up-left")
        self.redo_action = action(tr("Redo"), self.redo, "Ctrl+Y", icon="ph.arrow-u-up-right")
        self.run_action = action(tr("Run study"), self.run_study, "F5")
        self.stop_action = action(tr("Stop"), self.stop_study, "Shift+F5", tr("Stop the running study"))
        action(tr("Find a command or setting"), self.open_command_palette, "Ctrl+K")
        self.top_bar.set_history_actions(self.undo_action, self.redo_action)
        self.top_bar.set_run_actions(self.run_action, self.stop_action)
        # A click must leave the focus in the field being edited: Run reads it first
        # and does not start when the entry is refused.
        self.top_bar.run_button.setFocusPolicy(QtCore.Qt.TabFocus)
        self.title_menu = QtWidgets.QMenu(self.top_bar)
        self.title_menu.setToolTipsVisible(True)
        self.title_menu.aboutToShow.connect(self._fill_title_menu)
        self.top_bar.title.set_menu(self.title_menu)

    def _build_results_panel(self) -> None:
        self.results = ResultsPanel()
        self.results.setVisible(False)
        self.results.field_requested.connect(lambda field: self.viewer.set_result_field(field))
        self.results.hidden_parts_requested.connect(lambda names: self.viewer.set_hidden_result_parts(names))
        self.results.open_results_page_requested.connect(self.show_result_tables)
        self.results.result_received.connect(self._refresh_result_tables)
        self.result_tables = None

    # -- tables and charts of a result -----------------------------------------
    def show_result_tables(self, tab: str = "overview") -> None:
        """Open the tables and charts of the result below the model."""
        opened = self.result_tables is None or self.result_tables.isHidden()
        if self.result_tables is None:
            from pylcss.cae.user_interface.cad.results_dialog import DetailedResultsWidget

            tables = DetailedResultsWidget()
            tables.setObjectName("ResultTables")
            tables.case_requested.connect(self.show_case)
            tables.calculated_field_requested.connect(self.edit_calculated_fields)
            tables.crash_time_requested.connect(self._seek_crash_time)
            self.viewer.crash_time_changed.connect(tables.set_crash_time)
            tables.export_pdf_requested.connect(self.export_report_pdf)
            tables.close_requested.connect(self.hide_result_tables)
            self.view_splitter.addWidget(tables)
            self.result_tables = tables
        self.result_tables.show()
        self._refresh_result_tables(self._result_for_tables())
        self.result_tables.select_tab(tab)
        if opened:
            height = max(self.view_splitter.height(), 400)
            self.view_splitter.setSizes([height * 11 // 20, height * 9 // 20])

    def _result_for_tables(self) -> dict | None:
        """The result that the tables show; a flow does not go through the result panel."""
        if self.study is not None and self.study.kind == "cfd":
            return self.result.primary if self.result is not None else None
        return self.results.data

    def _refresh_result_tables(self, data) -> None:
        tables = self.result_tables
        if tables is None or tables.isHidden():
            return
        tables.update_result(data, self.viewer.probe_reading())
        has_cases = (self.result is not None and isinstance(data, dict)
                     and data.get("type") in {"fea", "external_solver", "modal"})
        tables.set_load_cases(self.result.results if has_cases else (), self.active_case)
        time_ms = self.viewer.crash_playback_time()
        if time_ms is not None:
            tables.set_crash_time(time_ms)

    def hide_result_tables(self) -> None:
        """Close the tables."""
        self.viewer.vtkWidget.setFocus()  # otherwise the next button takes the keys
        self.result_tables.hide()

    def _build_welcome(self) -> QtWidgets.QWidget:
        """What the work area shows while no study is open."""
        page = QtWidgets.QWidget()
        page.setObjectName("StartPanel")
        outer = QtWidgets.QHBoxLayout(page)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch(1)
        column = QtWidgets.QWidget()
        column.setMaximumWidth(620)
        layout = QtWidgets.QVBoxLayout(column)
        layout.setSpacing(6)
        layout.addStretch(1)
        title = QtWidgets.QLabel(tr("Start a study"))
        title.setObjectName("StartTitle")
        layout.addWidget(title)
        layout.addSpacing(6)
        for group, kinds in STUDY_GROUPS:
            layout.addWidget(field_hint(group))
            for kind in kinds:
                button = TwoLineButton(kind.short)
                button.setToolTip(kind.tip)
                button.clicked.connect(lambda _checked=False, key=kind.key: self.new_study(key))
                layout.addWidget(button)
            layout.addSpacing(10)
        row = QtWidgets.QHBoxLayout()
        for text, slot in ((tr("Open…"), lambda: self.window().open_project()), (tr("Examples…"), self.choose_example)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(lambda _checked=False, run=slot: run())
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(2)
        outer.addWidget(column, 4)
        outer.addStretch(1)
        area = _scroll_area()
        area.setWidget(page)
        return area

    def _build_settings_column(self) -> None:
        self.editor_stack = QtWidgets.QStackedWidget()
        self.editor_stack.setObjectName("InspectorPanel")
        self.page_scroll = _scroll_area()
        self.editor_stack.addWidget(self.page_scroll)

        self.results_scroll = _scroll_area()
        self.results_column = QtWidgets.QWidget()
        results_layout = QtWidgets.QVBoxLayout(self.results_column)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(0)
        results_layout.addWidget(self.results)
        results_layout.addStretch(1)
        self._results_header = None
        self.live_run = None  # what a running shape or size optimization has found so far
        self.results_scroll.setWidget(self.results_column)
        self.editor_stack.addWidget(self.results_scroll)
        self.frame.set_settings_widget(self.editor_stack)

    def _refresh_display_menu(self) -> None:
        undeformed, extrema = self.results.display_switches_enabled()
        self.viewer._btn_undeformed.setEnabled(undeformed)
        self.viewer._btn_extrema.setEnabled(extrema)

    def _show_study_layout(self, has_study: bool) -> None:
        """Steps and settings are there only while a study is open."""
        self.center_stack.setCurrentIndex(1 if has_study else 0)
        if self.result_tables is not None and self.result is None:
            self.result_tables.hide()
        self.frame.steps_panel.setVisible(has_study and self.frame.steps_wanted())
        self.frame.set_has_settings(has_study)
        self.frame.steps_toggle.setVisible(has_study)
        self.facts_label.setVisible(has_study)
        for button in (self.top_bar.undo_button, self.top_bar.redo_button):
            button.setVisible(has_study)
        self.run_action.setVisible(has_study)

    # ======================================================================
    # Title, progress and facts
    # ======================================================================
    def _update_title(self) -> None:
        if self.study is None:
            self.top_bar.title.set_title(tr("No study open"))
            self.setWindowTitle(tr("PyLCSS CAE"))
            return
        project = f"{self.project.name} · " if self.project and self.project.name else ""
        kind = STUDY_NAMES[self.study.kind]
        self.top_bar.title.set_title(tr_name(self.study.name), tr("{kind} study", kind=kind))
        changed = " *" if self._modified else ""
        self.setWindowTitle(tr("{project}{tr_name}{changed} - PyLCSS CAE",
                               project=project, tr_name=tr_name(self.study.name), changed=changed))

    def _fill_title_menu(self) -> None:
        """The studies of the project and what can be done with the open one."""
        menu = self.title_menu
        menu.clear()
        if self.study is None:
            add_study_kinds(menu, self.new_study)
            return
        for session in self.sessions:
            kind = STUDY_NAMES[session.study.kind]
            entry = menu.addAction(f"{session.study.name}   {kind}",
                                   lambda s=session: self.switch_study(s))
            entry.setCheckable(True)
            entry.setChecked(session is self._session)
        menu.addSeparator()
        menu.addAction(tr("Name, description and checks"), lambda: self._select(("study", None)))
        add_study_kinds(menu.addMenu(tr("Use this setup in a new study")),
                        lambda kind: self.derive_study(kind, self._session))
        add_study_kinds(menu.addMenu(tr("New study")), self.new_study)
        menu.addAction(tr("Remove this study from the project\u2026"),
                       lambda: self.remove_from_project(self._session))

    def _set_progress(self, text: str, value=None, maximum=None) -> None:
        self._progress_text = str(text)
        self.top_bar.set_progress(self._progress_text, value, maximum)

    def _clear_progress(self) -> None:
        if self._execution_is_active() or self._task is not None:
            return
        self._progress_text = ""
        self.top_bar.clear_progress()

    def _mesh_counts(self) -> tuple[int, int] | None:
        """Elements and nodes of the meshes that are ready; never meshes."""
        study = self.study
        if study is not None and study.kind == "cfd":
            return self.flow_mesh_counts()
        if study is None or not study.uses_mesh or not study.parts:
            return None
        elements = nodes = 0
        for part in study.parts:
            try:
                mesh = self.cache.peek_mesh(part, study.mesh, controls=study.part_mesh_controls(part))
                elements += element_count(mesh)
                nodes += int(mesh.p.shape[1])
            except Exception:
                return None
        return elements, nodes

    # ======================================================================
    # Steps
    # ======================================================================
    def study_issues(self) -> list[str]:
        """What keeps the study from running, with the selections that find nothing on the geometry."""
        if self.study is None:
            return []
        try:
            issues = self.study.issues()
        except Exception:
            logger.debug("Could not check the study.", exc_info=True)
            return []
        return issues + (self._overlay.problems if self._overlay is not None else [])

    def _describe_steps(self):
        issues = self.study_issues()
        counts = self._mesh_counts()
        note, attention = self._results_note()
        primary = None
        if self.result is not None:
            primary = self.result.case(self.active_case) if self.active_case else self.result.primary
        steps = study_steps(
            self.study,
            issues=issues,
            mesh_elements=counts[0] if counts else None,
            hidden_parts=self._session.hidden_geometry_parts if self._session else (),
            result=primary,
            has_result=self.result is not None,
            result_note=note if attention else "",
            running=self.worker is not None and self._execution_is_active(),
        )
        self.top_bar.set_attention(len(issues), "\n".join(issues))
        if self.study.kind == "cfd":
            self.facts_label.setText(tr("{count:,} cells, mm, m/s, Pa", count=counts[0]) if counts else "mm, m/s, Pa")
        else:
            self.facts_label.setText(
                tr("{value:,} elements, {value_2:,} nodes, mm, N, MPa", value=counts[0], value_2=counts[1])
                if counts else "mm, N, MPa")
        return steps

    def refresh_outline(self) -> None:
        """Rebuild the step list and show the page of the current item."""
        if self.study is None:
            return
        tree = self.tree
        blocker = QtCore.QSignalBlocker(tree)
        tree.clear()
        selected = None
        for step in self._describe_steps():
            item = tree.add_step(step.title, step.key, state=step.state, summary=step.summary)
            if step.key == self._current_key:
                selected = item
            for row in step.rows:
                if row.adds:
                    tree.add_action_row(item, row.title, row.adds)
                    continue
                child = tree.add_item(item, row.title, row.key, attention=row.attention, muted=row.muted)
                if row.key == self._current_key:
                    selected = child
        if selected is None and self._current_key is not None:
            parent_kind = {"selection_sets": 0, "parts": 0}.get(self._current_key[0])
            if parent_kind is not None:
                selected = tree.topLevelItem(parent_kind)
        if selected is None and (self._current_key is None or self._current_key[0] != "study"):
            self._current_key = ("study", None)
        tree.setCurrentItem(selected)
        if selected is None:
            tree.clearSelection()
        tree.show_items_of_current()
        del blocker
        self._refresh_next_button()
        self._show_page(self._current_key)

    def _refresh_outline_labels(self) -> None:
        """Update the texts and marks of the steps without rebuilding the page."""
        if self.study is None:
            return
        steps = self._describe_steps()
        tree = self.tree
        same = tree.topLevelItemCount() == len(steps) and all(
            tree.topLevelItem(index).childCount() == len(step.rows) for index, step in enumerate(steps)
        )
        blocker = QtCore.QSignalBlocker(tree)
        if not same:
            # A setting added or removed a step or a row; keep the open page.
            tree.clear()
            selected = None
            for step in steps:
                item = tree.add_step(step.title, step.key, state=step.state, summary=step.summary)
                selected = item if step.key == self._current_key else selected
                for row in step.rows:
                    if row.adds:
                        tree.add_action_row(item, row.title, row.adds)
                    else:
                        child = tree.add_item(item, row.title, row.key, attention=row.attention, muted=row.muted)
                        selected = child if row.key == self._current_key else selected
            tree.setCurrentItem(selected)
            tree.show_items_of_current()
        else:
            for index, step in enumerate(steps):
                item = tree.topLevelItem(index)
                item.setText(0, step.title)
                tree.update_step(item, state=step.state, summary=step.summary)
                for position, row in enumerate(step.rows):
                    if row.adds is None:
                        tree.update_item(item.child(position), row.title, attention=row.attention, muted=row.muted)
        del blocker
        self._refresh_next_button()

    def _step_index(self) -> int | None:
        item = self.tree.currentItem()
        if item is None:
            return None
        return self.tree.indexOfTopLevelItem(item.parent() or item)

    def _refresh_next_button(self) -> None:
        index = self._step_index()
        following = self.tree.topLevelItem(index + 1) if index is not None else self.tree.topLevelItem(0)
        self.frame.set_next(following.text(0) if following is not None else None)

    def _open_next_step(self) -> None:
        index = self._step_index()
        item = self.tree.topLevelItem(index + 1 if index is not None else 0)
        if item is not None:
            self._open_item(item)

    def _open_item(self, item: QtWidgets.QTreeWidgetItem) -> None:
        self.tree.setCurrentItem(item)
        self.tree.scrollToItem(item)

    def _on_item_changed(self, current, _previous) -> None:
        if current is None:
            return
        self._end_pick_session()
        key = self.tree.key_of(current)
        if not isinstance(key, tuple):
            return
        self._current_key = self._only_condition(key) or key
        # The list must not change inside its own selection signal.
        QtCore.QTimer.singleShot(0, self._follow_current_key)
        self._show_page(self._current_key)

    def _only_condition(self, key: tuple) -> tuple | None:
        """A step with a single support or load opens that one."""
        kind, conditions = {"supports": ("support", self.study.supports), "loads": ("load", self.study.loads),
                            }.get(key[0], ("", ()))
        if len(conditions) == 1:
            return kind, conditions[0]
        return None

    def _follow_current_key(self) -> None:
        """Mark the item whose page is shown and open its step."""
        blocker = QtCore.QSignalBlocker(self.tree)
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while iterator.value() is not None:
            item = iterator.value()
            if self.tree.key_of(item) == self._current_key:
                self.tree.setCurrentItem(item)
                break
            iterator += 1
        self.tree.show_items_of_current()
        del blocker
        self._refresh_next_button()

    def _add_item(self, kind: str) -> None:
        if self.study is None or self._execution_is_active():
            return
        {
            "part": self.add_part,
            "support": self.add_support,
            "load": self.add_load,
            "boundary": self.add_boundary,
            "selection_set": self.add_selection_set,
        }[kind]()

    def _tree_menu(self, point: QtCore.QPoint) -> None:
        item = self.tree.itemAt(point)
        if item is None or self.study is None:
            return
        key = self.tree.key_of(item)
        if not isinstance(key, tuple):
            key = (f"{key}s", None)
        kind, obj = key
        if item.parent() is None and kind == "part":
            kind = "parts" if not self.study.single_part else "part"
        menu = QtWidgets.QMenu(self.tree)
        if kind == "parts":
            menu.addAction(tr("Add part"), self.add_part)
        elif kind == "supports":
            menu.addAction(tr("Add support"), self.add_support)
            menu.addAction(tr("Add support without picking a face"),
                           lambda: self._add_condition_without_face("support"))
        elif kind == "loads":
            menu.addAction(tr("Add load"), self.add_load)
            menu.addAction(tr("Add load without picking a face"), lambda: self._add_condition_without_face("load"))
        elif kind == "selection_set":
            menu.addAction(tr("Rename…"), lambda: self.rename_selection_set(obj))
            menu.addAction(tr("Delete"), lambda: self.remove_selection_set(obj))
        elif kind == "coordinate_system":
            menu.addAction(tr("Delete"), lambda: self.remove_coordinate_system(obj))
        elif kind == "boundaries":
            menu.addAction(tr("Add boundary condition"), self.add_boundary)
        elif kind in {"support", "load", "boundary"}:
            menu.addAction(tr("Rename…"), lambda: self._rename_condition_dialog(obj))
            menu.addAction(tr("Duplicate"), lambda: self.duplicate_condition(obj))
            menu.addAction(tr("Unsuppress") if not obj.is_enabled() else tr("Suppress"),
                           lambda: self.set_condition_suppressed(obj, obj.is_enabled()))
            menu.addSeparator()
            menu.addAction(tr("Delete"), lambda: self.remove_item(obj))
        elif kind == "part":
            hidden = obj.name in self._session.hidden_geometry_parts
            menu.addAction(tr("Show part") if hidden else tr("Hide part"), lambda: self._set_part_visible(obj, hidden))
            menu.addAction(tr("Show only this part"), lambda: self._isolate_geometry_part(obj))
            menu.addAction(tr("Show all parts"), self._show_all_geometry_parts)
            if len(self.study.parts) > 1:
                menu.addSeparator()
                menu.addAction(tr("Delete"), lambda: self.remove_item(obj))
        if not menu.isEmpty():
            menu.exec(self.tree.viewport().mapToGlobal(point))

    def open_setup_issue(self, issue: str) -> None:
        """Show the editor most directly related to a study check."""
        if issue == self.study.solver_issue():
            from pylcss.cae.user_interface.solver_programs import SolverProgramsDialog

            SolverProgramsDialog(self).exec()
            self._select(("study", None))
            return
        key = issue_key(self.study, issue)
        if key is not None:
            self._select(self._only_condition(key) or key)

    def _open_first_issue(self) -> None:
        issues = self.study_issues()
        if len(issues) == 1:
            self.open_setup_issue(issues[0])
        elif issues:
            self._select(("study", None))

    def _first_open_key(self) -> tuple:
        """Where work goes on in a study that was just opened."""
        study = self.study
        for issue in self.study_issues() if self._session.was_opened else ():
            key = issue_key(study, issue)
            if key is not None:
                key = self._only_condition(key) or key
                return ("part", study.parts[0]) if key == ("parts", None) and len(study.parts) == 1 else key
        return ("part", study.parts[0]) if len(study.parts) == 1 else ("parts", None)

    # Names that other modules use.
    _condition_label = staticmethod(condition_label)
    _needs_pick = staticmethod(needs_pick)

    # ======================================================================
    # Command search
    # ======================================================================
    def open_command_palette(self) -> None:
        palette = CommandPalette(self.commands(), self)
        palette.show_below(self.top_bar.search)

    def commands(self) -> Iterator[Command]:
        """Everything that the search can open or run, the nearest first."""
        if self.study is not None:
            for index in range(self.tree.topLevelItemCount()):
                step = self.tree.topLevelItem(index)
                yield Command(step.text(0), tr_c("workspace", "Step"), lambda i=step: self._open_item(i))
                for position in range(step.childCount()):
                    row = step.child(position)
                    key = self.tree.key_of(row)
                    if isinstance(key, tuple):
                        yield Command(row.text(0), step.text(0), lambda k=key: self._select(k))
                    else:
                        yield Command(row.text(0).lstrip("+ "), step.text(0), lambda k=key: self._add_item(k))
            for action in (self.run_action, self.stop_action, self.undo_action, self.redo_action):
                if action.isEnabled() and action.isVisible():
                    yield Command(action.text(), "", action.trigger,
                                  action.shortcut().toString(QtGui.QKeySequence.NativeText))
        yield from menu_commands(self.top_bar.menu)
        if self.study is not None:
            yield Command(tr("Fit the whole model"), tr("View"), self.viewer._fit_visible_geometry, "F")
            yield from menu_commands(self.viewer.views_menu, tr("View"))
            yield from menu_commands(self.viewer.display_menu, tr("Display"))
            yield from self._setting_commands()
            yield from menu_commands(self.title_menu, tr("Studies"))

    def _setting_commands(self) -> Iterator[Command]:
        study = self.study
        groups = []
        if study.kind == "cfd":
            from pylcss.cae.user_interface.flow import layouts as flow_layouts

            groups += [
                (tr("Flow region"), ("region", None), study.solver, flow_layouts.region_layout),
                (tr("Fluid"), ("fluid", None), study.solver, lambda _study: flow_layouts.fluid_layout()),
                (tr("Mesh"), ("mesh", None), study.solver, lambda _study: flow_layouts.mesh_layout()),
                (tr("Analysis"), ("solver", None), study.solver, lambda _study: flow_layouts.solver_layout())]
        if study.uses_mesh:
            groups.append((tr("Mesh"), ("mesh", None), study.mesh, layouts.mesh_layout))
        if study.kind == "fea":
            groups.append((tr("Analysis"), ("solver", None), study.solver, layouts.fea_solver_layout))
        elif study.kind == "crash":
            groups.append((tr("Analysis"), ("solver", None), study.solver, layouts.crash_solver_layout))
        elif study.kind in {"shape_opt", "size_opt"}:
            groups.append((tr("Optimization"), ("solver", None), study.solver, layouts.shape_opt_solver_layout))
        if study.uses_material:
            for part in study.parts:
                groups.append((part.name, ("part", part), part.material, layouts.material_layout))
        for step, key, block, layout in groups:
            try:
                sections = layout(study)
            except Exception:
                logger.debug("No settings to search on %s.", step, exc_info=True)
                continue
            for section in sections:
                shown = section.visible is None or section.visible(block)
                for field in (section.fields if isinstance(section, Section) else (section,)):
                    if not shown or not isinstance(field, Field) or not block.has_property(field.name):
                        continue
                    if field.visible is not None and not field.visible(block):
                        continue
                    label = field.label
                    yield Command(label, step, lambda k=key, n=field.name: self.reveal_setting(k, n))

    def reveal_setting(self, key: tuple, name: str) -> None:
        """Open the page of *key* and put the cursor into the setting *name*."""
        self.frame.show_settings(True)
        self._select(key)
        page = self.page_scroll.widget()
        for form in page.findChildren(SettingsForm) if page is not None else ():
            editor = form.widgets.get(name)
            if editor is None:
                continue
            panel = editor.parentWidget()
            while panel is not None and panel is not page:
                if hasattr(panel, "set_expanded"):
                    panel.set_expanded(True)
                panel = panel.parentWidget()
            QtCore.QTimer.singleShot(0, editor, lambda: self.page_scroll.ensureWidgetVisible(editor, 20, 80))
            editor.setFocus(QtCore.Qt.ShortcutFocusReason)
            return

    # ======================================================================
    # Theme
    # ======================================================================
    def apply_theme(self, theme_name: str) -> None:
        refresh_icons(self)
        self.viewer.apply_theme(theme_name)
        if self.result_tables is not None:
            self.result_tables.apply_theme(theme_name)
        self._flow_theme_changed(theme_name)
