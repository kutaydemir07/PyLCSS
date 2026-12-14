# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Standalone CAE workspace for CAD, meshing, simulation and optimization."""

from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.study import StudyWorkbench
from pylcss.user_interface.background_shutdown import prepare_window_close
from pylcss.user_interface.common.theme_manager import (
    THEMES,
    apply_theme,
    current_theme,
    is_theme_applied,
    retheme_widget_styles,
)


_MENUBAR_DARK_QSS = """
    QMenuBar {
        background-color: #181a1f;
        color: #d1d5db;
        border-bottom: 1px solid #282c34;
        padding: 2px 6px;
        font-family: "Segoe UI";
        font-size: 12px;
    }
    QMenuBar::item {
        background: transparent;
        padding: 5px 12px;
        border-radius: 4px;
        color: #d1d5db;
    }
    QMenuBar::item:selected {
        background-color: #242933;
        color: #ffffff;
    }
    QMenuBar::item:pressed {
        background-color: #1c2027;
        color: #d29922;
    }
    QMenu {
        background-color: #21252b;
        border: 1px solid #323844;
        border-radius: 6px;
        padding: 4px;
        color: #e0e4ea;
    }
    QMenu::item {
        padding: 6px 24px 6px 16px;
        border-radius: 4px;
        font-size: 11px;
    }
    QMenu::item:selected {
        background-color: #2b3240;
        color: #d29922;
    }
    QMenu::separator {
        height: 1px;
        background: #2d333f;
        margin: 4px 6px;
    }
"""

_MENUBAR_LIGHT_QSS = """
    QMenuBar {
        background-color: #ffffff;
        color: #344054;
        border-bottom: 1px solid #e2e8f0;
        padding: 2px 6px;
        font-family: "Segoe UI";
        font-size: 12px;
    }
    QMenuBar::item {
        background: transparent;
        padding: 5px 12px;
        border-radius: 4px;
        color: #344054;
    }
    QMenuBar::item:selected {
        background-color: #f1f5f9;
        color: #0f172a;
    }
    QMenuBar::item:pressed {
        background-color: #e2e8f0;
        color: #4f6f91;
    }
    QMenu {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 4px;
        color: #1e293b;
    }
    QMenu::item {
        padding: 6px 24px 6px 16px;
        border-radius: 4px;
        font-size: 11px;
    }
    QMenu::item:selected {
        background-color: #f1f5f9;
        color: #4f6f91;
    }
    QMenu::separator {
        height: 1px;
        background: #e2e8f0;
        margin: 4px 6px;
    }
"""


class _PageMenuBar(QtWidgets.QMenuBar):
    """Menu bar that underlines the checked stage action and draws separators."""

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        super().paintEvent(event)
        colors = THEMES[current_theme()]
        painter = QtGui.QPainter(self)
        for action in self.actions():
            rect = self.actionGeometry(action)
            if action.isSeparator():
                painter.setPen(QtGui.QColor(colors.get("border", "#282c34")))
                x = rect.center().x()
                painter.drawLine(x, rect.top() + 6, x, rect.bottom() - 6)
            elif action.isCheckable() and action.isChecked():
                painter.fillRect(
                    rect.left() + 4,
                    rect.bottom() - 2,
                    rect.width() - 8,
                    3,
                    QtGui.QColor(colors["primary"]),
                )
        painter.end()


class CAEMainWindow(QtWidgets.QMainWindow):
    """Main application window for the PyLCSS CAE workspace."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PyLCSS CAE")
        self.setWindowIcon(QtGui.QIcon(str(Path(__file__).parents[2] / "user_interface/icon.png")))
        self.resize(1600, 900)

        # Central stacked widget for Setup and Results pages
        self.stack = QtWidgets.QStackedWidget(self)
        self.setCentralWidget(self.stack)

        self.cad_widget = StudyWorkbench()
        self.stack.addWidget(self.cad_widget)  # Index 0: Setup

        from pylcss.cae.user_interface.cad.results_dialog import DetailedResultsWidget
        from pylcss.cae.user_interface.cad.cad_viewer import CQ3DViewer

        self.results_page = DetailedResultsWidget(show_crash_graphs=False)
        self.results_workspace = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.results_viewer = CQ3DViewer(self.results_workspace)
        self.results_viewer.setObjectName("results_viewer")
        self.results_viewer.setMinimumWidth(380)
        self.results_viewer.setToolTip(
            "Interactive 3D results viewer. Use the view controls above the model to adjust the camera."
        )
        self.results_workspace.setObjectName("results_workspace")
        self.results_workspace.setChildrenCollapsible(False)
        self.results_workspace.addWidget(self.results_viewer)
        self.results_workspace.addWidget(self.results_page)
        self.results_workspace.setStretchFactor(0, 3)
        self.results_workspace.setStretchFactor(1, 2)
        self.results_workspace.setSizes([960, 640])
        self.stack.addWidget(self.results_workspace)  # Index 1: Results

        self._setup_viewer_dirty = False
        self._results_viewer_dirty = True
        self._pending_undeformed: bool | None = None
        self._pending_extrema: bool | None = None
        self._pending_scale: str | None = None

        # Connect results page back to cad_widget — only render the currently
        # visible 3D viewer and defer syncing the hidden viewer until set_page().
        self.results_page.switch_to_setup_requested.connect(
            lambda: self.set_page("setup")
        )
        self.results_page.case_requested.connect(self._on_results_page_case_requested)
        self.results_page.view_mode_requested.connect(
            self._on_results_page_view_mode_requested
        )
        self.results_page.undeformed_requested.connect(
            self._on_results_page_undeformed_requested
        )
        self.results_page.extrema_requested.connect(
            self._on_results_page_extrema_requested
        )
        self.results_page.deform_scale_requested.connect(
            self._on_results_page_deform_scale_requested
        )
        self.results_page.crash_curves_requested.connect(
            lambda: self.cad_widget.show_crash_curves(viewer=self.results_viewer)
        )
        self.results_page.export_pdf_requested.connect(self._export_pdf_report)
        self.results_viewer.result_field_changed.connect(
            self._on_results_viewer_field_changed
        )
        self.cad_widget.viewer.deformation_scale_changed.connect(
            lambda scale, choice: self._sync_deformation_scale(scale, choice, self.results_viewer)
        )
        self.results_viewer.deformation_scale_changed.connect(
            lambda scale, choice: self._sync_deformation_scale(scale, choice, self.cad_widget.viewer)
        )

        # Connect cad_widget results to results_page
        self.cad_widget.results.result_received.connect(
            self._on_result_received
        )
        self.cad_widget.results.open_results_page_requested.connect(
            self._on_open_results_page_requested
        )

        self.menu_bar = _PageMenuBar(self)
        self.setMenuBar(self.menu_bar)

        # File Menu
        self.file_menu = self.menu_bar.addMenu("File")

        new_menu = self.file_menu.addMenu("New Study")
        for kind, label in (("fea", "FEA"), ("crash", "Crash"),
                            ("topopt", "Topology Optimization"),
                            ("shape_opt", "Shape Optimization"),
                            ("size_opt", "Size Optimization"),
                            ("lattice", "Lattice Infill")):
            new_menu.addAction(
                label, lambda k=kind: self._open_in_setup(lambda: self.cad_widget.new_study(k))
            )

        act_open = self.file_menu.addAction("Open…")
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(lambda: self._open_in_setup(self.cad_widget._open_project))

        act_examples = self.file_menu.addAction("Examples…")
        act_examples.triggered.connect(lambda: self._open_in_setup(self.cad_widget._open_example))

        self.file_menu.addSeparator()

        act_save = self.file_menu.addAction("Save Study")
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self.cad_widget._save_project)

        act_save_as = self.file_menu.addAction("Save Study As…")
        act_save_as.setShortcut("Ctrl+Shift+S")
        act_save_as.triggered.connect(self.cad_widget._save_as_project)

        act_save_project = self.file_menu.addAction("Save Project…")
        act_save_project.setToolTip("Save every open study and a project file listing them.")
        act_save_project.triggered.connect(self.cad_widget.save_project_file)

        act_save_project_as = self.file_menu.addAction("Save Project As…")
        act_save_project_as.triggered.connect(self.cad_widget.save_project_file_as)

        act_import = self.file_menu.addAction("Import CAD…")
        act_import.triggered.connect(lambda: self._open_in_setup(self.cad_widget._import_cad))

        act_export = self.file_menu.addAction("Export Results…")
        act_export.triggered.connect(self.cad_widget._export_simulation_results)

        act_export_pdf = self.file_menu.addAction("Export Report (PDF)…")
        act_export_pdf.triggered.connect(self._export_pdf_report)

        self.file_menu.addSeparator()

        act_exit = self.file_menu.addAction("Exit")
        act_exit.triggered.connect(self.close)

        # View Menu
        self.view_menu = self.menu_bar.addMenu("View")

        theme_menu = self.view_menu.addMenu("Theme")
        self._theme_action_group = QtGui.QActionGroup(self)
        self._theme_action_group.setExclusive(True)
        self._theme_actions = {}
        for theme_name, label in (("dark", "Dark"), ("light", "Light")):
            action = QtGui.QAction(label, self)
            action.setCheckable(True)
            action.setData(theme_name)
            action.triggered.connect(
                lambda checked=False, name=theme_name: self._set_theme(name)
            )
            self._theme_action_group.addAction(action)
            theme_menu.addAction(action)
            self._theme_actions[theme_name] = action

        # Tools Menu
        self.tools_menu = self.menu_bar.addMenu("Tools")
        solver_programs = self.tools_menu.addAction("Solver Programs…")
        solver_programs.setToolTip("CalculiX and OpenCourant programs used by every study.")
        solver_programs.triggered.connect(self._show_solver_programs)

        # Help Menu
        self._help_dialog = None
        self.help_menu = self.menu_bar.addMenu("Help")
        help_action = self.help_menu.addAction("User Guide")
        help_action.setShortcut("F1")
        help_action.triggered.connect(self._show_help)

        # Results are shown under the study's Results item; its Tables & Graphs
        # button opens the full-width tables page, which returns here.
        self._page_actions = {}

        active_theme = current_theme()
        if is_theme_applied(active_theme):
            self.apply_theme(active_theme)
        else:
            self._set_theme(active_theme, persist=False)

    def set_page(self, page_id: str) -> None:
        """Switch active page between 'setup' and 'results'."""
        page_id = page_id.lower()
        action = self._page_actions.get(page_id)
        if action:
            action.setChecked(True)

        if page_id == "results":
            self.stack.setCurrentIndex(1)
            last_data = getattr(self.cad_widget.results, "_last_data", None)
            measurements = getattr(self.cad_widget.results, "_measurements", [])
            if last_data:
                self._on_result_received(last_data, measurements)
            self.cad_widget.link_crash_curves_to_viewer(self.results_viewer)
        else:  # "setup"
            self.stack.setCurrentIndex(0)
            if self._setup_viewer_dirty:
                self._setup_viewer_dirty = False
                last_data = self.cad_widget._last_render_data
                if isinstance(last_data, dict) and last_data:
                    self.cad_widget._render_object(last_data, part_name=None)
                if self._pending_undeformed is not None:
                    self.cad_widget._on_results_undeformed_requested(self._pending_undeformed)
                    self._pending_undeformed = None
                if self._pending_extrema is not None:
                    self.cad_widget._on_results_extrema_requested(self._pending_extrema)
                    self._pending_extrema = None
                if self._pending_scale is not None:
                    blocker = QtCore.QSignalBlocker(self.cad_widget.viewer)
                    self.cad_widget._on_results_deform_scale_requested(self._pending_scale)
                    del blocker
                    self._pending_scale = None
            self.cad_widget.link_crash_curves_to_viewer(self.cad_widget.viewer)
        self.menu_bar.update()

    def _on_results_page_case_requested(self, case: str) -> None:
        on_results = self.stack.currentWidget() is self.results_workspace
        if on_results:
            self._setup_viewer_dirty = True
            self.cad_widget.show_case(case, render_viewer=False)
        else:
            self.cad_widget.show_case(case)

    def _on_results_page_view_mode_requested(self, mode: str) -> None:
        if self.stack.currentWidget() is self.results_workspace:
            self._setup_viewer_dirty = True
            self.results_viewer.set_result_field(mode)
        else:
            self._results_viewer_dirty = True
            self.cad_widget._on_results_view_mode_requested(mode)

    def _on_results_page_undeformed_requested(self, visible: bool) -> None:
        if self.stack.currentWidget() is self.results_workspace:
            self._setup_viewer_dirty = True
            self._pending_undeformed = bool(visible)
            self.results_viewer.set_undeformed_overlay(visible)
        else:
            self._results_viewer_dirty = True
            self.cad_widget._on_results_undeformed_requested(visible)

    def _on_results_page_extrema_requested(self, visible: bool) -> None:
        if self.stack.currentWidget() is self.results_workspace:
            self._setup_viewer_dirty = True
            self._pending_extrema = bool(visible)
            self.results_viewer.set_result_extrema(visible)
        else:
            self._results_viewer_dirty = True
            self.cad_widget._on_results_extrema_requested(visible)

    def _on_results_page_deform_scale_requested(self, scale: str) -> None:
        if self.stack.currentWidget() is self.results_workspace:
            self._setup_viewer_dirty = True
            self._pending_scale = str(scale)
            self.results_viewer.set_deformation_scale(scale)
        else:
            self._results_viewer_dirty = True
            self.cad_widget._on_results_deform_scale_requested(scale)

    def _on_results_viewer_field_changed(self, field_name: str) -> None:
        self._setup_viewer_dirty = True
        # Update shared payload and summary labels without re-emitting
        # result_received back into results_viewer.render_simulation().
        self.cad_widget._on_viewer_result_field_changed(field_name, notify=False)
        combo = getattr(self.results_page, "_3d_mode_combo", None)
        if combo is not None and combo.currentText() != str(field_name):
            blocker = QtCore.QSignalBlocker(combo)
            idx = combo.findText(str(field_name))
            if idx >= 0:
                combo.setCurrentIndex(idx)
            del blocker

    def _open_in_setup(self, action) -> None:
        """Run a File action and return to Setup when the active study changes."""
        before = (self.cad_widget.study, self.cad_widget._study_generation)
        action()
        after = (self.cad_widget.study, self.cad_widget._study_generation)
        if after != before or self.cad_widget.result is None:
            self.set_page("setup")

    def _on_open_results_page_requested(self, initial_tab: str = "tables") -> None:
        """Open the requested detail tab for the current result."""
        self.set_page("results")
        self.results_page.select_tab(initial_tab)

    def _on_result_received(self, data, measurements=None) -> None:
        """Refresh the result panels and mirror the payload in the VTK pane."""
        self.results_page.update_result(data, measurements)
        study_result = self.cad_widget.result
        is_fea = isinstance(data, dict) and data.get("type") in {"fea", "external_solver", "modal"}
        self.results_page.set_load_cases(study_result.results if is_fea and study_result else (),
                                         self.cad_widget.active_case)
        if self.stack.currentWidget() is self.results_workspace and isinstance(data, dict) and data:
            self._results_viewer_dirty = False
            self.results_viewer.set_fea_result_display(is_fea)
            if is_fea:
                overlay = self.cad_widget.viewer._cached_bc_data or (None, None, None)
                self.results_viewer.set_bc_overlay_data(*overlay)
            self.results_viewer.render_simulation(data)
        else:
            self._results_viewer_dirty = True

    def _sync_deformation_scale(self, scale, choice, viewer) -> None:
        result = self.cad_widget._last_render_data
        if isinstance(result, dict) and not result.get("is_envelope"):
            result.update(deformation_scale=scale, _scale_choice=choice)
            if viewer.isVisible():
                blocker = QtCore.QSignalBlocker(viewer)
                viewer.set_deformation_scale(choice)
                del blocker

    def _show_solver_programs(self) -> None:
        from pylcss.cae.user_interface.solver_programs import SolverProgramsDialog

        SolverProgramsDialog(self).exec()

    def _show_help(self) -> None:
        if self._help_dialog is None:
            from pylcss.user_interface.help import HelpWidget
            self._help_dialog = QtWidgets.QDialog(self)
            self._help_dialog.setWindowTitle("PyLCSS User Guide")
            self._help_dialog.resize(1050, 750)
            layout = QtWidgets.QVBoxLayout(self._help_dialog)
            self._help_widget = HelpWidget()
            layout.addWidget(self._help_widget)
        self._help_widget.apply_theme(current_theme())
        self._help_dialog.show()
        self._help_dialog.raise_()
        self._help_dialog.activateWindow()

    def _set_theme(self, name: str, *, persist: bool = True) -> None:
        theme_name = apply_theme(name, persist=persist)
        app = QtWidgets.QApplication.instance()
        if app is None or self not in app.topLevelWidgets():
            self.apply_theme(theme_name)

    def apply_theme(self, theme_name: str) -> None:
        """Apply theme to CAE window, menu bar, results page and children."""
        theme_name = str(theme_name).lower()
        for theme_key, action in self._theme_actions.items():
            action.setChecked(theme_key == theme_name)
        if hasattr(self, "cad_widget") and self.cad_widget is not None:
            self.cad_widget.apply_theme(theme_name)
        if hasattr(self, "results_page") and self.results_page is not None:
            if hasattr(self.results_page, "apply_theme"):
                self.results_page.apply_theme(theme_name)
        if hasattr(self, "results_viewer") and self.results_viewer is not None:
            self.results_viewer.apply_theme(theme_name)
        if self._help_dialog is not None:
            self._help_widget.apply_theme(theme_name)

        # Style the menu bar to match active theme
        self.menu_bar.setStyleSheet(
            _MENUBAR_DARK_QSS if theme_name == "dark" else _MENUBAR_LIGHT_QSS
        )
        self.setStyleSheet(
            f"QMainWindow {{ background-color: {'#181a1f' if theme_name == 'dark' else '#f8fafc'}; }}"
        )
        retheme_widget_styles(self, theme_name)
        self.menu_bar.update()

    def _export_pdf_report(self) -> None:
        active_viewer = (
            self.results_viewer
            if self.stack.currentWidget() is self.results_workspace
            else self.cad_widget.viewer
        )
        self.cad_widget.export_report_pdf(viewer=active_viewer)

    def save_project(self) -> None:
        self.cad_widget._save_project()

    def load_project(self, path: str | None = None) -> None:
        self._open_in_setup(lambda: self.cad_widget._open_project(path=path))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if not self.cad_widget._confirm_discard():
            event.ignore()
            return
        prepare_window_close(self)
        super().closeEvent(event)
        if event.isAccepted():
            self.cad_widget.viewer.shutdown()
            self.results_viewer.shutdown()
