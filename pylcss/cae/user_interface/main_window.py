# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The CAE workspace for CAD, meshing, simulation and optimization."""

from PySide6 import QtGui, QtWidgets

from pylcss.cae.user_interface.study import StudyWorkbench
from pylcss.translation import tr, tr_name
from pylcss.user_interface.study_kinds import add_study_kinds
from pylcss.user_interface.workspace_window import WorkspaceWindow, add_command


class CAEMainWindow(WorkspaceWindow):
    """The studies of a project: one is open, the others are one click away."""

    def __init__(self, project=None) -> None:
        super().__init__("cae", tr("PyLCSS CAE"), project)
        self.cad_widget = StudyWorkbench()
        self.cad_widget.project = self.project
        self.setCentralWidget(self.cad_widget)
        self.cad_widget.top_bar.follow_project(self.project)
        self._build_menu(self.cad_widget.top_bar.menu)
        self.start_theme()
        self.project.add_part(self.name, self)

    def _build_menu(self, menu: QtWidgets.QMenu) -> None:
        """Fill the main menu of the top bar."""
        bench = self.cad_widget

        def add(text: str, slot, tip: str = "") -> QtGui.QAction:
            return add_command(self, menu, text, slot, tip=tip)

        self.add_project_commands(menu)
        menu.addSeparator()
        add_study_kinds(menu.addMenu(tr("New study")), self.new_study)
        add(tr("Add a study from a file\u2026"), bench.add_existing_study)
        export = add(tr("Export study\u2026"), bench.export_study,
                     tr("Save the open study to a file of its own"))
        add(tr("Examples\u2026"), bench.choose_example)
        menu.addSeparator()
        add(tr("Import CAD\u2026"), bench.import_geometry)
        results = [add(tr("Export results\u2026"), bench._export_simulation_results),
                   add(tr("Export report (PDF)\u2026"), bench.export_report_pdf)]
        menu.addSeparator()
        add(tr("Solver programs\u2026"), self._show_solver_programs,
            tr("CalculiX and OpenCourant programs used by every study."))
        self.add_window_commands(menu)

        def offer_exports() -> None:
            export.setEnabled(bench.study is not None)
            for action in results:
                action.setEnabled(bench.result_to_export() is not None)

        menu.aboutToShow.connect(offer_exports)

    def _show_solver_programs(self) -> None:
        from pylcss.cae.user_interface.solver_programs import SolverProgramsDialog

        SolverProgramsDialog(self).exec()

    def new_study(self, kind: str) -> None:
        """Add an empty study to the project and open it."""
        self.cad_widget.new_study(kind)

    def import_geometry(self, path) -> None:
        """Take a CAD or mesh file into the open study, or into a new one."""
        self.cad_widget.import_geometry(str(path))

    def open_example(self, path) -> None:
        """Open an example as a project of its own, which saving never writes back."""
        self.open_project(path)

    def picture(self) -> QtGui.QImage | None:
        if self.cad_widget.study is None:
            return None
        viewer = self.cad_widget.viewer
        viewer._nav_cube.setVisible(False)
        try:
            data = viewer.capture_png_bytes()
        finally:
            viewer._nav_cube.setVisible(True)
        return QtGui.QImage.fromData(data) if data else None

    def active_tasks(self) -> list[str]:
        bench = self.cad_widget
        return [tr("the study {name}", name=tr_name(bench.study.name))] if bench._execution_is_active() else []

    def stop_tasks(self) -> None:
        self.cad_widget._stop_running_study()

    def shut_down(self) -> None:
        self.cad_widget.drop_tasks()
        self.cad_widget.viewer.shutdown()

    def apply_theme(self, theme_name: str) -> None:
        """Apply theme to the CAE window and its children."""
        super().apply_theme(theme_name)
        self.cad_widget.apply_theme(theme_name)
