# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The analysis or optimization, and the connections of an assembly."""

from __future__ import annotations

from dataclasses import replace

from PySide6 import QtWidgets

from pylcss.translation import tr

from . import layouts
from .form_rows import SectionPanel
from .forms import Section, SettingsForm
from .page_base import Page


class SolverPage(Page):
    def __init__(self, workbench) -> None:
        title = tr("Optimization") if workbench.study.kind in {"shape_opt", "size_opt"} else tr("Analysis")
        super().__init__(workbench, title)
        study = self.study
        if study.kind in {"shape_opt", "size_opt"}:
            self._add_optimization_forms()
            self._add_expert_tools(workbench)
            self.write_input = None
            return
        if study.kind == "fea":
            form = self.form(study.solver, layouts.fea_solver_layout(study))
            form.changed.connect(self._changed)
        else:
            # Spot welds join the parts and stay open; the other groups start closed.
            sections = [
                replace(item, collapsed=True)
                if isinstance(item, Section) and item.title != tr("Spot welds") else item
                for item in layouts.crash_solver_layout(study, workbench.show_spot_welds)
            ]
            form = self.form(study.solver, sections)
            form.changed.connect(self._changed)
        solver = "CalculiX" if study.kind == "fea" else "OpenCourant"
        self.write_input = QtWidgets.QPushButton(tr("Write input file…"))
        self.write_input.setToolTip(tr("Write the {solver} input of this study to a folder without solving.",
                                       solver=solver))
        self.write_input.clicked.connect(self.workbench.write_input_file)
        if study.kind == "crash":
            self.body.addWidget(self.write_input)
        else:
            self._add_expert_tools(workbench, self.write_input)

    def _add_optimization_forms(self) -> None:
        """Objective and limits, design variables, then the settings that seldom change."""
        from .shape_opt_limits import ProtectedFaces
        from .shape_opt_widgets import DesignVariablesEditor

        study, workbench = self.study, self.workbench
        opened: set[str] = set()
        goal, *others = layouts.shape_opt_solver_layout(study, opened)
        goal_form = self.form(study.solver, [goal])
        goal_box = goal_form.section(goal.title).body_layout
        self.regional_limits = QtWidgets.QPushButton()
        self.regional_limits.clicked.connect(self._edit_response_limits)
        goal_box.addWidget(self.regional_limits)
        self._name_regional_limits()
        goal_box.addWidget(self._limit_button(goal, goal_form, opened))
        variables = SectionPanel(tr("Design variables"))
        self.variables_editor = DesignVariablesEditor(workbench)
        variables.body_layout.addWidget(self.variables_editor)
        self.body.addWidget(variables)
        other_form = self.form(study.solver, others)
        self.variables_editor.changed.connect(other_form.refresh_visibility)
        self.variables_editor.changed.connect(lambda: workbench.mark_dirty("solver"))
        for form in (goal_form, other_form):
            form.changed.connect(self._changed)
        protected = ProtectedFaces(workbench)
        if protected.count():
            box = other_form.section(tr("Mesh morphing")).body_layout
            box.addWidget(QtWidgets.QLabel(tr("Faces that stay in place")))
            box.addWidget(protected)

    def _limit_button(self, goal: Section, form: SettingsForm, opened: set[str]) -> QtWidgets.QPushButton:
        """Adds a limit that the study does not have yet."""
        from pylcss.cae.studies.shape_optimization import LIMIT_SETTINGS

        button = QtWidgets.QPushButton(tr("Add limit"))
        menu = QtWidgets.QMenu(button)
        button.setMenu(menu)

        def open_limit(name: str) -> None:
            opened.add(name)
            form.refresh_visibility()
            form.widgets[name].setFocus()

        def fill() -> None:
            menu.clear()
            for field in goal.fields:
                if field.name in LIMIT_SETTINGS and form.widgets[field.name].isHidden():
                    menu.addAction(field.label, lambda name=field.name: open_limit(name))
            menu.addSeparator()
            menu.addAction(tr("On a region or load case…"), self._edit_response_limits)

        menu.aboutToShow.connect(fill)
        return button

    def _name_regional_limits(self) -> None:
        count = len(self.study.solver.get_property("response_limits") or [])
        self.regional_limits.setVisible(bool(count))
        self.regional_limits.setText(tr("Limits on regions and load cases ({count})…", count=count))

    def _edit_response_limits(self) -> None:
        from .shape_opt_limits import RegionalLimitsDialog

        dialog = RegionalLimitsDialog(self.study, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.study.solver.set_property("response_limits", dialog.records)
            self._name_regional_limits()
            self.workbench.mark_dirty("solver")

    def _add_expert_tools(self, workbench, *buttons: QtWidgets.QPushButton) -> None:
        """Tools that few studies need, closed until they are opened."""
        section = SectionPanel(tr("Tools"), collapsed=True)
        for button in buttons:
            section.body_layout.addWidget(button)
        tools = [
            (tr("Check model"), tr("CalculiX reads the input without solving it."), workbench.check_calculix_model),
            (tr("Job monitor"), tr("Show the messages of the solver and the state of the run."),
             workbench.show_job_monitor),
        ]
        for label, tip, callback in tools:
            button = QtWidgets.QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, run=callback: run())
            section.body_layout.addWidget(button)
        if self.study.kind == "fea":
            self.keywords = QtWidgets.QPushButton()
            self.keywords.setToolTip(tr("Add CalculiX keywords by hand."))
            self.keywords.clicked.connect(self._edit_keywords)
            self._name_keywords()
            section.body_layout.addWidget(self.keywords)
        self.body.addWidget(section)

    def _edit_keywords(self) -> None:
        from .keyword_dialog import KeywordDialog

        result = self.workbench.result
        payload = result.primary if result is not None else {}
        dialog = KeywordDialog(self.study, str(payload.get("input_file") or ""), self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted and dialog.edits() != self.study.keyword_edits:
            self.study.keyword_edits = dialog.edits()
            self._name_keywords()
            self.workbench.mark_dirty("solver")

    def _name_keywords(self) -> None:
        count = len(self.study.keyword_edits)
        self.keywords.setText(tr("Keyword editor ({count})…", count=count) if count else tr("Keyword editor…"))

    def _changed(self, name, _value) -> None:
        if name in {"analysis_type", "prestressed_modal"}:
            # Loads and load cases appear or leave the outline and the 3D view.
            self.workbench.mark_dirty("analysis")
            self.workbench._current_key = ("solver", None)
            self.workbench.refresh_outline()
        else:
            self.workbench.mark_dirty("solver")


class ConnectionsPage(Page):
    """How the parts of an assembly are joined."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Connections"))
        form = self.form(self.study.solver, layouts.connections_layout(self.study))
        form.changed.connect(lambda *_: workbench.mark_dirty("solver"))
        preview = QtWidgets.QPushButton(tr("Preview connections"))
        preview.setToolTip(tr("Find the interfaces between the parts and show them in the 3D view."))
        preview.clicked.connect(workbench.preview_connections)
        self.body.addWidget(preview)
