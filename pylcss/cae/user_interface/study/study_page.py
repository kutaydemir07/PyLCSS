# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The study with what is missing before a run, and the lists of its items."""

from __future__ import annotations

import html

from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import dotted, listed, start_side
from pylcss.user_interface.common.ui_kit import Notice, TwoLineButton, field_hint

from .form_rows import FieldGrid
from .page_base import Page
from .study_steps import geometry_text, issue_key, load_text, support_text


class StudyPage(Page):
    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("{kind} study", kind=tr(workbench.study.title)))
        study = self.study
        form = FieldGrid()
        name = QtWidgets.QLineEdit(tr_name(study.name))
        name.home(False)
        name.editingFinished.connect(lambda: self._rename(name.text()) if name.isModified() else None)
        form.add_row(tr("Name"), name)
        description = QtWidgets.QPlainTextEdit(study.description)
        description.setFixedHeight(90)
        # A text box asks for all spare height even with a fixed one.
        description.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

        def describe() -> None:
            text = description.toPlainText()
            if study.description != text:
                study.description = text
                workbench._set_modified()

        description.textChanged.connect(describe)
        form.add_row(tr("Description"), description)
        self.body.addWidget(form)
        self.ready = field_hint("")
        self.checks = Notice()
        self.checks.linkActivated.connect(lambda index: workbench.open_setup_issue(self._issues[int(index)]))
        self._issues = []
        self.body.addWidget(self.checks)
        self.body.addWidget(self.ready)
        self.run_scope = field_hint("")
        self.run_scope.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.body.addWidget(self.run_scope)
        verification = study.info.get("optimization_verification") or {}
        if verification.get("manual_scope_review") and verification.get("model_signature"):
            confirm = QtWidgets.QPushButton(tr("Confirm the selections"))
            confirm.setToolTip(tr("Confirm that the supports and loads act on the same faces as in "
                                  "the optimization."))
            confirm.clicked.connect(workbench.confirm_verification_scopes)
            self.body.addWidget(confirm)

    def _rename(self, text: str) -> None:
        name = text.strip() or self.study.name
        if name != self.study.name:
            self.study.name = name
            self.workbench._set_modified()
        self.workbench.refresh_outline()

    def shown(self) -> None:
        study = self.study
        optimizes = study.kind in {"shape_opt", "size_opt"}
        self.run_scope.setVisible(optimizes)
        if optimizes:
            self.run_scope.setText("\n".join(_optimization_scope(study)))
        solver_issue = study.solver_issue()
        self._issues = issues = [*self.workbench.study_issues(), *([solver_issue] if solver_issue else [])]
        generates = study.kind == "lattice"
        rows = "".join(
            f'<li><a href="{index}">{html.escape(tr_message(issue))}</a></li>'
            if issue == solver_issue or issue_key(study, issue) is not None
            else f"<li>{html.escape(tr_message(issue))}</li>" for index, issue in enumerate(issues))
        heading = tr("Before generating:") if generates else tr("Before running:")
        self.checks.setText(f"<b>{heading}</b><ul style='margin-{start_side()}:-20px'>{rows}</ul>")
        self.checks.setVisible(bool(issues))
        self.ready.setText(tr("Ready to generate.") if generates else tr("Ready to run."))
        self.ready.setVisible(not issues)


def _optimization_scope(study) -> list[str]:
    """What an optimization works with, one line each."""
    from pylcss.cae.studies.shape_optimization import variable_unit

    lines = [dotted(tr("Mesh"), shown_value(study.mesh.get_property("mesh_type")),
                    f"{study.mesh.get_property('element_size'):g} mm")]
    supports = [tr_name(item.name()) for item in study.acting_supports()]
    if supports:
        lines.append(dotted(tr("Supports"), listed(supports)))
    loads = {item.name() for item in study.acting_loads()}
    for case in study.load_case_list():
        applied = [tr_message(case.load_text(name)) for name in case.loads if name in loads and case.applies(name)]
        lines.append(dotted(tr_name(case.name), listed(applied) or tr("No active loads")))
    lines.append(tr("Design variables"))
    for variable in study.solver.enabled_variables():
        lines.append("  " + tr("{name} · {low:g} to {high:g} {unit}", name=tr_name(variable["name"]),
                               low=variable["min"], high=variable["max"], unit=variable_unit(variable, study)).rstrip())
    protected = study.solver.get_property("protected_selection_sets") or []
    if protected:
        lines.append(dotted(tr("Protected selections"), listed(map(tr_name, protected))))
    return lines


_FIRST_ITEM_HINTS = {
    "supports": tr("Add a support, then click the face that is held."),
    "loads": tr("Add a load, then click the face it acts on."),
    "selection_sets": tr("A named selection keeps faces, edges or nodes that supports, loads and "
                         "mesh controls can share."),
}


class CollectionPage(Page):
    """The items of a step, each a click away, and a button that adds one."""

    def __init__(self, workbench, kind: str, title: str, add_label: str, add) -> None:
        super().__init__(workbench, title)
        items = self._items(kind)
        if not items and kind in _FIRST_ITEM_HINTS:
            self.body.addWidget(field_hint(_FIRST_ITEM_HINTS[kind]))
        for name, text, key in items:
            button = TwoLineButton(name, text)
            button.clicked.connect(lambda _checked=False, k=key: workbench._select(k))
            self.body.addWidget(button)
        button = QtWidgets.QPushButton(add_label)
        button.clicked.connect(lambda _checked=False: add())
        self.body.addWidget(button)

    def _items(self, kind: str) -> list[tuple[str, str, tuple]]:
        study = self.study
        if kind == "parts":
            return [(tr_name(part.name), geometry_text(study, part), ("part", part)) for part in study.parts]
        if kind == "supports":
            return [(tr_name(item.name()), support_text(item), ("support", item)) for item in study.supports]
        if kind == "loads":
            return [(tr_name(item.name()), load_text(item), ("load", item)) for item in study.loads]
        return [(tr_name(name), tr("Selection"), ("selection_set", name)) for name in study.selection_sets]
