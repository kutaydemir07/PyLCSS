# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The page of the load cases: which loads act together, and by which factor."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.model import LoadCase
from pylcss.translation import tr, tr_name
from pylcss.user_interface.common.ui_kit import field_hint

from .entries import NumberEdit
from .form_rows import FieldGrid, SectionPanel
from .page_base import Page

_SHOWN_CASES = 12


class LoadCasesPage(Page):
    """The cases on top, and the name and the loads of the selected one below them.

    A grid of cases and loads would need a column for each load, and the settings are narrow.
    """

    def __init__(self, workbench) -> None:
        super().__init__(workbench, tr("Load cases"))
        self._hint = field_hint(tr("Without load cases, all loads act together."))
        self.body.addWidget(self._hint)
        self.cases = QtWidgets.QListWidget()
        self.cases.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.cases.currentRowChanged.connect(self._show_case)
        self.body.addWidget(self.cases)
        buttons = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton(tr("Add load case"))
        add.clicked.connect(self._add)
        self.remove_button = QtWidgets.QPushButton(tr("Remove"))
        self.remove_button.clicked.connect(self._remove)
        buttons.addWidget(add)
        buttons.addWidget(self.remove_button)
        self.body.addLayout(buttons)
        self._case_panel = SectionPanel("")
        self.body.addWidget(self._case_panel)
        self._form: QtWidgets.QWidget | None = None
        self._fill(0)

    @property
    def _case(self) -> LoadCase | None:
        row = self.cases.currentRow()
        return self.study.load_cases[row] if 0 <= row < len(self.study.load_cases) else None

    def _fill(self, row: int) -> None:
        cases = self.study.load_cases
        blocker = QtCore.QSignalBlocker(self.cases)
        self.cases.clear()
        self.cases.addItems([tr_name(case.name) for case in cases])
        self.cases.setCurrentRow(min(row, len(cases) - 1))
        del blocker
        for widget in (self.cases, self.remove_button, self._case_panel):
            widget.setVisible(bool(cases))
        self._hint.setVisible(not cases)
        if cases:
            height = self.cases.sizeHintForRow(0) * min(len(cases), _SHOWN_CASES)
            self.cases.setFixedHeight(height + 2 * self.cases.frameWidth() + 2)
        self._show_case()

    # One case --------------------------------------------------------------------------------

    def _show_case(self, *_row) -> None:
        if self._form is not None:
            self._form.hide()
            self._form.deleteLater()
            self._form = None
        case = self._case
        if case is None:
            return
        self._case_panel.setTitle(tr_name(case.name))
        self._form = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(self._form)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(9)
        fields = FieldGrid()
        name = QtWidgets.QLineEdit(tr_name(case.name))
        name.editingFinished.connect(lambda: self._rename(case, name) if name.isModified() else None)
        fields.add_row(tr("Name"), name)
        if self.study.kind in {"topopt", "generative"}:
            weight = NumberEdit(case.weight, minimum=0.001, maximum=1000.0)
            weight.setToolTip(
                tr("Weight of this case in the weighted sum of the compliances.") if self.study.kind == "topopt" else
                tr("The designs get stiffer under a case with a higher weight. The limits hold for every case."))
            weight.committed.connect(lambda value: self._set_weight(case, value))
            fields.add_row(tr("Objective weight"), weight)
        column.addWidget(fields)
        column.addLayout(self._loads(case))
        self._case_panel.body_layout.addWidget(self._form)

    def _loads(self, case: LoadCase) -> QtWidgets.QGridLayout:
        """A row for each load: whether it acts in the case, and its factor."""
        scaled = self.study.kind not in {"topopt", "generative"}
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 1)
        if scaled and self.study.loads:
            title = QtWidgets.QLabel(tr("Factor"))
            title.setObjectName("FieldHint")
            grid.addWidget(title, 0, 1)
        for row, load in enumerate(self.study.loads, start=1):
            name = load.name()
            acts = QtWidgets.QCheckBox(tr_name(name))
            acts.setChecked(name in case.loads)
            grid.addWidget(acts, row, 0)
            factor = None
            if scaled:
                factor = NumberEdit(case.factors.get(name, 1.0))
                factor.setEnabled(acts.isChecked())
                factor.committed.connect(lambda value, name=name: self._set_factor(case, name, value))
                grid.addWidget(factor, row, 1)
            acts.toggled.connect(lambda checked, name=name, factor=factor: self._toggle(case, name, checked, factor))
        return grid

    def _rename(self, case: LoadCase, edit: QtWidgets.QLineEdit) -> None:
        wanted = edit.text().strip() or case.name
        case.name = self.study.unique_name(wanted, (other.name for other in self.study.load_cases if other is not case))
        self._changed()
        self._fill(self.cases.currentRow())

    def _set_weight(self, case: LoadCase, value: float) -> None:
        case.weight = value
        self._changed()

    def _set_factor(self, case: LoadCase, load: str, value: float) -> None:
        case.factors[load] = value
        self._changed()

    def _toggle(self, case: LoadCase, load: str, acts: bool, factor: NumberEdit | None) -> None:
        wanted = {*case.loads, load} if acts else {*case.loads} - {load}
        case.loads = [item.name() for item in self.study.loads if item.name() in wanted]
        if factor is not None:
            factor.setEnabled(acts)
        self._changed()

    # The list --------------------------------------------------------------------------------

    def _add(self) -> None:
        cases = self.study.load_cases
        name = self.study.unique_name(f"Load case {len(cases) + 1}", (case.name for case in cases))
        cases.append(LoadCase(name, [load.name() for load in self.study.loads]))
        self._changed()
        self._fill(len(cases) - 1)

    def _remove(self) -> None:
        row = self.cases.currentRow()
        del self.study.load_cases[row]
        self._changed()
        self._fill(row)

    def _changed(self) -> None:
        self.workbench.mark_dirty("load_cases")
