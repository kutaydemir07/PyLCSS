# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Limits on a region or a load case, and faces that mesh morphing must not move."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.shape_optimization import RESPONSE_UNITS, validate_response_limits
from pylcss.translation import tr, tr_message, tr_name

from .entries import NumberEdit, entries_confirmed


class RegionalLimitsDialog(QtWidgets.QDialog):
    """Stress and displacement limits on named selections or single load cases."""

    def __init__(self, study: Any, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._study = study
        self.records: list[dict[str, Any]] = []
        self.setWindowTitle(tr("Limits on regions and load cases"))
        self.resize(690, 360)
        self._responses = {name: f"{tr(name)} ({unit})" for name, unit in RESPONSE_UNITS.items()}
        self._cases = {"": tr("All"), **{case.name: tr_name(case.name) for case in study.load_case_list()}}
        self._scopes = {"": tr("Whole model"), **{
            name: tr_name(name) for name, scope in study.selection_sets.items() if not scope.is_condition()}}
        self.table = table = QtWidgets.QTableWidget(0, 4)
        table.setHorizontalHeaderLabels([tr("Response"), tr("Load case"), tr("Named selection"), tr("Upper limit")])
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        for record in study.solver.get_property("response_limits") or []:
            self.add_limit(record)
        add = QtWidgets.QPushButton(tr("Add"))
        add.clicked.connect(self._add_new)
        remove = QtWidgets.QPushButton(tr("Remove"))
        remove.clicked.connect(lambda: table.removeRow(table.currentRow()))
        remove.setEnabled(table.currentRow() >= 0)
        table.itemSelectionChanged.connect(lambda: remove.setEnabled(table.currentRow() >= 0))
        table.model().rowsRemoved.connect(lambda *_args: remove.setEnabled(table.rowCount() > 0))
        QtWidgets.QApplication.instance().focusChanged.connect(self._select_edited_row)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._confirm)
        buttons.rejected.connect(self.reject)
        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(add)
        actions.addWidget(remove)
        actions.addStretch()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(table)
        layout.addLayout(actions)
        layout.addWidget(buttons)

    def add_limit(self, record: dict[str, Any]) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, widget in enumerate((
            self._choice(self._responses, record["response"]), self._choice(self._cases, record.get("case", "")),
            self._choice(self._scopes, record.get("scope", "")),
            NumberEdit(record.get("limit", 0.0), minimum=0.0, parent=self.table),
        )):
            self.table.setCellWidget(row, column, widget)
        self.table.setCurrentCell(row, 0)

    def _add_new(self) -> None:
        self.add_limit({"response": "Stress"})
        value = self.table.cellWidget(self.table.rowCount() - 1, 3)
        value.setFocus()
        value.selectAll()

    def _select_edited_row(self, _old: QtWidgets.QWidget | None, editor: QtWidgets.QWidget | None) -> None:
        """Select the row that is being edited, so that Remove takes away this one."""
        for row in range(self.table.rowCount()):
            if editor is not None and editor in [self.table.cellWidget(row, column) for column in range(4)]:
                self.table.setCurrentCell(row, 0)

    def _choice(self, values: dict[str, str], current: str) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox(self.table)
        for value, label in values.items():
            combo.addItem(label, value)
        if current not in values:
            combo.addItem(str(current), current)
        combo.setCurrentIndex(combo.findData(current))
        return combo

    def _confirm(self) -> None:
        if not entries_confirmed(self):
            return
        cells = [[self.table.cellWidget(row, column) for column in range(4)] for row in range(self.table.rowCount())]
        records = [
            {"response": response.currentData(), "case": case.currentData(), "scope": scope.currentData(),
             "limit": limit.value()}
            for response, case, scope, limit in cells]
        try:
            validate_response_limits(self._study, records)
        except StudyError as exc:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), tr_message(exc))
            return
        self.records = records
        self.accept()


class ProtectedFaces(QtWidgets.QListWidget):
    """Named face selections; the checked ones stay in place during mesh morphing."""

    def __init__(self, workbench: Any) -> None:
        super().__init__()
        self.workbench = workbench
        settings = workbench.study.solver
        enabled = set(settings.get_property("protected_selection_sets") or [])
        for name, scope in workbench.study.selection_sets.items():
            if scope.get_property("entity_type") != "Face" or scope.is_condition():
                continue
            item = QtWidgets.QListWidgetItem(tr_name(name), self)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, name)
            item.setCheckState(QtCore.Qt.CheckState.Checked if name in enabled else QtCore.Qt.CheckState.Unchecked)
        self.setMaximumHeight(120)
        self.itemChanged.connect(self._store)
        self.itemClicked.connect(lambda item: workbench.show_selection(
            workbench.study.selection_sets[item.data(QtCore.Qt.ItemDataRole.UserRole)], include_solver=True))

    def _store(self, _item: QtWidgets.QListWidgetItem) -> None:
        items = [self.item(row) for row in range(self.count())]
        self.workbench.study.solver.set_property("protected_selection_sets", [
            item.data(QtCore.Qt.ItemDataRole.UserRole) for item in items
            if item.checkState() == QtCore.Qt.CheckState.Checked])
        self.workbench.mark_dirty("solver")
