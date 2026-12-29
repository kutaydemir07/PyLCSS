# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Table of the design variables of a shape or size optimization."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.meshing import SECTION_MESH_TYPES
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.shape_optimization import (
    DIMENSION_KINDS,
    VARIABLE_KIND_LABELS,
    auto_design_variables,
    dimension_label,
    new_variable,
    normalize_design_variable,
    part_dimensions,
    variable_unit,
)
from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.cae.user_interface.number_input import NumberFormatError, parse_decimal
from pylcss.translation import tr, tr_c, tr_message, tr_name
from pylcss.user_interface.common.language import dotted

from .shape_opt_details import KIND_HELP, VariableDetails

_NAME, _BASELINE, _LOW, _HIGH = range(4)
_MOST_ROWS = 8  # visible before the table scrolls


class _NameDelegate(QtWidgets.QStyledItemDelegate):
    """Rows high enough for the whole name. Qt forgets the check box when it breaks the lines."""

    def sizeHint(self, option, index) -> QtCore.QSize:  # noqa: N802 - Qt API
        option = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(option, index)
        text = option.widget.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_ItemViewItemText, option, option.widget)
        margin = 2 * option.widget.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_FocusFrameHMargin) + 2
        width = option.widget.columnWidth(index.column()) - text.left() - 2 * margin
        lines = option.fontMetrics.boundingRect(
            QtCore.QRect(0, 0, max(width, 20), 10_000), QtCore.Qt.TextFlag.TextWordWrap, option.text)
        return QtCore.QSize(option.rect.width(), max(super().sizeHint(option, index).height(), lines.height() + 12))


class DesignVariablesEditor(QtWidgets.QWidget):
    """The design variables with their bounds, and the settings of the selected one."""

    changed = QtCore.Signal()

    def __init__(self, workbench: Any, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.workbench = workbench
        self._filling = False
        self._variables: list[dict[str, Any]] = workbench.study.solver.design_variables()
        self.table = self._make_table()
        self.add_menu = QtWidgets.QMenu(self)
        self.add_menu.setToolTipsVisible(True)
        self.add_menu.aboutToShow.connect(self._fill_add_menu)
        self.add_button = QtWidgets.QPushButton(tr("Add"))
        self.add_button.setMenu(self.add_menu)
        self.suggest_button = QtWidgets.QPushButton(tr("Suggest"))
        self.suggest_button.setToolTip(tr("Add variables that suit the parts of this study."))
        self.suggest_button.clicked.connect(self._suggest)
        self.remove_button = QtWidgets.QPushButton(tr("Remove"))
        self.remove_button.clicked.connect(self._remove_selected)
        QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Delete, self.table, self._remove_selected,
                        context=QtCore.Qt.ShortcutContext.WidgetShortcut)
        self.message = QtWidgets.QLabel()
        self.message.setObjectName("FieldHint")
        self.message.setWordWrap(True)
        self.message.hide()
        self.details = VariableDetails(workbench)
        self.details.changed.connect(self._store_details)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(4)
        for button in (self.add_button, self.suggest_button, self.remove_button):
            button.setStyleSheet("padding: 5px 6px;")  # room for "Hinzufügen" and "Vorschlagen"
            buttons.addWidget(button, button.fontMetrics().horizontalAdvance(button.text()) + (28 if button.menu() else 12))
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        layout.addWidget(self.message)
        layout.addWidget(self.details)
        self._fill(0)

    def _make_table(self) -> QtWidgets.QTableWidget:
        table = QtWidgets.QTableWidget(0, 4)
        table.setHorizontalHeaderLabels([tr("Name"), tr_c("column", "Baseline"), tr("Min"), tr("Max")])
        table.setItemDelegateForColumn(_NAME, _NameDelegate(table))
        table.verticalHeader().hide()
        table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header = table.horizontalHeader()
        header.setMinimumSectionSize(20)
        header.setSectionResizeMode(_NAME, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for column in (_BASELINE, _LOW, _HIGH):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeaderItem(_NAME).setTextAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        table.setTabKeyNavigation(True)
        table.itemSelectionChanged.connect(self._row_selected)
        table.itemClicked.connect(lambda _item: self.details.show_faces())
        table.itemChanged.connect(self._cell_changed)
        # A wider number leaves less room for the names, which then need more lines.
        header.sectionResized.connect(lambda *_section: QtCore.QTimer.singleShot(0, self, self._fit_height))
        return table

    # -- table ---------------------------------------------------------------------
    def _fill(self, row: int) -> None:
        self._filling = True
        try:
            self.table.setRowCount(len(self._variables))
            for index in range(len(self._variables)):
                self._fill_row(index)
        finally:
            self._filling = False
        self.table.setCurrentCell(min(max(row, 0), len(self._variables) - 1), _NAME)
        self._row_selected()
        self._fit_height()

    def _fill_row(self, row: int) -> None:
        variable = self._variables[row]
        unit = variable_unit(variable, self.workbench.study)
        name = QtWidgets.QTableWidgetItem(tr_name(variable["name"]))
        name.setCheckState(QtCore.Qt.CheckState.Checked if variable["enabled"] else QtCore.Qt.CheckState.Unchecked)
        name.setToolTip(dotted(
            tr_name(variable["name"]), tr(VARIABLE_KIND_LABELS[variable["kind"]]), variable["parameter"]))
        cells = [name, *(QtWidgets.QTableWidgetItem(text) for text in (
            self._baseline_text(variable), format_number(variable["min"]), format_number(variable["max"])))]
        cells[_BASELINE].setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
        for column, item in enumerate(cells):
            if column != _NAME:
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                item.setToolTip(f"{item.text()} {unit}".strip())
            self.table.setItem(row, column, item)

    def _baseline_text(self, variable: dict[str, Any]) -> str:
        """The value of the present part."""
        if variable["kind"] not in DIMENSION_KINDS:
            return "1" if variable["kind"] == "region_scale" else "0"
        study = self.workbench.study
        part = next((part for part in study.parts if part.name == variable["part"]), None)
        value = None if part is None else part_dimensions(study, part, variable["kind"]).get(variable["parameter"])
        return "—" if value is None else format_number(value)

    def _fit_height(self) -> None:
        self.table.resizeRowsToContents()
        rows = min(self.table.rowCount(), _MOST_ROWS)
        height = self.table.horizontalHeader().sizeHint().height() + 2 * self.table.frameWidth() + 2
        self.table.setFixedHeight(height + max(30, sum(self.table.rowHeight(row) for row in range(rows))))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        QtCore.QTimer.singleShot(0, self, self._fit_height)

    def _row_selected(self) -> None:
        row = self.table.currentRow()
        found = 0 <= row < len(self._variables) and bool(self.table.selectedItems())
        self.remove_button.setEnabled(found)
        self.details.setVisible(found)
        if found and not self._filling:
            self.details.show_variable(self._variables[row])

    def _cell_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._filling:
            return
        row, column = item.row(), item.column()
        variable = self._variables[row]
        self._say("")
        if column == _NAME:
            variable["enabled"] = item.checkState() == QtCore.Qt.CheckState.Checked
            if item.text().strip() != tr_name(variable["name"]):
                variable["name"] = item.text().strip() or variable["name"]
        else:
            try:
                variable["min" if column == _LOW else "max"] = parse_decimal(
                    item.text(), variable_unit(variable, self.workbench.study))
            except NumberFormatError as exc:
                self._say(tr("{exc} The previous number was kept.", exc=tr_message(exc)))
        self._store(row)
        if row == self.table.currentRow():
            self.details.show_variable(self._variables[row])

    def _store_details(self, variable: dict[str, Any]) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._variables):
            before = self._variables[row]
            if (variable["part"], variable["parameter"]) != (before["part"], before["parameter"]):
                variable = self._other_dimension(before, variable)
            self._variables[row] = variable
            self._store(row)
            self.details.show_variable(self._variables[row])

    def _other_dimension(self, before: dict[str, Any], variable: dict[str, Any]) -> dict[str, Any]:
        """Bounds and name that fit the newly chosen part or dimension."""
        study = self.workbench.study
        part = study.part(variable["part"])
        if variable["kind"] not in DIMENSION_KINDS:
            return variable
        dimensions = part_dimensions(study, part, variable["kind"])
        parameter = variable["parameter"] if variable["parameter"] in dimensions else next(iter(dimensions), "")
        if not parameter:
            self._say(tr("{part} has no dimensions.", part=tr_name(part.name)))
            return before
        return new_variable(study, part, variable["kind"], parameter=parameter, taken=self._names(before))

    def _store(self, row: int) -> None:
        self._variables[row] = normalize_design_variable(self._variables[row])
        self._filling = True
        try:
            self._fill_row(row)
        finally:
            self._filling = False
        self._save()

    def _save(self) -> None:
        self._fit_height()
        self.workbench.study.solver.set_property("design_variables", [dict(variable) for variable in self._variables])
        self.changed.emit()

    def _say(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))

    # -- add and remove ---------------------------------------------------------------
    def _fill_add_menu(self) -> None:
        menu, study = self.add_menu, self.workbench.study
        menu.clear()
        used = {(variable["part"], variable["kind"], variable["parameter"]) for variable in self._variables}
        sections = study.mesh.get_property("mesh_type") in SECTION_MESH_TYPES
        for part in study.parts:
            target = menu.addMenu(tr_name(part.name)) if len(study.parts) > 1 else menu
            for kind in ("section", "cad_param") if sections else ("cad_param",):
                for name, value in part_dimensions(study, part, kind).items():
                    action = target.addAction(f"{tr(dimension_label(part, kind, name))} = {format_number(value)}")
                    action.setEnabled((part.name, kind, name) not in used)
                    action.triggered.connect(
                        lambda _checked=False, p=part, k=kind, n=name: self._add(new_variable(
                            study, p, k, parameter=n, taken=self._names())))
            if sections:
                continue
            target.addSeparator()
            for kind, mode, label in (("face_offset", 0, tr("Moved faces")), ("region_scale", 0, tr("Scale")),
                                      ("ffd_axis", 0, tr("Taper or bulge")), ("free_shape", 0, tr("Offset by stress")),
                                      ("free_shape", 1, tr("Smooth pattern"))):
                action = target.addAction(label)
                action.setToolTip(KIND_HELP[kind])
                action.triggered.connect(
                    lambda _checked=False, p=part, k=kind, m=mode: self._add_morphing(p, k, m))
        if menu.isEmpty():
            menu.addAction(tr("Add a part first")).setEnabled(False)

    def _names(self, without: dict[str, Any] | None = None) -> set[str]:
        return {variable["name"] for variable in self._variables if variable is not without}

    def _add_morphing(self, part: Any, kind: str, mode: int) -> None:
        self._add(new_variable(self.workbench.study, part, kind, mode=mode, wall=self.workbench.smallest_size(part),
                               taken=self._names()))
        if kind == "face_offset":
            self.details.start_picking()

    def _add(self, variable: dict[str, Any]) -> None:
        self._variables.append(variable)
        self._say("")
        self._fill(len(self._variables) - 1)
        self._save()

    def _suggest(self) -> None:
        try:
            found = auto_design_variables(self.workbench.study)
        except StudyError as exc:
            self._say(tr_message(exc))
            return

        def change(variable: dict[str, Any]) -> tuple:
            return tuple(variable[key] for key in ("part", "kind", "parameter", "direction", "axes", "ffd_region", "mode_index"))

        known = {change(variable) for variable in self._variables}
        added = [variable for variable in found if change(variable) not in known]
        if not added:
            if self._variables:
                self._say(tr("Nothing more to suggest."))
            elif self.workbench.study.mesh.get_property("mesh_type") in SECTION_MESH_TYPES:
                self._say(tr("Enter the thickness or the section of the part first."))
            else:
                self._say(tr("No suggestion for this geometry. Add a variable and select its faces."))
            return
        self._variables += added
        self._say("")
        self._fill(len(self._variables) - len(added))
        self._save()

    def _remove_selected(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._variables):
            del self._variables[row]
            self._fill(row)
            self._save()
