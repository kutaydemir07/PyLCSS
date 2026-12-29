# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What a finite element analysis found, beside the model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.cad.fea_quantities import Quantity, fea_quantities, stress_error
from pylcss.cae.user_interface.cad.result_fields import available_result_fields
from pylcss.cae.user_interface.cad.result_presentation import metric_value
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.theme_manager import set_look
from pylcss.user_interface.common.ui_kit import Notice, field_hint

from .mesh_convergence_view import convergence_quantity


_SHOWN_MODES = 10  # Rows of the mode list; the others are reached by scrolling.


class ModeList(QtWidgets.QTableWidget):
    """The modes of a modal or buckling analysis; the chosen one is drawn."""

    mode_chosen = QtCore.Signal(str)

    def __init__(self) -> None:
        super().__init__(0, 2)
        self._fields: list[str] = []
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setShowGrid(False)
        self.setTabKeyNavigation(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(28)
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.currentCellChanged.connect(self._choose)

    def show_modes(self, payload: Mapping[str, Any]) -> None:
        """List the modes and mark the drawn one."""
        fields = [field for field in available_result_fields(dict(payload)) if field.startswith("Mode ")]
        blocker = QtCore.QSignalBlocker(self)
        if fields != self._fields:
            self._fields = fields
            self._fill(payload.get("modes") or [])
        shown = str(payload.get("visualization_mode") or "")
        if shown in fields:
            self.setCurrentCell(fields.index(shown), 0)
        else:
            self.setCurrentCell(-1, -1)
        del blocker
        self.setVisible(bool(fields))

    def _fill(self, modes: Sequence[Mapping[str, Any]]) -> None:
        buckling = any(mode.get("buckling_factor") is not None for mode in modes)
        self.setHorizontalHeaderLabels([tr("Mode"), tr("Buckling load factor") if buckling else tr("Frequency (Hz)")])
        self.setRowCount(len(modes))
        for column, side in enumerate((QtCore.Qt.AlignmentFlag.AlignLeft, QtCore.Qt.AlignmentFlag.AlignRight)):
            alignment = side | QtCore.Qt.AlignmentFlag.AlignVCenter
            self.horizontalHeaderItem(column).setTextAlignment(alignment)
            for row, mode in enumerate(modes):
                item = QtWidgets.QTableWidgetItem(
                    metric_value(mode["buckling_factor" if buckling else "frequency_hz"]) if column else str(mode["mode"]))
                item.setTextAlignment(alignment)
                self.setItem(row, column, item)
        self.setFixedHeight(self.horizontalHeader().sizeHint().height() + 28 * min(len(modes), _SHOWN_MODES) + 4)

    def _choose(self, row: int, _column: int, previous: int, _previous_column: int) -> None:
        if row != previous and 0 <= row < len(self._fields):
            self.mode_chosen.emit(self._fields[row])


class FeaAnswers(QtWidgets.QWidget):
    """The most important result in large type and the others in rows below it."""

    check_requested = QtCore.Signal()

    def __init__(self, *, refinable: bool) -> None:
        super().__init__()
        self._refinable = refinable
        self._title = field_hint("")
        self._value = QtWidgets.QLabel()
        self._value.setObjectName("ResultHighlightValue")
        self._value.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._note = field_hint("")
        self._rows = QtWidgets.QWidget()
        self.modes = ModeList()
        self._doubt = Notice()
        self._doubt.linkActivated.connect(lambda _link: self.check_requested.emit())
        self._column = QtWidgets.QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(0)
        for widget in (self._title, self._value, self._note, self._rows, self.modes, self._doubt):
            self._column.addWidget(widget)

    def show_result(self, payload: Mapping[str, Any]) -> None:
        quantities = [quantity for quantity in fea_quantities(payload) if quantity.main]
        first, *others = _with_common_note(quantities or [Quantity("", "")])
        for label, text in ((self._title, first.label), (self._value, first.text), (self._note, first.note)):
            label.setText(text)
            label.setToolTip(first.meaning)
            label.setVisible(bool(text))
        set_look(self._value, tone=_tone(first))
        rows = _value_rows([*others, *_checks(payload)])
        self._column.replaceWidget(self._rows, rows)
        self._rows.deleteLater()
        self._rows = rows
        self.modes.show_modes(payload)
        doubt = stress_doubt(payload, tr("Mesh convergence…") if self._refinable else "")
        self._doubt.setText(doubt)
        self._doubt.setVisible(bool(doubt))


def _with_common_note(quantities: list[Quantity]) -> list[Quantity]:
    """Say what several notes say, such as a time, only once: below the first value."""
    notes = [quantity.note for quantity in quantities if quantity.note]
    if len(notes) < 2 or len(set(notes)) > 1:
        return quantities
    first, *others = quantities
    return [replace(first, note=notes[0]), *(replace(quantity, note="") for quantity in others)]


def stress_doubt(payload: Mapping[str, Any], action: str) -> str:
    """What to do about a maximum stress that the mesh does not resolve; *action* is the text of its link."""
    error = stress_error(payload)
    return "" if error is None else (
        tr("The maximum stress may be off by {error}.", error=metric_value(error, "%"))
        + (f" <a href='mesh'>{action}</a>" if action else ""))


def _tone(quantity: Quantity) -> str:
    return "bad" if quantity.alert else ""


def _value_rows(quantities: Sequence[Quantity]) -> QtWidgets.QWidget:
    """Names on the left, values on the right and notes below them."""
    host = QtWidgets.QWidget()
    grid = QtWidgets.QGridLayout(host)
    grid.setContentsMargins(0, 8, 0, 8)
    grid.setHorizontalSpacing(12)
    grid.setVerticalSpacing(2)
    grid.setColumnStretch(0, 1)
    for index, quantity in enumerate(quantities):
        name, value, note = QtWidgets.QLabel(quantity.label), QtWidgets.QLabel(quantity.text), field_hint(quantity.note)
        name.setWordWrap(True)
        set_look(value, strong=True, tone=_tone(quantity))
        value.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        note.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        note.setVisible(bool(quantity.note))
        for label in (name, value, note):
            label.setToolTip(quantity.meaning)
        grid.setRowMinimumHeight(2 * index, 24)
        grid.addWidget(name, 2 * index, 0)
        grid.addWidget(value, 2 * index, 1, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(note, 2 * index + 1, 0, 1, 2)
    return host


def _checks(payload: Mapping[str, Any]) -> list[Quantity]:
    """The error from the mesh and the check of an exported design, if they were found."""
    found = []
    if payload.get("mesh_convergence"):
        found.append(convergence_quantity(payload["mesh_convergence"]))
    verification = payload.get("cad_verification") or {}
    if verification:
        found.append(Quantity(tr("STEP verification"), tr_message(verification.get("status") or "Pending"),
                              "\n".join(map(tr_message, verification.get("failures") or [])),
                              tr_message(verification.get("scope_note") or "")))
        found += [Quantity(tr("Stress in the verification FEA"), metric_value(row["stress_mpa"], "MPa"), tr_name(row["case"]))
                  for row in verification.get("results") or []]
    return found
