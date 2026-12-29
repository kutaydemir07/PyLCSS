# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A table of the variables that several systems share."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.system_modeling.connections import Connections, SharedVariable
from pylcss.translation import tr
from pylcss.user_interface.common.ui_kit import field_hint

from .value_text import unit_text

__all__ = ["ConnectionsDialog"]


class ConnectionsDialog(QtWidgets.QDialog):
    """Which system calculates a variable and which ones use it."""

    def __init__(self, connections: Connections, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("How the systems connect"))
        self.resize(620, 420)
        layout = QtWidgets.QVBoxLayout(self)
        self.table = QtWidgets.QTableWidget(len(connections.shared), 4)
        self.table.setHorizontalHeaderLabels([tr("Variable"), tr("Unit"), tr("Calculated by"), tr("Used by")])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        calculated_first = sorted(connections.shared, key=lambda variable: variable.provider is None)
        for row, variable in enumerate(calculated_first):
            for column, text in enumerate(_texts(variable)):
                item = QtWidgets.QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(row, column, item)
        layout.addWidget(self.table)
        if not connections.shared:
            self.table.hide()
            layout.addWidget(field_hint(tr("The systems share no variables.")), 1, QtCore.Qt.AlignTop)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def _texts(variable: SharedVariable) -> tuple[str, str, str, str]:
    """The unit has its own column, unless the systems use different ones."""
    places = [*([variable.provider] if variable.provider else []), *variable.users]
    units = {unit_text(unit) for _system, unit in places}
    names = [system if len(units) == 1 else f"{system} [{unit_text(unit) or '-'}]" for system, unit in places]
    source = names.pop(0) if variable.provider else tr("Design variable")
    return variable.name, units.pop() if len(units) == 1 else "", source, ", ".join(names)
