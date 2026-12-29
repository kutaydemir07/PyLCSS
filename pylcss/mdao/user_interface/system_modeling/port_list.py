# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The inputs or the outputs of a function as a list that can be edited."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from NodeGraphQt import Port
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.system_modeling.block_properties import GraphCompilationError, require_identifier
from pylcss.translation import tr
from pylcss.user_interface.common.ui_kit import field_hint

__all__ = ["PortList"]

_PORT = QtCore.Qt.UserRole
_NAME = QtCore.Qt.UserRole + 1  # before the edit that is going on
_MOST_ROWS = 10


class PortList(QtWidgets.QWidget):
    """Names that are added, renamed and removed here; nothing changes on the canvas yet."""

    renamed = QtCore.Signal(str, str)
    changed = QtCore.Signal()

    def __init__(self, title: str, prefix: str, ports: Sequence[Port], taken: Callable[[], Sequence[str]]) -> None:
        super().__init__()
        self._prefix = prefix  # of the name of a new port
        self._taken = taken  # every name that is in use, in the other list too
        heading = QtWidgets.QLabel(title)
        heading.setObjectName("GroupTitle")
        self.list = QtWidgets.QListWidget()
        self.list.setAccessibleName(title)
        self.list.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked
                                  | QtWidgets.QAbstractItemView.EditKeyPressed)
        self._add = self._button("+", tr("Add"), self.add_port)
        self._remove = self._button("\u2212", tr("Remove"), self.remove_port)
        delete = QtGui.QShortcut(QtGui.QKeySequence.Delete, self.list, self.remove_port)
        delete.setContext(QtCore.Qt.WidgetShortcut)
        self._problem = field_hint("")
        self._problem.setObjectName("EntryNotice")
        self._problem.hide()

        top = QtWidgets.QHBoxLayout()
        top.setSpacing(4)
        top.addWidget(heading, 1)
        top.addWidget(self._add)
        top.addWidget(self._remove)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(top)
        layout.addWidget(self.list)
        layout.addWidget(self._problem)
        for port in ports:
            self._append(port, port.name())
        self.list.itemChanged.connect(self._on_edited)
        self.list.currentRowChanged.connect(self._show_state)
        self._show_state()

    def _button(self, text: str, tip: str, slot) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        button.setText(text)
        button.setToolTip(tip)
        button.setAccessibleName(tip)
        button.clicked.connect(lambda _checked=False: slot())
        return button

    def _append(self, port: Port | None, name: str) -> QtWidgets.QListWidgetItem:
        item = QtWidgets.QListWidgetItem(name)
        item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
        item.setData(_PORT, port)
        item.setData(_NAME, name)
        others = ", ".join(other.node().name() for other in port.connected_ports()) if port is not None else ""
        item.setToolTip(tr("Connected to {blocks}", blocks=others) if others else tr("Not connected"))
        self.list.addItem(item)
        return item

    def ports(self) -> list[tuple[Port | None, str]]:
        """Each port with its name; None stands for a new one."""
        items = [self.list.item(row) for row in range(self.list.count())]
        return [(item.data(_PORT), item.data(_NAME)) for item in items]

    def names(self) -> list[str]:
        return [name for _port, name in self.ports()]

    def add_port(self) -> None:
        """Add a port with a free name and let the person type a better one."""
        number = 1
        while f"{self._prefix}_{number}" in self._taken():
            number += 1
        self.list.blockSignals(True)
        item = self._append(None, f"{self._prefix}_{number}")
        self.list.blockSignals(False)
        self.list.setCurrentItem(item)
        self._show_state()
        self.changed.emit()
        self.list.editItem(item)

    def remove_port(self) -> None:
        if self.list.currentRow() >= 0:
            self.list.takeItem(self.list.currentRow())
            self._show_state()
            self.changed.emit()

    def _on_edited(self, item: QtWidgets.QListWidgetItem) -> None:
        old, new = item.data(_NAME), item.text().strip()
        problem = ""
        if new != old:
            try:
                require_identifier(new, "port")
            except GraphCompilationError:
                problem = tr("Use letters, digits and _, and start with a letter.")
            else:
                if new in self._taken():
                    problem = tr("{name} is used already.", name=new)
        self.list.blockSignals(True)
        item.setText(old if problem else new)
        item.setData(_NAME, old if problem else new)
        self.list.blockSignals(False)
        self._show_state(problem=problem)
        if new != old and not problem:
            self.renamed.emit(old, new)
            self.changed.emit()

    def _show_state(self, _row: int = 0, *, problem: str = "") -> None:
        self._remove.setEnabled(self.list.currentRow() >= 0)
        self._problem.setText(problem)
        self._problem.setVisible(bool(problem))
        row = self.list.sizeHintForRow(0) if self.list.count() else 24
        self.list.setFixedHeight(min(_MOST_ROWS, max(1, self.list.count())) * row + 2 * self.list.frameWidth() + 2)
