# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The systems of a model, one NodeGraphQt graph each."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.system_modeling.types import SystemRecord
from pylcss.translation import tr, tr_message, tr_name

from .canvas import ModelGraph

__all__ = ["SystemManager"]


class _SystemsList(QtWidgets.QListWidget):
    """As tall as its rows, up to eight of them."""

    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet("QListWidget::item { padding: 4px; }")

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        rows = max(1, min(self.count(), 8))
        row = self.sizeHintForRow(0) if self.count() else self.fontMetrics().height() + 8
        return QtCore.QSize(200, rows * row + 2 * self.frameWidth())

    minimumSizeHint = sizeHint  # noqa: N815 - Qt API


class SystemManager(QtCore.QObject):
    """Keeps the systems, their canvases and which one is shown."""

    system_selected = QtCore.Signal()
    system_added = QtCore.Signal(object)
    systems_changed = QtCore.Signal()  # added, removed or renamed

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.systems: list[SystemRecord] = []
        self.current_graph: ModelGraph | None = None

        self.graph_stack = QtWidgets.QStackedWidget()
        self.systems_list = _SystemsList()
        self.systems_list.setAccessibleName(tr("Systems"))
        self.systems_list.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.systems_list.itemSelectionChanged.connect(self._on_system_selected)

        self.btn_add_system = QtWidgets.QPushButton(tr("Add\u2026"))
        self.btn_add_system.setToolTip(tr("Add a system to the model"))
        self.btn_add_system.clicked.connect(self.add_system)
        self.btn_rename_system = QtWidgets.QPushButton(tr("Rename\u2026"))
        self.btn_rename_system.setToolTip(tr("Rename the selected system"))
        self.btn_rename_system.clicked.connect(self.rename_system)
        self.btn_remove_system = QtWidgets.QPushButton(tr("Remove"))
        self.btn_remove_system.setToolTip(tr("Remove the selected system"))
        self.btn_remove_system.clicked.connect(self.remove_system)

        self.product_name = QtWidgets.QLineEdit("Product")
        self.product_name.setPlaceholderText(tr("Name of the product"))
        self.product_name.textChanged.connect(self._show_start_of_name)
        self.product_name.setToolTip(tr("Name of the product that the model describes"))

        self.graph_area = QtWidgets.QWidget()

        graph_layout = QtWidgets.QVBoxLayout(self.graph_area)
        graph_layout.setContentsMargins(0, 0, 0, 0)
        graph_layout.addWidget(self.graph_stack)

    def _show_start_of_name(self) -> None:
        """A long name that was not typed here is read from its start."""
        if not self.product_name.isModified():
            QtCore.QTimer.singleShot(0, self.product_name, lambda: self.product_name.setCursorPosition(0))

    def _on_system_selected(self) -> None:
        row = self.systems_list.currentRow()
        if 0 <= row < len(self.systems):
            self.graph_stack.setCurrentIndex(row)
            self.current_graph = self.systems[row]["graph"]
            current_widget = self.graph_stack.currentWidget()
            if current_widget is not None:
                current_widget.setFocus()
        else:
            self.current_graph = None
        self.system_selected.emit()

    def add_system(self) -> None:
        name, accepted = QtWidgets.QInputDialog.getText(
            self.parent(),
            tr("Add system"),
            tr("Name of the system:"),
        )
        if not accepted:
            return
        try:
            self._add_system(name)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self.parent(), tr("Invalid system name"), tr_message(exc)
            )

    def _add_system(self, name: str) -> ModelGraph:
        normalized = self._validate_name(name)
        created_graph = ModelGraph()
        self.systems.append({"name": normalized, "graph": created_graph})
        self.systems_list.addItem(tr_name(normalized))
        self.graph_stack.addWidget(created_graph.widget)
        self.systems_list.setCurrentRow(len(self.systems) - 1)
        self.system_added.emit(created_graph)
        self.systems_list.updateGeometry()
        self.systems_changed.emit()
        return created_graph

    def system_names(self) -> list[str]:
        """Return the names of the systems in the order of the list."""

        return [str(item["name"]) for item in self.systems]

    def current_system(self) -> SystemRecord | None:
        row = self.systems_list.currentRow()
        return self.systems[row] if 0 <= row < len(self.systems) else None

    def current_system_name(self) -> str | None:
        system = self.current_system()
        return str(system["name"]) if system is not None else None

    def graph_for_system(self, name: str) -> ModelGraph | None:
        for row, item in enumerate(self.systems):
            if item["name"] == name:
                self.systems_list.setCurrentRow(row)
                return item["graph"]
        return None

    def create_named_system(self, name: str) -> tuple[str, ModelGraph]:
        requested = str(name or "").strip() or "CAE study"
        existing = set(self.system_names())
        unique_name = requested
        suffix = 2
        while unique_name in existing:
            unique_name = f"{requested} ({suffix})"
            suffix += 1
        return unique_name, self._add_system(unique_name)

    def replace_systems(
        self,
        systems: Sequence[SystemRecord],
    ) -> None:
        """Replace all systems with graphs that were already loaded."""

        names = [str(system["name"]).strip() for system in systems]
        if any(not name for name in names):
            raise ValueError("System names must be non-empty.")
        if len(set(names)) != len(names):
            raise ValueError("System names must be unique.")

        old_widgets = [
            self.graph_stack.widget(index) for index in range(self.graph_stack.count())
        ]
        self.systems_list.blockSignals(True)
        try:
            self.systems_list.clear()
            while self.graph_stack.count():
                self.graph_stack.removeWidget(self.graph_stack.widget(0))
            self.systems = []
            self.current_graph = None
            for name, system in zip(names, systems):
                self.systems.append({**system, "name": name})
                self.systems_list.addItem(tr_name(name))
                self.graph_stack.addWidget(system["graph"].widget)
                self.system_added.emit(system["graph"])
            if self.systems:
                self.systems_list.setCurrentRow(0)
        finally:
            self.systems_list.blockSignals(False)

        for widget in old_widgets:
            if widget is not None:
                widget.deleteLater()
        self.systems_list.updateGeometry()
        self.systems_changed.emit()
        self._on_system_selected()

    def remove_system(self) -> None:
        row = self.systems_list.currentRow()
        if not 0 <= row < len(self.systems):
            return
        system_name = self.systems[row]["name"]
        reply = QtWidgets.QMessageBox.question(
            self.parent(),
            tr("Remove system"),
            tr("Remove system {system_name!r}?", system_name=tr_name(system_name)),
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        graph = self.systems.pop(row)["graph"]
        self.systems_list.takeItem(row)
        self.graph_stack.removeWidget(graph.widget)
        graph.widget.deleteLater()
        if self.systems:
            self.systems_list.setCurrentRow(min(row, len(self.systems) - 1))
        else:
            self.current_graph = None
            self.system_selected.emit()
        self.systems_list.updateGeometry()
        self.systems_changed.emit()

    def rename_system(self) -> None:
        row = self.systems_list.currentRow()
        if not 0 <= row < len(self.systems):
            return
        current_name = self.systems[row]["name"]
        new_name, accepted = QtWidgets.QInputDialog.getText(
            self.parent(),
            tr("Rename system"),
            tr("New name:"),
            text=current_name,
        )
        if not accepted or new_name.strip() == current_name:
            return
        try:
            normalized = self._validate_name(new_name, exclude_row=row)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self.parent(), tr("Invalid system name"), tr_message(exc)
            )
            return
        self.systems[row]["name"] = normalized
        item = self.systems_list.item(row)
        if item is not None:
            item.setText(tr_name(normalized))
        self.systems_list.updateGeometry()
        self.systems_changed.emit()

    def _validate_name(self, name: str, exclude_row: int | None = None) -> str:
        normalized = str(name).strip()
        if not normalized:
            raise ValueError("System name cannot be empty.")
        existing = {
            system["name"]
            for index, system in enumerate(self.systems)
            if index != exclude_row
        }
        if normalized in existing:
            raise ValueError(f"A system named {normalized!r} already exists.")
        return normalized
