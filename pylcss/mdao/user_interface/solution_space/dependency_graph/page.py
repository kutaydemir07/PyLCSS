# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The tab with the dependency graph of the model."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr, tr_n
from pylcss.user_interface.common.chart_picture import write_picture
from pylcss.user_interface.common.choices import choose, chosen
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.language import listed, margins
from pylcss.user_interface.common.ui_kit import FlowLayout, Notice

from .structure import BETWEEN, FUNCTION, INPUT, OUTPUT, DependencyGraph, read_systems
from .view import OUTLINE, GraphView, paint_shape

__all__ = ["DependencyGraphPage"]


_PICTURE_SCALE = 3  # sharp enough for a document
_NAMED = 5  # inputs without effect that are listed by name


class DependencyGraphPage(QtWidgets.QWidget):
    """Draws the model as it is now whenever the tab is opened.

    *systems* returns the systems of the Model page, *outputs* the names of its results.
    """

    def __init__(
        self, systems: Callable[[], Sequence[Mapping[str, Any]]], outputs: Callable[[], Sequence[str]]
    ) -> None:
        super().__init__()
        self._systems, self._outputs = systems, outputs
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        self.combo_system = QtWidgets.QComboBox()
        self.combo_system.setAccessibleName(tr("System"))
        self.combo_system.setMinimumWidth(150)
        self.combo_system.currentIndexChanged.connect(self._draw)
        self.combo_variable = QtWidgets.QComboBox()
        self.combo_variable.setAccessibleName(tr("Variable"))
        self.combo_variable.setToolTip(tr("Show only what is connected with one variable"))
        self.combo_variable.setMinimumWidth(150)
        self.combo_variable.setEditable(True)
        self.combo_variable.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.combo_variable.completer().setCompletionMode(QtWidgets.QCompleter.PopupCompletion)
        self.combo_variable.completer().setFilterMode(QtCore.Qt.MatchContains)
        self.combo_variable.currentIndexChanged.connect(self._draw)
        self.combo_variable.lineEdit().editingFinished.connect(self._restore_text)
        self.btn_fit = QtWidgets.QToolButton()
        self.btn_fit.setText(tr("Fit"))
        self.btn_fit.setToolTip(tr("Show the whole graph (F)"))
        self.btn_save = QtWidgets.QPushButton(tr("Save graph\u2026"))
        self.btn_save.clicked.connect(self.save)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.combo_system)
        row.addWidget(self.combo_variable)
        self._keys = {role: _RoleKey(role, text) for role, text in (
            (INPUT, tr("Design variable")), (FUNCTION, tr("Function")),
            (BETWEEN, tr("Intermediate variable")), (OUTPUT, tr("Quantity of interest")),
        )}
        row.addStretch(1)
        row.addWidget(self.btn_fit)
        row.addWidget(self.btn_save)
        layout.addLayout(row)
        legend = FlowLayout(spacing=16)
        for key in self._keys.values():
            legend.addWidget(key)
        layout.addLayout(legend)
        self.notice = Notice()
        layout.addWidget(self.notice)
        self.view = GraphView()
        self.view.setAccessibleName(tr("Dependency graph"))
        self.btn_fit.clicked.connect(self.view.fit)
        layout.addWidget(self.view, 1)
        self._empty = EmptyStateOverlay(self.view.viewport(), tr("The model has no blocks yet."),
                                        lambda: not self.view.graph.nodes)
        copy = QtGui.QAction(tr("Copy the graph"), self)
        copy.triggered.connect(lambda: QtWidgets.QApplication.clipboard().setPixmap(self.picture()))
        save = QtGui.QAction(tr("Save graph\u2026"), self)
        save.triggered.connect(self.save)
        fit = QtGui.QAction(tr("Fit"), self)
        fit.triggered.connect(self.view.fit)
        self.view.addActions([fit, copy, save])
        self.view.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        """Read the systems of the model again."""
        wanted = chosen(self.combo_system)
        names = [system["name"] for system in self._systems()]
        with QtCore.QSignalBlocker(self.combo_system):
            self.combo_system.clear()
            self.combo_system.addItem(tr("All systems"), "")
            for name in names:
                self.combo_system.addItem(name, name)
            if wanted in names:
                choose(self.combo_system, wanted)
        self.combo_system.setVisible(len(names) > 1)
        self._draw()

    def _restore_text(self) -> None:
        """A typed text that names no variable changes nothing."""
        self.combo_variable.setEditText(self.combo_variable.itemText(self.combo_variable.currentIndex()))

    def _list_variables(self, graph: DependencyGraph) -> None:
        wanted = self.combo_variable.currentData()
        with QtCore.QSignalBlocker(self.combo_variable):
            self.combo_variable.clear()
            self.combo_variable.addItem(tr("All variables"), "")
            for name in graph.variables():
                self.combo_variable.addItem(name, name)
            if not choose(self.combo_variable, wanted):
                self.combo_variable.setCurrentIndex(0)

    def _draw(self, _index: int = 0) -> None:
        wanted = chosen(self.combo_system)
        systems = [system for system in self._systems() if wanted in ("", system["name"])]
        whole = read_systems(systems, self._outputs())
        self._list_variables(whole)
        variable = self.combo_variable.currentData()
        graph = whole.around(variable) if variable else whole
        if graph != self.view.graph:
            self.view.show_graph(graph)
        for role, key in self._keys.items():
            key.setVisible(bool(graph.of_role(role)))
        for button in (self.btn_fit, self.btn_save):
            button.setEnabled(bool(graph.nodes))
        self.notice.setText(_unused_text(whole))
        self.notice.setVisible(bool(self.notice.text()))
        self._empty.refresh()

    # -- files -----------------------------------------------------------------------
    def picture(self) -> QtGui.QPixmap:
        size = self.view.sceneRect().size().toSize()
        pixmap = QtGui.QPixmap(size * _PICTURE_SCALE)
        pixmap.setDevicePixelRatio(_PICTURE_SCALE)
        painter = QtGui.QPainter(pixmap)
        self.view.draw_picture(painter, QtCore.QRectF(QtCore.QPointF(), QtCore.QSizeF(size)))
        painter.end()
        return pixmap

    def save(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Save graph"), f"{tr('Dependency graph')}.png",
            tr("PNG image (*.png);;SVG image (*.svg);;GraphML (*.graphml)"),
        )
        if path:
            save_file(self, with_ending(path, ".png", ".svg", ".graphml"), self._write)

    def _write(self, path: Path) -> None:
        ending = path.suffix.lower()
        if ending == ".graphml":
            nx.write_graphml(self.view.graph.as_network(), str(path))
        elif ending == ".svg":
            self._save_svg(str(path))
        else:
            write_picture(self.picture(), path)

    def _save_svg(self, path: str) -> None:
        from PySide6.QtSvg import QSvgGenerator

        area = QtCore.QRectF(QtCore.QPointF(), self.view.sceneRect().size())
        device = QSvgGenerator()
        device.setFileName(path)
        device.setSize(area.size().toSize())
        device.setViewBox(area)
        painter = QtGui.QPainter()
        if not painter.begin(device):
            raise OSError(path)
        self.view.draw_picture(painter, area)
        painter.end()


class _RoleKey(QtWidgets.QWidget):
    """The shape and the name of one kind of node."""

    def __init__(self, role: str, text: str) -> None:
        super().__init__()
        self._role = role
        self._area = QtCore.QRectF(1, 1, 22, 12)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(margins(int(self._area.width()) + 8, 0, 6, 0))
        row.addWidget(QtWidgets.QLabel(text))

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QColor(OUTLINE))
        area = QtCore.QRectF(self._area)
        area.moveTop((self.height() - area.height()) / 2)
        if self.layoutDirection() == QtCore.Qt.RightToLeft:
            area.moveRight(self.width() - 1.0)
        paint_shape(painter, area, self._role)


def _unused_text(graph: DependencyGraph) -> str:
    names = [graph.nodes[key].label for key in graph.unused_inputs()]
    if not names or not graph.of_role(OUTPUT):
        return ""
    shown = names[:_NAMED] + (["\u2026"] if len(names) > _NAMED else [])
    return tr_n("No quantity of interest depends on the design variable {names}.",
                "No quantity of interest depends on these {count} design variables: {names}.",
                len(names), names=listed(shown))
