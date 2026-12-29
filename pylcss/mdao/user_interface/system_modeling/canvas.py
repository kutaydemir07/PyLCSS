# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The canvas of one system: adding, wiring and arranging its blocks, and the view on them."""

from __future__ import annotations

from copy import deepcopy
import json
import re
from typing import Any

from NodeGraphQt import NodeGraph, Port
from NodeGraphQt.constants import ViewerEnum
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import mid_sentence, tr
from pylcss.user_interface.common.theme_manager import COLORS

from . import wire_painting  # noqa: F401 - gives the wires their look
from .canvas_layout import Wire, tidy_positions
from .canvas_view import CanvasView
from .nodes import (
    LARGE_BLOCK_PROPERTIES,
    OBSOLETE_PROPERTIES,
    CustomBlockNode,
    InputNode,
    IntermediateNode,
    OutputNode,
)
from .ports import name_after_variable, name_ports_of_variable, one_step

__all__ = ["ModelGraph", "put_in_order"]

_FIT_MARGIN = 60  # around the blocks, for the names of open ports
_ADD_GAP = 24
_NEW_BLOCK = QtCore.QSizeF(170, 72)
_COLUMN = {InputNode: 0.2, OutputNode: 0.8}  # where a new block goes, as a share of the width
_BLOCK_ORDER = (InputNode, CustomBlockNode, IntermediateNode, OutputNode)
_UNDO_STEPS = 50
_COPIED_BLOCKS = "application/x-pylcss-blocks"


def put_in_order(graph: NodeGraph, order: list[str]) -> None:
    """Give the blocks this order, in which the analyses list their variables."""
    nodes = graph.model.nodes
    for key in order:
        if key in nodes:
            nodes[key] = nodes.pop(key)


class _KeepOrder(QtGui.QUndoCommand):
    """Restore the order at the end of an undo, which adds deleted blocks behind the others."""

    def __init__(self, graph: NodeGraph) -> None:
        super().__init__()
        self._graph, self._order = graph, list(graph.model.nodes)

    def undo(self) -> None:
        put_in_order(self._graph, self._order)


class _Move(QtGui.QUndoCommand):
    """Move blocks; one press of an arrow key after the other is one step to undo."""

    def __init__(self, nodes: list[Any], right: int, down: int) -> None:
        super().__init__(tr("Move"))
        self.nodes, self.right, self.down = nodes, right, down

    def id(self) -> int:
        return 1  # any number: tells Qt that these commands may be joined

    def mergeWith(self, later: QtGui.QUndoCommand) -> bool:  # noqa: N802 - Qt API
        if later.nodes != self.nodes:
            return False
        self.right, self.down = self.right + later.right, self.down + later.down
        return True

    def redo(self) -> None:
        self._move(self.right, self.down)

    def undo(self) -> None:
        self._move(-self.right, -self.down)

    def _move(self, right: int, down: int) -> None:
        for node in self.nodes:
            node.set_property("pos", [node.x_pos() + right, node.y_pos() + down], push_undo=False)


class ModelGraph(NodeGraph):
    """The blocks and wires of one system."""

    def __init__(self) -> None:
        history = QtGui.QUndoStack()
        super().__init__(undo_stack=history, viewer=CanvasView(history))
        self.viewer().moved_by_key.connect(self._move_selected)
        for node_class in _BLOCK_ORDER:
            self.register_node(node_class)
        self.set_acyclic(False)  # loops are solved, see system_modeling.loop_solver
        self.undo_stack().setUndoLimit(_UNDO_STEPS)
        # The index of the scene can crash while blocks are added and removed quickly.
        self.scene().setItemIndexMethod(QtWidgets.QGraphicsScene.NoIndex)
        self._fitted: QtGui.QTransform | None = None
        self.set_grid_mode(ViewerEnum.GRID_DISPLAY_NONE.value)
        self.viewer().setFrameShape(QtWidgets.QFrame.NoFrame)
        self.widget.setStyleSheet("QTabWidget::pane { border: none; }")
        self.show_theme()

    def show_theme(self) -> None:
        """Draw the blocks and the background in the colors of the active theme."""
        self.set_background_color(*QtGui.QColor(COLORS["canvas"]).getRgb()[:3])
        for node in self.all_nodes():
            node.view.draw_node()
        self.viewer().viewport().update()

    def load(self, session: dict[str, Any]) -> None:
        """Show the blocks of a saved system."""
        session = deepcopy(session)
        had_large_blocks = False
        for node in session.get("nodes", {}).values():
            properties = node.get("custom", {})
            had_large_blocks |= any(name in properties for name in LARGE_BLOCK_PROPERTIES)
            for name in OBSOLETE_PROPERTIES:
                properties.pop(name, None)
        self.deserialize_session(session)
        self.set_acyclic(False)  # older files forbid loops
        for node in self.all_nodes():
            for port in node.output_ports():
                port.model.multi_connection = True
            for port in node.input_ports():
                port.model.multi_connection = False
            if node.variable_name():
                name_ports_of_variable(node, node.variable_name(), undo=False)
            node.after_loading()
        if had_large_blocks:  # their places leave wide gaps between the cards
            self.tidy_up()
        self.clear_undo_stack()

    # -- clipboard ---------------------------------------------------------------
    def copy_selected(self) -> None:
        """Put the selected blocks and the wires between them on the clipboard."""
        data = QtCore.QMimeData()
        data.setData(_COPIED_BLOCKS, json.dumps(self._serialize(self.selected_nodes())).encode())
        QtWidgets.QApplication.clipboard().setMimeData(data)

    def paste(self) -> None:
        """Add the copied blocks and select them.

        A variable gets a name of its own, also in the code of the functions that were
        copied with it. A function alone keeps the wires from its inputs.
        """
        copied = QtWidgets.QApplication.clipboard().mimeData().data(_COPIED_BLOCKS)
        if copied.isEmpty():
            return
        with one_step(self, tr("Paste")):
            for node in self.selected_nodes():
                node.set_property("selected", False, push_undo=False)
            nodes = self._deserialize(json.loads(copied.data()), adjust_graph_style=False)
            for node in nodes:
                node.refresh_card()
            self._move_to_free_place(nodes)
            for node in nodes:
                if node.variable_name():
                    node.set_property("var_name", self._free_name(node))
                node.set_property("selected", True, push_undo=False)
        if nodes and not all(self._shown_area().contains(node.view.sceneBoundingRect()) for node in nodes):
            self.viewer().center_selection([node.view for node in nodes])

    def _move_to_free_place(self, nodes: list[Any]) -> None:
        """Move new blocks down until they cover no other ones."""
        taken = [node.view.sceneBoundingRect() for node in self.all_nodes() if node not in nodes]
        places = [node.view.sceneBoundingRect().adjusted(-8, -_ADD_GAP, 8, 8) for node in nodes]
        down = 0.0
        while hit := [other.bottom() - place.top() - down for other in taken for place in places
                      if place.translated(0, down).intersects(other)]:
            down += max(hit) + 1
        for node in nodes:
            node.set_pos(node.x_pos(), node.y_pos() + down)

    # -- blocks and wires --------------------------------------------------------
    def delete_nodes(self, nodes: list[Any], push_undo: bool = True) -> None:
        if not (nodes and push_undo):
            super().delete_nodes(nodes, push_undo)
            return
        with one_step(self, tr("Delete")):
            self.undo_stack().push(_KeepOrder(self))
            super().delete_nodes(nodes)

    def blocks(self) -> list[Any]:
        """Inputs, functions, intermediates, then outputs, from the top."""

        def key(node: Any) -> tuple[int, float, float]:
            kind = next((place for place, kind in enumerate(_BLOCK_ORDER) if isinstance(node, kind)), 9)
            return kind, node.y_pos(), node.x_pos()

        return sorted(self.all_nodes(), key=key)

    def add_block(self, node_class: type) -> Any:
        """Add one block at a free place in view; a variable gets a name of its own."""
        node_type = f"{node_class.__identifier__}.{node_class.__name__}"
        place = self._free_place(_COLUMN.get(node_class, 0.5))
        with one_step(self, tr("Add {kind}", kind=mid_sentence(node_class.KIND))):
            node = self.create_node(node_type, pos=[place.x(), place.y()])
            if node.variable_name():
                name = self._free_name(node)
                node.model.set_property("var_name", name)
                name_ports_of_variable(node, name)
                node.set_name(name)
            node.refresh_card()
        return node

    def _on_connection_changed(self, disconnected: list, connected: list) -> None:
        """Also give the ports of functions the names of the variables at the new wires."""
        with one_step(self, tr("Connect") if connected else tr("Disconnect")):
            super()._on_connection_changed(disconnected, connected)
            for views in connected:
                ports = [self._port(view) for view in views]
                source, target = ports if ports[0].type_() == "out" else reversed(ports)
                if target in source.connected_ports():
                    name_after_variable(source, target)

    def _port(self, view: Any) -> Port:
        node = self.get_node_by_id(view.node.id)
        return next(port for port in (*node.input_ports(), *node.output_ports()) if port.view is view)

    def get_unique_name(self, name: str) -> str:
        """Number equal titles from 2, as the names of the variables."""
        taken = {node.name() for node in self.all_nodes()}
        title, number = " ".join(name.split()), 2
        start = re.sub(r" \d+$", "", title)
        while title in taken:
            title = f"{start} {number}"
            number += 1
        return title

    def _free_name(self, node: Any) -> str:
        taken = {other.variable_name() for other in self.all_nodes() if other is not node}
        name, number = node.variable_name(), 2
        while name in taken:
            name = f"{node.variable_name()}_{number}"
            number += 1
        return name

    def _free_place(self, column: float) -> QtCore.QPointF:
        """The middle of the view, or below the blocks that are already there."""
        view = self._shown_area()
        spot = QtCore.QRectF(QtCore.QPointF(), _NEW_BLOCK)
        spot.moveCenter(QtCore.QPointF(view.left() + column * view.width(), view.center().y()))
        taken = [node.view.sceneBoundingRect() for node in self.all_nodes()]
        while hit := next((rect for rect in taken if rect.adjusted(-8, -8, 8, 8).intersects(spot)), None):
            spot.moveTop(hit.bottom() + _ADD_GAP)
        return spot.topLeft()

    # -- places ------------------------------------------------------------------
    def tidy_places(self) -> dict[str, tuple[float, float]]:
        """Where each block would stand in columns from the inputs to the outputs."""
        nodes = sorted(self.all_nodes(), key=lambda node: (node.y_pos(), node.x_pos()))
        sizes = {node.id: (node.view.width, node.view.height) for node in nodes}
        wires = [
            Wire(node.id, other.node().id, _below_middle(port), _below_middle(other))
            for node in nodes
            for port in node.output_ports()
            for other in port.connected_ports()
        ]
        return tidy_positions(sizes, wires)

    def _move_selected(self, right: int, down: int) -> None:
        self.undo_stack().push(_Move(self.selected_nodes(), right, down))

    def tidy_up(self) -> None:
        """Arrange the blocks in columns, as one step to undo."""
        with one_step(self, tr("Tidy up")):
            for block, (x, y) in self.tidy_places().items():
                self.get_node_by_id(block).set_pos(x, y)
        for pipe in self.viewer().all_pipes():  # a wire that leads back avoids the other blocks
            pipe.draw_path(pipe.input_port, pipe.output_port)

    # -- view --------------------------------------------------------------------
    def fit(self) -> None:
        """Show every block, at most at its real size."""
        nodes = self.all_nodes()
        if not nodes:
            return
        rect = QtCore.QRectF()
        for node in nodes:
            rect = rect.united(node.view.sceneBoundingRect())
        rect.adjust(-_FIT_MARGIN, -_FIT_MARGIN, _FIT_MARGIN, _FIT_MARGIN)
        viewer = self.viewer()
        size = QtCore.QSizeF(viewer.viewport().size())
        scale = max(1.0, rect.width() / max(size.width(), 1), rect.height() / max(size.height(), 1))
        shown = QtCore.QRectF(QtCore.QPointF(), size * scale)
        shown.moveCenter(rect.center())
        viewer._scene_range = shown
        viewer._update_scene()
        self._fitted = viewer.transform()

    def fit_again(self) -> None:
        """Keep a fitted system fitted after the window changed its size."""
        if self._fitted == self.viewer().transform():
            self.fit()

    def show_block(self, node: Any) -> None:
        """Bring a block into view."""
        if not self._shown_area().contains(node.view.sceneBoundingRect()):
            self.viewer().center_selection([node.view])

    def _shown_area(self) -> QtCore.QRectF:
        viewer = self.viewer()
        return viewer.mapToScene(viewer.viewport().rect()).boundingRect()

    def picture(self) -> QtGui.QImage:
        """The blocks and wires, for the list of projects on the Home page."""
        scene = self.scene()
        area = scene.itemsBoundingRect().adjusted(-_FIT_MARGIN, -_FIT_MARGIN, _FIT_MARGIN, _FIT_MARGIN)
        image = QtGui.QImage(960, 528, QtGui.QImage.Format_RGB32)
        image.fill(QtGui.QColor(COLORS["canvas"]))
        painter = QtGui.QPainter(image)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        scene.render(painter, QtCore.QRectF(image.rect()), area)
        painter.end()
        return image


def _below_middle(port: Port) -> float:
    """How far a port is below the middle of its block."""
    return port.view.pos().y() + (port.view.boundingRect().height() - port.node().view.height) / 2
