# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Draw a dependency graph that can be moved, zoomed and searched with the mouse."""

from __future__ import annotations

from collections.abc import Hashable
from itertools import chain

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS

from .layout import place_nodes
from .structure import BETWEEN, FUNCTION, INPUT, OUTPUT, DependencyGraph

__all__ = ["GraphView", "paint_shape"]

# The graph is white in both themes, like the plots, because it is also used as a figure.
ROLE_COLORS = {INPUT: "#dbe9fb", FUNCTION: "#ffffff", BETWEEN: "#eceef0", OUTPUT: "#fde3cf"}
OUTLINE, _LINE, _MARKED = "#8b949e", "#a5adb5", "#1a62c0"
_PADDING, _LONGEST = 10, 200  # pixels
_DIMMED = 0.13
_MOST_ZOOM = 4.0
_LARGEST_FIT = 1.6  # a small graph does not fill the page with huge names


def paint_shape(painter: QtGui.QPainter, area: QtCore.QRectF, role: str) -> None:
    """The outline of a node: functions have corners, variables are round at the ends."""
    painter.setBrush(QtGui.QColor(ROLE_COLORS[role]))
    radius = 3.0 if role == FUNCTION else area.height() / 2
    painter.drawRoundedRect(area, radius, radius)


class _NodeItem(QtWidgets.QGraphicsItem):
    def __init__(self, key: Hashable, label: str, role: str, width: float, height: float, font: QtGui.QFont):
        super().__init__()
        self.key = key
        self._role = role
        self._font = font
        self._area = QtCore.QRectF(-width / 2, -height / 2, width, height)
        self._text = QtGui.QFontMetricsF(font).elidedText(label, QtCore.Qt.ElideMiddle, width - 2 * _PADDING + 1)
        self.chosen = False
        self.setZValue(1)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAcceptHoverEvents(True)

    def boundingRect(self) -> QtCore.QRectF:  # noqa: N802 - Qt API
        return self._area.adjusted(-2, -2, 2, 2)

    def paint(self, painter, _option, _widget=None) -> None:
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(_MARKED if self.chosen else OUTLINE), 2.0 if self.chosen else 1.0))
        paint_shape(painter, self._area, self._role)
        painter.setFont(self._font)
        painter.setPen(QtGui.QColor(COLORS["chart_fg"]))
        painter.drawText(self._area, QtCore.Qt.AlignCenter, self._text)


class _LineItem(QtWidgets.QGraphicsPathItem):
    def __init__(self, path: QtGui.QPainterPath, leads_back: bool) -> None:
        super().__init__(path)
        self._style = QtCore.Qt.DashLine if leads_back else QtCore.Qt.SolidLine
        self.mark(False)

    def mark(self, marked: bool) -> None:
        self.setPen(QtGui.QPen(QtGui.QColor(_MARKED if marked else _LINE), 1.4 if marked else 1.0, self._style))
        self.setZValue(0.5 if marked else 0.0)


class GraphView(QtWidgets.QGraphicsView):
    """The nodes are chosen with a click, which shows everything they are connected with."""

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setRenderHint(QtGui.QPainter.Antialiasing)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setBackgroundBrush(QtGui.QColor(COLORS["chart_bg"]))
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.graph = DependencyGraph()
        self._nodes: dict[Hashable, _NodeItem] = {}
        self._lines: dict[tuple[Hashable, Hashable], _LineItem] = {}
        self._chosen: Hashable | None = None
        self._pressed: QtCore.QPoint | None = None
        self._dragged = False
        self._fitted = True  # the view still shows the whole graph

    # -- content ---------------------------------------------------------------------
    def show_graph(self, graph: DependencyGraph) -> None:
        self.graph = graph
        self.scene().clear()
        self._nodes, self._lines, self._chosen = {}, {}, None
        font = QtGui.QFont(self.font())
        font.setPixelSize(13)
        metrics = QtGui.QFontMetricsF(font)
        roles = {key: graph.role(key) for key in graph.nodes}
        widest = dict.fromkeys(ROLE_COLORS, 0.0)
        for key, node in graph.nodes.items():
            width = min(metrics.horizontalAdvance(node.label), _LONGEST) + 2 * _PADDING
            widest[roles[key]] = max(widest[roles[key]], width)
        height = metrics.height() + 6
        sizes = {key: (widest[roles[key]], height) for key in graph.nodes}
        layout = place_nodes(sizes, graph.edges, graph.of_role(OUTPUT))
        for (source, target) in graph.edges:
            start, end = layout.centers[source], layout.centers[target]
            leads_back = (source, target) in layout.feedback
            start = start[0] + sizes[source][0] / 2, start[1]
            end = end[0] - sizes[target][0] / 2, end[1]
            if leads_back:
                below = max(y for x, y in layout.centers.values() if end[0] <= x <= start[0]) + 1.5 * height
                path = _curve_back(start, end, below)
            else:
                path = _curve(start, layout.bends.get((source, target), []), end)
            line = _LineItem(path, leads_back)
            self.scene().addItem(line)
            self._lines[source, target] = line
        for key, node in graph.nodes.items():
            item = _NodeItem(key, node.label, roles[key], *sizes[key], font)
            item.setPos(*layout.centers[key])
            item.setToolTip(self._describe(key))
            self.scene().addItem(item)
            self._nodes[key] = item
        margin = 24
        self.scene().setSceneRect(self.scene().itemsBoundingRect().adjusted(-margin, -margin, margin, margin))
        self.fit()

    def _describe(self, key: Hashable) -> str:
        graph, role = self.graph, self.graph.role(key)
        inputs = sum(graph.role(other) == INPUT for other in graph.needed_by(key))
        outputs = sum(graph.role(other) == OUTPUT for other in graph.affected_by(key))
        lines = [text for text in (graph.nodes[key].label, graph.nodes[key].title) if text]
        if role != INPUT:
            lines.append(tr("Depends on {count} of {all} design variables", count=inputs, all=len(graph.of_role(INPUT))))
        if role != OUTPUT:
            lines.append(tr("Affects {count} of {all} quantities of interest", count=outputs, all=len(graph.of_role(OUTPUT))))
        return "\n".join(lines)

    # -- the chosen node ---------------------------------------------------------------
    def choose(self, key: Hashable | None) -> None:
        """Show what a node depends on and what it affects; None shows everything again."""
        self._chosen = key
        graph = self.graph
        kept = set(graph.nodes) if key is None else {key} | graph.needed_by(key) | graph.affected_by(key)
        before = set() if key is None else {key} | graph.needed_by(key)
        after = set() if key is None else {key} | graph.affected_by(key)
        for node, item in self._nodes.items():
            item.setOpacity(1.0 if node in kept else _DIMMED)
            item.chosen = node == key and key is not None
            item.update()
        for (source, target), line in self._lines.items():
            on_path = {source, target} <= before or {source, target} <= after
            line.setOpacity(1.0 if key is None or on_path else _DIMMED)
            line.mark(on_path)

    # -- view --------------------------------------------------------------------------
    def fit(self) -> None:
        """Show the whole graph."""
        self._fitted = True
        area = self.sceneRect()
        if area.isEmpty() or self.viewport().width() < 2:
            return
        scale = min(self.viewport().width() / area.width(), self.viewport().height() / area.height(), _LARGEST_FIT)
        self.setTransform(QtGui.QTransform.fromScale(scale, scale))
        self.centerOn(area.center())

    def zoom(self, factor: float) -> None:
        now = self.transform().m11()
        area = self.sceneRect()
        least = min(self.viewport().width() / area.width(), self.viewport().height() / area.height(), 1.0) * 0.5
        factor = min(max(now * factor, least), _MOST_ZOOM) / now
        self.scale(factor, factor)
        self._fitted = False

    def draw_picture(self, painter: QtGui.QPainter, target: QtCore.QRectF) -> None:
        """Paint the whole graph, not only the visible part."""
        painter.fillRect(target, QtGui.QColor(COLORS["chart_bg"]))
        self.scene().render(painter, target, self.sceneRect())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.zoom(1.0015 ** event.angleDelta().y())
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() in (QtCore.Qt.LeftButton, QtCore.Qt.MiddleButton):
            self._pressed, self._dragged = event.position().toPoint(), False
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._pressed is None:
            super().mouseMoveEvent(event)
            return
        moved = event.position().toPoint() - self._pressed
        if not self._dragged and moved.manhattanLength() < QtWidgets.QApplication.startDragDistance():
            return
        self._dragged, self._fitted = True, False
        self._pressed = event.position().toPoint()
        self.viewport().setCursor(QtCore.Qt.ClosedHandCursor)
        for bar, step in ((self.horizontalScrollBar(), moved.x()), (self.verticalScrollBar(), moved.y())):
            bar.setValue(bar.value() - step)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._pressed is None:
            return
        if self._dragged:
            self.viewport().unsetCursor()
        elif event.button() == QtCore.Qt.LeftButton:
            item = self.itemAt(event.position().toPoint())
            key = item.key if isinstance(item, _NodeItem) else None
            self.choose(None if key == self._chosen else key)
        self._pressed = None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if isinstance(self.itemAt(event.position().toPoint()), _NodeItem):
            self.mousePressEvent(event)
        else:
            self.fit()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        keys = {
            QtCore.Qt.Key_F: self.fit,
            QtCore.Qt.Key_Escape: lambda: self.choose(None),
            QtCore.Qt.Key_Plus: lambda: self.zoom(1.25),
            QtCore.Qt.Key_Equal: lambda: self.zoom(1.25),
            QtCore.Qt.Key_Minus: lambda: self.zoom(0.8),
        }
        action = keys.get(event.key())
        if action is None:
            super().keyPressEvent(event)  # the arrow keys move the view
        else:
            action()


def _curve(start, bends, end) -> QtGui.QPainterPath:
    """A line that leaves to the right and arrives from the left."""
    path = QtGui.QPainterPath(QtCore.QPointF(*start))
    x, y = start
    for next_x, next_y in chain(bends, [end]):
        half = (next_x - x) / 2
        path.cubicTo(x + half, y, next_x - half, next_y, next_x, next_y)
        x, y = next_x, next_y
    return path


def _curve_back(start, end, below) -> QtGui.QPainterPath:
    """A line of a loop, which passes *below* the nodes between its ends."""
    path = QtGui.QPainterPath(QtCore.QPointF(*start))
    out = 50.0
    path.cubicTo(start[0] + out, start[1], start[0] + out, below, start[0], below)
    path.lineTo(end[0], below)
    path.cubicTo(end[0] - out, below, end[0] - out, end[1], *end)
    return path
