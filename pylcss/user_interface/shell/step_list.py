# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The list of steps at the left of a workspace.

Each step has a state, a title and one line that sums it up.  The items of a step,
such as the loads of a study, are listed only while that step is open, so the list
stays short however large the project gets.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.language import draw_line
from pylcss.user_interface.common.theme_manager import COLORS

__all__ = ["StepList"]

KEY_ROLE = QtCore.Qt.UserRole
KIND_ROLE = QtCore.Qt.UserRole + 1
STATE_ROLE = QtCore.Qt.UserRole + 2
SUMMARY_ROLE = QtCore.Qt.UserRole + 3
MUTED_ROLE = QtCore.Qt.UserRole + 4

STEP, ITEM, ADD, HEADING = "step", "item", "add", "heading"

_STATE_TEXT = {
    "done": tr("Ready"),
    "todo": tr("Not done yet"),
    "attention": tr("Needs attention"),
    "running": tr("Running"),
    "optional": tr("Optional"),
}


class _Key:
    """Holds the key of a row, because Qt hands a tuple back as a list."""

    def __init__(self, key) -> None:
        self.key = key


class _StepDelegate(QtWidgets.QStyledItemDelegate):
    """Paints steps on two lines and their items on one."""

    _TEXT_LEFT = 38

    def sizeHint(self, option, index) -> QtCore.QSize:  # noqa: N802 - Qt API
        line = QtGui.QFontMetrics(option.font).height()
        if index.data(KIND_ROLE) == STEP:
            small = QtGui.QFontMetrics(self._small(option.font)).height()
            return QtCore.QSize(120, line + small + 13)
        if index.data(KIND_ROLE) == HEADING:
            return QtCore.QSize(120, line + 21)
        return QtCore.QSize(120, line + 11)

    @staticmethod
    def _small(font: QtGui.QFont) -> QtGui.QFont:
        small = QtGui.QFont(font)
        small.setPointSizeF(max(7.5, font.pointSizeF() - 0.75))
        return small

    def paint(self, painter, option, index) -> None:
        colors = COLORS
        kind = index.data(KIND_ROLE)
        state = index.data(STATE_ROLE)
        rect = QtCore.QRectF(option.rect).adjusted(6, 1, -6, -1)
        selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.State_MouseOver)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if (selected or hovered) and kind != HEADING:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(colors["selected" if selected else "bg_input"]))
            painter.drawRoundedRect(rect, 5, 5)
        if option.state & QtWidgets.QStyle.State_HasFocus and self.parent().shows_keyboard_focus():
            painter.setPen(QtGui.QPen(QtGui.QColor(colors["focus"]), 1.5))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 5, 5)

        def placed(area: QtCore.QRect) -> QtCore.QRect:
            return QtWidgets.QStyle.visualRect(option.direction, option.rect, area)

        font = QtGui.QFont(option.font)
        text_rect = placed(option.rect.adjusted(self._TEXT_LEFT, 0, -14, 0))
        title = str(index.data(QtCore.Qt.DisplayRole) or "")
        if kind == HEADING:
            self._draw_text(painter, self._small(option.font), colors["text_dim"], title,
                            option.rect.adjusted(14, 12, -14, -2))
        elif kind == STEP:
            font.setWeight(QtGui.QFont.DemiBold)
            summary = str(index.data(SUMMARY_ROLE) or "")
            small = self._small(option.font)
            line = QtGui.QFontMetrics(font).height()
            small_line = QtGui.QFontMetrics(small).height()
            top = option.rect.top() + (option.rect.height() - line - small_line) // 2
            self._draw_text(painter, font, colors["text_main"], title,
                            QtCore.QRect(text_rect.left(), top, text_rect.width(), line))
            role = "warn_text" if state == "attention" else "text_dim"
            self._draw_text(painter, small, colors[role], summary,
                            QtCore.QRect(text_rect.left(), top + line, text_rect.width(), small_line))
            mark = placed(QtCore.QRect(option.rect.left() + 21, option.rect.center().y(), 2, 1))
            draw_state(painter, QtCore.QRectF(mark).center(), str(state or "todo"), colors)
        else:
            if kind == ADD or index.data(MUTED_ROLE):
                color = colors["text_dim"]
            elif state == "attention":
                color = colors["warn_text"]
            else:
                color = colors["text_soft"]
            if selected:
                font.setWeight(QtGui.QFont.DemiBold)
                color = colors["warn_text"] if state == "attention" else colors["text_main"]
            self._draw_text(painter, font, color, title, text_rect)
        painter.restore()

    @staticmethod
    def _draw_text(painter, font, color, text, rect) -> None:
        painter.setFont(font)
        painter.setPen(QtGui.QColor(color))
        elided = QtGui.QFontMetrics(font).elidedText(text, QtCore.Qt.ElideRight, rect.width())
        draw_line(painter, rect, elided)


def draw_state(painter: QtGui.QPainter, center: QtCore.QPointF, state: str, colors: dict) -> None:
    """Draw the round mark of a step; every state differs in shape, not only in color."""
    radius = 7.0
    box = QtCore.QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
    if state == "done":
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(colors["primary"]))
        painter.drawEllipse(box)
        pen = QtGui.QPen(QtGui.QColor(colors["on_primary"]), 1.6)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawPolyline([center + QtCore.QPointF(*p) for p in ((-3.0, 0.3), (-0.8, 2.5), (3.2, -2.3))])
        return
    painter.setBrush(QtCore.Qt.NoBrush)
    if state == "attention":
        pen = QtGui.QPen(QtGui.QColor(colors["warn_text"]), 1.5)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        painter.setPen(pen)
        painter.drawEllipse(box)
        painter.drawLine(center + QtCore.QPointF(0, -3.2), center + QtCore.QPointF(0, 0.8))
        painter.drawPoint(center + QtCore.QPointF(0, 3.3))
    elif state == "running":
        painter.setPen(QtGui.QPen(QtGui.QColor(colors["border"]), 2))
        painter.drawEllipse(box)
        painter.setPen(QtGui.QPen(QtGui.QColor(colors["focus"]), 2))
        painter.drawArc(box, 90 * 16, -120 * 16)
    else:
        pen = QtGui.QPen(QtGui.QColor(colors["outline"]), 1.3)
        if state == "todo":
            pen.setStyle(QtCore.Qt.CustomDashLine)
            pen.setDashPattern([2.0, 2.0])
        painter.setPen(pen)
        painter.drawEllipse(box)


class StepList(QtWidgets.QTreeWidget):
    """Steps with their items; only the step in use shows its items."""

    add_requested = QtCore.Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StepList")
        self.setAccessibleName(tr("Steps"))
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setIndentation(0)
        self.setItemsExpandable(False)
        self.setExpandsOnDoubleClick(False)
        self.setMouseTracking(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.setTextElideMode(QtCore.Qt.ElideRight)
        self.setItemDelegate(_StepDelegate(self))
        self._keyboard_focus = False
        self.itemClicked.connect(self._item_clicked)

    # -- content ---------------------------------------------------------------
    def add_step(self, title: str, key, *, state: str = "todo", summary: str = "",
                 tooltip: str = "") -> QtWidgets.QTreeWidgetItem:
        item = QtWidgets.QTreeWidgetItem([title])
        item.setData(0, KIND_ROLE, STEP)
        item.setData(0, KEY_ROLE, _Key(key))
        self.addTopLevelItem(item)
        self.update_step(item, state=state, summary=summary, tooltip=tooltip)
        return item

    @staticmethod
    def key_of(item: QtWidgets.QTreeWidgetItem):
        """What the row was added with; ``None`` for a heading."""
        holder = item.data(0, KEY_ROLE)
        return holder.key if holder is not None else None

    def add_heading(self, title: str) -> QtWidgets.QTreeWidgetItem:
        """Add the name of a group of steps; it cannot be chosen."""
        item = QtWidgets.QTreeWidgetItem([title])
        item.setData(0, KIND_ROLE, HEADING)
        item.setFlags(QtCore.Qt.NoItemFlags)
        self.addTopLevelItem(item)
        return item

    @staticmethod
    def update_step(item, *, state: str, summary: str, tooltip: str = "") -> None:
        item.setData(0, STATE_ROLE, state)
        item.setData(0, SUMMARY_ROLE, summary)
        item.setToolTip(0, tooltip or summary)
        item.setData(0, QtCore.Qt.AccessibleDescriptionRole, f"{_STATE_TEXT[state]}. {summary}")

    def add_item(self, step, title: str, key, *, attention: bool = False, muted: bool = False,
                 tooltip: str = "") -> QtWidgets.QTreeWidgetItem:
        item = QtWidgets.QTreeWidgetItem([title])
        item.setData(0, KIND_ROLE, ITEM)
        item.setData(0, KEY_ROLE, _Key(key))
        self.update_item(item, title, attention=attention, muted=muted, tooltip=tooltip)
        step.addChild(item)
        return item

    @staticmethod
    def update_item(item, title: str, *, attention: bool = False, muted: bool = False,
                    tooltip: str = "") -> None:
        item.setText(0, title)
        item.setData(0, STATE_ROLE, "attention" if attention else None)
        item.setData(0, MUTED_ROLE, muted)
        item.setToolTip(0, tooltip or title)

    def add_action_row(self, step, title: str, request) -> QtWidgets.QTreeWidgetItem:
        """Add a row such as "+ Add load" that emits :attr:`add_requested` with *request*."""
        item = QtWidgets.QTreeWidgetItem([title])
        item.setData(0, KIND_ROLE, ADD)
        item.setData(0, KEY_ROLE, _Key(request))
        item.setFlags(QtCore.Qt.ItemIsEnabled)
        step.addChild(item)
        return item

    def show_items_of_current(self) -> None:
        """Open the step in use and close the others."""
        current = self.currentItem()
        step = current.parent() if current is not None and current.parent() is not None else current
        for index in range(self.topLevelItemCount()):
            item = self.topLevelItem(index)
            item.setExpanded(item is step and item.childCount() > 0)

    def _item_clicked(self, item, _column: int) -> None:
        if item.data(0, KIND_ROLE) == ADD:
            self.add_requested.emit(self.key_of(item))

    # -- keyboard --------------------------------------------------------------
    def shows_keyboard_focus(self) -> bool:
        return self._keyboard_focus

    def focusInEvent(self, event: QtGui.QFocusEvent) -> None:  # noqa: N802 - Qt API
        self._keyboard_focus = event.reason() in (
            QtCore.Qt.TabFocusReason, QtCore.Qt.BacktabFocusReason, QtCore.Qt.ShortcutFocusReason
        )
        super().focusInEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Down, QtCore.Qt.Key_Home, QtCore.Qt.Key_End):
            self._keyboard_focus = True
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt API
        self._keyboard_focus = False
        super().mousePressEvent(event)
