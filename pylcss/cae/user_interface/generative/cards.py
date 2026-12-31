# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The designs as cards with a picture and the main values."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.language import dotted, listed
from pylcss.user_interface.common.theme_manager import COLORS
from pylcss.user_interface.shell.icons import shell_icon

from .designs import DesignModel, ShownDesign
from .pictures import PICTURE_SIZE
from .values import BEST_NAMES, BY_KEY, STATE_NAMES, STATE_TONES, material_name, method_text, target_text

_PAD, _GAP, _STAR = 10, 10, 18
_TONES = {"good": "success", "warning": "warn_text", "bad": "danger"}


def state_color(design: ShownDesign) -> str:
    return COLORS[_TONES.get(STATE_TONES.get(design.state, ""), "text_dim")]


def state_text(design: ShownDesign) -> str:
    """The state of a design; a running one says what it does."""
    if design.state != "Running":
        return STATE_NAMES.get(design.state, design.state)
    if design.stage == "Optimizing" and design.iteration:
        return tr("Iteration {step}", step=design.iteration)
    return tr_message(design.stage) or STATE_NAMES["Running"]


class CardDelegate(QtWidgets.QStyledItemDelegate):
    """Draws a card. A click on its star changes the favorites."""

    favorite_clicked = QtCore.Signal(object)
    width = PICTURE_SIZE.width() + 2 * _PAD

    @property
    def picture_height(self) -> int:
        return round((self.width - 2 * _PAD) * PICTURE_SIZE.height() / PICTURE_SIZE.width())

    def sizeHint(self, option, _index) -> QtCore.QSize:  # noqa: N802 - Qt API
        line = QtGui.QFontMetrics(option.font).height()
        return QtCore.QSize(self.width, self.picture_height + 2 * _PAD + 5 * line + 24)

    def paint(self, painter, option, index) -> None:
        design: ShownDesign = index.data(DesignModel.DESIGN)
        area = QtCore.QRect(option.rect)
        selected = bool(option.state & QtWidgets.QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.StateFlag.State_MouseOver)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(COLORS["focus" if selected else "outline" if hovered else "border"]),
                                  2 if selected else 1))
        painter.setBrush(QtGui.QColor(COLORS["bg_panel"]))
        painter.drawRoundedRect(QtCore.QRectF(area).adjusted(1, 1, -1, -1), 6, 6)
        picture = QtCore.QRect(area.x() + _PAD, area.y() + _PAD, area.width() - 2 * _PAD, self.picture_height)
        self._paint_picture(painter, picture, design)
        self._paint_texts(painter, area.adjusted(_PAD, _PAD + self.picture_height + 6, -_PAD, -_PAD), option, design)
        painter.restore()

    # -- parts of a card -----------------------------------------------------------------
    @staticmethod
    def _paint_picture(painter, area, design) -> None:
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(COLORS["canvas"]))
        painter.drawRoundedRect(area, 4, 4)
        if design.picture is not None:
            if design.state in {"Failed", "Stopped"}:
                painter.setOpacity(0.35)
            painter.drawImage(QtCore.QRectF(area), design.picture)
            painter.setOpacity(1.0)
        else:
            painter.setPen(QtGui.QColor(COLORS["text_dim"]))
            painter.drawText(area, QtCore.Qt.AlignmentFlag.AlignCenter, STATE_NAMES.get(design.state, "")
                             if not design.finished else "")
        if design.state == "Running" and design.iterations:
            share = min(1.0, design.iteration / design.iterations) if design.stage == "Optimizing" else 1.0
            bar = QtCore.QRectF(area.left() + 6, area.bottom() - 6, area.width() - 12, 3)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(COLORS["border"]))
            painter.drawRoundedRect(bar, 1.5, 1.5)
            bar.setWidth(bar.width() * share)
            painter.setBrush(QtGui.QColor(COLORS["focus"]))
            painter.drawRoundedRect(bar, 1.5, 1.5)

    def _paint_texts(self, painter, area, option, design) -> None:
        metrics = QtGui.QFontMetrics(option.font)
        line = metrics.height() + 3
        self._paint_name(painter, QtCore.QRect(area.left(), area.top(), area.width(), line), option, design)
        row = QtCore.QRect(area.left(), area.top() + line, area.width(), line)
        self._line(painter, row, option, method_text(design.method, design.directions), COLORS["text_main"])
        row.translate(0, line)
        self._line(painter, row, option, material_name(design.material), COLORS["text_dim"])
        row.translate(0, line)
        values = design.values()
        texts = []
        if values.get("safety_factor") is not None:
            texts.append(f"{BY_KEY['safety_factor'].name} {BY_KEY['safety_factor'].text(values)}")
        if values.get("displacement_mm") is not None:
            texts.append(BY_KEY["displacement_mm"].text(values))
        if not texts:
            texts.append(target_text(design.target, design.target_unit))
        self._line(painter, row, option, "  ·  ".join(texts), COLORS["text_soft"])
        row.translate(0, line)
        dot = QtWidgets.QStyle.visualRect(option.direction, row, QtCore.QRect(row.left(), row.center().y() - 3, 7, 7))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(state_color(design)))
        painter.drawEllipse(dot)
        best = [BEST_NAMES[label] for label in (design.row or {}).get("best") or ()]
        status = state_text(design)
        if best and metrics.horizontalAdvance(dotted(status, best[0])) <= row.width() - 16:
            status = dotted(status, best[0])
        self._line(painter, QtWidgets.QStyle.visualRect(option.direction, row, row.adjusted(13, 0, 0, 0)),
                   option, status, state_color(design))

    def _paint_name(self, painter, row, option, design) -> None:
        font = QtGui.QFont(option.font)
        font.setWeight(QtGui.QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(COLORS["text_main"]))
        flags = QtWidgets.QStyle.visualAlignment(option.direction, QtCore.Qt.AlignmentFlag.AlignLeft)
        mass = BY_KEY["mass_g"].text(design.values())
        text = dotted(design.title, mass) if mass else design.title
        text = QtGui.QFontMetrics(font).elidedText(text, QtCore.Qt.TextElideMode.ElideRight, row.width() - _STAR - 5)
        painter.drawText(row, flags | QtCore.Qt.AlignmentFlag.AlignVCenter, text)
        painter.setFont(option.font)
        if design.finished:
            favorite = design.row["favorite"]
            icon = shell_icon("ph.star-fill" if favorite else "ph.star", "text_main" if favorite else "text_dim")
            icon.paint(painter, self._star_area(option))

    @staticmethod
    def _line(painter, row, option, text: str, color: str) -> None:
        painter.setPen(QtGui.QColor(color))
        flags = QtWidgets.QStyle.visualAlignment(option.direction, QtCore.Qt.AlignmentFlag.AlignLeft)
        shown = QtGui.QFontMetrics(option.font).elidedText(text, QtCore.Qt.TextElideMode.ElideRight, row.width())
        painter.drawText(row, flags | QtCore.Qt.AlignmentFlag.AlignVCenter, shown)

    def _star_area(self, option) -> QtCore.QRect:
        area = option.rect
        star = QtCore.QRect(area.right() - _PAD - _STAR, area.top() + _PAD + self.picture_height + 6, _STAR, _STAR)
        return QtWidgets.QStyle.visualRect(option.direction, area, star)

    # -- input ----------------------------------------------------------------------------
    def editorEvent(self, event, _model, option, index) -> bool:  # noqa: N802 - Qt API
        pressed = event.type() in {QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.MouseButtonDblClick}
        if not pressed and event.type() != QtCore.QEvent.Type.MouseButtonRelease:
            return False
        design = index.data(DesignModel.DESIGN)
        if not design.finished or not self._star_area(option).adjusted(-4, -4, 4, 4).contains(event.position().toPoint()):
            return False
        if not pressed:
            self.favorite_clicked.emit(design)
        return True

    def helpEvent(self, event, view, option, index) -> bool:  # noqa: N802 - Qt API
        design = index.data(DesignModel.DESIGN) if index.isValid() else None
        if design is None or event.type() != QtCore.QEvent.Type.ToolTip:
            return super().helpEvent(event, view, option, index)
        lines = [dotted(design.title, state_text(design)),
                 dotted(material_name(design.material), method_text(design.method, design.directions))]
        if design.row and design.row["best"]:
            lines.append(listed([BEST_NAMES[label] for label in design.row["best"]]))
        lines += [tr_message(design.error)] if design.error else [
            tr_message(reason) for reason in (design.row or {}).get("reasons") or ()]
        fea_error = (design.output or {}).get("fea_analysis_error")
        if fea_error and tr_message(fea_error) not in lines:
            lines.append(tr_message(fea_error))
        QtWidgets.QToolTip.showText(event.globalPos(), "\n".join(lines), view)
        return True


class CardView(QtWidgets.QListView):
    """A grid of cards that fills the width."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("DesignCards")
        self.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        self.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.setMovement(QtWidgets.QListView.Movement.Static)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setUniformItemSizes(True)
        self.setSpacing(_GAP // 2)
        self.setDragEnabled(False)
        self.setMouseTracking(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setAccessibleName(tr("Designs"))
        self.cards = CardDelegate(self)
        self.setItemDelegate(self.cards)

    def row_height(self) -> int:
        """The height of the view with a single row of cards."""
        option = QtWidgets.QStyleOptionViewItem()
        self.initViewItemOption(option)
        return self.cards.sizeHint(option, None).height() + 2 * _GAP

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        width = self.viewport().width()
        columns = max(1, width // (215 + _GAP))
        fitted = max(165, min(320, width // columns - _GAP - 1))
        if fitted != self.cards.width:
            self.cards.width = fitted
            self.scheduleDelayedItemsLayout()


__all__ = ["CardView", "state_color", "state_text"]
