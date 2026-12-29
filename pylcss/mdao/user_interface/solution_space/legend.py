# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The legend below the plots: good designs, violated limits and boxes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import percentage, tr, tr_n
from pylcss.user_interface.common.theme_manager import COLORS
from pylcss.user_interface.common.ui_kit import FlowLayout

from .plots.groups import FAILED_KEY, PointGroup, marker_image, point_groups

__all__ = ["Legend"]

# A long legend would take the room of the plots. The rest opens with a click.
_SHOWN_VIOLATIONS = 5


class Legend(QtWidgets.QWidget):
    """A click on an entry shows or hides its points in every plot."""

    changed = QtCore.Signal()

    def __init__(self, page) -> None:
        super().__init__()
        self._page = page
        self._unfolded = False
        self._entries = FlowLayout(spacing=16)
        self.setLayout(self._entries)
        self.setAccessibleName(tr("Legend"))

    def refresh(self) -> None:
        """Count the points of the plots again."""
        while self._entries.count():
            widget = self._entries.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        groups = self.groups()
        folded = self._folded(groups)
        self._fill(self._entries, groups if self._unfolded else [g for g in groups if g.key not in folded])
        if folded:
            more = QtWidgets.QToolButton()
            more.setText(tr("Show fewer") if self._unfolded
                         else tr_n("{count} more limit", "{count} more limits", len(folded)))
            more.setObjectName("LinkButton")
            more.setCursor(QtCore.Qt.PointingHandCursor)
            more.clicked.connect(self._fold_or_unfold)
            self._entries.addWidget(more)

    def for_paper(self, width: int) -> QtWidgets.QWidget:
        """The legend in black and with all points, because on paper nothing opens with a click."""
        legend = QtWidgets.QWidget()
        legend.setStyleSheet("QLabel { color: black; }")
        layout = FlowLayout(spacing=16)
        legend.setLayout(layout)
        self._fill(layout, [group for group in self.groups() if group.mask.any()], paper=True)
        legend.resize(width, max(layout.heightForWidth(width), 0))
        return legend

    def groups(self) -> list[PointGroup]:
        """Good designs, then the violated limits with the most frequent one first."""
        problem, samples = self._page.problem, self._page.last_samples
        if problem is None or samples is None:
            return []
        quantities = problem.quantities_of_interest
        groups = point_groups(quantities, self._page.qoi_colors, samples)
        without = {
            item["name"] for item in quantities
            if not item.get("show_in_legend", True) or math.isinf(item["min"]) and math.isinf(item["max"])
        }
        # The sort is stable, so ties keep their order.
        return [
            group for group in groups[:1] + sorted(groups[1:], key=lambda group: -group.mask.sum())
            if group.key not in without and (group.key != FAILED_KEY or group.mask.any())
        ]

    def boxes(self) -> list[tuple[str, str]]:
        """Name and color of every box on the plots, if there are several."""
        boxes = self._page.boxes
        return [(name, color) for name, color, _bounds in boxes.shown()] if boxes.several else []

    def _folded(self, groups: Sequence[PointGroup]) -> set[str]:
        """Limits without points or after the most frequent ones, unless they are switched off."""
        folded = {
            group.key for place, group in enumerate(groups[1:])
            if (place >= _SHOWN_VIOLATIONS or not group.mask.any())
            and group.key != FAILED_KEY and group.key not in self._page.hidden_legend_keys
        }
        # A link in place of a single entry would save no room.
        return folded if len(folded) > 1 else set()

    def _fold_or_unfold(self) -> None:
        self._unfolded = not self._unfolded
        # The button that was clicked is part of the legend that is built again.
        QtCore.QTimer.singleShot(0, self.refresh)

    def _fill(self, layout: QtWidgets.QLayout, groups: Sequence[PointGroup], *, paper: bool = False) -> None:
        areas = self._page.shows_areas()
        for group in groups:
            count = _count_text(int(group.mask.sum()), group.mask.size, paper)
            entry = _Entry(group.label + count, group.color, None if areas else group.symbol)
            entry.set_shown(group.key not in self._page.hidden_legend_keys)
            entry.let_choose(lambda shown, key=group.key: self._show_group(key, shown))
            layout.addWidget(entry)
        for name, color in self.boxes():
            layout.addWidget(_Entry(name, color, None))

    def _show_group(self, key: str, shown: bool) -> None:
        if shown:
            self._page.hidden_legend_keys.discard(key)
        else:
            self._page.hidden_legend_keys.add(key)
        self.changed.emit()


class _Entry(QtWidgets.QWidget):
    """A mark as on the plots, or a square for areas and boxes, with its name."""

    def __init__(self, html: str, color: str, symbol: str | None) -> None:
        super().__init__()
        self._color, self._symbol = color, symbol
        self._shown = True
        self._chosen: Callable[[bool], None] | None = None
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(7)
        self._mark = QtWidgets.QLabel()
        self._mark.setFixedSize(16, 16)
        self._mark.setAlignment(QtCore.Qt.AlignCenter)
        self._text = QtWidgets.QLabel(html)
        self._text.setTextFormat(QtCore.Qt.RichText)
        layout.addWidget(self._mark)
        layout.addWidget(self._text)
        self.set_shown(True)

    def set_shown(self, shown: bool) -> None:
        self._shown = shown
        self._text.setEnabled(shown)
        if shown and self._symbol is not None:
            self._mark.setStyleSheet("")
            self._mark.setPixmap(QtGui.QPixmap.fromImage(marker_image(self._symbol, self._color)))
            return
        self._mark.setPixmap(QtGui.QPixmap())
        fill, border = (self._color, "none") if shown else ("transparent", "1px dashed #7a848d")
        self._mark.setStyleSheet(f"background-color: {fill}; border: {border}; border-radius: 3px;")

    def let_choose(self, chosen: Callable[[bool], None]) -> None:
        """A click or the space bar shows or hides the entry and tells *chosen*."""
        self._chosen = chosen
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.TabFocus)
        self.setToolTip(tr("Click to show or hide these points"))

    def _toggle(self) -> None:
        if self._chosen is not None:
            self.set_shown(not self._shown)
            self._chosen(self._shown)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt API
        if event.button() == QtCore.Qt.LeftButton:
            self._toggle()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() in (QtCore.Qt.Key_Space, QtCore.Qt.Key_Return):
            self._toggle()
        else:
            super().keyPressEvent(event)


def _count_text(count: int, total: int, paper: bool) -> str:
    color = "#555555" if paper else COLORS["text_dim"]
    share = percentage(f"{100.0 * count / total:.0f}%") if 200 * count >= total else "&lt;" + percentage("1%")
    return f"&nbsp;&nbsp;<span style='color: {color};'>{count:,}{f' ({share})' if count else ''}</span>"
