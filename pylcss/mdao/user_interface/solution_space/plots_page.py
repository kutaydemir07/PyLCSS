# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The tab with the plots, their legend and the choices for all of them."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.file_saving import save_file, show_status, with_ending
from pylcss.user_interface.report import ask_pdf_path, save_pdf

from .legend import Legend
from .plots import PlotCard, make_plot
from .plots.export import draw_plot, draw_title
from .report import solution_space_report

__all__ = ["PlotsPage"]

_MANY_PLOTS = 12  # more than this are only added after a question
_MOST_COLUMNS = 4
_HEAD = 60  # pixels for the title of a saved picture
_CARD_HEAD = 26  # and for that of one plot


class PlotsPage(QtWidgets.QWidget):
    def __init__(self, page) -> None:
        super().__init__()
        self._page = page
        self.cards: list[PlotCard] = []
        self._columns = 2
        self._exports_allowed = True
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(self._build_tools())
        self.new_plot = _NewPlotRow(self.btn_new_plot)
        self.new_plot.wanted.connect(self.add)
        layout.addWidget(self.new_plot)
        layout.addWidget(self._build_grid(), 1)
        self.legend = Legend(page)
        self.legend.changed.connect(self.draw_cards)
        layout.addWidget(self.legend)

    # -- layout ----------------------------------------------------------------------
    def _build_tools(self) -> QtWidgets.QLayout:
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        self.btn_new_plot = QtWidgets.QToolButton()
        self.btn_new_plot.setText(tr("+ Add plot"))
        self.btn_new_plot.setToolTip(tr("Choose the variables of another plot"))
        self.btn_new_plot.setCheckable(True)
        row.addWidget(self.btn_new_plot)
        row.addStretch(1)
        self.combo_axes = _choice(
            (tr("Whole design range"), "design"), (tr("Around the box"), "box"),
            tooltip=tr("What the axes of the design variables show"),
        )
        self.combo_axes.currentIndexChanged.connect(self.reset_axes)
        self.combo_viz_mode = _choice(
            (tr("Points"), "Points"), (tr("Areas"), "Areas"),
            tooltip=tr("Points shows every evaluated design. Areas colors the plane of two design variables by "
                       "the limit that is violated."),
        )
        self.combo_viz_mode.currentIndexChanged.connect(self.draw)
        for text, combo in ((tr("Axes"), self.combo_axes), (tr("Show as"), self.combo_viz_mode)):
            label = QtWidgets.QLabel(text)
            label.setBuddy(combo)
            row.addWidget(label)
            row.addWidget(combo)
            row.addSpacing(6)

        self.act_add_all_1d = self._action(tr("Add a 1D plot for every variable"), self.add_all_1d)
        self.act_colors = self._action(tr("Colors\u2026"), self._page.configure_colors)
        self.act_save_all = self._action(tr("Save all plots\u2026"), self.save_all)
        self.act_report = self._action(tr("Export report (PDF)\u2026"), self.export_report)
        self.act_clear = self._action(tr("Remove all plots"), self._confirm_clear)
        self.btn_more = QtWidgets.QToolButton()
        self.btn_more.setText(tr("More"))
        self.btn_more.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(self.btn_more)
        menu.addAction(self.act_add_all_1d)
        columns_menu = menu.addMenu(tr("Plots side by side"))
        group = QtGui.QActionGroup(self)
        for count in range(1, _MOST_COLUMNS + 1):
            action = columns_menu.addAction(str(count))
            action.setCheckable(True)
            action.setChecked(count == self._columns)
            action.triggered.connect(lambda _checked=False, count=count: self.set_columns(count))
            group.addAction(action)
        menu.addSeparator()
        menu.addActions([self.act_colors, self.act_save_all, self.act_report])
        menu.addSeparator()
        menu.addAction(self.act_clear)
        self.btn_more.setMenu(menu)
        row.addWidget(self.btn_more)
        return row

    def _action(self, text: str, slot) -> QtGui.QAction:
        action = QtGui.QAction(text, self)
        action.triggered.connect(lambda _checked=False: slot())
        return action

    def _build_grid(self) -> QtWidgets.QWidget:
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setObjectName("PlotArea")
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._container = QtWidgets.QWidget()
        self._grid = QtWidgets.QGridLayout(self._container)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(10)
        self._grid.setAlignment(QtCore.Qt.AlignTop)
        self._scroll.setWidget(self._container)
        self._scroll.viewport().installEventFilter(self)
        self._empty = EmptyStateOverlay(
            self._scroll.viewport(), tr("No plots yet.\nPress Compute, or add a plot above."),
            lambda: not self.cards,
        )
        return self._scroll

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QtCore.QEvent.Resize:
            self._fit_heights()
        return False

    def set_columns(self, count: int) -> None:
        self._columns = count
        self._arrange()

    def _arrange(self) -> None:
        """Place the plots row by row."""
        while self._grid.count():
            self._grid.takeAt(0)
        columns = self._columns_in_use()
        for index, card in enumerate(self.cards):
            self._grid.addWidget(card, *divmod(index, columns), QtCore.Qt.AlignTop)
        for column in range(_MOST_COLUMNS):
            self._grid.setColumnStretch(column, 1 if column < columns else 0)
        self._fit_heights()

    def _columns_in_use(self) -> int:
        return max(1, min(self._columns, len(self.cards)))

    def _fit_heights(self) -> None:
        """A single row of plots takes the whole height; more rows scroll."""
        single_row = len(self.cards) <= self._columns_in_use()
        room = self._scroll.viewport().height() if single_row else 0
        for card in self.cards:
            card.setFixedHeight(max(card.least_height, room))

    # -- plots -----------------------------------------------------------------------
    def offer(self, inputs: Sequence[str], outputs: Sequence[str]) -> None:
        """The variables that a new plot can show."""
        self.new_plot.offer(inputs, outputs)
        self.act_colors.setEnabled(bool(outputs))

    def add(self, names: Sequence[str], *, sample: bool = True) -> None:
        """Add a plot of one to three variables; those of another model are left out."""
        if not set(names) <= {*self._page.inputs, *self._page.outputs}:
            return
        card = make_plot(self._page, names)
        card.btn_remove.clicked.connect(lambda: self.remove(card))
        card.btn_save.setEnabled(self._exports_allowed)
        self.cards.append(card)
        self._arrange()
        card.plot()
        if sample:
            self._page.sample_now()

    def add_all_1d(self) -> None:
        """Add a 1D plot for every variable that has none yet."""
        shown = {card.axis_names for card in self.cards}
        names = [name for name in (*self._page.inputs, *self._page.outputs) if (name,) not in shown]
        if len(names) > _MANY_PLOTS:
            answer = QtWidgets.QMessageBox.question(
                self, tr("Add 1D plots"),
                tr("Add {names_count} plots? Each plot gets its own samples.", names_count=len(names)),
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return
        for name in names:
            self.add([name], sample=False)
        if names:
            self._page.sample_now()

    def remove(self, card: PlotCard) -> None:
        self._delete(card)
        self._arrange()
        self._page.forget_samples(card)
        self.legend.refresh()

    def clear(self) -> None:
        for card in list(self.cards):
            self._delete(card)
        self._arrange()

    def _confirm_clear(self) -> None:
        if len(self.cards) > 1 and QtWidgets.QMessageBox.question(
            self, tr("Remove all plots"), tr("Remove all {count} plots?", count=len(self.cards))
        ) != QtWidgets.QMessageBox.Yes:
            return
        self.clear()

    def _delete(self, card: PlotCard) -> None:
        card.stop_background_work()
        self.cards.remove(card)
        self._grid.removeWidget(card)
        card.hide()
        card.deleteLater()

    def keep_known(self, names: set[str]) -> None:
        """Remove the plots of variables that the model no longer has."""
        for card in list(self.cards):
            if not names.issuperset(card.axis_names):
                self._delete(card)
        self._arrange()

    # -- drawing ---------------------------------------------------------------------
    def draw(self) -> None:
        self.draw_cards()
        self.legend.refresh()

    def draw_cards(self) -> None:
        for card in self.cards:
            card.plot()

    def reset_axes(self) -> None:
        for card in self.cards:
            card.reset_axes()

    def allow_exports(self, allowed: bool, reason: str) -> None:
        """Pictures of an outdated result would show ranges that no longer hold."""
        self._exports_allowed = allowed
        for control in (*(card.btn_save for card in self.cards), self.act_save_all, self.act_report):
            control.setEnabled(allowed)
            control.setToolTip(reason)

    # -- files -----------------------------------------------------------------------
    def export_report(self) -> None:
        """Write the answer, the plots, all ranges and the requirements to a PDF report."""
        problem = self._page.problem
        if not self._ready_for_files(problem is not None, tr("Build a model first.")):
            return
        path = ask_pdf_path(self, tr("{name} solution space report", name=problem.name))
        if path is not None:
            save_pdf(self, path, solution_space_report(self._page))

    def _ready_for_files(self, anything: bool, nothing: str) -> bool:
        """Whether there is something to save and it is complete; says so if not."""
        if anything and not self._page.has_active_background_tasks():
            return True
        show_status(self, tr("Wait until the calculation and the plots have finished.") if anything else nothing)
        return False

    def save_all(self) -> None:
        if not self._ready_for_files(bool(self.cards), tr("There are no plots to save.")):
            return
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Save all plots"), "",
            tr("PNG image (*.png);;JPEG image (*.jpg);;PDF document (*.pdf);;SVG image (*.svg)"),
        )
        if not path:
            return
        if path.lower().endswith(".pdf"):
            save_pdf(self, Path(path), solution_space_report(self._page, tables=False))
        else:
            save_file(self, with_ending(path, ".png", ".svg", ".jpg", ".jpeg"),
                      lambda path: self._save_picture(str(path)))

    def _save_picture(self, path: str) -> None:
        """Write all plots to an SVG file, or to a picture of twice the size on the screen."""
        width = max(self._container.width(), 600)
        legend = self.legend.for_paper(width - 20)
        size = QtCore.QSize(width, _HEAD + self._container.sizeHint().height() + legend.height() + 20)
        if path.lower().endswith(".svg"):
            from PySide6.QtSvg import QSvgGenerator

            device = QSvgGenerator()
            device.setFileName(path)
            device.setResolution(self.logicalDpiX())
            device.setSize(size)
            device.setViewBox(QtCore.QRect(QtCore.QPoint(), size))
        else:
            device = QtGui.QPixmap(size * 2)
            device.setDevicePixelRatio(2)
            device.fill(QtCore.Qt.white)
        painter = QtGui.QPainter()
        if not painter.begin(device):
            raise OSError(path)
        try:
            self._draw_picture(painter, width, legend)
        finally:
            painter.end()
        if isinstance(device, QtGui.QPixmap) and not device.save(path):
            raise OSError(path)

    def _draw_picture(self, painter: QtGui.QPainter, width: int, legend: QtWidgets.QWidget) -> None:
        """Title, plots and legend one below the other, as they are on the page."""
        font = QtGui.QFont(self.font())
        font.setPixelSize(22)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtCore.Qt.black)
        title = tr("Solution space of {name}", name=self._page.problem.name)
        painter.drawText(QtCore.QRect(0, 0, width, _HEAD), QtCore.Qt.AlignCenter, title)
        for card in self.cards:
            view = card.plot_widget
            corner = view.mapTo(self._container, QtCore.QPoint(0, _HEAD))
            draw_title(painter, QtCore.QPointF(corner - QtCore.QPoint(0, _CARD_HEAD)), card.title.text(), card.title.font())
            draw_plot(view, painter, QtCore.QRectF(corner, view.size()))
        corner = QtCore.QPoint(10, _HEAD + self._container.sizeHint().height() + 10)
        legend.render(painter, corner, QtGui.QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)


class _NewPlotRow(QtWidgets.QFrame):
    """The choice of axes; open only while a plot is being added."""

    wanted = QtCore.Signal(object)

    def __init__(self, opener: QtWidgets.QToolButton) -> None:
        super().__init__()
        self.setObjectName("ToolRow")
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(10, 6, 10, 6)
        row.setSpacing(8)
        self.combo_dim = _choice(("1D", 1), ("2D", 2), ("3D", 3), tooltip=tr("Number of variables on the plot"))
        self.combo_dim.setCurrentIndex(1)
        row.addWidget(self.combo_dim)
        self.axes: list[tuple[QtWidgets.QLabel, QtWidgets.QComboBox]] = []
        for axis in "XYZ":
            label, combo = QtWidgets.QLabel(axis), QtWidgets.QComboBox()
            combo.setAccessibleName(tr("Variable of the {label} axis", label=axis))
            # Long names must not widen the window.
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(3)
            combo.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            row.addWidget(label)
            row.addWidget(combo, 1)
            self.axes.append((label, combo))
        self.btn_add = QtWidgets.QPushButton(tr("Add plot"))
        self.btn_add.clicked.connect(self._add)
        row.addWidget(self.btn_add)
        self._opener = opener
        opener.toggled.connect(self.setVisible)
        self.combo_dim.currentIndexChanged.connect(self._show_axes)
        self._show_axes()
        self.hide()

    def offer(self, inputs: Sequence[str], outputs: Sequence[str]) -> None:
        for position, (_label, combo) in enumerate(self.axes):
            combo.clear()
            combo.addItems([*inputs, *outputs])
            if inputs:
                combo.setCurrentIndex(min(position, len(inputs) - 1))
        self.btn_add.setEnabled(bool(inputs))

    def _show_axes(self) -> None:
        for number, widgets in enumerate(self.axes, 1):
            for widget in widgets:
                widget.setVisible(number <= self.combo_dim.currentData())

    def _add(self) -> None:
        self._opener.setChecked(False)
        self.wanted.emit([combo.currentText() for _label, combo in self.axes[:self.combo_dim.currentData()]])


def _choice(*entries: tuple[str, object], tooltip: str) -> QtWidgets.QComboBox:
    combo = QtWidgets.QComboBox()
    for text, value in entries:
        combo.addItem(text, value)
    combo.setToolTip(tooltip)
    return combo
