# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""All designs of a study in the middle of the window: as cards, as a chart, as a table, and compared."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr, tr_c
from pylcss.user_interface.common.choices import add_choices, chosen
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.ui_kit import FlowLayout, SegmentedControl, field_hint
from pylcss.user_interface.shell import set_icon
from pylcss.user_interface.shell.command_palette import add_heading

from .cards import CardView
from .chart import DesignChart
from .comparison_view import MOST_COMPARED, ComparisonView
from .designs import DesignFilter, DesignModel, ShownDesign, table_text
from .pictures import DesignPictures
from .scene import LOOK_NAMES, LOOKS
from .values import STATE_NAMES, count_text, known_quantities, material_name, method_text

_CARDS, _CHART, _TABLE, _COMPARISON = range(4)


class DesignExplorer(QtWidgets.QWidget):
    """The designs of a finished or a running study. One of them is the current one, and several can be selected."""

    current_changed = QtCore.Signal(object)
    opened = QtCore.Signal(object)  # in the 3D view
    favorite_changed = QtCore.Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("DesignExplorer")
        self.model = DesignModel(self)
        self.shown = DesignFilter(self.model)
        self.pictures = DesignPictures(self)
        self.pictures.drawn.connect(self.model.changed)
        self.cards = CardView()
        self.cards.setModel(self.shown)
        self.cards.cards.favorite_clicked.connect(self.toggle_favorite)
        self.chart = DesignChart()
        self.overview = DesignChart(compact=True)
        for plot in (self.chart, self.overview):
            plot.selected.connect(self._select_in_chart)
            plot.opened.connect(self.opened)
        gallery = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(gallery)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.cards)
        column.addWidget(self.overview, 1)
        self.overview.hide()
        self._resize_gallery = QtCore.QTimer(self)
        self._resize_gallery.setSingleShot(True)
        self._resize_gallery.timeout.connect(self._fit_gallery)
        self.table = self._build_table()
        self.comparison = ComparisonView()
        self.comparison.opened.connect(self.opened)
        self.pages = QtWidgets.QStackedWidget()
        for page in (gallery, self.chart, self.table, self.comparison):
            self.pages.addWidget(page)
        for view in (self.cards, self.table):
            view.doubleClicked.connect(self._open_index)
            view.activated.connect(self._open_index)
        self.selection = self.cards.selectionModel()
        self.table.setSelectionModel(self.selection)
        self.selection.selectionChanged.connect(lambda *_: self._selection_changed())
        self.selection.currentChanged.connect(lambda *_: self._current_changed())
        self.empty = field_hint(tr("No design matches the filter."))
        self.empty.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(self._build_bar())
        layout.addWidget(self.empty)
        layout.addWidget(self.pages, 1)
        self.empty.hide()
        self._current: ShownDesign | None = None
        self._show_page(_CARDS)
        self._selection_changed()

    # -- parts --------------------------------------------------------------------------------
    def _build_table(self) -> QtWidgets.QTableView:
        table = QtWidgets.QTableView()
        table.setModel(self.shown)
        table.setSortingEnabled(True)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.verticalHeader().hide()
        table.horizontalHeader().setHighlightSections(False)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        table.setAccessibleName(tr("Designs"))
        return table

    def _build_bar(self) -> QtWidgets.QLayout:
        self.views = SegmentedControl([tr("Cards"), tr("Chart"), tr("Table")])
        self.views.index_changed.connect(self._show_page)
        self.look = QtWidgets.QComboBox()
        self.look.setAccessibleName(tr("Pictures"))
        self.look.setToolTip(tr("Preview field"))
        add_choices(self.look, LOOKS, LOOK_NAMES.get)
        self.look.currentIndexChanged.connect(
            lambda *_: self.pictures.show_look(chosen(self.look), self.model.designs))
        self.order = QtWidgets.QComboBox()
        self.order.setAccessibleName(tr("Sort by"))
        self.order.setToolTip(tr("Sort designs"))
        self.order.currentIndexChanged.connect(lambda *_: self.shown.sort_by(chosen(self.order)))
        self.filter = QtWidgets.QToolButton()
        self.filter.setText(tr_c("designs", "Filter"))
        self.filter.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.filter.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        set_icon(self.filter, "ph.funnel")
        menu = QtWidgets.QMenu(self.filter)
        menu.aboutToShow.connect(lambda: self._fill_filter(menu))
        self.filter.setMenu(menu)
        self.compare = QtWidgets.QPushButton(tr("Compare"))
        self.compare.setToolTip(tr("Hold Ctrl and click two to four designs to compare them."))
        self.compare.clicked.connect(lambda *_: self._compare())
        self.export = QtWidgets.QPushButton(tr("Export CSV…"))
        self.export.setToolTip(tr("Export the visible designs in their current order."))
        self.export.clicked.connect(lambda *_: self._export())
        self.count = field_hint("")
        self.count.setWordWrap(False)
        self.count.setMinimumHeight(self.export.sizeHint().height())
        self.order_row = QtWidgets.QWidget()
        for combo in (self.order, self.look):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        row = QtWidgets.QHBoxLayout(self.order_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QtWidgets.QLabel(tr("Sort by")))
        row.addWidget(self.order)
        bar = FlowLayout()
        bar.setContentsMargins(12, 8, 12, 8)
        for widget in (self.views, self.filter, self.compare, self.export, self.count):
            bar.addWidget(widget)
        self.preview = QtWidgets.QWidget()
        controls = FlowLayout()
        controls.setContentsMargins(12, 0, 12, 8)
        self.preview.setLayout(controls)
        controls.addWidget(self.look)
        controls.addWidget(self.order_row)
        header = QtWidgets.QVBoxLayout()
        header.setSpacing(0)
        header.addLayout(bar)
        header.addWidget(self.preview)
        return header

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._resize_gallery.start(0)

    def _fit_gallery(self) -> None:
        """Use space below a single row of cards for a linked mass–displacement plot."""
        if self.pages.currentIndex() != _CARDS:
            return
        designs = self.shown.shown_designs()
        height = self.cards.row_height()
        show = (len(designs) > 1 and len(designs) * (self.cards.cards.width + 10) <= self.cards.width()
                and self.pages.height() - height >= 225
                and all(d.finished and d.row.get("displacement_mm") is not None for d in designs))
        self.cards.setMinimumHeight(height if show else 0)
        self.cards.setMaximumHeight(height if show else 16777215)
        self.overview.setVisible(show)
        if show:
            self.overview.show_designs(designs, self.selected())

    # -- content --------------------------------------------------------------------------------
    @property
    def current(self) -> ShownDesign | None:
        return self._current

    def show_designs(self, designs: list[ShownDesign], current: str | None = None) -> None:
        """Show other designs. Pictures of the same results stay."""
        earlier = {design.name: design for design in self.model.designs}
        for design in designs:
            known = earlier.get(design.name)
            if known is not None and known.picture is not None and design.picture is None and (
                    design.output is not None and known.picture_of is design.output):
                design.picture, design.picture_of = known.picture, known.picture_of
        blocker = QtCore.QSignalBlocker(self.selection)
        self.model.show_designs(designs)
        del blocker
        self._fill_order()
        if chosen(self.look) != LOOKS[0]:
            self.pictures.show_look(chosen(self.look), designs)
        else:
            self.pictures.request(*designs)
        self.select(current or (self._current.name if self._current else ""))
        if self._current is None and designs:
            self.select(designs[0].name)
        if self.pages.currentIndex() == _COMPARISON:
            self._show_page(_CARDS)
        self._refresh()

    def update_design(self, design: ShownDesign) -> None:
        """A running design has news."""
        self.model.changed(design)
        self.pictures.request(design)
        if design.finished:
            self._fill_order()
            self._refresh()

    def refresh_verification(self) -> None:
        """A new analysis can change the ranking and the common field scale of every design."""
        for design in self.model.designs:
            if design.row is not None:
                design.state = design.row["state"]
                self.model.changed(design)
        if self.pictures.look != LOOKS[0]:
            self.pictures.show_look(self.pictures.look, self.model.designs)
        self._fill_order()
        self._refresh()
        if self.pages.currentIndex() == _COMPARISON:
            self._compare()

    def _refresh(self) -> None:
        shown, total = self.shown.rowCount(), len(self.model.designs)
        self.count.setText(count_text(total) if shown == total else tr(
            "{shown} of {total} designs", shown=shown, total=total))
        self.empty.setVisible(bool(total) and not shown)
        self.pages.setVisible(bool(shown) or not total)
        self.export.setEnabled(bool(shown))
        if self._current is not None and self._current not in self.shown.shown_designs():
            self._current = None
        if self._current is None and shown:
            self.select(self.shown.index(0, 0).data(DesignModel.DESIGN).name)
            self.current_changed.emit(self._current)
        elif self._current is None and total:
            self.current_changed.emit(None)
        self.filter.setProperty("active", self.shown.is_active())
        set_icon(self.filter, "ph.funnel-simple" if self.shown.is_active() else "ph.funnel",
                 "focus" if self.shown.is_active() else "text_main")
        if self.pages.currentIndex() == _CHART:
            self.chart.show_designs(self.shown.shown_designs(), self.selected())
        elif self.pages.currentIndex() == _CARDS:
            self._resize_gallery.start(0)
        self._selection_changed()

    def _fill_order(self) -> None:
        keys = ["name", *(quantity.key for quantity in known_quantities(self.model.rows()))]
        if keys == [self.order.itemData(row) for row in range(self.order.count())]:
            self.shown.sort_by(chosen(self.order))
            return
        current = self.order.currentData()
        with QtCore.QSignalBlocker(self.order):
            self.order.clear()
            self.order.addItem(tr("Number"), "name")
            for quantity in known_quantities(self.model.rows()):
                self.order.addItem(quantity.name, quantity.key)
            self.order.setCurrentIndex(max(0, self.order.findData(current)))
        self.shown.sort_by(chosen(self.order))

    # -- selection ----------------------------------------------------------------------------------
    def selected(self) -> list[ShownDesign]:
        names = {index.data(DesignModel.DESIGN).name for index in self.selection.selectedIndexes()}
        return [design for design in self.model.designs if design.name in names]

    def select(self, name: str, *, add: bool = False) -> None:
        """Make a design the current one."""
        design = self.model.design(name)
        if design is None:
            self._current = None
            return
        index = self.shown.mapFromSource(self.model.index(self.model.designs.index(design), 0))
        self._current = design
        if index.isValid():
            flags = QtCore.QItemSelectionModel.SelectionFlag
            self.selection.setCurrentIndex(index, (flags.Select if add else flags.ClearAndSelect) | flags.Rows)

    def _current_changed(self) -> None:
        index = self.selection.currentIndex()
        design = index.data(DesignModel.DESIGN) if index.isValid() else None
        if design is not None and design is not self._current:
            self._current = design
            self.current_changed.emit(design)

    def _selection_changed(self) -> None:
        finished = [design for design in self.selected() if design.finished]
        self.compare.setEnabled(2 <= len(finished) <= MOST_COMPARED)
        self.compare.setText(tr("Compare {count} designs", count=len(finished)) if len(finished) > 1 else tr("Compare"))
        self.filter.setEnabled(self.pages.currentIndex() != _COMPARISON)
        if self.pages.currentIndex() == _CHART:
            self.chart.choose(self.selected())
        elif self.pages.currentIndex() == _CARDS and not self.overview.isHidden():
            self.overview.choose(self.selected())

    def _select_in_chart(self, design: ShownDesign, add: bool) -> None:
        self.select(design.name, add=add)
        self.current_changed.emit(design)

    def _open_index(self, index: QtCore.QModelIndex) -> None:
        self.opened.emit(index.data(DesignModel.DESIGN))

    def toggle_favorite(self, design: ShownDesign) -> None:
        if design.row is not None:
            design.row["favorite"] = not design.row["favorite"]
            self.model.changed(design)
            if self.shown.favorites_only:
                self.shown.changed()
                self._refresh()
            self.favorite_changed.emit(design)

    # -- pages -----------------------------------------------------------------------------------------
    def _show_page(self, number: int) -> None:
        self.pages.setCurrentIndex(number)
        self.views.set_index(number if number < _COMPARISON else None)
        self.preview.setVisible(number == _CARDS)
        self._refresh()

    def _compare(self) -> None:
        finished = [design for design in self.selected() if design.finished]
        if 2 <= len(finished) <= MOST_COMPARED:
            self._show_page(_COMPARISON)
            self.comparison.show_designs(finished)

    def _fill_filter(self, menu: QtWidgets.QMenu) -> None:
        menu.clear()
        shown = self.shown

        def option(text: str, checked: bool, switch) -> None:
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(checked)
            action.toggled.connect(lambda on: (switch(on), shown.changed(), self._refresh()))

        for key, title, name_of in (("method", tr("Manufacturing"), method_text), ("material", tr("Material"), material_name),
                                    ("state", tr("State"), lambda state: STATE_NAMES.get(state, state))):
            values = list(dict.fromkeys(getattr(design, key) for design in self.model.designs))
            if len(values) < 2 and not shown.hidden[key]:
                continue
            add_heading(menu, title)
            for value in values:
                hidden = shown.hidden[key]
                option(name_of(value), value not in hidden,
                       lambda on, value=value, hidden=hidden: hidden.discard(value) if on else hidden.add(value))
            menu.addSeparator()
        option(tr("Only favorites"), shown.favorites_only, lambda on: setattr(shown, "favorites_only", on))
        option(tr("Pareto front (mass and displacement)"), shown.pareto_only,
               lambda on: setattr(shown, "pareto_only", on))
        option(tr("One of several similar shapes"), shown.one_of_each_shape,
               lambda on: setattr(shown, "one_of_each_shape", on))
        menu.addSeparator()
        menu.addAction(tr("Show all designs"), lambda: (shown.reset(), self._refresh())).setEnabled(shown.is_active())

    def _export(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export table"), f"{tr('Designs')}.csv", tr("CSV files (*.csv)"))
        if path:
            text = table_text(self.shown.shown_designs())
            # Excel reads UTF-8 only with its mark at the start.
            save_file(self, with_ending(path, ".csv"), lambda file: Path(file).write_text(text, encoding="utf-8-sig"))

    def shutdown(self) -> None:
        self._resize_gallery.stop()
        self.chart.shutdown()
        self.overview.shutdown()
        self.pictures.stop()
        self.comparison.shutdown()


__all__ = ["DesignExplorer"]
