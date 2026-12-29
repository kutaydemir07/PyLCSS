# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The settings column of the Solution space page, with the result on top."""

from __future__ import annotations

import math
import secrets
from collections.abc import Mapping, Sequence
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.solution_space import Requirement
from pylcss.mdao.solution_space.multiple_boxes import RegionBox
from pylcss.translation import percentage, tr, tr_c
from pylcss.user_interface.common.ui_kit import (
    FittingStack,
    FormRows,
    Notice,
    SegmentedControl,
    SettingsColumn,
    show_percent,
)

from .colors import color_of
from .result_card import ResultCard
from .results import good_share, mean_range
from .solver_workers import SEED_LIMIT
from .tables import fit_to_rows

__all__ = ["FAMILY", "REPEAT_COUNT", "SEVERAL_BOXES", "SINGLE_BOX", "Settings"]

SINGLE_BOX, SEVERAL_BOXES, FAMILY = range(3)  # the pages of the method switch
REPEAT_COUNT = 5
_FEWEST_EVALUATIONS = 1000
_USUAL_EVALUATIONS = 2000  # to confirm a box with 90% good designs; 99% takes about 12,000
_METHODS = (
    (tr("Single box"), tr("Largest box in which nearly all designs are good.")),
    (tr("Multiple boxes"), tr("Separate boxes, if the design space has more than one good region.")),
    (tr("Product family"), tr("One box per product variant, and the common range of all variants.")),
)


class Settings(SettingsColumn):
    method_changed = QtCore.Signal(int)

    def __init__(self, variants: QtWidgets.QWidget) -> None:
        super().__init__(tr("Solution space"))
        self.hint = Notice()
        self.result_card = ResultCard()
        self.result_card.seed_reused.connect(lambda seed: self.seed_edit.setText(str(seed)))
        self.body.addWidget(self.hint)
        self.body.addWidget(self.result_card)
        self._method = self._build_method(variants)
        self._sampling = self._build_sampling()
        self._solver = self._build_solver()

    # -- layout ----------------------------------------------------------------------
    def _build_method(self, variants: QtWidgets.QWidget) -> QtWidgets.QWidget:
        section = self.add_section(tr("Method"))
        self._switch = SegmentedControl(*zip(*_METHODS))
        section.body_layout.addWidget(self._switch)
        self._pages = FittingStack()
        self.boxes_table = BoxesTable()
        for page in (self._build_single_box(), self.boxes_table, variants):
            self._pages.addWidget(page)
        section.body_layout.addWidget(self._pages)
        self._switch.set_index(SINGLE_BOX)
        self._switch.index_changed.connect(self.show_method)
        return section

    def _build_single_box(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)
        self.chk_objectives = QtWidgets.QCheckBox(tr("Include the objectives"))
        self.chk_objectives.setToolTip(tr("Put the box around the best design. The table of the quantities of "
                                          "interest tells which ones are minimized or maximized."))
        layout.addWidget(self.chk_objectives)
        return page

    def _build_sampling(self) -> QtWidgets.QWidget:
        section = self.add_section(tr("Plots"))
        form = FormRows()
        self.sample_size_spin = QtWidgets.QSpinBox()
        self.sample_size_spin.setRange(10, 100000)
        self.sample_size_spin.setValue(300)
        self.sample_size_spin.setToolTip(tr("Designs that are evaluated for each plot. With a slow model, start "
                                            "with 10 to 100."))
        form.addRow(tr("Points per plot"), self.sample_size_spin)
        section.body_layout.addLayout(form)
        self.chk_center_slice = QtWidgets.QCheckBox(tr("Other variables at the middle of the box"))
        self.chk_center_slice.setToolTip(tr("Otherwise the variables that a plot does not show take random "
                                            "values within the box."))
        section.body_layout.addWidget(self.chk_center_slice)
        self.btn_resample = QtWidgets.QPushButton(tr("Sample again"))
        self.btn_resample.setToolTip(tr("Evaluate new points without changing the box"))
        section.body_layout.addWidget(self.btn_resample, 0, QtCore.Qt.AlignLeft)
        return section

    def _build_solver(self) -> QtWidgets.QWidget:
        section = self.add_section(tr("More settings"), expanded=False)
        self._solver_form = form = FormRows()
        self.share_spin = QtWidgets.QDoubleSpinBox()
        self.share_spin.setRange(90.0, 99.9)
        self.share_spin.setDecimals(1)
        show_percent(self.share_spin)
        self.share_spin.setValue(100.0 * Requirement().good_share)
        self.share_spin.setToolTip(tr("Share of the designs in a box that must be good. A lower share gives a "
                                      "larger box."))
        form.addRow(tr("Good designs"), self.share_spin)
        self.evaluations_spin = QtWidgets.QSpinBox()
        self.evaluations_spin.setRange(0, 10_000_000)
        self.evaluations_spin.setSingleStep(_FEWEST_EVALUATIONS)
        self.evaluations_spin.setSpecialValueText(tr("No limit"))
        self.evaluations_spin.setToolTip(
            tr("A run stops here and shows its best box. To confirm 99% good designs it takes about 12,000 "
               "evaluations, for 90% about 2,000.")
        )
        self.evaluations_spin.editingFinished.connect(self._raise_small_limit)
        form.addRow(tr("Maximum evaluations"), self.evaluations_spin)
        self.seed_edit = QtWidgets.QLineEdit()
        self.seed_edit.setPlaceholderText(tr("Random"))
        self.seed_edit.setValidator(QtGui.QIntValidator(0, SEED_LIMIT - 1, self))
        self.seed_edit.setToolTip(tr("With the same seed, a run repeats exactly. Empty: a new seed for every run."))
        form.addRow(tr("Seed"), self.seed_edit)
        section.body_layout.addLayout(form)
        self.btn_repeat = QtWidgets.QPushButton(tr("Compute with {count} seeds", count=REPEAT_COUNT))
        section.body_layout.addWidget(self.btn_repeat, 0, QtCore.Qt.AlignLeft)
        return section

    def _raise_small_limit(self) -> None:
        """Fewer evaluations could not even test a box."""
        if 0 < self.evaluations_spin.value() < _FEWEST_EVALUATIONS:
            self.evaluations_spin.setValue(_FEWEST_EVALUATIONS)

    # -- choices ---------------------------------------------------------------------
    def method(self) -> int:
        return self._pages.currentIndex()

    def show_method(self, index: int) -> None:
        self._switch.set_index(index)
        self._pages.setCurrentIndex(index)
        self._solver_form.setRowVisible(self.evaluations_spin, index == SINGLE_BOX)
        self.btn_repeat.setVisible(index == SINGLE_BOX)
        self._sampling.setVisible(index != FAMILY)
        self.method_changed.emit(index)

    def values(self) -> dict[str, Any]:
        """The settings that are stored with the project."""
        return {
            "seed": self.seed_edit.text(),
            "good_share": self.requirement().good_share,
            "max_evaluations": self.max_evaluations(),
        }

    def set_values(self, stored: Mapping[str, Any]) -> None:
        """Take over stored settings; those that an older project lacks get their default."""
        self.seed_edit.setText(stored.get("seed", ""))
        self.share_spin.setValue(100.0 * stored.get("good_share", Requirement().good_share))
        self.evaluations_spin.setValue(stored.get("max_evaluations") or 0)

    def requirement(self) -> Requirement:
        return Requirement(good_share=round(self.share_spin.value() / 100.0, 6))

    def max_evaluations(self) -> int | None:
        return self.evaluations_spin.value() or None

    def expected_evaluations(self) -> int:
        """Roughly how many evaluations one box needs, as measured on the bundled models."""
        needed = _USUAL_EVALUATIONS * (0.1 / (1.0 - self.requirement().good_share)) ** 0.78
        limit = self.max_evaluations() if self.method() == SINGLE_BOX else None
        return round(min(needed, limit or math.inf))

    def has_valid_seed(self) -> bool:
        return not self.seed_edit.text() or self.seed_edit.hasAcceptableInput()

    def seed(self) -> int:
        """The seed that was entered, or a new one."""
        text = self.seed_edit.text()
        return int(text) if text else secrets.randbelow(SEED_LIMIT)

    def lock(self, locked: bool) -> None:
        """Nothing here can change while a run is active."""
        for section in (self._method, self._sampling, self._solver):
            section.setEnabled(not locked)


class BoxesTable(QtWidgets.QTableWidget):
    """The boxes that were found; the chosen row decides what the plots show.

    A view is "all", "recommended" for the common ranges, or "box:" with the number of a box.
    """

    view_chosen = QtCore.Signal(str)

    def __init__(self) -> None:
        super().__init__(0, 3)
        self._views: list[str] = []
        self.setHorizontalHeaderLabels(
            [tr_c("solution space", "Box"), tr("Mean range"), tr("Good designs")]
        )
        self.horizontalHeaderItem(1).setToolTip(tr("Geometric mean of the ranges, relative to the design ranges"))
        self.setToolTip(tr("Choose a box to see only this one and to edit it"))
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        fit_to_rows(self)
        self.currentCellChanged.connect(self._on_row_changed)
        self.offer([], [], common=False)

    def offer(self, boxes: Sequence[RegionBox], variables: Sequence[Mapping[str, Any]], *, common: bool) -> None:
        """List the boxes; several of them can also be shown together."""
        rows = [
            (f"box:{box.index}", tr("Box {number}", number=box.index + 1),
             percentage(f"{100.0 * mean_range(box.bounds, variables):.3g}%"),
             f"\u2265 {good_share(box.good_share)}", color_of(box.index))
            for box in boxes
        ]
        if len(boxes) > 1:
            rows.insert(0, ("all", tr("All boxes"), "", "", None))
        if common:
            rows.append(("recommended", tr("Common ranges"), "", "", None))
        with QtCore.QSignalBlocker(self):
            self._views = [view for view, *_texts in rows]
            self.clearSpans()
            self.setRowCount(len(rows))
            for row, (_view, *texts, color) in enumerate(rows):
                if not texts[1]:
                    self.setSpan(row, 0, 1, self.columnCount())
                for column, text in enumerate(texts):
                    self.setItem(row, column, QtWidgets.QTableWidgetItem(text))
                if color is not None and len(boxes) > 1:
                    self.item(row, 0).setIcon(_square(color))
        self.choose("all")
        self.setVisible(bool(rows))

    def view(self) -> str:
        """The chosen row, or "all"."""
        return self._views[self.currentRow()] if 0 <= self.currentRow() < len(self._views) else "all"

    def choose(self, view: str) -> str:
        """Choose a row without a signal; returns the view, the first one if this is not offered."""
        row = self._views.index(view) if view in self._views else 0
        with QtCore.QSignalBlocker(self):
            self.setCurrentCell(row, 0)
        return self.view()

    def _on_row_changed(self, row: int, _column: int, old_row: int, _old_column: int) -> None:
        if row != old_row and 0 <= row < len(self._views):
            self.view_chosen.emit(self._views[row])


def _square(color: str) -> QtGui.QIcon:
    picture = QtGui.QPixmap(12, 12)
    picture.fill(QtGui.QColor(color))
    return QtGui.QIcon(picture)
