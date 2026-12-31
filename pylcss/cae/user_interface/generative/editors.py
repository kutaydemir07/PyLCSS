# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Editors for the settings of a generative study that hold a list or a table."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.fem_helpers import MATERIAL_DATABASE
from pylcss.cae.studies.generative_design.cost import RATE_UNITS
from pylcss.cae.studies.generative_design.plan import ADDITIONAL_MATERIALS
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.cae.user_interface.study.entries import NumberEdit
from pylcss.translation import tr
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.ui_kit import field_hint
from pylcss.user_interface.shell import set_icon

Commit = Callable[[Any], None]


class SeveralChoices(QtWidgets.QWidget):
    """A check box for every choice. One of them always stays checked."""

    def __init__(self, block: SettingsBlock, commit: Commit, *, name: str, choices: Sequence[str], rows: int) -> None:
        super().__init__()
        self._commit = commit
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(24)
        layout.setVerticalSpacing(4)
        layout.setColumnStretch(len(choices), 1)
        self.boxes = {choice: QtWidgets.QCheckBox(shown_value(choice)) for choice in choices}
        for number, box in enumerate(self.boxes.values()):
            layout.addWidget(box, number % rows, number // rows)
            box.clicked.connect(self._clicked)
        self.set_value(block.get_property(name))

    def set_value(self, value: Any) -> None:
        for choice, box in self.boxes.items():
            box.setChecked(choice in (value or ()))

    def _clicked(self, checked: bool) -> None:
        chosen = [choice for choice, box in self.boxes.items() if box.isChecked()]
        if chosen:
            self._commit(chosen)
        else:
            self.sender().setChecked(not checked)


def _remove_button(text: str, action: Callable[[], None]) -> QtWidgets.QToolButton:
    button = QtWidgets.QToolButton()
    set_icon(button, "ph.trash")
    button.setToolTip(text)
    button.setAccessibleName(text)
    button.clicked.connect(lambda *_: action())
    return button


class _Rows(QtWidgets.QWidget):
    """A grid that is filled again whenever a setting changes."""

    def __init__(self, block: SettingsBlock) -> None:
        super().__init__()
        self.block = block
        self._host: QtWidgets.QWidget | None = None
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)

    def set_value(self, _value: Any) -> None:
        """Show the rows of the present settings."""
        host = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 1)
        self.fill(grid)
        if self._host is not None:
            self._layout.removeWidget(self._host)
            self._host.hide()
            self._host.deleteLater()
        self._host = host
        self._layout.insertWidget(0, host)
        host.setVisible(grid.count() > 0)

    def fill(self, grid: QtWidgets.QGridLayout) -> None:
        raise NotImplementedError


class MaterialList(_Rows):
    """The materials that are tried in addition to that of the design space."""

    def __init__(self, main: Callable[[], str], block: SettingsBlock, commit: Commit) -> None:
        super().__init__(block)
        self._main, self._commit = main, commit
        add = QtWidgets.QPushButton(tr("Add material…"))
        menu = QtWidgets.QMenu(add)
        menu.aboutToShow.connect(lambda: self._fill_menu(menu))
        add.setMenu(menu)
        self._layout.addWidget(add)
        self.set_value(None)

    def _names(self) -> list[str]:
        return list(self.block.get_property("additional_materials") or [])

    def fill(self, grid) -> None:
        main = QtWidgets.QLabel(shown_value(self._main()))
        main.setToolTip(tr("Edit the base material under Geometry."))
        grid.addWidget(main, 0, 0)
        for row, name in enumerate(self._names(), 1):
            grid.addWidget(QtWidgets.QLabel(shown_value(name)), row, 0)
            grid.addWidget(_remove_button(tr("Remove {name}", name=shown_value(name)),
                                          lambda name=name: self._change(name, False)), row, 1)

    def _fill_menu(self, menu: QtWidgets.QMenu) -> None:
        menu.clear()
        taken = {self._main(), *self._names()}
        for name in ADDITIONAL_MATERIALS:
            if name not in taken and MATERIAL_DATABASE[name].get("yield_strength"):
                menu.addAction(shown_value(name), lambda name=name: self._change(name, True))

    def _change(self, name: str, added: bool) -> None:
        names = [one for one in self._names() if one != name]
        self._commit([*names, name] if added else names)
        self.set_value(None)


class PriceTable(_Rows):
    """The price per kg of every material of the study."""

    def __init__(self, materials: Callable[[], list[str]], block: SettingsBlock, commit: Commit) -> None:
        super().__init__(block)
        self._materials, self._commit = materials, commit
        self.set_value(None)

    def fill(self, grid) -> None:
        prices = dict(self.block.get_property("material_prices") or {})
        currency = str(self.block.get_property("currency") or "")
        for row, name in enumerate(self._materials()):
            entry = NumberEdit(prices.get(name) or 0.0, minimum=0.0, special_zero=tr("Not set"))
            entry.setMaximumWidth(90)
            entry.setAccessibleName(tr("Price of {name}", name=shown_value(name)))
            entry.committed.connect(lambda value, name=name: self._commit(
                {**(self.block.get_property("material_prices") or {}), name: value}))
            label = QtWidgets.QLabel(shown_value(name))
            label.setWordWrap(True)
            grid.addWidget(label, row, 0)
            grid.addWidget(entry, row, 1)
            grid.addWidget(QtWidgets.QLabel(f"{currency}/kg"), row, 2)


class RateTable(_Rows):
    """What every method of the study costs for each part, and for its volume or cut."""

    def __init__(self, block: SettingsBlock, commit: Commit) -> None:
        super().__init__(block)
        self._commit = commit
        self.set_value(None)

    def fill(self, grid) -> None:
        costs = self.block.get_property("method_costs") or {}
        currency = str(self.block.get_property("currency") or "")
        methods = [method for method in self.block.get_property("methods") or () if method in RATE_UNITS]
        if not methods:
            grid.addWidget(field_hint(tr("Select a manufacturing method to estimate cost.")), 0, 0)
            return
        for row, method in enumerate(methods):
            unit = f"{currency}/{RATE_UNITS[method]}"
            title = QtWidgets.QLabel(shown_value(method))
            title.setToolTip(_CHARGED[method])
            grid.addWidget(title, 2 * row, 0, 2, 1, QtCore.Qt.AlignmentFlag.AlignTop)
            for line, (key, shown_unit, name) in enumerate((
                    ("fixed", tr("{currency} per part", currency=currency), tr("Fixed cost of {method}", method=shown_value(method))),
                    ("rate", unit, tr("Rate of {method}", method=shown_value(method))))):
                entry = NumberEdit((costs.get(method) or {}).get(key) or 0.0, minimum=0.0,
                                   special_zero=tr("Not set") if key == "rate" else None)
                entry.setMaximumWidth(90)
                entry.setAccessibleName(name)
                entry.setToolTip(_CHARGED[method] if key == "rate" else tr("Setup, tools and rework of one part"))
                entry.committed.connect(lambda value, method=method, key=key: self._store(method, key, value))
                grid.addWidget(entry, 2 * row + line, 1)
                grid.addWidget(QtWidgets.QLabel(shown_unit), 2 * row + line, 2)

    def _store(self, method: str, key: str, value: float) -> None:
        costs = self.block.get_property("method_costs") or {}
        self._commit({**costs, method: {**(costs.get(method) or {}), key: value}})


_CHARGED = {
    "Additive": tr("Rate per cm³ of printed material."),
    "3-axis milling": tr("Rate per cm³ removed. Material cost includes the full stock."),
    "2-axis cutting": tr("Rate per cm² of cut surface. Material cost includes the full plate."),
    "Casting": tr("Rate per cm³ of cast material."),
}


def prices_text(settings: SettingsBlock) -> str:
    currency = settings.get_property("currency")
    return ", ".join(f"{shown_value(name)} {price:g} {currency}/kg"
                     for name, price in (settings.get_property("material_prices") or {}).items() if price)


def rates_text(settings: SettingsBlock) -> str:
    currency, costs = settings.get_property("currency"), settings.get_property("method_costs") or {}
    return ", ".join(
        f"{shown_value(method)} {costs[method].get('rate') or 0.0:g} {currency}/{unit}"
        + (f" + {costs[method]['fixed']:g} {currency}" if costs[method].get("fixed") else "")
        for method, unit in RATE_UNITS.items() if method in costs and method in settings.get_property("methods"))


def choices_text(settings: SettingsBlock, name: str) -> str:
    return ", ".join(map(shown_value, settings.get_property(name) or ()))


__all__ = ["MaterialList", "PriceTable", "RateTable", "SeveralChoices", "choices_text", "prices_text", "rates_text"]
