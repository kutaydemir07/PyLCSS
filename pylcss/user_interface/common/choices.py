# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""List boxes whose entries show a translated text and keep the value of the program as data."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from PySide6 import QtWidgets

from pylcss.cae.studies.value_labels import value_label
from pylcss.translation import tr, tr_c

__all__ = ["add_choices", "choose", "chosen", "shown_value"]


def shown_value(value: object) -> str:
    """The name on screen of an option value, in the chosen language."""
    if value == "Components":  # of a force; the word also names the bodies of an assembly
        return tr_c("vector", "Components")
    if value == "Uniform":  # grading of a lattice; the word also names a distribution
        return tr_c("grading", "Uniform")
    return tr(value_label(value))


def add_choices(
    combo: QtWidgets.QComboBox,
    values: Iterable[object],
    label: Callable[[object], str] = shown_value,
) -> None:
    """Add an entry for every value; :func:`chosen` reads the value again."""
    for value in values:
        combo.addItem(label(value), value)


def chosen(combo: QtWidgets.QComboBox) -> str:
    """The value of the current entry, or its text if the entry has no value."""
    value = combo.currentData()
    return combo.currentText() if value is None else str(value)


def choose(combo: QtWidgets.QComboBox, value: object) -> bool:
    """Select the entry of *value*; False if there is none."""
    index = combo.findData(value)
    if index < 0:
        return False
    combo.setCurrentIndex(index)
    return True
