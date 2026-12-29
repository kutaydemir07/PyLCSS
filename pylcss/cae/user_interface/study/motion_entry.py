# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""One direction of a support: free, or held at an entered motion."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from PySide6 import QtWidgets

from pylcss.cae.studies.settings import SettingsBlock
from pylcss.cae.user_interface.number_input import format_number
from pylcss.translation import tr

from .entries import NumberEdit
from .forms import Field


class MotionEntry(QtWidgets.QWidget):
    """A box that holds the direction, and the motion it is held at."""

    def __init__(self, name: str, block: SettingsBlock, commit: Callable[..., None]) -> None:
        super().__init__()
        self._name, self._block, self._commit = name, block, commit
        self.held = QtWidgets.QCheckBox()
        self.held.setToolTip(tr("Off: the support leaves this direction free."))
        self.motion = NumberEdit(0.0)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.held)
        layout.addWidget(self.motion, 1)
        self.set_value(block.get_property(name))
        self.held.toggled.connect(self._store)
        self.motion.committed.connect(self._store)

    def set_value(self, value: Any) -> None:
        held = bool(self._block.get_property(f"{self._name}_enabled"))
        self.held.setChecked(held)
        self.motion.set_value(value)
        self.motion.setEnabled(held)

    def _store(self, _change: Any) -> None:
        self.motion.setEnabled(self.held.isChecked())
        self._commit(self.motion.value(), **{f"{self._name}_enabled": self.held.isChecked()})


def motion_field(name: str, label: str, shown: Callable[[SettingsBlock], bool]) -> Field:
    """The field of the motion *name*, which has a second setting ``{name}_enabled``."""
    def text(block: SettingsBlock) -> str:
        held = block.get_property(f"{name}_enabled")
        return format_number(float(block.get_property(name) or 0.0)) if held else tr("Free")

    return Field(name, label, shown, editor=partial(MotionEntry, name), text=text)


__all__ = ["MotionEntry", "motion_field"]
