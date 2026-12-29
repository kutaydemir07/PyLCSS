# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Choose the axes in which a load, a support or a material is given."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.coordinate_systems import takes_angles
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr, tr_name

_GLOBAL, _ROTATED = "Global", "Rotated Cartesian"
_NEW = object()


class AxesChoice(QtWidgets.QWidget):
    """The global axes, axes turned by angles, or a coordinate system of the study.

    It edits the setting *name*, which holds the coordinate system, and ``vector_frame`` where the
    axes can be turned by angles. *axes* are the names of the three directions.
    """

    def __init__(self, study: Study, block: SettingsBlock, commit: Callable[..., None], *,
                 name: str, axes: str = "X, Y, Z") -> None:
        super().__init__()
        self._study, self._block, self._name, self._commit = study, block, name, commit
        self._choices: list[Any] = []
        #: Makes a coordinate system for this setting; the page sets it.
        self.make_system: Callable[[SettingsBlock, str], None] = lambda _block, _name: None
        self.choice = QtWidgets.QComboBox()
        self.choice.setMinimumContentsLength(8)
        self.choice.activated.connect(self._chosen)
        self.meaning = QtWidgets.QLabel(tr("{axes}: radial, tangential, axial", axes=axes))
        self.meaning.setObjectName("FieldHint")
        self.meaning.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.choice)
        layout.addWidget(self.meaning)
        self.set_value(None)

    def _takes_angles(self) -> bool:
        return self._block.has_property("vector_frame") and takes_angles(self._block)

    def set_value(self, _value: Any) -> None:
        """Show the settings of the block; the axes can hang on more than one of them."""
        systems = {str(entry["name"]): entry for entry in self._study.coordinate_systems}
        chosen = str(self._block.get_property(self._name) or "")
        items = [("", tr("Global"))]
        if self._takes_angles():
            items.append((_ROTATED, tr("Turned by angles")))
            if not chosen and self._block.get_property("vector_frame") == _ROTATED:
                chosen = _ROTATED
        items += [(name, tr_name(name)) for name in systems]
        if chosen not in dict(items):
            items.append((chosen, tr("{name} (missing)", name=chosen)))
        items.append((_NEW, tr("New coordinate system…")))
        self._choices = [value for value, _label in items]
        self.choice.clear()
        self.choice.addItems([label for _value, label in items])
        self.choice.setCurrentIndex(self._choices.index(chosen))
        self.meaning.setVisible(systems.get(chosen, {}).get("kind") == "Cylindrical")

    def _chosen(self, row: int) -> None:
        value = self._choices[row]
        if value is _NEW:
            self.set_value(None)
            QtCore.QTimer.singleShot(0, self, lambda: self.make_system(self._block, self._name))
            return
        turned = value == _ROTATED
        others = {"vector_frame": _ROTATED if turned else _GLOBAL} if self._block.has_property("vector_frame") else {}
        self._commit("" if turned else value, **others)
        self.set_value(None)
