# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The constants of a hyperelastic material, typed in or fitted to a tensile test."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtWidgets

from pylcss.cae.solver_backends.hyperelastic import constant_names
from pylcss.cae.studies.elasticity import hyperelastic_settings
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr

from .entries import NumberEdit
from .form_rows import FieldGrid


def _constants_text(values: Any) -> str:
    return ", ".join(f"{float(value):.8g}" for value in values)


class HyperelasticConstants(QtWidgets.QWidget):
    """One field for each constant of the model, and the fit to a tensile test."""

    def __init__(self, block: SettingsBlock, commit: Callable[..., None]) -> None:
        super().__init__()
        self._block, self._commit = block, commit
        self.edits: dict[str, NumberEdit] = {}
        self._rows = FieldGrid()
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.addWidget(self._rows)
        fit = QtWidgets.QPushButton(tr("Fit to test data…"))
        fit.clicked.connect(self._fit)
        self._layout.addWidget(fit)
        self.set_value(None)

    def set_value(self, _value: Any) -> None:
        settings = hyperelastic_settings(self._block)
        names = constant_names(settings["hyperelastic_model"], settings["hyperelastic_order"])
        if tuple(self.edits) != names:
            self._make_rows(names)
        values = [*settings["hyperelastic_coeffs"], *([0.0] * len(names))]
        for edit, value in zip(self.edits.values(), values):
            edit.set_value(value)

    def _make_rows(self, names: tuple[str, ...]) -> None:
        rows = FieldGrid()
        self.edits = {}
        for name in names:
            unit = "" if name[0] in "αλ" else " (1/MPa)" if name[0] == "D" else " (MPa)"
            edit = NumberEdit(0.0, special_zero=tr("Automatic") if name[0] == "D" else None)
            if name == "D1":
                edit.setToolTip(tr("Sets how much the volume changes. Automatic: a Poisson's ratio of 0.475."))
            edit.committed.connect(self._store)
            rows.add_row(f"{name}{unit}", edit)
            self.edits[name] = edit
        self._layout.replaceWidget(self._rows, rows)
        self._rows.hide()
        self._rows.deleteLater()
        self._rows = rows

    def _store(self, _value: float) -> None:
        self._commit(_constants_text(edit.value() for edit in self.edits.values()))

    def _fit(self) -> None:
        from .hyperelastic_fit_dialog import HyperelasticFitDialog

        settings = hyperelastic_settings(self._block)
        dialog = HyperelasticFitDialog(settings["hyperelastic_model"], settings["hyperelastic_order"], self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted and dialog.fit is not None:
            self._commit(_constants_text(dialog.fit.constants),
                         hyperelastic_model=dialog.fit.model, hyperelastic_order=dialog.fit.order)
            self.set_value(None)
