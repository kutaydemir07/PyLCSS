# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Fit a hyperelastic model to a tensile test."""

from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.hyperelastic import MODELS_WITH_ORDER
from pylcss.cae.solver_backends.hyperelastic_fit import FITTED_MODELS, HyperelasticFit, fit_tensile_test
from pylcss.cae.user_interface.number_input import IntegerSpinBox, format_number
from pylcss.translation import tr, tr_c, tr_message
from pylcss.user_interface.common.theme_manager import set_look

from .curve_table import CurveTable
from .entries import NumberEdit, entries_confirmed
from .form_rows import FieldGrid


class HyperelasticFitDialog(QtWidgets.QDialog):
    """Fits a model to a tensile test. The fit follows every change of the points."""

    def __init__(self, model: str, order: int, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Fit to a tensile test"))
        self.resize(440, 640)
        self.fit: HyperelasticFit | None = None
        self.model = QtWidgets.QComboBox()
        self.model.addItems(FITTED_MODELS)
        self.model.setCurrentIndex(max(0, self.model.findText(model)))
        self.order = IntegerSpinBox()
        self.order.setRange(1, 3)
        self.order.setValue(order)
        self.poisson = NumberEdit(0.495, minimum=0.0, maximum=0.4999)
        rows = FieldGrid()
        rows.add_row(tr_c("material", "Strain energy"), self.model)
        self._order_label = rows.add_row(tr("Terms"), self.order)
        rows.add_row(tr("Poisson's ratio"), self.poisson)
        self.table = CurveTable(
            None, "", lambda _rows: self._update_fit(), headers=(tr("Engineering strain"), tr("Engineering stress (MPa)")),
            empty_text=tr("Type the points of the test, or copy two columns from a spreadsheet and click Paste."))
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(self.table)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(rows)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.table.preview)
        layout.addWidget(self.message)
        layout.addWidget(self.buttons)
        self.model.currentIndexChanged.connect(lambda _row: self._update_fit())
        self.order.valueChanged.connect(lambda _value: self._update_fit())
        self.poisson.committed.connect(lambda _value: self._update_fit())
        self._update_fit()

    def accept(self) -> None:
        if entries_confirmed(self) and self.fit is not None:
            super().accept()

    def _update_fit(self) -> None:
        model, points = self.model.currentText(), np.array(self.table.rows(), dtype=float).reshape(-1, 2)
        for widget in (self.order, self._order_label):
            widget.setVisible(model in MODELS_WITH_ORDER)
        self.fit, text, tone = None, "", "bad"
        if len(points) > 1:
            try:
                self.fit = fit_tensile_test(model, *points.T, poissons_ratio=self.poisson.value(), order=self.order.value())
            except SolverBackendError as exc:
                text = tr_message(exc)
            else:
                tone = ""
                text = tr("Mean difference to the test: {stress} MPa", stress=format_number(float(f"{self.fit.error:.2g}")))
        self.message.setText(text)
        set_look(self.message, tone=tone)
        self.table.show_model(None if self.fit is None else self.fit.stress)
        self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setEnabled(self.fit is not None)
