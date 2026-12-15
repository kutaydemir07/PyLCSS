# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Interactive dialogs for CalculiX Keyword Editing, Hyperelastic Curve Fitting, Derived Fields, and Geometry Preparation."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets


class KeywordEditorDialog(QtWidgets.QDialog):
    """Tree + text editor for inspecting, modifying, disabling, and validating CalculiX ``.inp`` blocks."""

    def __init__(self, deck_text: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("CalculiX Keyword Editor")
        self.resize(920, 620)
        from pylcss.cae.solver_backends.calculix_keywords import parse_calculix_deck

        self._blocks = parse_calculix_deck(deck_text)
        self._current_index: int = -1

        layout = QtWidgets.QVBoxLayout(self)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)

        self.block_list = QtWidgets.QListWidget()
        self.block_list.setMinimumWidth(260)
        self.block_list.currentRowChanged.connect(self._on_select_block)
        splitter.addWidget(self.block_list)

        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        self.header_edit = QtWidgets.QLineEdit()
        self.disabled_chk = QtWidgets.QCheckBox("Disable this keyword block (comment out)")
        self.data_edit = QtWidgets.QPlainTextEdit()
        self.data_edit.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        rlay.addWidget(QtWidgets.QLabel("Keyword header:"))
        rlay.addWidget(self.header_edit)
        rlay.addWidget(self.disabled_chk)
        rlay.addWidget(QtWidgets.QLabel("Data lines:"))
        rlay.addWidget(self.data_edit, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)

        self.status_label = QtWidgets.QLabel("")
        layout.addWidget(self.status_label)

        btn_row = QtWidgets.QHBoxLayout()
        btn_insert = QtWidgets.QPushButton("Insert Block After")
        btn_insert.clicked.connect(self._insert_after)
        btn_validate = QtWidgets.QPushButton("Validate Deck")
        btn_validate.clicked.connect(self._validate)
        btn_row.addWidget(btn_insert)
        btn_row.addWidget(btn_validate)
        btn_row.addStretch(1)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_and_save)
        buttons.rejected.connect(self.reject)
        btn_row.addWidget(buttons)
        layout.addLayout(btn_row)

        self._populate_list()
        if self._blocks:
            self.block_list.setCurrentRow(0)

    def _populate_list(self) -> None:
        self.block_list.clear()
        for blk in self._blocks:
            prefix = "[OFF] " if blk.disabled else ""
            step_tag = f" (Step {blk.step_index + 1})" if blk.step_index is not None else ""
            self.block_list.addItem(f"{prefix}{blk.index:02d}: {blk.keyword}{step_tag}")

    def _flush_current(self) -> None:
        if 0 <= self._current_index < len(self._blocks):
            blk = self._blocks[self._current_index]
            blk.header = self.header_edit.text()
            blk.keyword = blk.header.split(",", 1)[0].strip().upper() or blk.keyword
            blk.disabled = self.disabled_chk.isChecked()
            text = self.data_edit.toPlainText()
            blk.data_lines = text.splitlines() if text else []

    def _on_select_block(self, row: int) -> None:
        self._flush_current()
        self._current_index = row
        if 0 <= row < len(self._blocks):
            blk = self._blocks[row]
            self.header_edit.setText(blk.header)
            self.disabled_chk.setChecked(blk.disabled)
            self.data_edit.setPlainText("\n".join(blk.data_lines))

    def _insert_after(self) -> None:
        from pylcss.cae.solver_backends.calculix_keywords import KeywordBlock

        self._flush_current()
        pos = self._current_index + 1 if self._current_index >= 0 else len(self._blocks)
        new_blk = KeywordBlock(index=pos, keyword="*CONTROLS", header="*CONTROLS, RESET", data_lines=[])
        self._blocks.insert(pos, new_blk)
        for i, b in enumerate(self._blocks):
            b.index = i
        self._populate_list()
        self.block_list.setCurrentRow(pos)

    def _validate(self) -> None:
        from pylcss.cae.solver_backends.calculix_keywords import validate_keyword_blocks

        self._flush_current()
        issues = validate_keyword_blocks(self._blocks)
        if not issues:
            self.status_label.setText("Validation passed: 0 structural issues.")
        else:
            self.status_label.setText(f"{len(issues)} issue(s): " + "; ".join(issues[:3]))

    def _accept_and_save(self) -> None:
        self._flush_current()
        self.accept()

    def rendered_deck(self) -> str:
        from pylcss.cae.solver_backends.calculix_keywords import render_calculix_deck

        self._flush_current()
        return render_calculix_deck(self._blocks)


class HyperelasticFitDialog(QtWidgets.QDialog):
    """Curve-fitting dialog for hyperelastic material models from uniaxial/biaxial/planar test data."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hyperelastic Material Curve Fitter")
        self.resize(560, 440)
        self.fitted_result: dict[str, Any] | None = None

        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.addItems(["Neo-Hookean", "Mooney-Rivlin", "Yeoh", "Ogden"])
        self.nu_spin = QtWidgets.QDoubleSpinBox()
        self.nu_spin.setRange(0.0, 0.4999)
        self.nu_spin.setDecimals(4)
        self.nu_spin.setSingleStep(0.005)
        self.nu_spin.setValue(0.495)
        top.addWidget(QtWidgets.QLabel("Model:"))
        top.addWidget(self.model_combo)
        top.addWidget(QtWidgets.QLabel("Poisson's ratio (nu):"))
        top.addWidget(self.nu_spin)
        lay.addLayout(top)

        self.table = QtWidgets.QTableWidget(6, 2)
        self.table.setHorizontalHeaderLabels(["Engineering Strain", "Engineering Stress (MPa)"])
        sample = [(0.0, 0.0), (0.1, 0.32), (0.25, 0.72), (0.5, 1.30), (1.0, 2.45), (1.5, 3.80)]
        for r, (eps, sig) in enumerate(sample):
            self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(str(eps)))
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(str(sig)))
        lay.addWidget(self.table, 1)

        self.result_label = QtWidgets.QLabel("Click Fit to compute CalculiX *HYPERELASTIC coefficients.")
        self.result_label.setWordWrap(True)
        lay.addWidget(self.result_label)

        row = QtWidgets.QHBoxLayout()
        btn_fit = QtWidgets.QPushButton("Fit Curve")
        btn_fit.clicked.connect(self._run_fit)
        row.addWidget(btn_fit)
        row.addStretch(1)
        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        row.addWidget(btns)
        lay.addLayout(row)

    def _run_fit(self) -> None:
        from pylcss.cae.solver_backends.calculix_materials import fit_hyperelastic_test_data

        strains, stresses = [], []
        for r in range(self.table.rowCount()):
            i0, i1 = self.table.item(r, 0), self.table.item(r, 1)
            if i0 and i1 and i0.text().strip() and i1.text().strip():
                try:
                    strains.append(float(i0.text()))
                    stresses.append(float(i1.text()))
                except ValueError:
                    continue
        if len(strains) < 2:
            self.result_label.setText("Enter at least two numeric (strain, stress) points.")
            return
        res = fit_hyperelastic_test_data(
            self.model_combo.currentText(),
            list(zip(strains, stresses)),
            poissons_ratio=float(self.nu_spin.value()),
        )
        self.fitted_result = res
        coeff_str = ", ".join(f"{c:.6g}" for c in res["coeffs"])
        self.result_label.setText(f"Fitted {res['model']} (RMS={res['rms_error']:.4g} MPa): {coeff_str}")


class DerivedFieldDialog(QtWidgets.QDialog):
    """Build a custom mathematical derived field (or cylindrical CSYS stress) from cached FEA results."""

    def __init__(self, result: dict[str, Any], parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create Derived Result Field")
        self.resize(480, 260)
        self._result = result
        self.field_name: str = ""
        self.field_values: np.ndarray | None = None

        lay = QtWidgets.QFormLayout(self)
        self.name_edit = QtWidgets.QLineEdit("Custom Field")
        self.expr_edit = QtWidgets.QLineEdit("TRESCA / max(VM, 1e-6)")
        self.csys_chk = QtWidgets.QCheckBox("Rotate stress into Cylindrical CSYS (adds SR, STHETA, SZ)")
        self.min_edit = QtWidgets.QLineEdit("")
        self.max_edit = QtWidgets.QLineEdit("")
        self.status_lbl = QtWidgets.QLabel(
            "Variables: VM, SXX..SZX, S1..S3, TRESCA, HYDRO, EEQ, PEEQ, UX..UMAG, TEMP, HFLMAG, CPRESS, CSHEAR, CSLIP, x, y, z"
        )
        self.status_lbl.setWordWrap(True)

        lay.addRow("Field name:", self.name_edit)
        lay.addRow("Expression:", self.expr_edit)
        lay.addRow("", self.csys_chk)
        lay.addRow("Min clamp (optional):", self.min_edit)
        lay.addRow("Max clamp (optional):", self.max_edit)
        lay.addRow(self.status_lbl)

        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._evaluate_and_accept)
        btns.rejected.connect(self.reject)
        lay.addRow(btns)

    def _evaluate_and_accept(self) -> None:
        from pylcss.cae.solver_backends.calculix_post import compute_derived_field

        name = self.name_edit.text().strip() or "Custom Field"
        expr = self.expr_edit.text().strip()
        min_v = float(self.min_edit.text()) if self.min_edit.text().strip() else None
        max_v = float(self.max_edit.text()) if self.max_edit.text().strip() else None
        csys = {"type": "Cylindrical", "origin": (0.0, 0.0, 0.0), "axis": (0.0, 0.0, 1.0)} if self.csys_chk.isChecked() else None
        try:
            vals = compute_derived_field(self._result, expr, csys=csys, min_limit=min_v, max_limit=max_v)
        except Exception as exc:
            self.status_lbl.setText(f"Error: {exc}")
            return
        self.field_name = name
        self.field_values = vals
        self._result.setdefault("derived_fields", {})[name] = vals
        self.accept()


__all__ = [
    "DerivedFieldDialog",
    "HyperelasticFitDialog",
    "KeywordEditorDialog",
]
