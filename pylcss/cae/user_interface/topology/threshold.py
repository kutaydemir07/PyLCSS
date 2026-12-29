# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Retained threshold of a topology result: preview in the Density view, then a new geometry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.cad.result_presentation import metric_value
from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.translation import tr


class RetainedThreshold(SectionPanel):
    """The densities from which the result geometry is made. The optimization is not repeated."""

    previewed = QtCore.Signal(float)
    applied = QtCore.Signal(float)  # 0 is automatic

    def __init__(self, result: Mapping[str, Any], densities: np.ndarray) -> None:
        """*densities* are those of the design space, in ascending order."""
        super().__init__(tr("Retained threshold"))
        self._densities = densities
        self._solved = result.get("solver_result") is not None
        self._busy = False
        percent = round(100 * float(result["density_cutoff"]))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(1, 95)
        self.slider.setValue(round(100 * float(result.get("_density_preview_cutoff", percent / 100))))
        self.slider.setAccessibleName(tr("Retained threshold"))
        self.text = QtWidgets.QLabel()
        self.text.setWordWrap(True)
        self.automatic = QtWidgets.QCheckBox(tr("Automatic"))
        self.automatic.setChecked(bool(result.get("automatic_threshold")))
        self.automatic.setToolTip(tr("The result geometry gets the volume of the optimized densities."))
        self.apply = QtWidgets.QPushButton(tr("Apply"))
        self._current = 0 if self.automatic.isChecked() else percent
        # One preview for a quick movement of the slider.
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(100)
        self._timer.timeout.connect(lambda: self.previewed.emit(self.slider.value() / 100))

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.automatic)
        row.addStretch(1)
        row.addWidget(self.apply)
        self.body_layout.addWidget(self.slider)
        self.body_layout.addWidget(self.text)
        self.body_layout.addLayout(row)
        self.slider.valueChanged.connect(self._moved)
        self.automatic.toggled.connect(self._refresh)
        self.apply.clicked.connect(lambda: self.applied.emit(self._chosen() / 100))
        self._show_share()
        self._refresh()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._refresh()

    def _chosen(self) -> int:
        """The threshold in percent; 0 is automatic."""
        return 0 if self.automatic.isChecked() else self.slider.value()

    def _moved(self, _percent: int) -> None:
        self.automatic.setChecked(False)
        self._show_share()
        self._refresh()
        if not self._timer.isActive():
            self._timer.start()

    def _show_share(self) -> None:
        cutoff = self.slider.value() / 100
        kept = self._densities.size - np.searchsorted(self._densities, self._densities.dtype.type(cutoff))
        self.text.setText(tr("{threshold:.2f}, keeps {share} of the design space", threshold=cutoff,
                             share=metric_value(kept / self._densities.size, "%", 100.0)))

    def _refresh(self, *_args) -> None:
        self.apply.setEnabled(not self._busy and self._solved and self._chosen() != self._current)
        self.apply.setToolTip(
            tr("Rebuilds the result geometry. A CAD body and an FEA of the current geometry are discarded.")
            if self._solved else tr("Run the study again to change the threshold of this result."))


__all__ = ["RetainedThreshold"]
