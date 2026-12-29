# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""FEA of a topology result, in a separate process."""

import logging

from PySide6 import QtCore

from pylcss.cae.background.optimization_jobs import run_optimized_body_analysis
from pylcss.cae.design_studio.topology_optimization.configuration.fea_meshing import (
    DEFAULT_FEA_QUALITY,
)


class TopOptFeaWorker(QtCore.QThread):
    analysis_finished = QtCore.Signal(object)
    analysis_error = QtCore.Signal(str)
    analysis_cancelled = QtCore.Signal()
    analysis_progress = QtCore.Signal(str)

    def __init__(
        self,
        result,
        material,
        supports,
        loads,
        *,
        quality=DEFAULT_FEA_QUALITY,
        mesh_options=None,
        load_cases=None,
        parent=None,
    ):
        super().__init__(parent)
        self.result = dict(result)
        self.material = dict(material or {})
        self.supports = list(supports)
        self.loads = list(loads)
        self.quality = quality
        self.mesh_options = dict(mesh_options or {})
        self.load_cases = list(load_cases or [])

    def run(self):
        try:
            # Keep mesh validation and the solver out of the GUI process.
            analysis = run_optimized_body_analysis(
                self.result,
                self.material,
                self.supports,
                self.loads,
                {'quality': self.quality, 'mesh_options': self.mesh_options, 'load_cases': self.load_cases},
                progress_callback=lambda payload, _density, _step, _total:
                    self.analysis_progress.emit(str(payload.get('stage', 'FEA'))),
                cancel_callback=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested() or analysis is None:
                self.analysis_cancelled.emit()
            else:
                self.analysis_finished.emit(analysis)
        except Exception as exc:
            if self.isInterruptionRequested():
                self.analysis_cancelled.emit()
            else:
                logging.getLogger(__name__).exception("FEA of the optimized part failed")
                self.analysis_error.emit(str(exc))
