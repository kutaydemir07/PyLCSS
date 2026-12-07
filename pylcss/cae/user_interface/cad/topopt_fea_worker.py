# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Background CalculiX analysis requested from the TopOpt inspector."""

import logging

from PySide6 import QtCore

from pylcss.cae.design_studio.topology_optimization.configuration.fea_meshing import (
    DEFAULT_FEA_QUALITY,
)

from .cad_background import run_cad_job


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
            analysis = run_cad_job(
                'fea',
                self.result,
                self.material,
                self.supports,
                self.loads,
                {'quality': self.quality, 'mesh_options': self.mesh_options, 'load_cases': self.load_cases},
                progress_callback=lambda payload, _density, _step, _total:
                    self.analysis_progress.emit(str(payload.get('stage', 'CAD FEA'))),
                cancel_callback=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested() or analysis is None:
                self.analysis_cancelled.emit()
            else:
                # Precompute the matching geometry fingerprint off the GUI thread
                # so the main-thread _finished slot and later limit edits stay instant.
                self.geometry_fingerprint_cache = None
                try:
                    if isinstance(analysis, dict) and analysis.get("source") == "topopt_lattice_fea":
                        surface = self.result.get("recovered_shape")
                        if isinstance(surface, dict):
                            from pylcss.cae.design_studio.topology_optimization.geometry.lattice_tet_mesh import (
                                lattice_surface_fingerprint,
                            )
                            self.geometry_fingerprint_cache = (
                                "lattice",
                                surface.get("vertices"),
                                surface.get("faces"),
                                lattice_surface_fingerprint(surface),
                            )
                    elif isinstance(analysis, dict) and analysis.get("source") == "topopt_cad_fea":
                        current_cad = self.result.get("cad_shape")
                        if current_cad is None:
                            current_cad = self.result.get("shape")
                        if current_cad is not None:
                            from pylcss.cae.design_studio.topology_optimization.geometry.cad_fingerprint import (
                                cad_shape_fingerprint,
                            )
                            self.geometry_fingerprint_cache = (
                                "cad",
                                current_cad,
                                cad_shape_fingerprint(current_cad),
                            )
                except Exception:
                    self.geometry_fingerprint_cache = None
                self.analysis_finished.emit(analysis)
        except Exception as exc:
            if self.isInterruptionRequested():
                self.analysis_cancelled.emit()
            else:
                logging.getLogger(__name__).exception("TopOpt FEA analysis failed")
                self.analysis_error.emit(str(exc))
