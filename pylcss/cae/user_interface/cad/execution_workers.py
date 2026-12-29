# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Threads that wait for the background jobs of a topology result: CAD body, lattice, export."""

from __future__ import annotations

import logging

from PySide6 import QtCore

from pylcss.cae.background.cad_jobs import run_display_mesh, run_topology_body
from pylcss.cae.background.export_jobs import run_mesh_export, run_step_export
from pylcss.cae.background.optimization_jobs import run_lattice_generation
from pylcss.cae.background.runner import JobCancelled

logger = logging.getLogger(__name__)


class _JobThread(QtCore.QThread):
    """Calls ``work`` and then emits one of the three signals that a subclass names."""

    def work(self) -> tuple:
        """Do the job. Returns the values of the ``finished`` signal."""
        raise NotImplementedError

    def report(self, finished, failed, cancelled) -> None:
        try:
            if self.isInterruptionRequested():
                raise JobCancelled("Cancelled")
            values = self.work()
        except Exception as exc:
            if isinstance(exc, (InterruptedError, JobCancelled)) or self.isInterruptionRequested():
                cancelled.emit()
                return
            logger.exception("%s failed", type(self).__name__)
            failed.emit(str(exc))
            return
        if self.isInterruptionRequested():
            cancelled.emit()
        else:
            finished.emit(*values)


class TopOptLatticeWorker(_JobThread):
    """Create the lattice of an optimized result."""

    lattice_finished = QtCore.Signal(object)
    lattice_error = QtCore.Signal(str)
    lattice_cancelled = QtCore.Signal()
    lattice_progress = QtCore.Signal(object, object, int, int)

    def __init__(self, result, settings, parent=None):
        super().__init__(parent)
        self.result = result
        self.settings = dict(settings)

    def run(self):
        self.report(self.lattice_finished, self.lattice_error, self.lattice_cancelled)

    def work(self):
        return (run_lattice_generation(
            self.result, self.settings, progress_callback=self.lattice_progress.emit,
            cancel_callback=self.isInterruptionRequested),)


class TopOptCadDisplayWorker(_JobThread):
    """Mesh a CAD body for the view."""

    display_finished = QtCore.Signal(object)
    display_error = QtCore.Signal(str)
    display_cancelled = QtCore.Signal()
    display_progress = QtCore.Signal(object, object, int, int)

    def __init__(self, shape, *, parent=None):
        super().__init__(parent)
        self.shape = shape
        self.preview_mesh = None

    def run(self):
        self.report(self.display_finished, self.display_error, self.display_cancelled)

    def work(self):
        self.display_progress.emit(
            {"type": "topopt_progress", "status_only": True,
             "stage": "Preparing CAD display in the background"}, None, 0, 0)
        self.preview_mesh = run_display_mesh(self.shape, cancel_callback=self.isInterruptionRequested)
        return (self.preview_mesh,)


class TopOptCadPreviewWorker(_JobThread):
    """Build the CAD body of a topology result."""

    preview_finished = QtCore.Signal(object, object)
    preview_error = QtCore.Signal(str)
    preview_cancelled = QtCore.Signal()
    preview_progress = QtCore.Signal(object, object, int, int)

    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.result = dict(result)
        self.preview_mesh = None

    def run(self):
        self.report(self.preview_finished, self.preview_error, self.preview_cancelled)

    def work(self):
        shape, report, self.preview_mesh = run_topology_body(
            self.result, progress_callback=self.preview_progress.emit, cancel_callback=self.isInterruptionRequested)
        return shape, report


class TopOptMeshExportWorker(_JobThread):
    """Write a result as STL, 3MF, INP or STEP made of triangles."""

    export_finished = QtCore.Signal(object)
    export_error = QtCore.Signal(str)
    export_cancelled = QtCore.Signal()

    def __init__(self, path, *, cad_shape=None, recovered_shape=None, topology_result=None, export_format="stl",
                 parent=None):
        super().__init__(parent)
        self.path = str(path)
        self.cad_shape = cad_shape
        self.recovered_shape = recovered_shape
        self.topology_result = dict(topology_result or {})
        self.export_format = export_format

    def run(self):
        self.report(self.export_finished, self.export_error, self.export_cancelled)

    def work(self):
        return (run_mesh_export(
            self.path, self.export_format, self.topology_result, cad_shape=self.cad_shape,
            surface=self.recovered_shape, cancel_callback=self.isInterruptionRequested),)


class TopOptStepExportWorker(_JobThread):
    """Write the CAD body of a result as STEP, and build it first if that was not done yet."""

    export_finished = QtCore.Signal(str)
    export_error = QtCore.Signal(str)
    export_cancelled = QtCore.Signal()

    def __init__(self, result, path, *, cached_shape=None, parent=None):
        super().__init__(parent)
        self.result = dict(result)
        self.path = str(path)
        self.cached_shape = cached_shape
        self.reconstruction_report = None
        self.preview_mesh = None

    def run(self):
        self.report(self.export_finished, self.export_error, self.export_cancelled)

    def work(self):
        from pylcss.cae.design_studio.topology_optimization.geometry.export_formats import topopt_export_formats

        if "STEP" not in topopt_export_formats(self.result):
            raise ValueError("Export the lattice as STL or 3MF.")
        if self.cached_shape is None:
            # The CAD body stays with the result, so it is only built once.
            self.cached_shape, self.reconstruction_report, self.preview_mesh = run_topology_body(
                self.result, cancel_callback=self.isInterruptionRequested)
        run_step_export(self.cached_shape, self.path, cancel_callback=self.isInterruptionRequested)
        return (self.path,)
