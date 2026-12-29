# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Display meshes of the CAD bodies from topology optimization, prepared in the background."""

from __future__ import annotations

import logging

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr, tr_message

logger = logging.getLogger(__name__)


def cad_body(result):
    """The CAD body of a topology result, or None."""
    shape = result.get("cad_shape")
    return result.get("shape") if shape is None else shape


def cad_display_mesh(result, shape):
    """The prepared display mesh of a CAD body, None if it is missing or belongs to another body."""
    mesh = result.get("cad_preview_mesh")
    if not isinstance(mesh, dict):
        return None
    try:
        vertices, faces = np.asarray(mesh["vertices"]), np.asarray(mesh["faces"])
        # First and last vertex, first and last triangle of each CAD face, one after the other
        ranges = np.asarray(mesh["face_ranges"])
        body = shape.val() if hasattr(shape, "val") else shape
        usable = (
            vertices.ndim == 2 and vertices.shape[1] == 3 and np.isfinite(vertices).all()
            and faces.ndim == 2 and faces.shape[1] == 3 and np.issubdtype(faces.dtype, np.integer) and len(faces)
            and faces.min() >= 0 and faces.max() < len(vertices)
            and ranges.shape == (len(body.Faces()), 4) and len(ranges)
            and np.issubdtype(ranges.dtype, np.integer)
            and (ranges[0, [0, 2]] == 0).all() and (ranges[-1, [1, 3]] == (len(vertices), len(faces))).all()
            and (ranges[:, [1, 3]] > ranges[:, [0, 2]]).all()
            and (ranges[1:, [0, 2]] == ranges[:-1, [1, 3]]).all())
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return mesh if usable else None


class PreparedDisplayMixin:
    """Prepares display meshes without stopping the window."""

    def _init_prepared_display(self):
        self._display_jobs = {}  # workers that prepare a display mesh
        self._awaited_display = None  # (result, view) to draw when its display mesh is ready

    def _wait_for_display(self, result, view):
        """Draw *view* again once the display mesh of *result* is ready."""
        self._awaited_display = result, view

    def _is_awaited(self, result):
        return self._awaited_display is not None and self._awaited_display[0] is result

    def _prepare_topopt_cad_display(self, result, shape, *, force=False):
        """Create the display mesh of a saved CAD body in the background."""
        from .execution_workers import TopOptCadDisplayWorker

        jobs, key = self._display_jobs, id(shape)
        if key in jobs or (result.get("_cad_display_error") and not force):
            return
        result.pop("_cad_display_error", None)
        worker = jobs[key] = TopOptCadDisplayWorker(shape, parent=self)

        def finish(mesh):
            if self._viewer_closed or cad_body(result) is not shape:
                return
            result["cad_preview_mesh"] = mesh
            if cad_display_mesh(result, shape) is None:
                fail(tr("The prepared CAD display mesh does not match the CAD faces."))
            elif self._is_awaited(result):
                self.render_simulation(self._awaited_display[1])
                self._show_status(tr("CAD display ready"), 12000)

        def fail(message):
            if self._viewer_closed or cad_body(result) is not shape:
                return
            result["_cad_display_error"] = str(message)
            logger.error("Could not prepare the display: %s", message)
            if self._is_awaited(result):
                self._show_status(tr("The CAD body could not be drawn. {reason}", reason=tr_message(message)), 15000)

        def forget():
            if jobs.get(key) is worker:
                del jobs[key]

        queued = QtCore.Qt.ConnectionType.QueuedConnection
        worker.display_finished.connect(finish, queued)
        worker.display_error.connect(fail, queued)
        worker.finished.connect(forget, queued)
        worker.finished.connect(worker.deleteLater)
        self._show_status(tr("Preparing the CAD display…"))
        worker.start()

    def _show_status(self, text, milliseconds=0):
        """Show a text in the status bar of the window around the view."""
        window = self.window()
        window = getattr(window, "cad_widget", window)
        if isinstance(window, QtWidgets.QMainWindow):
            window.statusBar().showMessage(text, milliseconds)
