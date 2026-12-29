# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Opens a part in FreeCAD and takes over what is saved there."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.geometry import freecad_document_path
from pylcss.cae.studies.model import Part
from pylcss.cae.studies.settings import StudyError
from pylcss.translation import tr, tr_message, tr_name

from .workers import TaskWorker


class FreeCadMixin:
    """The connection of a part to FreeCAD."""

    def open_in_freecad(self, part: Part) -> None:
        try:
            from pylcss.cae.design_studio.freecad_bridge.launcher import FreeCadLauncher, prepare_document
            from pylcss.cae.design_studio.freecad_bridge.watcher import FCStdWatcher
        except ImportError as exc:
            QtWidgets.QMessageBox.warning(self, "FreeCAD", tr("FreeCAD cannot be used: {exc}",
                                                              exc=tr_message(exc)))
            return
        path = freecad_document_path(part.geometry, part.name)
        launcher, watcher = self._freecad.get(part.name, (None, None))
        if launcher is None:
            launcher = FreeCadLauncher(parent=self)
            launcher.error_occurred.connect(lambda _p, msg: self.timeline.add_event(tr("FreeCAD: {msg}",
                msg=tr_message(msg))))
        if not launcher.is_available():
            QtWidgets.QMessageBox.information(
                self, "FreeCAD", tr("FreeCAD is not installed. Run "
                "`python scripts/install_solvers.py --only freecad`.")
            )
            return
        if watcher is None or str(watcher.fcstd_path) != str(path):
            if watcher is not None:
                watcher.stop()
            watcher = FCStdWatcher(path, parent=self)
            watcher.saved.connect(lambda _p, name=part.name: self._freecad_saved(name))
        self._freecad[part.name] = (launcher, watcher)

        if launcher.is_open(path):
            launcher.open(path, prepared=True, wait_for_started=False)
            self.statusBar().showMessage(tr("FreeCAD is already open on {name}.", name=Path(path).name))
            return

        pending = getattr(self, "_freecad_prepare_workers", None)
        if pending is None:
            pending = self._freecad_prepare_workers = {}
        key = str(Path(path).resolve())
        existing_worker = pending.get(key)
        if existing_worker is not None and existing_worker.isRunning():
            self.statusBar().showMessage(tr("Preparing {name} for FreeCAD…", name=Path(path).name))
            return

        self.statusBar().showMessage(tr("Preparing {name} for FreeCAD…", name=Path(path).name))
        prep_worker = TaskWorker(lambda p=path: prepare_document(p), self)
        pending[key] = prep_worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _ready(warning_msg):
            if pending.get(key) is prep_worker:
                pending.pop(key, None)
            if warning_msg:
                self.timeline.add_event(tr("FreeCAD: {warning_msg}", warning_msg=tr_message(warning_msg)))
            if launcher.open(path, prepared=True, wait_for_started=False):
                self.statusBar().showMessage(
                    tr("Opening {name} in FreeCAD; save there to update {name_2}.",
                       name=Path(path).name, name_2=tr_name(part.name))
                )

        def _failed(message):
            if pending.get(key) is prep_worker:
                pending.pop(key, None)
            self.timeline.add_event(tr("FreeCAD: {message}", message=tr_message(message)))
            self.statusBar().showMessage(tr("Could not prepare FreeCAD document: {message}",
                                            message=tr_message(message)), 10000)

        prep_worker.succeeded.connect(_ready, queued)
        prep_worker.failed.connect(_failed, queued)
        prep_worker.finished.connect(prep_worker.deleteLater)
        prep_worker.start()

    def _freecad_saved(self, part_name: str) -> None:
        if self.study is None:
            return
        try:
            part = self.study.part(part_name)
        except StudyError:
            return
        self.cache.clear()
        self.mark_dirty("geometry", part=part)
        self.timeline.add_event(tr("FreeCAD saved: rebuilding {part_name}", part_name=part_name))
