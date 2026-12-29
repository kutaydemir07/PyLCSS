# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What is done with a topology or lattice result after the run: CAD body, lattice, FEA and export."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.configuration.fea_meshing import fea_mesh_options_from_node
from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import built_cad
from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import LATTICE_GEOMETRY_DEFAULTS
from pylcss.cae.design_studio.topology_optimization.verification.fea_limits import judge_fea
from pylcss.cae.user_interface.cad.execution_workers import (
    TopOptCadPreviewWorker,
    TopOptLatticeWorker,
    TopOptMeshExportWorker,
    TopOptStepExportWorker,
)
from pylcss.cae.user_interface.cad.result_fields import available_result_fields
from pylcss.cae.user_interface.cad.topopt_fea_worker import TopOptFeaWorker
from pylcss.translation import stored, tr, tr_message, tr_n
from pylcss.user_interface.common.file_saving import show_save_error


def attach_cad(result: dict[str, Any], shape, report: dict[str, Any], display_mesh) -> None:
    """Store the CAD body with its result; an FEA of an earlier geometry no longer counts."""
    result.update(cad_shape=shape, shape=shape, cad_reconstruction=report, cad_preview_mesh=display_mesh)
    result.pop("cad_error", None)
    if result.pop("validation", None):
        result["fea_analysis_status"] = "geometry_changed"
        judge_fea(result)


class TopologyJobs(QtCore.QObject):
    """Runs one job at a time in the background for the result that the workbench shows."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench)
        self._bench = workbench
        self._worker: QtCore.QThread | None = None
        self._kind = ""

    def running(self, kind: str = "") -> bool:
        """Whether a job runs, or a job of this *kind*: "cad", "lattice", "fea" or "export"."""
        return self._worker is not None and kind in {"", self._kind}

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.requestInterruption()

    # -- the shown result -----------------------------------------------------------------

    @property
    def _settings(self):
        return self._bench.study.solver

    def _result(self) -> dict[str, Any] | None:
        result = self._bench.result
        return None if result is None else result.primary

    def _show(self, result: dict[str, Any], field: str) -> None:
        """Show *result* with this field in the view, the tables and the results page."""
        result["visualization_mode"] = field
        self._settings.set_property("visualization", field)
        self._settings._last_result = result
        self._bench.show_case(self._bench.active_case)

    def _show_geometry(self, result: dict[str, Any]) -> None:
        fields = available_result_fields(result)
        self._show(result, next((field for field in ("Lattice", "Recovered Surface") if field in fields), "Density"))

    def _start(self, kind: str, worker, text: str, finished: Callable[..., str], failed: Callable[[str], None],
               signals: str, stopped: Callable[[], None] = lambda: None) -> None:
        """Run *worker*. The workers name their signals with a common prefix, such as export_finished.

        *finished* shows the outcome and returns the line for the status bar. The outcome of a job whose
        result is no longer shown is dropped.
        """
        bench, result = self._bench, self._result()
        self._worker, self._kind = worker, kind

        def end() -> bool:
            self._worker, self._kind = None, ""
            bench._clear_progress()
            bench._update_actions()
            return self._result() is result

        def on_finished(*outcome) -> None:
            if end():
                bench.statusBar().showMessage(finished(*outcome), 12000)

        def on_failed(message: str) -> None:
            if end():
                failed(message)

        def on_stopped() -> None:
            if end():
                stopped()
                bench.statusBar().showMessage(tr("Stopped."), 12000)

        queued = QtCore.Qt.QueuedConnection
        getattr(worker, f"{signals}_finished").connect(on_finished, queued)
        getattr(worker, f"{signals}_error").connect(on_failed, queued)
        getattr(worker, f"{signals}_cancelled").connect(on_stopped, queued)
        worker.finished.connect(worker.deleteLater)
        bench._set_progress(text)
        worker.start()
        bench._update_actions()

    def _report(self, title: str) -> Callable[[str], None]:
        return lambda message: QtWidgets.QMessageBox.critical(self._bench, title, tr_message(message))

    # -- jobs ---------------------------------------------------------------------------------

    def build_cad(self, then: Callable[[], None] = lambda: None) -> None:
        """Build the CAD body, then do *then*. A body that is only not drawn yet gets its display mesh."""
        result = self._result()
        body = built_cad(result)
        if body is not None:
            self._show(result, "CAD")
            self._bench.viewer._prepare_topopt_cad_display(result, body, force=True)
            return
        worker = TopOptCadPreviewWorker(result, parent=self)

        def finished(shape, report) -> str:
            attach_cad(result, shape, report, worker.preview_mesh)
            self._show(result, "CAD")
            QtCore.QTimer.singleShot(0, self, then)
            return tr("CAD body built.")

        def failed(message: str) -> None:
            result["cad_error"] = message
            result["cad_reconstruction"] = {"method": stored("The CAD body could not be built"), "failed": True,
                                            "editable": False, "error": message}
            self._show_geometry(result)
            self._report(tr("Build CAD"))(message)

        worker.preview_progress.connect(self._bench._on_progress, QtCore.Qt.QueuedConnection)
        self._start("cad", worker, tr("Building CAD"), finished, failed, "preview")

    def generate_lattice(self) -> None:
        settings = {name: self._settings.get_property(name) for name in LATTICE_GEOMETRY_DEFAULTS}
        worker = TopOptLatticeWorker(self._result(), settings, parent=self)

        def finished(output) -> str:
            results = self._bench.result.results
            results[self._bench.active_case or next(iter(results))] = output
            self._show(output, "Lattice")
            return tr("Lattice generated.")

        def progress(info, _density, _step, _total) -> None:
            self._bench._set_progress(tr_message(info.get("stage") or ""))

        worker.lattice_progress.connect(progress, QtCore.Qt.QueuedConnection)
        self._start("lattice", worker, tr("Generating lattice"), finished, self._report(tr("Generate lattice")),
                    "lattice")

    def verify(self) -> None:
        """Run a linear FEA of the result geometry; the settings need material, supports and loads."""
        result, settings = self._result(), self._settings
        options = fea_mesh_options_from_node(settings)
        quality = settings.get_property("fea_quality")
        worker = TopOptFeaWorker(
            result, settings.get_input_value("material"), settings.get_input_list("supports"),
            settings.get_input_list("loads"), quality=quality, mesh_options=options,
            load_cases=settings.get_input_value("load_cases"), parent=self)
        result.pop("fea_analysis_error", None)
        result["fea_analysis_status"] = "running"
        judge_fea(result)

        def finished(analysis) -> str:
            same = options == fea_mesh_options_from_node(settings) and quality == settings.get_property("fea_quality")
            result["validation"] = analysis
            result["fea_analysis_status"] = "completed" if same else "settings_changed"
            judge_fea(
                result, yield_strength=worker.material.get("yield_strength"),
                safety_factor=settings.get_property("validation_yield_safety_factor"),
                displacement_limit=settings.get_property("validation_displacement_limit_mm"))
            self._show(result, "FEA Lattice Von Mises Stress" if result.get("generated_lattice")
                       else "FEA Von Mises Stress")
            return tr("FEA finished.")

        def failed(message: str) -> None:
            result["fea_analysis_status"] = "failed"
            result["fea_analysis_error"] = message
            judge_fea(result)
            self._bench.show_case(self._bench.active_case)
            self._report(tr("Verify with FEA"))(message)

        def stopped() -> None:
            result["fea_analysis_status"] = "cancelled"
            judge_fea(result)
            self._bench.show_case(self._bench.active_case)

        worker.analysis_progress.connect(lambda text: self._bench._set_progress(tr_message(text)),
                                         QtCore.Qt.QueuedConnection)
        self._start("fea", worker, tr("Meshing the geometry"), finished, failed, "analysis", stopped)

    def export(self, path: str, format_name: str) -> None:
        """Save the result geometry as STEP, STL, 3MF, INP or FSTEP (a STEP solid of triangles)."""
        result = self._result()
        body = built_cad(result)
        if format_name == "STEP":
            worker = TopOptStepExportWorker(result, path, cached_shape=body, parent=self)
        else:
            surface = format_name in {"STL", "3MF"}
            worker = TopOptMeshExportWorker(
                path, export_format=format_name.lower(), topology_result=result,
                cad_shape=body if surface else None,
                recovered_shape=result.get("recovered_shape") if surface else None, parent=self)

        def finished(written) -> str:
            if format_name == "STEP":
                if worker.reconstruction_report is not None:
                    attach_cad(result, worker.cached_shape, worker.reconstruction_report, worker.preview_mesh)
                    self._bench.show_case(self._bench.active_case)
                return tr("Exported {path}", path=path)
            return _export_text(format_name, written)

        self._start("export", worker, tr("Exporting {name}", name=Path(path).name), finished,
                    lambda message: show_save_error(self._bench, path, message), "export")


def _export_text(format_name: str, written: dict[str, Any]) -> str:
    """What the file contains, and what was left out or changed for it."""
    path = written["path"]
    if format_name == "INP":
        text = (tr("Exported {path} with {count:,} beams.", count=written["elements"], path=path)
                if written["kind"] == "beam" else
                tr("Exported {path} with {count:,} shells.", count=written["elements"], path=path))
        if written["loose_pieces"]:
            text += " " + tr_n("{count} loose piece left out ({share:.2g}%).",
                               "{count} loose pieces left out ({share:.2g}%).",
                               written["loose_pieces"], share=100.0 * written["loose_share"])
        return text
    text = tr("Exported {path} with {count:,} triangles.", path=path,
              count=written["faces" if format_name == "FSTEP" else "triangles"])
    if format_name == "FSTEP" and written["deviation_mm"]:
        text += " " + tr("Reduced from {count:,} triangles. The surface moved by up to {distance:.2g} mm.",
                         count=written["source_faces"], distance=written["deviation_mm"])
    return text


__all__ = ["TopologyJobs", "attach_cad"]
