# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What is done with a topology or lattice result after the run: CAD body, lattice, FEA and export."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.configuration.fea_meshing import fea_mesh_options_from_node
from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import built_cad
from pylcss.cae.design_studio.topology_optimization.geometry.export_formats import topopt_export_formats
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
from pylcss.cae.user_interface.lattice.results import is_lattice
from pylcss.translation import stored, tr, tr_message, tr_n
from pylcss.user_interface.common.file_saving import show_save_error

_CAD_FIELDS = ("recovery_density", "recovery_cutoff", "design_domain", "bounds", "source_cad_shape")


def can_auto_build_cad(result: Any) -> bool:
    """Whether a topology result can have its CAD body built automatically in the background."""
    if not isinstance(result, dict) or result.get("type") != "topopt_voxel":
        return False
    if is_lattice(result) or built_cad(result) is not None or result.get("_cad_cancelled"):
        return False
    if (result.get("cad_reconstruction") or {}).get("failed"):
        return False
    return "STEP" in topopt_export_formats(result) and all(result.get(key) is not None for key in _CAD_FIELDS)


def attach_cad(result: dict[str, Any], shape, report: dict[str, Any], display_mesh) -> None:
    """Store the CAD body with its result; an FEA of an earlier geometry no longer counts.

    That of a generative design stays, because its shape does not change.
    """
    result.update(cad_shape=shape, shape=shape, cad_reconstruction=report, cad_preview_mesh=display_mesh)
    result.pop("cad_error", None)
    result.pop("_cad_cancelled", None)
    if not result.get("design") and result.pop("validation", None):
        result["fea_analysis_status"] = "geometry_changed"
        judge_fea(result)


@dataclass
class _ActiveJob:
    worker: QtCore.QThread
    kind: str
    target: dict[str, Any] | None = None
    auto: bool = False
    then: Callable[[], None] = lambda: None


class TopologyJobs(QtCore.QObject):
    """Runs one job at a time in the background for the result that the workbench shows."""

    def __init__(self, workbench) -> None:
        super().__init__(workbench)
        self._bench = workbench
        self._job: _ActiveJob | None = None

    def running(self, kind: str = "") -> bool:
        """Whether a job runs, or a job of this *kind*: "cad", "lattice", "fea" or "export"."""
        return self._job is not None and kind in {"", self._job.kind}

    def blocking(self) -> bool:
        """Whether a user-requested job runs and should disable other result actions."""
        return self._job is not None and not self._job.auto

    def building_cad_for(self, result: Mapping[str, Any] | None) -> bool:
        """Whether the CAD body of *result* is currently being built."""
        return self._job is not None and self._job.kind == "cad" and self._job.target is result

    def stop(self) -> None:
        if self._job is not None:
            self._job.worker.requestInterruption()

    def cancel_background(self) -> None:
        """Stop an automatic background job at once so another action can go ahead."""
        if self._job is None or not self._job.auto:
            return
        worker = self._job.worker
        self._job = None
        from pylcss.user_interface.background_shutdown import stop_detached_workers

        stop_detached_workers([worker])
        if not self._bench._execution_is_active():
            self._bench._clear_progress()
        self._bench._update_actions()

    def _promote_cad(self, then: Callable[[], None]) -> None:
        """Turn an automatic CAD build into a foreground one and run *then* once it finishes."""
        job = self._job
        previous = job.then
        job.auto = False
        job.then = lambda: (previous(), then())
        self._bench._update_actions()

    # -- the shown result -----------------------------------------------------------------

    @property
    def _settings(self):
        return self._bench.study.solver

    def _result(self) -> dict[str, Any] | None:
        result = self._bench.result
        return None if result is None else result.case(self._bench.active_case)

    def _shows_in_3d(self, result: dict[str, Any]) -> bool:
        study = self._bench.study
        return (
            study is not None
            and self._bench.shows_page("results")
            and self._result() is result
            and (study.kind != "generative" or self._bench.design_in_view)
        )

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
               signals: str, stopped: Callable[[], None] = lambda: None, *,
               auto: bool = False, then: Callable[[], None] = lambda: None,
               target: dict[str, Any] | None = None) -> _ActiveJob:
        """Run *worker*. The workers name their signals with a common prefix, such as export_finished.

        *finished* shows the outcome and returns the line for the status bar. The outcome of a job whose
        result is no longer shown is dropped.
        """
        bench, result = self._bench, self._result()
        job = _ActiveJob(worker, kind, target if target is not None else result, auto, then)
        self._job = job

        def end() -> bool:
            if self._job is not job:
                return False
            self._job = None
            bench._clear_progress()
            bench._update_actions()
            return self._result() is result

        def on_finished(*outcome) -> None:
            if end():
                note = finished(*outcome)
                if note:
                    bench.statusBar().showMessage(note, 12000)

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
        return job

    def _report(self, title: str) -> Callable[[str], None]:
        return lambda message: QtWidgets.QMessageBox.critical(self._bench, title, tr_message(message))

    # -- jobs ---------------------------------------------------------------------------------

    def build_cad(self, then: Callable[[], None] = lambda: None, *, auto: bool = False) -> None:
        """Build the CAD body, then do *then*. A body that is only not drawn yet gets its display mesh."""
        result = self._result()
        if result is None:
            return
        body = built_cad(result)
        if body is not None:
            if not auto:
                self._show(result, "CAD")
                self._bench.viewer._prepare_topopt_cad_display(result, body, force=True)
            QtCore.QTimer.singleShot(0, self, then)
            return
        if self.building_cad_for(result):
            if not auto:
                self._promote_cad(then)
            return
        if auto and not can_auto_build_cad(result):
            return
        if self.blocking():
            return
        self.cancel_background()
        if not auto:
            result.pop("_cad_cancelled", None)
        worker = TopOptCadPreviewWorker(result, parent=self)
        job: _ActiveJob | None = None

        def finished(shape, report) -> str:
            attach_cad(result, shape, report, worker.preview_mesh)
            if not job.auto:
                self._show(result, "CAD")
            else:
                wants_cad = result.get("visualization_mode") in {None, "", "Recovered Surface", "CAD"}
                if self._shows_in_3d(result) and wants_cad:
                    self._show(result, "CAD")
                else:
                    if wants_cad:
                        result["visualization_mode"] = "CAD"
                    if self._bench.shows_page("results"):
                        self._bench.results.show_result(result, notify=False)
                        if self._bench._results_header is not None:
                            self._bench._results_header.update_summary(result)
            QtCore.QTimer.singleShot(0, self, job.then)
            return tr("CAD body built.")

        def failed(message: str) -> None:
            result["cad_error"] = message
            result["cad_reconstruction"] = {"method": stored("The CAD body could not be built"), "failed": True,
                                            "editable": False, "error": message}
            if job.auto:
                if self._bench.shows_page("results") and self._bench._results_header is not None:
                    self._bench._results_header.update_summary(result)
                self._bench.statusBar().showMessage(tr("The CAD body could not be built."), 12000)
            else:
                self._show_geometry(result)
                self._report(tr("CAD body"))(message)

        def stopped() -> None:
            if job.auto:
                result["_cad_cancelled"] = True
                if self._bench.shows_page("results") and self._bench._results_header is not None:
                    self._bench._results_header.refresh_actions()

        worker.preview_progress.connect(
            lambda *args: self._job is not None and self._job.worker is worker and self._bench._on_progress(*args),
            QtCore.Qt.QueuedConnection,
        )
        job = self._start(
            "cad", worker, tr("Building CAD"), finished, failed, "preview", stopped,
            auto=auto, then=then, target=result,
        )

    def generate_lattice(self) -> None:
        self.cancel_background()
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
        self.cancel_background()
        result, settings = self._result(), self._settings
        options = fea_mesh_options_from_node(settings)
        quality = settings.get_property("fea_quality")
        worker = TopOptFeaWorker(
            result, result.get("design_material") or settings.get_input_value("material"), settings.get_input_list("supports"),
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
            if result.get("design"):
                self._bench._design_verified(result)
            self._show(result, "FEA Lattice Von Mises Stress" if result.get("generated_lattice")
                       else "FEA Von Mises Stress")
            return tr("FEA finished.")

        def unfinished(status: str) -> None:
            result["fea_analysis_status"] = status
            judge_fea(result)
            if result.get("design"):
                result.pop("validation", None)
                self._bench._design_verified(result)
                self._show(result, "CAD")
            else:
                self._bench.show_case(self._bench.active_case)

        def failed(message: str) -> None:
            result["fea_analysis_error"] = message
            unfinished("failed")
            self._report(tr("Verify with FEA"))(message)

        def stopped() -> None:
            unfinished("cancelled")

        worker.analysis_progress.connect(lambda text: self._bench._set_progress(tr_message(text)),
                                         QtCore.Qt.QueuedConnection)
        self._start("fea", worker, tr("Meshing the geometry"), finished, failed, "analysis", stopped)

    def export(self, path: str, format_name: str) -> None:
        """Save the result geometry as STEP, STL, 3MF, INP or FSTEP (a STEP solid of triangles)."""
        result = self._result()
        if format_name == "STEP" and self.building_cad_for(result):
            self._promote_cad(lambda: self.export(path, format_name))
            return
        self.cancel_background()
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


__all__ = ["TopologyJobs", "attach_cad", "can_auto_build_cad"]
