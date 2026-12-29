# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What can be done with a topology or lattice result."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import built_cad
from pylcss.cae.studies.runner import prepare_density_settings
from pylcss.cae.studies.study_result import StudyResult
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.user_interface.lattice.results import is_lattice
from pylcss.translation import tr, tr_message

from .workers import StudyRunWorker


class TopologyMixin:
    """Views, thresholds, CAD body and export of a topology result."""

    def run_topology_job(self, kind: str) -> None:
        """Start a job on the shown result: "cad", "lattice", "fea" or "export"."""
        if self.study is None or self.study.kind not in {"topopt", "lattice"} or self.result is None:
            return
        if self._execution_is_active() or self.topology_jobs.running():
            return
        if kind == "cad":
            self.topology_jobs.build_cad()
        elif kind == "lattice":
            self.topology_jobs.generate_lattice()
        elif kind == "export":
            self._export_result_geometry()
        elif kind == "fea":
            self._verify_result()

    def _verify_result(self) -> None:
        """Run the FEA. It needs the CAD body, and a reopened result the material, supports and loads."""
        result = self.result.primary
        if not is_lattice(result) and built_cad(result) is None:
            self.topology_jobs.build_cad(then=self._verify_result)
            return
        if self.design_domain() is None:
            self.build_geometry(then=self._verify_result)
            return
        try:
            prepare_density_settings(self.study, self.cache)
        except StudyError as exc:
            QtWidgets.QMessageBox.warning(self, tr("Verify with FEA"), tr_message(exc))
            return
        self.topology_jobs.verify()

    def _export_result_geometry(self) -> None:
        """Save the result geometry in one of the formats that it has."""
        from pylcss.cae.design_studio.topology_optimization.geometry.export_formats import topopt_export_formats

        settings = self.study.solver
        formats = topopt_export_formats(self.result.primary)
        if not formats:
            return
        filters = {"STEP": tr("STEP files (*.step *.stp)"), "STL": tr("STL files (*.stl)"), "3MF": tr("3MF files (*.3mf)"),
                   "INP": tr("CalculiX beam or shell mesh (*.inp)"),
                   "FSTEP": tr("STEP solid of triangles (*.step *.stp)")}
        suffixes = {"STEP": (".step", ".stp"), "STL": (".stl",), "3MF": (".3mf",), "INP": (".inp",),
                    "FSTEP": (".step", ".stp")}
        last = str(settings.get_property("cad_export_format")).upper()
        current = last if last in formats else formats[0]
        name = Path(str(settings.get_property("cad_export_filename") or self.study.name)).with_suffix(suffixes[current][0])
        ordered = [current, *(fmt for fmt in formats if fmt != current)]
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export geometry"), str(name), ";;".join(filters[fmt] for fmt in ordered), filters[current],
        )
        if not path:
            return
        fmt = next((f for f in formats if path.lower().endswith(suffixes[f])), None)
        if fmt is None:
            fmt = next((f for f in formats if filters[f] == chosen), current)
            path += suffixes[fmt][0]
        settings.set_property("cad_export_format", fmt)
        settings.set_property("cad_export_filename", path)
        self._set_modified()
        self.topology_jobs.export(path, fmt)

    def apply_retained_threshold(self, cutoff: float) -> None:
        """Rebuild the result geometry at *cutoff* from the solved densities; 0 is automatic.

        The optimization is not repeated. Built CAD and FEA verification
        belong to the old geometry and go with the result it replaces.
        """
        study = self.study
        if study is None or study.kind != "topopt" or self.result is None:
            return
        if self._execution_is_active() or self.topology_jobs.running():
            return
        solved = (self.result.primary or {}).get("solver_result")
        if solved is None:
            return
        if self._task is not None or self._task_queue:
            self.statusBar().showMessage(tr("Wait for the geometry preparation to finish."), 8000)
            return
        study.solver.set_property("density_cutoff", float(cutoff))
        self._set_modified()
        solve_time = self.result.elapsed_s
        worker = StudyRunWorker(study, self.cache, self, solved_result=solved)
        self.worker = worker
        worker.progress.connect(self._on_progress, QtCore.Qt.QueuedConnection)
        worker.succeeded.connect(
            lambda result: self._on_threshold_applied(result, solve_time), QtCore.Qt.QueuedConnection
        )
        worker.failed.connect(self._on_failed, QtCore.Qt.QueuedConnection)
        worker.cancelled.connect(self._on_cancelled, QtCore.Qt.QueuedConnection)
        worker.finished.connect(self._on_worker_finished, QtCore.Qt.QueuedConnection)
        self._set_progress(tr("Rebuilding the result geometry"))
        worker.start()
        self._update_actions()

    def _on_threshold_applied(self, result: StudyResult, solve_time: float) -> None:
        rebuild_time = result.elapsed_s
        # The page reports the solve this geometry comes from.
        result.elapsed_s = solve_time
        self._on_succeeded(
            result, tr("Result geometry rebuilt at retained threshold {cutoff:.2f} in {rebuild_time:.1f} s.",
                       cutoff=result.primary["density_cutoff"], rebuild_time=rebuild_time)
        )

    def preview_topology_density(self, cutoff: float) -> None:
        if self.study is None or self.study.kind != "topopt" or self.result is None:
            return
        payload = self.result.case(self.active_case)
        if payload is not None:
            payload["_density_preview_cutoff"] = cutoff
            payload["visualization_mode"] = "Density"
            self._last_render_data = payload
            self._render_object(payload)
            # Update the field list without the result_received signal, which would build all tables again.
            self.results.show_result(payload, notify=False)

    def show_optimization_stress(self, baseline: bool) -> None:
        """Switch between the baseline and selected design on one stress scale."""
        payload = self.result.case(self.active_case) if self.result else None
        reference = (payload or {}).get("_baseline_contour")
        if not reference or reference.get("stress") is None:
            return
        maximum = max(float(np.nanmax(reference["stress"])), float(np.nanmax(payload["stress"])), 1e-12)
        comparison = dict(reference if baseline else payload)
        comparison.update(
            type="fea", visualization_mode="Von Mises Stress", deformation_scale=0.0,
            _scale_choice="Undeformed", _scalar_range=(0.0, maximum),
        )
        self._render_object(comparison)
        label = tr("Baseline stress") if baseline else tr("Selected design stress")
        self.statusBar().showMessage(tr("{label}, undeformed, 0 to {maximum:.4g} MPa",
                                        label=label, maximum=maximum))

    def show_case(self, case: str | None = None, *, render_viewer: bool = True) -> None:
        result = self.result
        if result is None:
            return
        payload = result.case(case) if case else result.primary
        if payload is None:
            return
        self.active_case = case or next(iter(result.results))
        if self._session is not None:
            self._session.last_case = self.active_case
        study = self.study
        if study.uses_calculix and not study.solver.is_modal:
            from pylcss.cae.user_interface.cad.result_fields import available_result_fields

            payload["calculated_fields"] = study.info.get("calculated_fields") or {}
            # The field that the user looks at stays in the next load case and after the next run.
            chosen = self._session.shown_field if self._session else ""
            if chosen in available_result_fields(payload):
                payload["visualization_mode"] = chosen
        self._last_render_data = payload
        if render_viewer:
            self._render_object(payload, part_name=None)
        self.results.setVisible(True)
        self.results.show_result(payload)
        if self._results_header is not None:
            self._results_header.update_summary(payload)
