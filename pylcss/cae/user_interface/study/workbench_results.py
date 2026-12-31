# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The shown result: fields, crash filters, files and the report."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.model import Study
from pylcss.cae.studies.study_result import StudyResult
from pylcss.translation import stored, tr, tr_message
from pylcss.user_interface.common.file_saving import say_saved, show_save_error

from .entries import flush_pending_edits
from .page_base import Page
from .workers import TaskWorker

logger = logging.getLogger(__name__)


class ResultsMixin:
    """Keeps the views of a result in line and writes it to files."""

    def _on_viewer_result_field_changed(self, field_name, *, notify: bool = True) -> None:
        result = self._last_render_data
        if not isinstance(result, dict):
            return
        from pylcss.cae.user_interface.cad.result_fields import activate_modal_mode

        activate_modal_mode(result, str(field_name))
        result["visualization_mode"] = str(field_name)
        if self._session is not None:
            self._session.shown_field = str(field_name)
        try:
            if notify:
                self.results.show_result(result)
            else:
                self.results.show_result(result, notify=False)
            if self._results_header is not None:
                self._results_header.update_summary(result)
        except Exception:
            logger.debug("Could not update the result summary.", exc_info=True)

    def edit_calculated_fields(self) -> None:
        """Let the user define a field with an expression, and show it. The study keeps the expressions."""
        payload, study = self._last_render_data, self.study
        if study is None or not isinstance(payload, dict):
            return
        from pylcss.cae.user_interface.cad.result_fields import available_result_fields

        from .calculated_field_dialog import CalculatedFieldDialog

        dialog = CalculatedFieldDialog(payload, available_result_fields(payload), self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        study.info["calculated_fields"] = payload["calculated_fields"] = dialog.fields
        self._set_modified()
        if dialog.shown:
            payload["visualization_mode"] = dialog.shown
            self.hide_result_tables()
        self._render_object(payload, part_name=None)
        self.results.show_result(payload)

    def _seek_crash_time(self, time_ms: float) -> None:
        payload = self._last_render_data
        if isinstance(payload, dict) and payload.get("frames"):
            if not self.viewer.has_crash_playback(payload):
                self.viewer.start_crash_playback(payload)
            self.viewer.seek_crash_time(time_ms)

    @staticmethod
    def _apply_crash_filters(study: Study, result: StudyResult) -> bool:
        from pylcss.cae.crash.evaluation import refilter_crash_result
        acceleration_cfc, force_cfc = study.solver.filter_class("acceleration"), study.solver.filter_class("force")
        changed = False
        for payload in result.results.values():
            changed |= refilter_crash_result(
                payload, acceleration_cfc=acceleration_cfc, force_cfc=force_cfc
            )
        if changed:
            result.warnings = [str(w) for p in result.results.values() for w in p.get("warnings") or []]
        return changed

    def refilter_crash_results(self) -> None:
        """Process the crash result again with the CFC classes set on the Results page."""
        study, result = self.study, self.result
        if study is None or study.kind != "crash" or result is None:
            return
        self._set_modified()
        try:
            changed = self._apply_crash_filters(study, result)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, tr("Filter crash histories"), tr_message(exc))
            return
        if not changed:
            return
        self.timeline.add_event(tr("Crash histories filtered: force {get_property}, "
                                "acceleration {get_property_2}",
                                   get_property=study.solver.get_property('force_cfc'), get_property_2=study.solver.get_property('acceleration_cfc')))

        def rebuild() -> None:
            # The page that sent the change is replaced once its signal returns.
            if self.result is result:
                self._show_results_column()
                self._refresh_outline_labels()

        QtCore.QTimer.singleShot(0, rebuild)

    def confirm_verification_scopes(self) -> None:
        study = self.study
        if study is None or self._execution_is_active():
            return
        verification = study.info.get("optimization_verification")
        if not verification:
            return
        flush_pending_edits(self)
        if issues := study.issues():
            QtWidgets.QMessageBox.warning(self, tr("Verification selections"), "\n".join(map(tr_message, issues)))
            return
        from pylcss.cae.studies.shape_optimization import export_verification_signature

        model_signature = export_verification_signature(study)
        if model_signature != verification.get("model_signature"):
            QtWidgets.QMessageBox.warning(
                self, tr("Verification selections"),
                tr("The geometry, materials, loads and analysis settings must match the study the "
                   "design was exported from."),
            )
            return
        verification["setup_signature"] = export_verification_signature(study, include_scopes=True)
        verification["manual_scope_review"] = False
        if self._session and self._session.verification_report is not None:
            report = self._session.verification_report
            report.clear()
            report.update(status=stored("Not verified yet"), study=study.name)
        self.mark_dirty("solver")
        self.refresh_current_page()

    def result_to_export(self) -> dict | None:
        """The result of the chosen load case, whether or not it is on screen."""
        payload = None
        if self.result is not None:
            payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        if not isinstance(payload, dict):
            payload = self._last_render_data
        return payload if self.study is not None and isinstance(payload, dict) and payload else None

    def export_results(self) -> None:
        if self.study is not None and self.study.kind == "cfd":
            self.export_flow_field()
        else:
            self._export_simulation_results()

    def _export_simulation_results(self) -> None:
        payload = self.result_to_export()
        if payload is None:
            self.statusBar().showMessage(tr("Run the study first."), 8000)
            return
        active_export = getattr(self, "_result_export_worker", None)
        if active_export is not None and active_export.isRunning():
            self.statusBar().showMessage(tr("An export is already running."))
            return
        from .result_export import simulation_export_payload, validate_exportable_result

        try:
            validate_exportable_result(payload)
        except (ValueError, TypeError) as exc:
            QtWidgets.QMessageBox.warning(self, tr("Export results"), tr_message(exc))
            return

        has_multi_case = (
            self.active_case
            and self.result is not None
            and len(self.result.results) > 1
        )
        name = self.study.name + (f" {self.active_case}" if has_multi_case else "")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_") or "results"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export results"), f"{safe}.json", tr("JSON files (*.json);;HDF5 files (*.h5)")
        )
        if not path:
            return
        is_h5 = path.lower().endswith(".h5")
        if not is_h5 and not path.lower().endswith(".json"):
            path += ".json"

        payload_snapshot = dict(payload)
        self.statusBar().showMessage(tr("Exporting {name}…", name=Path(path).name))

        def _do_export() -> str:
            from pylcss.io_manager.data_io import DataExporter

            json_payload, datasets, metadata = simulation_export_payload(
                name, payload_snapshot, include_json=not is_h5
            )
            if is_h5:
                attrs = {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}
                for key, value in json_payload.get("summary", {}).items():
                    attrs[f"summary_{key}"] = value
                DataExporter.to_hdf5(path, datasets, attrs=attrs)
            else:
                DataExporter.to_json(path, json_payload)
            return path

        worker = TaskWorker(_do_export, self)
        self._result_export_worker = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _done(out_path: str) -> None:
            if self._result_export_worker is worker:
                self._result_export_worker = None
            say_saved(self, out_path)

        def _failed(message: str) -> None:
            if self._result_export_worker is worker:
                self._result_export_worker = None
            show_save_error(self, path, message)

        worker.succeeded.connect(_done, queued)
        worker.failed.connect(_failed, queued)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _hides_symbols_on_results(self) -> bool:
        """Whether the edges and the symbols of supports and loads start switched off on a result of this study."""
        return self.study.uses_calculix or self.study.kind == "generative"

    @contextmanager
    def _result_in_view(self, payload: dict):
        """Draw the result while its pictures are taken, whatever the open step shows before and after."""
        viewer = self.viewer
        if viewer.shows_result():
            yield
            return
        drawn, part_name = self._last_rendered_geom, self._displayed_part_name
        viewer.set_fea_result_display(self._hides_symbols_on_results())
        if payload.get("type") == "cfd":
            viewer.show_flow(self.flow_scene_of(payload))
        else:
            self._render_object(payload)
        try:
            yield
        finally:
            viewer.set_fea_result_display(False)
            viewer.clear()
            self._render_object(drawn, part_name=part_name)
            page = self.page_scroll.widget()
            if isinstance(page, Page):
                page.geometry_shown()  # draws the non-design layers

    def export_report_pdf(self) -> None:
        """Export the PDF report."""
        payload = self.result_to_export()
        if payload is None:
            self.statusBar().showMessage(tr("Run the study first."), 8000)
            return
        active_export = getattr(self, "_pdf_report_worker", None)
        if active_export is not None and active_export.isRunning():
            self.statusBar().showMessage(tr("A report is already being written."))
            return

        from pylcss.cae.user_interface.generative.report import designs_picture
        from pylcss.user_interface.report import ask_pdf_path, save_pdf

        from .report_export import build_report, capture_viewer_snapshots, reported_increment

        several = self.active_case and self.result is not None and len(self.result.results) > 1
        name = f"{self.study.name} {self.active_case}" if several else self.study.name
        path = ask_pdf_path(self, tr("{name} report", name=name))
        if path is None:
            return
        study, result, payload = self.study, self.result, reported_increment(payload, self.viewer)
        probe = self.viewer.probe_reading()
        self.statusBar().showMessage(tr("Writing {name}…", name=path.name))
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            with self._result_in_view(payload):
                snapshots = capture_viewer_snapshots(self.viewer, payload)
            designs = designs_picture(result.results, payload["bounds"]) if payload.get("design") else []
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        worker = TaskWorker(
            lambda: build_report(study, payload, study_result=result, probe=probe, snapshots=snapshots, designs=designs),
            self,
        )
        self._pdf_report_worker = worker
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def _finished() -> None:
            if self._pdf_report_worker is worker:
                self._pdf_report_worker = None
            self.statusBar().clearMessage()

        def _done(report) -> None:
            _finished()
            save_pdf(self, path, report)

        def _failed(message: str) -> None:
            _finished()
            show_save_error(self, path, message)

        worker.succeeded.connect(_done, queued)
        worker.failed.connect(_failed, queued)
        worker.finished.connect(worker.deleteLater)
        worker.start()
