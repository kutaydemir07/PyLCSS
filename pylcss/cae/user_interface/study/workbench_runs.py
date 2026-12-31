# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Runs the shown study in the background."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.model import Study
from pylcss.cae.studies.project import derive_study
from pylcss.cae.studies.runner import run_study
from pylcss.cae.studies.study_result import StudyResult
from pylcss.translation import stored, tr, tr_message, tr_name
from pylcss.user_interface.common.language import dotted

from .entries import flush_pending_edits
from .workers import StudyRunWorker


class RunsMixin:
    """Starts, watches and stops the run of a study."""

    def _execution_is_active(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_actions(self) -> None:
        self._update_history_actions()
        running = self._execution_is_active()
        sub_running = self.topology_jobs.running()
        sub_blocking = self.topology_jobs.blocking()
        task_running = self._task is not None and self._task.isRunning()
        has_study = self.study is not None
        is_lattice = has_study and self.study.kind == "lattice"
        self.run_action.setText(tr("Generate lattice") if is_lattice else tr("Run study"))
        self.run_action.setEnabled(has_study and not running and not sub_blocking)
        self.stop_action.setEnabled(running or sub_running or task_running)
        # The Results step says while the study runs.
        QtCore.QTimer.singleShot(0, self, self._refresh_outline_labels)
        if self._results_header is not None and self.editor_stack.currentWidget() is self.results_scroll and has_study:
            self._results_header.refresh_actions()

    def run_study(self) -> None:
        study = self.study
        if study is None or self._execution_is_active():
            return
        self._end_condition_placement()
        if notice := flush_pending_edits(self):
            # The number being edited was refused or changed; let the user look at it first.
            self.statusBar().showMessage(tr("Study not started.") + f" {tr_message(notice)}")
            return
        issues = self.study_issues()
        if issue := study.solver_issue():
            issues.append(issue)
        if issues:
            self._show_setup_issues()
            return
        if self._task is not None or self._task_queue:
            # Start when the parts are built; see _next_task.
            self._run_when_idle = True
            self.statusBar().showMessage(tr("The study starts when the geometry is ready…"))
            return
        self._end_pick_session()
        self.topology_jobs.cancel_background()
        if study.kind == "crash" and self.result is not None:
            self.viewer.stop_crash_playback()
            self.results.clear_results()
            self.viewer.set_hidden_result_parts((), rerender=False)
        self.result = None
        self.active_case = None
        self.live_run = None
        self._last_render_data = None
        self._running_designs = None
        if study.kind == "cfd":
            self._flow_setup_changed("run")
            if isinstance(self._last_rendered_geom, dict):  # the flow of the last run
                self._render_geometry_parts(self._visible_geometry_parts())
        if study.kind in {"topopt", "generative", "lattice"}:
            study.solver._last_result = None
        worker = StudyRunWorker(study, self.cache, self)
        self.worker = worker
        self._connect_study_worker(worker, self._on_succeeded)
        progress = tr("Generating lattice") if study.kind == "lattice" else tr(study.title)
        self._set_progress(progress)
        self.statusBar().showMessage(f"{progress}…")
        self.timeline.add_event(tr("Run {title}: {name}", title=tr(study.title), name=tr_name(study.name)))
        worker.start()
        self._update_actions()

    def _show_setup_issues(self) -> None:
        """Open the page that lists what is missing, each a click away."""
        self._select(("study", None))
        self.statusBar().showMessage(tr("Fix the listed problems first."))

    def write_input_file(self) -> None:
        """Write the solver input of the FEA, crash or CFD study without solving."""
        study = self.study
        if study is None or study.kind not in {"fea", "crash", "cfd"} or self._execution_is_active():
            return
        flush_pending_edits(self)
        if self.study_issues():
            self._show_setup_issues()
            return
        if self._task is not None or self._task_queue:
            self.statusBar().showMessage(tr("Wait for the geometry preparation to finish."), 8000)
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, tr("Write input file"), str(study.project_dir or Path.home())
        )
        if not folder:
            return
        worker = StudyRunWorker(study, self.cache, self, input_file_dir=folder)
        self.worker = worker
        self._connect_study_worker(worker, self._on_input_written)
        self._set_progress(tr("Writing input file"))
        self.statusBar().showMessage(tr("Writing input file…"))
        worker.start()
        self._update_actions()

    def _connect_study_worker(self, worker, succeeded) -> None:
        generation = self._study_generation
        queued = QtCore.Qt.ConnectionType.QueuedConnection

        def guarded(callback):
            def deliver(*args):
                if self.worker is worker and generation == self._study_generation:
                    callback(*args)
            return deliver

        worker.progress.connect(guarded(self._on_progress), queued)
        worker.succeeded.connect(guarded(succeeded), queued)
        worker.failed.connect(guarded(self._on_failed), queued)
        worker.cancelled.connect(guarded(self._on_cancelled), queued)
        worker.finished.connect(lambda: self._on_worker_finished(worker), queued)

    def check_calculix_model(self) -> None:
        """Check each load case using CalculiX's no-analysis procedure."""
        study = self.study
        if study is None or self._execution_is_active():
            return
        flush_pending_edits(self)
        from pylcss.cae.solver_backends.calculix import check_calculix_deck

        model = Study.from_dict(study.to_dict(), study.project_dir)
        if model.kind != "fea":
            model, _ = derive_study(model, "fea")
        cache = self.cache.fork()

        def prepare():
            cancelled = QtCore.QThread.currentThread().isInterruptionRequested
            with TemporaryDirectory(prefix="pylcss-data-check-") as folder:
                prepared = run_study(model, cache=cache, input_file_dir=folder, cancel_callback=cancelled)
                return {
                    name: check_calculix_deck(
                        Path(payload.get("input_file") or payload["input_deck"]),
                        executable=payload.get("solver_executable"),
                        timeout_s=min(120.0, float(model.solver.get_property("external_timeout_s"))),
                        cancel_callback=cancelled,
                    )
                    for name, payload in prepared.results.items()
                }

        def show(reports):
            dialog = QtWidgets.QMessageBox(self)
            dialog.setWindowTitle(tr("CalculiX model check"))
            summary = [
                dotted(tr_name(name), tr("Passed") if item["passed"] else tr("Check the messages"))
                for name, item in reports.items()
            ]
            dialog.setText("\n".join(summary))
            dialog.setDetailedText("\n\n".join(f"{name}\n{item['log']}" for name, item in reports.items()))
            self.timeline.add_event(dotted(tr("Model check"), *(
                f"{tr_name(name)}: " + (tr("passed") if item["passed"] else tr("messages"))
                for name, item in reports.items())))
            dialog.exec()

        self._run_task(prepare, show, tr("Checking the CalculiX model"))

    def show_job_monitor(self) -> None:
        """Show the progress of the run, and the messages of the solver after each load case."""
        monitor = QtWidgets.QDialog(self)
        monitor.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        monitor.setWindowTitle(tr("CAE job monitor"))
        monitor.resize(680, 460)
        layout = QtWidgets.QVBoxLayout(monitor)
        status = QtWidgets.QLabel()
        layout.addWidget(status)
        output = QtWidgets.QPlainTextEdit(readOnly=True)
        layout.addWidget(output)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(monitor.close)
        layout.addWidget(close)

        def refresh():
            if self._execution_is_active() or self._task is not None:
                state = self._progress_text
            else:
                state = tr("Complete") if self.result else tr("Idle")
            status.setText(dotted(self.study.name, state) if self.study else state)
            lines = self.timeline.events()
            if self.result:
                for case, payload in self.result.results.items():
                    if payload.get("is_envelope"):
                        continue
                    diagnostics = [*payload.get("warnings", ())]
                    if payload.get("solver_log"):
                        diagnostics.append(str(payload["solver_log"]))
                    if diagnostics:
                        lines.extend(("", case, *diagnostics))
            text = "\n".join(lines)
            if output.toPlainText() != text:
                output.setPlainText(text)
                output.verticalScrollBar().setValue(output.verticalScrollBar().maximum())

        timer = QtCore.QTimer(monitor)
        timer.timeout.connect(refresh)
        timer.start(500)
        refresh()
        monitor.show()

    def preview_connections(self) -> None:
        if self.study is None or self._execution_is_active():
            return
        flush_pending_edits(self)
        source = self.study
        model = Study.from_dict(source.to_dict(), source.project_dir)
        if model.kind != "fea":
            model, _ = derive_study(model, "fea")
        cache = self.cache

        def prepare():
            with TemporaryDirectory(prefix="pylcss_connections_") as folder:
                result = run_study(model, cache=cache, input_file_dir=folder)
                return (result.primary or {}).get("connections") or []

        def show(connections):
            dialog = QtWidgets.QMessageBox(self)
            dialog.setWindowTitle(tr("Assembly connections"))
            dialog.setText(tr("Interfaces found in the CalculiX model."))
            if connections:
                descriptions = [
                    f"{tr_name(pair['component_a'])} ↔ {tr_name(pair['component_b'])}: {tr_message(pair['label'])}\n"
                    + tr("Largest gap {gap:.3g} mm, largest overlap {overlap:.3g} mm",
                         gap=pair["largest_gap_mm"], overlap=pair["largest_overlap_mm"])
                    for pair in connections]
                dialog.setInformativeText("\n\n".join(descriptions))
            else:
                dialog.setInformativeText(tr("No interfaces in this model."))
            dialog.exec()

        self._run_task(prepare, show, tr("Preparing assembly connections"))

    def _on_input_written(self, result) -> None:
        files = []
        for payload in result.results.values():
            if payload.get("type") == "cfd":
                files.append(str(payload["work_dir"]))
                continue
            for key in ("input_file", "engine_file"):
                if payload.get(key):
                    files.append(str(payload[key]))
        message = tr("Exported {path}", path=", ".join(files)) if files else tr("No input file was written.")
        self.timeline.add_event(message)
        self.statusBar().showMessage(message, 10000)

    def stop_study(self) -> None:
        self._run_when_idle = False
        stopped_any = False
        message = tr("Stopping…")
        if self._execution_is_active():
            if self.worker.finish_early():
                message = (tr("Ending the run and keeping its result. Press Stop again to discard it.")
                           if self.study.kind == "cfd" else
                           tr("Stopping and keeping the finished designs. Press Stop again to discard them.")
                           if self.study.kind == "generative" else
                           tr("Stopping and keeping the last design. Press Stop again to discard it.")
                           if self.study.kind == "topopt" else
                           tr("Stopping and keeping the best design. Press Stop again to discard it."))
            stopped_any = True
        if self.topology_jobs.running():
            self.topology_jobs.stop()
            stopped_any = True
        if self._task is not None and self._task.isRunning():
            self._task.requestInterruption()
            self._task_queue.clear()
            stopped_any = True
        if stopped_any:
            self.statusBar().showMessage(tr_message(message))

    def _stop_running_study(self) -> None:
        """Stop the running study at once so another action can go ahead.

        Its thread ends in the background; its late results are discarded.
        """
        self._run_when_idle = False
        self.topology_jobs.cancel_background()
        worker = self.worker
        if worker is None:
            return
        self.worker = None
        if not worker.isRunning():
            worker.deleteLater()
            return
        from pylcss.user_interface.background_shutdown import stop_detached_workers

        stop_detached_workers([worker])
        self._end_live_run()
        self._clear_progress()
        self._update_actions()
        message = tr("{title} stopped.", title=tr(self.study.title)) if self.study is not None else tr("Study stopped.")
        self.statusBar().showMessage(tr_message(message), 8000)
        self.timeline.add_event(tr_message(message))

    def _on_worker_finished(self, worker) -> None:
        if self.worker is not worker:
            return
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self._end_live_run()
        self._clear_progress()
        self._update_actions()
        self._prepare_solver()
        self._maybe_auto_build_cad()
        QtCore.QTimer.singleShot(0, self, self._next_task)

    def _end_live_run(self) -> None:
        shown, self.live_run = self.live_run is not None, None
        self._running_designs = None
        self._hide_run_charts()
        if shown and self.result is None and self._current_key == ("results", None):
            self.refresh_current_page()

    def _follow_run(self, run) -> None:
        """Show on the Results page what a running optimization has found, or how far a flow has settled."""
        started, self.live_run = self.live_run is None, run
        if started:
            self._current_key = ("results", None)
            self.refresh_outline()
        elif self._current_key == ("results", None) and self._results_header is not None:
            self._results_header.show_run(run)

    def _show_best_design(self, info) -> None:
        """Show the trials so far, and the best design when it changes."""
        run, previous = info["shape_opt"], self.live_run
        self._follow_run(run)
        shows_best = previous is not None and previous["selected_evaluation"] == run["selected_evaluation"]
        if self._current_key == ("results", None) and not shows_best:
            self._render_object({
                **info, "visualization_mode": "Von Mises Stress", "deformation_scale": 0.0, "_preview": True})

    def _on_progress(self, info, density, step, total) -> None:
        if isinstance(info, dict) and info.get("shape_opt"):
            self._show_best_design(info)
            return
        if isinstance(info, dict) and info.get("designs"):
            self._follow_designs(info, step, total)
            return
        if isinstance(info, dict) and info.get("status_only"):
            stage = str(info.get("stage") or "").strip()
            if flow := info.get("flow"):
                steady = flow["steady"]
                self._set_progress(tr_message(stage), int(flow["now"] if steady else 1000 * flow["now"] / flow["end"]),
                                   int(flow["end"]) if steady else 1000)
                self._show_run_charts(flow)
                self._follow_run(flow)
                return
            if stage:
                text = tr_message(stage)
                if info.get("cells"):
                    text = dotted(text, tr("{count:,} cells", count=info["cells"]))
                self._set_progress(text, step, total if total > 0 else None)
                return
            self._set_progress(tr("Iteration {step} of {total}", step=step + 1, total=total), step + 1, total)
            if info.get("topology_run"):
                self._follow_run(info["topology_run"])
            return
        self.viewer.render_simulation(info)

    def _on_succeeded(self, result: StudyResult, message: str | None = None) -> None:
        study = self.study
        verification = (result.primary or {}).get("cad_verification")
        previous_verification = self._session.verification_report if self._session else None
        if verification is not None and previous_verification is not None:
            previous_verification.clear()
            previous_verification.update(verification, study=study.name, elapsed_s=result.elapsed_s)
        self.result = result
        self.active_case = next(iter(result.results), None)
        if self._session is not None:
            self._session.solved(result, self.active_case)
        self._set_modified()
        message = message or (
            tr("Lattice generated in {elapsed_s:.1f} s.", elapsed_s=result.elapsed_s)
            if study.kind == "lattice" else tr("{title} finished in {elapsed_s:.1f} s.",
                                               title=tr(study.title), elapsed_s=result.elapsed_s)
        )
        if study.kind == "generative":
            message = self._designs_message(result.elapsed_s)
        elif (result.primary or {}).get("stopped"):
            message = tr("{study} stopped after {count} iterations. Showing the last design.",
                         study=tr(study.title), count=result.primary["iterations"])
        if verification is not None:
            message += " " + tr("STEP verification: {status}.", status=tr_message(verification["status"]))
        self.statusBar().showMessage(tr_message(message), 15000)
        self.timeline.add_event(tr_message(message))
        self.results.setVisible(study.kind != "cfd")
        self._current_key = ("results", None)
        self.refresh_outline()

    def _on_failed(self, message: str) -> None:
        if self._session and self._session.verification_report is not None:
            self._session.verification_report.update(status=stored("Reanalysis failed"), error=message)
        self.statusBar().showMessage(tr("Study failed."), 10000)
        self.timeline.add_event(tr("Study failed: {message}", message=tr_message(message)))
        QtWidgets.QMessageBox.warning(self, tr("{study} failed", study=tr(self.study.title)), tr_message(message))

    def _on_cancelled(self) -> None:
        if self._session and self._session.verification_report is not None:
            self._session.verification_report["status"] = stored("Finer mesh solve stopped")
        self.statusBar().showMessage(tr("Study stopped."), 8000)
        self.timeline.add_event(tr("Study stopped."))
