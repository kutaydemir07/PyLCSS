# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The Sensitivity page: runs the analysis and keeps its result up to date with the problem."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.io_manager.project_io import atomic_json_dump, load_json_object
from pylcss.mdao.problem import DesignProblem
from pylcss.mdao.sensitivity import Analysis, SobolResult, Study
from pylcss.mdao.user_interface.run_control import MODEL_NOT_STARTED, RunControl, StepStatus, slow_run_text
from pylcss.project.records import read_record, write_record
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.report import ask_pdf_path, save_pdf

from .export import write_results
from .labels import extremes_text
from .report import sensitivity_report
from .results_view import ResultsView
from .settings import SettingsPanel
from .workers import AnalysisWorker, TimingWorker

__all__ = ["SensitivityAnalysisWidget"]


_SETTINGS_FILE = "sensitivity.json"
_RESULT_FILE = "sensitivity_result.npz"
_LARGER_RUN = "larger"
_NO_RESULT = tr("No result yet.\nPress Run sensitivity.")


class SensitivityAnalysisWidget(QtWidgets.QWidget):
    """Calculates how much each input contributes to the variance of every output."""

    page_wanted = QtCore.Signal(str)  # name of another page of the window

    def __init__(self) -> None:
        super().__init__()
        self.problem: DesignProblem | None = None
        self.results: dict[str, SobolResult] = {}
        self.errors: dict[str, str] = {}  # why the other outputs have no result
        self._result_key: tuple | None = None  # what the results were computed from
        self._result_seed: int | None = None  # unknown for a result of an older project
        self._stopped = False
        self._last: Analysis | None = None  # its evaluations are used again
        self._worker: AnalysisWorker | None = None
        self._timing: TimingWorker | None = None
        self._timed: DesignProblem | None = None
        self._slow_note = ""  # that the run would take very long

        self.control = RunControl(
            self,
            tr("Run sensitivity"),
            tr("Calculate how much each design variable contributes to the variance of a quantity of interest"),
            self.run_analysis,
            self.stop_analysis,
        )
        self.settings_panel = SettingsPanel()
        self.settings_panel.inputs_changed.connect(self._refresh_state)
        self.settings_panel.hint.linkActivated.connect(self.page_wanted)
        self.view = ResultsView()
        self.view.output_changed.connect(self._refresh_state)
        self.view.link_clicked.connect(self._follow_link)
        self.view.btn_export.clicked.connect(self.export_results)
        self.view.btn_report.clicked.connect(self.export_report)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self.forget_results()

    def show_theme(self) -> None:
        self.view.show_theme()

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._time_model()

    # -- problem -------------------------------------------------------------------
    def set_problem(self, problem: DesignProblem | None) -> None:
        """Work on this problem; also called when it changed."""
        self.problem = problem
        if self._worker is None:
            self.settings_panel.set_variables(problem.design_variables if problem else [])
        if problem is not self._timed:
            self.settings_panel.set_seconds(None)
        self._time_model()
        self._refresh_state()

    def _study(self) -> Study:
        settings = self.settings_panel
        return Study.of(self.problem, held=settings.held, distributions=settings.distributions,
                        accuracy=settings.accuracy, base_samples=settings.base_samples, seed=settings.seed)

    def _time_model(self) -> None:
        """Measure once per model how long an evaluation takes, while the page is open."""
        if (self._timing is not None or self._worker is not None or self.problem is self._timed
                or not self.isVisible() or self._blocker()):
            return
        self._timed = self.problem
        self._timing = TimingWorker(self._study())
        self._timing.timed.connect(self.settings_panel.set_seconds)
        self._timing.finished.connect(self._on_timing_finished)
        self._timing.start()

    def _on_timing_finished(self) -> None:
        self._timing.deleteLater()
        self._timing = None
        if self.problem is not self._timed:  # another one came in the meantime
            self.settings_panel.set_seconds(None)
            self._time_model()

    # -- run -----------------------------------------------------------------------
    def _blocker(self) -> str:
        """Why no run can start right now, or an empty string."""
        problem = self.problem
        if problem is None or problem.system_model is None:
            return MODEL_NOT_STARTED
        if not problem.quantities_of_interest:
            return tr("The model has no quantity of interest.")
        if not self.settings_panel.distributions:
            return tr("Tick at least one design variable that varies.")
        return ""

    def run_analysis(self) -> None:
        """Start a run. It continues the last one if only the accuracy or the limit changed."""
        if self._worker is not None or self._blocker():
            return
        self._worker = worker = AnalysisWorker(self._study(), self._last, self._inputs_key())
        worker.progress.connect(self._on_progress)
        worker.shown.connect(self._use)
        worker.finished.connect(self._on_finished)
        self.control.report(tr("Starting\u2026"), 0, 100)
        self._slow_note = ""
        if not self.results and not self.errors:
            self.view.clear(tr("Running\u2026"))
        self._refresh_state()
        worker.start()

    def stop_analysis(self) -> None:
        if self._worker is not None:
            self._worker.requestInterruption()
            self.control.stopping()

    def _on_progress(self, done: int, expected: int) -> None:
        if not self.control.stop_action.isEnabled():
            return
        self.control.report(tr("{evaluations:,} evaluations", evaluations=done), done, expected)
        note = slow_run_text(self.settings_panel.seconds or 0.0, expected)
        if bool(note) != bool(self._slow_note):
            self._slow_note = note
            self._refresh_state()

    def _on_finished(self) -> None:
        worker = self._worker
        if not worker.error:
            self._use(worker.analysis)
        self._worker = None
        worker.deleteLater()
        self.settings_panel.set_variables(self.problem.design_variables if self.problem else [])
        self.control.finish()
        self._refresh_state()
        if worker.error:
            if not self.results and not self.errors:
                self.view.clear(_NO_RESULT)
            QtWidgets.QMessageBox.critical(self, tr("Sensitivity analysis failed"), tr_message(worker.error))

    def _use(self, analysis: Analysis) -> None:
        """Show an analysis, also during its run."""
        self._last = analysis
        if not analysis.results and not analysis.errors:  # stopped too early
            if not self.results:
                self.view.clear(tr("Stopped before there was a result.\nThe next run goes on from there."))
            return
        self.results, self.errors = analysis.results, analysis.errors
        self._result_key, self._result_seed, self._stopped = self._worker.key, analysis.study.seed, analysis.stopped
        self._show_results(self.view.output)

    def _show_results(self, output: str | None) -> None:
        inputs = self.problem.design_variables if self.problem else ()
        self.view.show_results(self.results, self.errors, output, inputs)
        self._refresh_state()

    def _follow_link(self, link: str) -> None:
        if link == _LARGER_RUN:
            self.settings_panel.choose_base_samples(self._larger_run())
            self.control.run_action.trigger()

    # -- state ---------------------------------------------------------------------
    def _inputs_key(self) -> tuple | None:
        """Everything the indices depend on; requirement limits do not matter."""
        if self.problem is None:
            return None
        settings = self.settings_panel
        return self.problem.model_fingerprint(), settings.held, settings.distributions

    def _is_stale(self) -> bool:
        return self._result_key != self._inputs_key()

    def _refresh_state(self) -> None:
        """Say whether a run can start and whether the result still belongs to the problem."""
        running, blocker = self._worker is not None, self._blocker()
        self.control.set_blocker(tr("Running\u2026") if running else blocker, needs_model=blocker == MODEL_NOT_STARTED)
        self.settings_panel.set_state(self._slow_note if running else self.control.hint, running=running)
        shown = bool(self.results or self.errors)
        stale = shown and self._is_stale()
        self.view.show_state(self._banner(stale) if shown and not running else "",
                             exportable=bool(self.results) and not stale and not running)

    def _banner(self, stale: bool) -> str:
        if stale:
            return tr("The model or a setting changed. Run again to update.")
        if self._stopped:
            return tr("Stopped early. The next run goes on from there.")
        if self.view.result is not None and self.view.result.ruled_by_extremes:
            return html.escape(extremes_text(self.view.output, self.view.result))
        larger = self._larger_run()
        if larger is None:
            return ""
        return tr("{output} needs more evaluations for indices within \u00b1{accuracy}. "
                  "<a href=\"{link}\">Run up to {count}</a>",
                  output=html.escape(self.view.output), accuracy=self.view.result.accuracy, link=_LARGER_RUN,
                  count=self.settings_panel.evaluations(larger))

    def _larger_run(self) -> int | None:
        """The base samples that should make the shown result converge, if it has not."""
        result = self.view.result
        if result is None or result.converged:
            return None
        wanted = self.settings_panel.choice_with(result.sufficient_base_samples)
        return wanted if wanted > result.base_samples else None

    def step_status(self) -> StepStatus:
        """What the step list says about this page."""
        if self._worker is not None:
            return StepStatus("running", tr("Running\u2026"))
        if not self.results and not self.errors:
            return StepStatus("todo", tr("Not run yet"))
        if self._is_stale():
            return StepStatus("attention", tr("Out of date, run again"))
        if self.errors:
            return StepStatus("attention", tr("No result for {outputs}", outputs=listed(self.errors)))
        result = self.view.result
        return StepStatus("done", tr("Strongest on {output}: {input}",
                                     output=self.view.output, input=result.inputs[result.order[0]]))

    # -- files ---------------------------------------------------------------------
    def export_results(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export the indices"), "", tr("CSV files (*.csv);;JSON files (*.json)"))
        if path:
            save_file(self, with_ending(path, ".csv", ".json"), lambda path: write_results(path, self.results))

    def export_report(self) -> None:
        """Write the indices of all outputs, their charts and the inputs to a PDF report."""
        problem = self.problem
        path = ask_pdf_path(self, tr("{name} sensitivity report", name=problem.name))
        if path is None:
            return
        report = sensitivity_report(problem.name, self.results, self.errors, self.view.output,
                                    problem.design_variables, self.settings_panel.held, problem.parameters,
                                    seed=self._result_seed)
        save_pdf(self, path, report)

    # -- project -------------------------------------------------------------------
    def project_data(self) -> dict[str, Any]:
        """The settings that belong to a saved project."""
        return {**self.settings_panel.project_data(), "output_name": self.view.output or ""}

    def forget_results(self) -> None:
        """Drop the results and the choices for the inputs, because their problem is gone."""
        self.settings_panel.forget_inputs()
        self.results, self.errors = {}, {}
        self._result_key = self._last = None
        self._stopped = False
        self.view.clear(_NO_RESULT)
        self._refresh_state()

    def result_identity(self) -> tuple:
        """What makes up the results of all outputs; empty without a result."""
        return (*self.results.values(), *self.errors.values())

    def save_result(self, folder_path: str | Path) -> None:
        if not self.results and not self.errors:
            return
        write_record(Path(folder_path) / _RESULT_FILE, {
            "results": {name: result.stored() for name, result in self.results.items()}
            | {name: {"error": reason} for name, reason in self.errors.items()},
            "shown": self.view.output,
            "key": self._result_key,
            "seed": self._result_seed,
            "stopped": self._stopped,
        })

    def load_result(self, folder_path: str | Path) -> None:
        """Show the saved indices; the problem has been loaded before."""
        path = Path(folder_path) / _RESULT_FILE
        if self.problem is None or not path.is_file():
            return
        stored = read_record(path)
        outcomes = stored["results"]
        self.results = {name: SobolResult.from_stored(item) for name, item in outcomes.items() if "error" not in item}
        self.errors = {name: item["error"] for name, item in outcomes.items() if "error" in item}
        self._result_key, self._result_seed = stored["key"], stored.get("seed")
        self._stopped = stored.get("stopped", False)
        self._show_results(stored["shown"])

    def save_to_folder(self, folder_path: str | Path) -> None:
        atomic_json_dump(self.project_data(), Path(folder_path) / _SETTINGS_FILE)

    def load_from_folder(self, folder_path: str | Path) -> None:
        path = Path(folder_path) / _SETTINGS_FILE
        if path.exists():
            self.settings_panel.load(load_json_object(path), self.problem.design_variables if self.problem else [])
            self._refresh_state()
