# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The Optimization page."""

from __future__ import annotations

import copy
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.optimization import OptimizationResult, Problem
from pylcss.mdao.optimization.methods import check_method
from pylcss.mdao.problem import DesignProblem
from pylcss.mdao.system_modeling.surrogate_block import can_run_real_functions
from pylcss.mdao.user_interface.run_control import (
    MODEL_NOT_STARTED,
    RunControl,
    StepStatus,
)
from pylcss.project.records import read_record, write_record
from pylcss.translation import english, tr, tr_message
from pylcss.user_interface.common.ui_kit import PageTabs
from pylcss.user_interface.report import ask_pdf_path, save_pdf

from .objective_rows import is_objective
from .outcome import outcome, short_result
from .problem_view import ProblemView
from .progress_view import ProgressView
from .report import optimization_report
from .results_view import ResultsView
from .run_record import RunSnapshot, limits_of, read_result, stored_result
from .settings_panel import SettingsPanel
from .stored_setup import carry_over, read_setup, same_names, setup_data, write_setup
from .worker import OptimizationWorker

logger = logging.getLogger(__name__)

__all__ = ["OptimizationWidget"]

NO_OBJECTIVE_TEXT = tr("Choose a quantity of interest to minimize or maximize.")
_RESULT_FILE = "optimization_result.npz"
_COUNT_INTERVAL = 200  # milliseconds


class OptimizationWidget(QtWidgets.QWidget):
    """Search for the best design; ``settings_panel`` holds the controls.

    ``surrogates_improved`` carries the surrogates that learned from designs checked
    with the original functions, by the file name their blocks hold.
    """

    surrogates_improved = QtCore.Signal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.problem: DesignProblem | None = None
        self.objectives: list[dict[str, Any]] = []
        self.constraints: list[dict[str, Any]] = []
        self.run: RunSnapshot | None = None  # of the result on display
        self.worker: OptimizationWorker | None = None
        self._has_real_functions = False
        self._stopping = False
        self._counted = 0  # evaluations that the line of progress says
        self._counter = QtCore.QTimer(self, interval=_COUNT_INTERVAL)
        self._counter.timeout.connect(self._show_evaluations)

        self.control = RunControl(
            self,
            tr("Run optimization"),
            tr("Search for the best design that meets the constraints"),
            self.start_optimization,
            self.stop_optimization,
        )
        self.problem_view = ProblemView()
        self.progress_view = ProgressView()
        self.results = ResultsView()
        self.results.report_requested.connect(self._export_report)
        self.results.design_chosen.connect(self._keep_design)
        self.tabs = PageTabs()
        self.tabs.addTab(self.problem_view, tr("Problem"))
        self.tabs.addTab(self.progress_view, tr("Progress"))
        self.tabs.addTab(self.results, tr("Results"))
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.addWidget(self.tabs)
        self.tabs.currentChanged.connect(self._show_best_so_far)
        self._latest: dict[str, Any] | None = None  # report of a run that goes on

        self.settings_panel = SettingsPanel()
        self.settings_panel.objectives_edited.connect(self.refresh_result_state)
        self.settings_panel.settings_changed.connect(self._refresh)
        self._refresh()

    def show_theme(self) -> None:
        """Write the texts with colors of their own again."""
        self.problem_view.show_theme()
        self.results.table.show_theme()

    # -- problem -------------------------------------------------------------------
    def set_problem(self, problem: DesignProblem | None) -> None:
        """Show ``problem``, which other pages may share and edit; ``None`` clears.

        Calling this again keeps the weights, the scales, and the last result as long as
        the variables and outputs have the same names.
        """
        previous, self.problem = self.problem, problem
        self._has_real_functions = problem is not None and can_run_real_functions(
            problem.system_code
        )
        self.settings_panel.set_problem(problem, has_surrogates=self._has_real_functions)
        if previous is None or problem is None or not same_names(previous, problem):
            if self.worker is None:
                self._forget_result()
        elif previous is not problem:
            carry_over(previous, problem)
        self.refresh_result_state()

    def refresh_result_state(self) -> None:
        """Follow edits of the shared problem and mark a result they outdated."""
        outputs = self.problem.quantities_of_interest if self.problem else []
        self.objectives = [item for item in outputs if is_objective(item)]
        # An objective with a limit is improved only as far as the limit allows.
        self.constraints = [
            item
            for item in outputs
            if not is_objective(item) or np.isfinite(limits_of(item)).any()
        ]
        if self.run is not None and self.problem is not None:
            self.results.set_outdated(self.run.key != self._run_key(self.run.pareto))
        self.settings_panel.refresh(self.problem)
        self._refresh()

    def _refresh(self) -> None:
        """Show the problem as the solver gets it, and whether a run can start."""
        self.problem_view.show_problem(
            self.problem,
            self.objectives,
            self.constraints,
            weighted=len(self.objectives) > 1 and not self.settings_panel.pareto,
        )
        blocker, running = self._blocker(), self.worker is not None
        self.control.set_blocker(blocker, needs_model=blocker == MODEL_NOT_STARTED)
        self.settings_panel.set_running(running)
        # The list of the objectives itself says that one has to be chosen.
        said = running or blocker == NO_OBJECTIVE_TEXT
        self.settings_panel.set_hint("" if said else self.control.hint)

    def _blocker(self) -> str:
        """Why no run can start right now, or an empty string."""
        if self.problem is None or self.problem.system_model is None:
            return MODEL_NOT_STARTED
        if self.worker is not None:
            return tr("Running\u2026")
        if not self.objectives:
            return NO_OBJECTIVE_TEXT
        try:
            check_method(self.settings_panel.settings.method, self._engine_problem(self._snapshot()))
        except ValueError as exc:
            return tr_message(exc)
        return ""

    def _run_key(self, pareto: bool) -> tuple[Any, ...]:
        """Identify everything in the problem that changes a result."""
        preferences = () if pareto else tuple(
            (item.get("weight", 1.0), item.get("scale")) for item in self.objectives
        )
        return self.problem.fingerprint(), preferences

    def _snapshot(self) -> RunSnapshot:
        settings, objectives = self.settings_panel.settings, copy.deepcopy(self.objectives)
        settings = replace(
            settings,
            check_real_functions=settings.check_real_functions and self._has_real_functions,
        )
        if self.settings_panel.pareto:  # does not know them, whatever another solver had
            for item in objectives:
                item.pop("weight", None)
                item.pop("scale", None)
        return RunSnapshot(
            variables=copy.deepcopy(self.problem.design_variables),
            objectives=objectives,
            constraints=copy.deepcopy(self.constraints),
            settings=settings.stored(),
            key=self._run_key(self.settings_panel.pareto),
        )

    def _engine_problem(self, run: RunSnapshot) -> Problem:
        parameters = {item["name"]: item["value"] for item in self.problem.parameters}
        return Problem.read(run.variables, run.objectives, run.constraints, parameters)

    # -- run -----------------------------------------------------------------------
    def step_status(self) -> StepStatus:
        """What the step list says about this page."""
        if self.worker is not None:
            return StepStatus("running", tr("Running\u2026"))
        if self.problem is not None and not self.objectives:
            return StepStatus("todo", tr("No objective"))
        text, tone = self.results.status
        if not text:
            return StepStatus("todo", tr("Not run yet"))
        if self.results.outdated:
            return StepStatus("attention", tr("Out of date, run again"))
        if tone == "good":
            return StepStatus("done", short_result(self.run, self.results.result))
        return StepStatus("attention", text)

    def start_optimization(self) -> None:
        self.refresh_result_state()
        if self._blocker():
            return
        settings, run = self.settings_panel.settings, self._snapshot()
        self.run = run
        self._stopping, self._counted = False, 0
        self.worker = OptimizationWorker(
            self.problem.system_model,
            self._engine_problem(run),
            replace(settings, check_real_functions=run.settings["check_real_functions"]),
            self.settings_panel.start.design(settings.scaling_mode),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.status.connect(self._on_status)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.results.begin(run)
        self.progress_view.begin(run)
        self.tabs.setCurrentWidget(self.progress_view)
        self.worker.start()
        self._counter.start()
        self.control.report(tr("Starting\u2026"))
        self._refresh()

    def stop_optimization(self) -> None:
        if self.worker is not None and not self._stopping:
            self.worker.stop()
            self._stopping = True
            self._counter.stop()
            self.control.stopping()

    def _expected_evaluations(self) -> int | None:
        """Only for solvers that use all evaluations they get."""
        settings = self.run.settings
        if settings["check_real_functions"]:
            return None  # searches several times
        if self.run.pareto:
            return settings["nsga_popsize"] * (settings["nsga_generations"] + 1)
        return settings["max_evaluations"] if self.run.method == "L-SHADE" else None

    def _show_evaluations(self) -> None:
        count = self.worker.evaluations
        if count == self._counted:
            return  # a text about the original functions stays while they run
        self._counted, expected = count, self._expected_evaluations()
        if expected is None:
            self.control.report(tr("{evaluations:,} evaluations", evaluations=count))
        else:
            self.control.report(
                tr("{evaluations:,} of {maximum:,} evaluations",
                   evaluations=count, maximum=expected),
                count,
                expected,
            )

    def _on_status(self, text: str) -> None:
        if not self._stopping:
            self._counted = self.worker.evaluations
            self.control.report(tr_message(text))

    def _on_progress(self, reports: list[dict[str, Any]]) -> None:
        self.progress_view.add(reports)
        self._latest = reports[-1]
        self._show_best_so_far()

    def _show_best_so_far(self, _tab: int = 0) -> None:
        if self._latest is not None and self.tabs.currentWidget() is self.results:
            self.results.show_live(self._latest)

    def _release_worker(self) -> None:
        # The result arrives just before the thread ends; Qt aborts the program
        # when a running QThread is destroyed.
        self._counter.stop()
        self._latest = None
        self.worker.wait()
        self.worker = None
        self._stopping = False
        self.control.finish()

    def _on_finished(self, result: OptimizationResult) -> None:
        status, improved = outcome(result, self._stopping), self.worker.improved_surrogates
        self._release_worker()
        logger.info("Optimization finished: %s %s", english(status[0]), result.message)
        self._show_result(result, status)
        if result.objectives:
            self._keep_design()
        self.refresh_result_state()
        if improved:
            self.surrogates_improved.emit(improved)

    def _on_error(self, message: str) -> None:
        self.results.set_status(tr("The run failed"), "bad")
        self._release_worker()
        self.refresh_result_state()
        QtWidgets.QMessageBox.critical(self, tr("Optimization failed"), tr_message(message))

    # -- result --------------------------------------------------------------------
    def _show_result(self, result: OptimizationResult, status: tuple[str, str]) -> None:
        if result.pareto_front:
            self.progress_view.show_front(result.pareto_front)
        self.results.show_result(result, status)
        self.tabs.setCurrentWidget(self.results)

    def _keep_design(self) -> None:
        """Offer the design on display as a start, here and as the nominal point elsewhere."""
        if self.problem is None:
            return
        names = [item["name"] for item in self.run.variables]
        values = dict(zip(names, self.results.result.x.tolist()))
        for item in self.problem.design_variables:
            if item["name"] in values:
                item["value"] = values[item["name"]]
        self.settings_panel.refresh(self.problem)

    def _forget_result(self) -> None:
        self.run = None
        self.results.reset()
        self.progress_view.reset()

    def keep_result(self) -> None:
        """The model changed, but only because its surrogates learned from this run."""
        if self.run is not None:
            self.run = replace(self.run, key=self._run_key(self.run.pareto))
            self.refresh_result_state()

    def _export_report(self) -> None:
        path = ask_pdf_path(self, tr("{name} optimization report", name=self.problem.name))
        if path is None:
            return
        report = optimization_report(
            self.problem.name,
            self.run,
            self.results.result,
            self.results.status,
            self.progress_view.history,
            self.problem.parameters,
        )
        save_pdf(self, path, report)

    # -- project -------------------------------------------------------------------
    def project_data(self) -> dict[str, Any]:
        """The entries of the user that belong to a saved project."""
        panel = self.settings_panel
        return setup_data(self.problem, panel.settings, panel.start.stored())

    def save_to_folder(self, folder: str | Path) -> None:
        write_setup(folder, self.project_data())

    def load_from_folder(self, folder: str | Path) -> None:
        setup = read_setup(folder, self.problem)
        if setup is None:
            return
        settings, start = setup
        self.refresh_result_state()
        self.settings_panel.set_settings(settings)
        if start is not None:
            self.settings_panel.start.restore(start)

    def result_identity(self) -> tuple[Any, ...]:
        """What makes up the result on display; empty without a result."""
        return () if self.results.result is None else (self.results.result,)

    def save_result(self, folder: str | Path) -> None:
        """Save the design that was found and the way to it."""
        results = self.results
        if results.result is not None:
            write_record(
                Path(folder) / _RESULT_FILE,
                stored_result(
                    self.run, self.progress_view.history, results.result, results.status
                ),
            )

    def load_result(self, folder: str | Path) -> None:
        """Show the saved result of the problem that was loaded before."""
        path = Path(folder) / _RESULT_FILE
        if self.problem is None or not path.is_file():
            return
        self.run, history, result, status = read_result(read_record(path))
        self.results.begin(self.run)
        self.progress_view.begin(self.run)
        self.progress_view.show_history(history, result.limit_sizes)
        self._show_result(result, status)
        self.refresh_result_state()
