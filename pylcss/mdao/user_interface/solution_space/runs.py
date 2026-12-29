# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Runs of the Solution space page: what starts them, and what becomes of their results."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable

import numpy as np
from PySide6 import QtWidgets

from pylcss.mdao.solution_space import FamilyResult, Limits, MultipleBoxResult
from pylcss.mdao.user_interface.run_control import MODEL_NOT_STARTED, slow_run_text
from pylcss.translation import tr, tr_message

from .results import (
    RunOrigin,
    SolverRun,
    TestedBox,
    failed_result,
    family_result,
    single_box_result,
)
from .settings import FAMILY, REPEAT_COUNT, SEVERAL_BOXES
from .solver_workers import (
    SEED_LIMIT,
    AnalysisWorker,
    BoxTestWorker,
    MultipleBoxWorker,
    ProductFamilyWorker,
    RunInputs,
    SolverWorker,
)

__all__ = ["RunsMixin"]

_TIMED_SECONDS = 2.0  # after which the speed of a model is known


class RunsMixin:
    # -- whether a run can start -------------------------------------------------------
    def _run_blocker(self) -> str:
        """Why no run can start right now, or an empty string."""
        if self.problem is None or self.problem.system_model is None:
            return MODEL_NOT_STARTED
        error = self.inputs_table.first_error() or self.outputs_table.first_error()
        if error:
            return error
        if self.boxes.is_held().all():
            return tr("Every variable is held. Release one of them.")
        if not self.settings_panel.has_valid_seed():
            return tr("Seed: enter a whole number below {seed_limit}, or leave it empty.", seed_limit=SEED_LIMIT)
        if self.settings_panel.method() == FAMILY:
            if not self.problem.requirement_sets:
                return tr("Add a product variant first.")
            try:
                self._variant_limits()
            except ValueError as error:
                return str(error)
        if self._active_run is not None:
            return tr("Stopping the last run\u2026") if self._active_run.stopped() else tr("Computing\u2026")
        return ""

    def _update_run_controls(self) -> None:
        """Enable the run buttons, or say why they are disabled."""
        blocker, panel = self._run_blocker(), self.settings_panel
        running = self._active_run is not None
        self.control.set_blocker(blocker, needs_model=blocker == MODEL_NOT_STARTED)
        panel.btn_repeat.setEnabled(not blocker)
        panel.btn_repeat.setToolTip(
            blocker or tr("Compute {count} times and show how much each side of the box changes.", count=REPEAT_COUNT)
        )
        panel.btn_resample.setEnabled(not blocker and not self.resampling)
        panel.result_card.btn_test.setEnabled(not blocker)
        panel.chk_objectives.setEnabled(
            self.problem is not None
            and any(item.get("minimize") or item.get("maximize") for item in self.problem.quantities_of_interest)
        )
        panel.lock(running)  # the run works on its own copy of them
        self.tables.setEnabled(not running)
        hint = self._slow_note if running else self.control.hint or self._slow_note
        panel.hint.setText(hint)
        panel.hint.setVisible(bool(hint))

    def _run_inputs(self, *, include_objectives: bool = True) -> RunInputs:
        """A private description for a worker thread; only the model is shared."""
        problem = copy.copy(self.problem)
        for name in ("design_variables", "quantities_of_interest", "requirement_sets"):
            setattr(problem, name, copy.deepcopy(getattr(self.problem, name)))
        if not include_objectives:
            for item in problem.quantities_of_interest:
                item["minimize"] = item["maximize"] = False
        return RunInputs(
            problem, self.dsl, self.dsu, self._requirement_limits(), self.boxes.held_ranges(),
            self.settings_panel.requirement(), self.settings_panel.seed(),
        )

    def _origin(self, inputs: RunInputs, fingerprint: str) -> RunOrigin:
        return RunOrigin(fingerprint, inputs.seed, inputs.requirement.good_share, dict(self.boxes.held))

    def _requirement_limits(self) -> Limits:
        items = self.problem.quantities_of_interest
        return Limits(np.array([item["min"] for item in items], float), np.array([item["max"] for item in items], float))

    # -- one run at a time -------------------------------------------------------------
    def _start_run(
        self, worker: AnalysisWorker, text: str, on_result: Callable, on_error: Callable[[str], None], expected: int
    ) -> None:
        """Run ``worker`` in the background; ``finished`` alone frees the controls.

        *expected* is roughly the number of evaluations that it needs.
        """
        if self.resampling:
            self.pending_restart = False
            self.resample_thread.stop()
        self._active_run = worker
        self._run_note = self._slow_note = ""

        def deliver(result):
            if not self._active_run.stopped():
                on_result(result)

        # Slots that hold on to the worker would keep it alive for good.
        worker.result_signal.connect(deliver)
        worker.error_signal.connect(on_error)
        worker.finished.connect(self._on_run_stopped)
        worker.progress_signal.connect(self._show_phase)
        self._phase, self._expected = text, expected
        self.control.report(text)
        self._update_run_controls()
        self._show_card()
        worker.start()
        self._meter.start()

    def _show_progress(self) -> None:
        if self._active_run is not None:
            self._show_run_progress()
        elif self.control.running and not self.resample_thread.stopped():
            self.control.report(self._phase, self.resample_thread.evaluations, self._expected)

    def _show_phase(self, text: str) -> None:
        self._phase = text
        self._show_run_progress()

    def _show_run_progress(self) -> None:
        """Say what the run does and how many evaluations it has used, and warn before a long wait."""
        worker = self._active_run
        if worker is None or worker.stopped():
            return
        if not worker.evaluations:
            self.control.report(self._phase)
            return
        self.control.report(tr("{count:,} evaluations. {step}", count=worker.evaluations, step=self._phase))
        if not self._slow_note and worker.model_seconds > _TIMED_SECONDS:
            self._slow_note = slow_run_text(worker.model_seconds / worker.evaluations, self._expected)
            if self._slow_note:
                self._update_run_controls()

    def stop_run(self) -> None:
        """Ask the run to stop; the controls return when its thread has ended."""
        if self._active_run is not None:
            self._active_run.stop()
            self.control.stopping()
            self._update_run_controls()
        elif self.resampling:
            self.pending_restart = False
            self.resample_thread.stop()
            self._run_note = tr("Sampling was stopped. The old points are still shown.")
            self.control.stopping()

    def _on_run_stopped(self) -> None:
        self._meter.stop()
        self.control.finish()
        worker, self._active_run = self._active_run, None
        if worker.stopped():
            family = self.settings_panel.method() == FAMILY
            answer = self.family_answer if family else self.boxes.result
            self._run_note = (
                tr("The last run was stopped.") if answer is None
                else tr("The last run was stopped. The result before it is still shown.")
            )
        self._show_card()
        self._update_run_controls()

    def _show_failure(self, message: str) -> None:
        self._show_finished_run(sample=False)
        QtWidgets.QMessageBox.critical(
            self, tr("Computation failed"), tr_message(message)
        )

    def _show_finished_run(self, *, sample: bool = True) -> None:
        self._slow_note = ""
        self.refresh_result_state()
        if sample and not self.plots_page.cards:
            self._add_first_plot()
        self.plots_page.draw()
        if sample:
            self._sample(asked=False)

    # -- the methods -------------------------------------------------------------------
    def compute(self) -> None:
        """Run the chosen method; this is what the Compute button does."""
        if self._run_blocker():
            return
        method = self.settings_panel.method()
        if method == SEVERAL_BOXES:
            self._compute_several_boxes()
        elif method == FAMILY:
            self._compute_family()
        else:
            self._compute_single_box(1)

    def compute_repeatedly(self) -> None:
        """Compute one box several times, each time with another seed."""
        if not self._run_blocker():
            self._compute_single_box(REPEAT_COUNT)

    def _compute_single_box(self, run_count: int) -> None:
        fingerprint = self.problem.fingerprint()
        with_objectives = self.settings_panel.chk_objectives.isEnabled() and self.settings_panel.chk_objectives.isChecked()
        inputs = self._run_inputs(include_objectives=with_objectives)
        origin = self._origin(inputs, fingerprint)
        worker = SolverWorker(
            inputs,
            include_objectives=with_objectives,
            max_evaluations=self.settings_panel.max_evaluations(),
            run_count=run_count,
        )

        def show(runs: list[SolverRun]) -> None:
            self._forget_run()
            found = next((run for run in runs if run.found_box), None)
            self.boxes.show_result(
                single_box_result(runs, origin, self.problem.design_variables),
                found.optimum if found is not None and with_objectives else None,
            )
            self._show_finished_run()

        self._start_run(
            worker, tr("Computing the solution space\u2026"), show, self._fail_with(fingerprint),
            run_count * self.settings_panel.expected_evaluations(),
        )

    def _compute_several_boxes(self) -> None:
        inputs, fingerprint = self._run_inputs(), self.problem.fingerprint()
        origin = self._origin(inputs, fingerprint)

        def show(found: MultipleBoxResult) -> None:
            self._forget_run()
            self.boxes.use_several(found, origin)
            self._offer_boxes()
            self._show_boxes(self.settings_panel.boxes_table.view())

        self._start_run(
            MultipleBoxWorker(inputs), tr("Looking for separate boxes\u2026"), show, self._fail_with(fingerprint),
            2 * self.settings_panel.expected_evaluations(),
        )

    def _offer_boxes(self) -> None:
        """List the boxes that the plots can show."""
        found = self.boxes.found
        self.settings_panel.boxes_table.offer(
            found.boxes if found is not None else [],
            self.problem.design_variables if self.problem is not None else [],
            common=self.boxes.common_ranges is not None,
        )

    def _show_boxes(self, view: str) -> None:
        self.boxes.select(view)
        self._show_finished_run()

    def test_box(self) -> None:
        """Count the good designs in a box that was set by hand."""
        if self._run_blocker():
            return
        inputs, fingerprint = self._run_inputs(), self.problem.fingerprint()
        origin = self._origin(inputs, fingerprint)

        def show(tested: TestedBox) -> None:
            self.boxes.take_test(tested, origin, inputs.requirement.confidence)
            self._offer_boxes()
            self.settings_panel.boxes_table.choose(self.boxes.view)
            self._show_finished_run(sample=not self._has_sampled)

        self._start_run(
            BoxTestWorker(inputs, self.boxes.bounds), tr("Testing the box\u2026"), show, self._fail_with(fingerprint),
            inputs.requirement.test_designs,
        )

    def _fail_with(self, fingerprint: str) -> Callable[[str], None]:
        def fail(message: str) -> None:
            self._forget_run()
            self.boxes.show_result(failed_result(fingerprint, message))
            self._show_failure(message)

        return fail

    def _forget_run(self) -> None:
        """Remove the boxes and the points of the last run."""
        self.boxes.clear()
        self._outdated = False
        self._offer_boxes()
        self.clear_samples()

    # -- product family ----------------------------------------------------------------
    def _compute_family(self) -> None:
        inputs, fingerprint = self._run_inputs(), self._family_fingerprint()
        origin = self._origin(inputs, fingerprint)

        def fail(message: str) -> None:
            self._forget_family()
            self.family_answer = failed_result(fingerprint, message)
            self._show_failure(message)

        self._start_run(
            ProductFamilyWorker(inputs, self._variant_limits()), tr("Computing the product family\u2026"),
            lambda found: self._show_family(found, origin), fail,
            len(self.problem.requirement_sets) * self.settings_panel.expected_evaluations(),
        )

    def _show_family(self, found: FamilyResult, origin: RunOrigin) -> None:
        self.family, self.family_answer = found, family_result(found, origin)
        self.family_page.show_family(self.problem.design_variables, found)
        self.refresh_result_state()

    def _forget_family(self) -> None:
        self.family = self.family_answer = None
        self.family_page.clear()

    def _variant_limits(self) -> dict[str, Limits]:
        """The limits of every variant; what a variant does not set follows the problem."""
        variants = {}
        for name, changes in self.problem.requirement_sets.items():
            limits = []
            for item in self.problem.quantities_of_interest:
                own = changes.get(item["name"], {})
                lower, upper = own.get("req_min", item["min"]), own.get("req_max", item["max"])
                if lower > upper:
                    raise ValueError(tr("The lower limit of {output} in variant {variant} is above its upper limit.",
                                        output=item["name"], variant=name))
                limits.append((lower, upper))
            variants[name] = Limits(*np.array(limits, float).T)
        return variants

    def _family_fingerprint(self) -> str:
        """Problem identity including the variants' own limits."""
        return self.problem.fingerprint() + json.dumps(self.problem.requirement_sets, sort_keys=True)
