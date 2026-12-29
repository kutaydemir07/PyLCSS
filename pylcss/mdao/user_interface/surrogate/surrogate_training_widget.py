# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The Surrogates page: get samples of a function, train a surrogate and use it."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.io_manager.data_io import DataExporter
from pylcss.mdao.surrogate_modeling import (
    OWN_ARCHITECTURE,
    BlockSampling,
    train_adaptively,
    train_surrogate,
)
from pylcss.mdao.surrogate_modeling.metrics import MINIMUM_USABLE_R2, weakest_output
from pylcss.mdao.user_interface.run_control import RunControl, StepStatus
from pylcss.translation import tr, tr_message, tr_name, tr_n
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.ui_kit import OutcomeLabel, field_hint

from .background_task import BackgroundTask
from .node_binding import NodeBinding, attach_surrogate, exchange_surrogates, port_names
from .persistence import SurrogatePersistenceMixin
from .result_tabs import ResultTabs
from .samples import Samples, run_missing
from .settings_panel import SurrogateSettings

__all__ = ["SurrogateTrainingWidget"]

logger = logging.getLogger(__name__)


class SurrogateTrainingWidget(SurrogatePersistenceMixin, QtWidgets.QWidget):
    """The page shows the result; ``settings_panel`` holds the controls.

    The samples, and the surrogate trained with them, stay with the function block
    they were made for, also while another one is chosen.
    """

    def __init__(self, modeling_widget: QtWidgets.QWidget | None = None) -> None:
        super().__init__()
        self.modeling_widget = modeling_widget
        self.samples: Samples | None = None
        self.current_model: Any | None = None
        self.current_metrics: dict[str, Any] | None = None
        self._attached = False  # the shown model is in use for its block
        self._task: BackgroundTask | None = None
        self._sampling: BlockSampling | None = None  # of the chosen function
        self._sampling_problem = ""

        self.control = RunControl(
            self,
            tr("Train"),
            tr("Run the function for samples and train a surrogate with them"),
            self.train,
            self.stop,
        )
        self._build()
        self.settings_panel = settings = SurrogateSettings()
        settings.changed.connect(self._show_state)
        settings.combo_function.currentIndexChanged.connect(self._prepare_sampling)
        settings.btn_browse.clicked.connect(self.load_file)
        settings.btn_export.clicked.connect(self.export_samples)
        settings.btn_discard.clicked.connect(self.discard_samples)
        self._show_state()

    def _build(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(8)
        heading = QtWidgets.QHBoxLayout()
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(2)
        self.lbl_outcome = OutcomeLabel()
        texts.addWidget(self.lbl_outcome)
        self.lbl_details = field_hint("")
        self.lbl_details.setTextFormat(QtCore.Qt.PlainText)
        texts.addWidget(self.lbl_details)
        heading.addLayout(texts, 1)
        self.btn_use = QtWidgets.QPushButton(tr("Use in the model"))
        self.btn_use.setToolTip(tr("Replace the function of the block with this surrogate"))
        self.btn_use.clicked.connect(self.use_model)
        heading.addWidget(self.btn_use, 0, QtCore.Qt.AlignTop)
        layout.addLayout(heading)
        self.results = ResultTabs(lambda: self._port_counts())
        layout.addWidget(self.results, 1)
        self._show_outcome("")

    # -- function ------------------------------------------------------------------
    @property
    def function(self) -> Any | None:
        """The chosen function block."""
        return self.settings_panel.combo_function.currentData()

    def select_function(self, node: Any) -> None:
        """Choose the function block to train a surrogate for."""
        self.refresh_nodes()
        box = self.settings_panel.combo_function
        for index in range(box.count()):
            if box.itemData(index) is node:
                box.setCurrentIndex(index)

    def refresh_nodes(self) -> None:
        """List the function blocks of the active system, keeping the selection.

        If the selected block is not in this system, the block of the samples is
        preferred.
        """
        box = self.settings_panel.combo_function
        selected = box.currentData()
        graph = self.modeling_widget.current_graph if self.modeling_widget else None
        nodes = [
            node
            for node in (graph.all_nodes() if graph else ())
            if node.type_.startswith("com.pfd.custom_block")
        ]
        with QtCore.QSignalBlocker(box):
            box.clear()
            for node in nodes:
                box.addItem(tr_name(node.name()), node)
            box.setCurrentIndex(0 if nodes else -1)
            for wanted in (selected, self.samples.binding.node if self.samples else None):
                index = next((i for i, node in enumerate(nodes) if node is wanted), -1)
                if index >= 0:
                    box.setCurrentIndex(index)
                    break
        self._prepare_sampling()

    def _prepare_sampling(self) -> None:
        """Find out how the chosen function gets its inputs, or why it cannot run."""
        self._sampling, self._sampling_problem = None, ""
        if self.function is not None:
            try:
                self._sampling = BlockSampling.from_graph(
                    self.modeling_widget.current_graph, self.function
                )
                self.settings_panel.suggest_samples(self._sampling.varying_inputs)
            except Exception as exc:
                self._sampling_problem = tr_message(exc)
        self._show_state()

    def _port_counts(self) -> tuple[int, int]:
        """Inputs and outputs of the network that is to be trained."""
        if self.function is None:
            return 4, 1
        inputs, outputs = port_names(self.function)
        return len(inputs), len(outputs)

    def _binding(self, *, generated: bool) -> NodeBinding:
        system = self.modeling_widget.system_manager.current_system_name() or ""
        return NodeBinding.to_node(self.function, system, generated=generated)

    # -- samples -------------------------------------------------------------------
    def _samples_for_runs(self) -> Samples:
        """Return the runs so far, or none if they do not fit the function any more."""
        samples = self.samples
        if (
            samples is not None
            and samples.runs is not None
            and not samples.binding.mismatch(self.function)
            and samples.origin in (None, self._sampling.origin)
        ):
            return replace(samples, origin=self._sampling.origin)
        return Samples.none_yet(self._binding(generated=True), self._sampling)

    def _missing_runs(self) -> int:
        if not self.settings_panel.runs_function() or self._sampling is None:
            return 0
        return sum(self._samples_for_runs().missing(self.settings_panel.wanted_runs()))

    def _set_samples(self, samples: Samples) -> None:
        """Take over samples; a surrogate of other data goes with those data."""
        before = self.samples
        self.samples = samples
        if before is not None and (
            before.binding != samples.binding or before.origin not in (None, samples.origin)
        ):
            self._forget_model()
        self._show_state()

    def load_file(self) -> None:
        """Read samples from a table that the user chooses."""
        from pylcss.mdao.surrogate_modeling.data_importer import load_table

        from .data_import_dialog import DataImportDialog

        formats = [
            tr("Tables (*.csv *.tsv *.txt *.xlsx *.json *.npy *.npz)"),
            tr("All files (*)"),
        ]
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, tr("Load samples"), "", ";;".join(formats)
        )
        if not path:
            return
        name = Path(path).name
        try:
            table = load_table(path)
        except Exception as exc:
            logger.warning("%s could not be read", name, exc_info=True)
            QtWidgets.QMessageBox.critical(self, tr("The file could not be read"), tr_message(exc))
            return
        dialog = DataImportDialog(table, name, *port_names(self.function), parent=self)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        rows = dialog.samples
        self._forget_model()
        self._set_samples(
            Samples(
                self._binding(generated=False), rows.X, rows.y, rows.X_test, rows.y_test, file=name
            )
        )
        self.settings_panel.choose_source(False)

    def export_samples(self) -> None:
        """Save all samples as a table that can be loaded again."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            tr("Save the samples"),
            f"{self.samples.binding.node.name()}.csv",
            tr("CSV files (*.csv)"),
        )
        if not path:
            return
        samples = self.samples
        rows = np.vstack(
            [np.hstack([samples.X, samples.y]), np.hstack([samples.X_test, samples.y_test])]
        )
        names = [*samples.binding.input_names, *samples.binding.output_names]
        save_file(self, with_ending(path, ".csv"), lambda path: DataExporter.to_csv(path, rows, names))

    def discard_samples(self) -> None:
        """Ask before runs are lost, because they can have taken hours."""
        if self.samples.runs is not None:
            answer = QtWidgets.QMessageBox.question(
                self,
                tr("Discard the samples?"),
                tr("The samples and the surrogate trained with them are deleted. A surrogate "
                   "that is in use stays in the model."),
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return
        self.forget_data()

    def forget_data(self) -> None:
        """Drop the samples and the surrogate."""
        self.samples = None
        self._forget_model()
        self.refresh_nodes()

    def _forget_model(self) -> None:
        self.current_model = self.current_metrics = None
        self._attached = False
        self.results.clear()
        self._show_outcome("")

    # -- runs ----------------------------------------------------------------------
    def train(self) -> None:
        """Run the function for the samples that are missing, then train."""
        self._prepare_sampling()
        if self.control.running or self._blocker():
            return
        if not self._missing_runs():
            if self.settings_panel.runs_function():
                self.samples = self._samples_for_runs()
            self._start_training()
            return
        self._start(
            lambda task, *data: run_missing(*data, task),
            self._sampling_finished,
            self._samples_for_runs(),
            self._sampling,
            self.settings_panel.wanted_runs(),
            self.settings_panel.run_options(),
        )

    def stop(self) -> None:
        """Ask the task to stop; it still finishes the current run of the function."""
        if self._task is not None:
            self._task.stop_flag = True
            self.control.stopping()

    def _start(self, work: Callable[..., Any], finished: Callable[..., None], *data: Any) -> None:
        self._task = BackgroundTask(lambda task: work(task, *data))
        self._task.progress.connect(self._show_progress)
        self._task.loss.connect(self.results.add_loss)
        self._task.done.connect(finished)
        self.control.report(tr("Starting\u2026"))
        self._show_state()
        self._task.start()

    def _end_task(self) -> bool:
        """Wait for the thread to end; returns whether the user stopped it."""
        task, self._task = self._task, None
        task.wait()
        self.control.finish()
        self._show_state()
        return task.stop_flag

    def _show_progress(self, percent: int, text: str) -> None:
        if self._task is not None and not self._task.stop_flag:
            self.control.report(tr_message(text), percent, 100)

    def _sampling_finished(self, result: tuple[Samples, str] | None, error: str) -> None:
        stopped = self._end_task()
        if result is not None:
            samples, error = result
            if samples.count:
                self._set_samples(samples)
        if error:
            self._fail(tr("Runs failed"), error)
        elif stopped:
            self._show_stopped()
        else:
            self._start_training()

    def _start_training(self) -> None:
        settings, samples = self.settings_panel, self.samples
        config = {
            "model_type": settings.method(),
            "input_names": list(samples.binding.input_names),
            "output_names": list(samples.binding.output_names),
            **self.results.architecture(),
        }
        self.results.clear_losses()
        adaptive = settings.adaptive_sampling()
        if adaptive is None:

            def work(task: BackgroundTask) -> Any:
                return train_surrogate(
                    samples.X, samples.y, config, samples.X_test, samples.y_test,
                    callback=task.progress.emit, stop_flag=task.stopped, loss_callback=task.loss.emit,
                )

            self._start(work, self._training_finished)
            return
        sampling, options = self._sampling, settings.run_options()

        def work_adaptively(task: BackgroundTask) -> Any:
            return train_adaptively(
                sampling, samples.X, samples.y, config, adaptive, samples.X_test, samples.y_test,
                samples.designs, options, report=task.progress.emit, stopped=task.stopped,
            )

        self._start(work_adaptively, self._adaptive_training_finished)

    def _training_finished(self, result: tuple[Any, Mapping[str, Any]] | None, error: str) -> None:
        stopped = self._end_task()
        if result is not None:
            self._show_result(*result)
        elif stopped:
            self._show_stopped()
        else:
            self._fail(tr("Training failed"), error)

    def _adaptive_training_finished(self, result: Any, error: str) -> None:
        if result is None:
            self._training_finished(None, error)
            return
        adaptive = result.metrics["adaptive"]
        self.samples = replace(
            self.samples,
            X=result.X,
            y=result.y,
            failed=self.samples.failed + adaptive["failed"],
            designs=result.known_designs if self.samples.designs is not None else None,
        )
        self._training_finished((result.model, result.metrics), "")
        if adaptive["error"]:
            QtWidgets.QMessageBox.critical(self, tr("Runs failed"), tr_message(adaptive["error"]))

    def _show_stopped(self) -> None:
        """Say what a stop kept, unless an earlier result is still shown."""
        if self.current_metrics is not None:
            return
        count = self.samples.count if self.samples is not None else 0
        kept = tr_n(
            "{count} finished sample is kept. Train continues from there.",
            "{count} finished samples are kept. Train continues from there.",
            count,
        )
        self._show_outcome(tr("Stopped"), [kept] if count else ())

    def _fail(self, title: str, error: str) -> None:
        """Say it on the page, or in a box if an earlier result is still shown."""
        if self.current_metrics is None:
            self._show_outcome(title, [tr_message(error)], "bad")
        else:
            QtWidgets.QMessageBox.critical(self, title, tr_message(error))

    # -- result --------------------------------------------------------------------
    def _show_result(self, model: Any | None, metrics: Mapping[str, Any]) -> None:
        """Take over a trained surrogate; ``model`` is None if its file stays closed."""
        self.current_model, self.current_metrics = model, metrics
        self._attached = False
        self.results.show_result(model, metrics, self.samples)
        adaptive = metrics.get("adaptive")
        usable = weakest_output(metrics)["R2"] >= MINIMUM_USABLE_R2
        if not usable:
            title, tone = tr("Not accurate enough"), "warning"
        elif adaptive and adaptive["end"] in ("limit", "failed", "complete"):
            title, tone = tr("Target accuracy not reached"), "warning"
        else:
            title, tone = tr("Accurate enough to use"), "good"
        advice = [] if usable else [
            tr("Add samples or narrow the ranges of the design variables.")
            if adaptive or self.samples.runs is None
            else tr("Turn on adaptive sampling, or narrow the ranges of the design variables.")
        ]
        self._show_outcome(title, [*advice, *self._facts()], tone)
        self._show_state()

    def _facts(self) -> list[str]:
        """How the surrogate was made and rated."""
        metrics = self.current_metrics
        adaptive = metrics.get("adaptive")
        return [
            _how_measured(metrics),
            *([_how_sampling_ended(adaptive)] if adaptive else []),
            *self._without_influence(metrics),
        ]

    def _without_influence(self, metrics: Mapping[str, Any]) -> list[str]:
        """Name the inputs that no model uses; fixed ones are not meant."""
        used = [set(item["inputs"]) for item in metrics["per_output"] if "inputs" in item]
        if not used:
            return []
        varied = np.ptp(self.samples.X, axis=0) > 0
        names = [
            name
            for name, changes in zip(self.samples.binding.input_names, varied)
            if changes and name not in set().union(*used)
        ]
        return [tr("Without influence: {unused}", unused=", ".join(names))] if names else []

    def use_model(self) -> None:
        """Replace the function of the block with the surrogate."""
        node = self.function
        weakest = weakest_output(self.current_metrics)
        if weakest["R2"] < MINIMUM_USABLE_R2:
            answer = QtWidgets.QMessageBox.question(
                self,
                tr("The surrogate is not accurate enough"),
                tr("R² for '{name}' is only {r2:.2f}. Results from this surrogate can be far "
                   "off.\n\nReplace the function of '{name_2}' with it anyway?",
                   name=weakest["name"], r2=weakest["R2"], name_2=tr_name(node.name())),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return
        try:
            attach_surrogate(node, self.current_model, self._method_of_model())
        except Exception as exc:
            logger.exception("The surrogate could not be connected to the block.")
            QtWidgets.QMessageBox.critical(self, tr("The surrogate could not be saved"), tr_message(exc))
            return
        self._show_in_use()

    def _method_of_model(self) -> str:
        from pylcss.mdao.surrogate_modeling import AUTOMATIC, AutoSurrogateModel

        return AUTOMATIC if isinstance(self.current_model, AutoSurrogateModel) else OWN_ARCHITECTURE

    def use_improved(self, models: Mapping[str, Any]) -> bool:
        """Take over surrogates that learned from checked designs.

        The keys of ``models`` are the files that the blocks hold now. Returns
        whether any block changed.
        """
        changed = exchange_surrogates(
            (node for _index, node in self._function_blocks()), models
        )
        for node, model in changed:
            if self._attached and node is self.samples.binding.node:
                self.samples = replace(self.samples, X=model.X, y=model.y)
                self._show_result(model, model.metrics)
                self._show_in_use()
        return bool(changed)

    def _show_in_use(self) -> None:
        self._attached = True
        lines = self._facts()
        if self.current_model.domain is not None:
            ranges = [name + " " + tr("{low} to {high}", low=f"{low:.4g}", high=f"{high:.4g}")
                      for name, low, high in self.current_model.domain.ranges()]
            lines.append(tr("Valid for {ranges}", ranges=", ".join(ranges)))
        self._show_outcome(
            tr("In use for '{name}'", name=tr_name(self.samples.binding.node.name())),
            lines,
            "good",
        )
        self._show_state()

    def _show_outcome(self, title: str, details: Iterable[str] = (), tone: str = "") -> None:
        self.lbl_outcome.set_outcome(title, tone)
        self.lbl_details.setText("\n".join(details))
        for label in (self.lbl_outcome, self.lbl_details):
            label.setVisible(bool(label.text()))

    # -- state ---------------------------------------------------------------------
    def _blocker(self) -> str:
        """Why no training can start, or an empty string."""
        settings = self.settings_panel
        if self.function is None:
            return tr("This system has no function yet. Add one in the Model step.")
        if self._sampling_problem and (settings.runs_function() or settings.adaptive_sampling()):
            return self._sampling_problem
        if settings.runs_function():
            return ""
        if self.samples is None or self.samples.runs is not None:
            return tr("Choose a file with the samples.")
        return self._mismatch()

    def _mismatch(self) -> str:
        """Why the samples and the surrogate do not fit the chosen function, if so."""
        if self.samples is None or self.function is None:
            return ""
        return self.samples.binding.mismatch(self.function) or ""

    def step_status(self) -> StepStatus:
        """What the step list says about this page."""
        if self.control.running:
            return StepStatus("running", tr("Training\u2026"))
        if self.current_metrics is None:
            return StepStatus("todo", tr("Optional"))
        if self._mismatch():
            return StepStatus("attention", tr("Function changed, train again"))
        if self._attached:
            name = tr_name(self.samples.binding.node.name())
            return StepStatus("done", tr("In use for {name}", name=name))
        return StepStatus("done", tr("Trained, not in use yet"))

    def _show_state(self) -> None:
        """Allow a run only when it can work, and otherwise say why not."""
        settings, running = self.settings_panel, self.control.running
        blocker, mismatch = self._blocker(), self._mismatch()
        settings.show_state(blocker or mismatch, self._missing_runs(), running)
        settings.btn_browse.setEnabled(self.function is not None)
        self._describe_samples()
        self.results.show_architecture(settings.method() == OWN_ARCHITECTURE)
        self.control.set_blocker(tr("Training\u2026") if running else blocker)
        trained = self.current_model is not None
        self.btn_use.setVisible(trained and not self._attached)
        self.btn_use.setEnabled(trained and not running and not mismatch)

    def _describe_samples(self) -> None:
        """Say what is at hand for the chosen function and source."""
        samples = self.samples
        settings = self.settings_panel
        if (
            samples is None
            or (samples.runs is not None) != settings.runs_function()
            or self._mismatch()
        ):
            settings.show_samples("")
            return
        lines = [tr_n("{count:,} sample at hand", "{count:,} samples at hand", samples.count)]
        if samples.file:
            lines.insert(0, samples.file)
        if len(samples.X_test):
            lines.append(tr("{count:,} of them only to test", count=len(samples.X_test)))
        if samples.failed:
            lines.append(tr_n("{count} run failed (see the log)", "{count} runs failed (see the log)", samples.failed))
        if samples.origin and self._sampling and samples.origin != self._sampling.origin:
            lines = [tr("The ranges of the design variables changed, so the function has to run again.")]
        settings.show_samples("\n".join(lines))


def _how_measured(metrics: Mapping[str, Any]) -> str:
    count = metrics["evaluation_samples"]
    if metrics["evaluation_source"] == "holdout":
        return tr("Accuracy from {count:,} test samples", count=count)
    return tr("Accuracy from cross-validation with {count:,} samples", count=count)


def _how_sampling_ended(adaptive: Mapping[str, Any]) -> str:
    added, target = adaptive["new_samples"], adaptive["target_r2"]
    return {
        "reached": tr("{count} samples added to reach R² {target:g}", count=added, target=target),
        "limit": tr("{count} samples added, still below R² {target:g}", count=added, target=target),
        "stopped": tr("{count} samples added before you stopped it", count=added),
        "failed": tr("{count} samples added before the runs failed", count=added),
        "complete": tr("{count} samples added, the steps of the inputs allow no others", count=added),
    }[adaptive["end"]]
