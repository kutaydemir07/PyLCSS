# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The settings column of the Surrogates page."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import os
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.surrogate_modeling import (
    METHODS,
    OWN_ARCHITECTURE,
    AdaptiveSamplingConfig,
    RunOptions,
)
from pylcss.translation import tr, tr_c, tr_n
from pylcss.user_interface.common.ui_kit import (
    CollapsibleSection,
    FittingStack,
    FormRows,
    Notice,
    SegmentedControl,
    SettingsColumn,
    field_hint,
)

from .node_binding import METHOD_LABELS

__all__ = ["SurrogateSettings"]

_RUN, _FILE = 0, 1
_MOST_SAMPLES = 1_000_000
_SAMPLES_PER_INPUT = 10  # Loeppky, Sacks and Welch, Technometrics 51 (2009)
_FEWEST_SUGGESTED = 20


class SurrogateSettings(SettingsColumn):
    """Which function, which samples, which method. The page reads and fills it."""

    changed = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__(tr("Surrogates"))
        self.lbl_blocker = Notice()
        self.body.addWidget(self.lbl_blocker)
        self._sections = [
            self._function_section(),
            self._samples_section(),
            self._method_section(),
            self._adaptive_section(),
        ]
        self.lbl_runs = QtWidgets.QLabel()
        self.body.addWidget(self.lbl_runs)
        for signal in (
            self.combo_function.currentIndexChanged,
            self.seg_source.index_changed,
            self.spin_samples.valueChanged,
            self.spin_test_samples.valueChanged,
            self.combo_method.currentIndexChanged,
            self.chk_adaptive.toggled,
            self.spin_new_samples.valueChanged,
        ):
            signal.connect(self.changed)

    # -- layout --------------------------------------------------------------------
    def _function_section(self) -> CollapsibleSection:
        section = self.add_section(tr("Function"))
        self.combo_function = _list_box(tr("Function"))
        self.combo_function.setPlaceholderText(tr("No function in this system"))
        section.body_layout.addWidget(self.combo_function)
        return section

    def _samples_section(self) -> CollapsibleSection:
        section = self.add_section(tr("Samples"))
        self.seg_source = SegmentedControl([tr("Run the function"), tr("Load a file")])
        section.body_layout.addWidget(self.seg_source)
        self._sources = FittingStack()
        section.body_layout.addWidget(self._sources)
        self.seg_source.index_changed.connect(self._sources.setCurrentIndex)
        self.seg_source.set_index(_RUN)

        runs = QtWidgets.QWidget()
        form = FormRows()
        runs.setLayout(form)
        self.spin_samples = _number_box(3, _MOST_SAMPLES, _FEWEST_SUGGESTED, step=10)
        self.spin_samples.setToolTip(tr("Start with about 10 per input."))
        self._suggests_samples = True  # until somebody enters a number
        self.spin_samples.valueChanged.connect(self._keep_samples)
        form.addRow(tr("Samples"), self.spin_samples)
        self.spin_test_samples = _number_box(0, _MOST_SAMPLES, 0, step=10)
        self.spin_test_samples.setSpecialValueText(tr_c("samples", "None"))
        self.spin_test_samples.setToolTip(
            tr("Additional samples that only measure the accuracy. Without them, "
               "cross-validation measures it: every sample is predicted by a model "
               "that did not see it.")
        )
        form.addRow(tr("Extra test samples"), self.spin_test_samples)
        self.spin_parallel = _number_box(0, os.cpu_count() or 1, 0)
        self.spin_parallel.setSpecialValueText(tr("Automatic"))
        self.spin_parallel.setToolTip(
            tr("Automatic: several for a slow function, such as a CAE study, as far as the "
               "memory allows.")
        )
        form.addRow(tr("Parallel runs"), self.spin_parallel)
        self.spin_failure_limit = _number_box(0, 9999, 10)
        self.spin_failure_limit.setSpecialValueText(tr("Never"))
        self.spin_failure_limit.setSuffix(tr(" failures"))
        self.spin_failure_limit.setToolTip(tr("Failed runs in a row"))
        form.addRow(tr("Stop after"), self.spin_failure_limit)
        self._sources.addWidget(runs)

        file = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(file)
        layout.setContentsMargins(0, 0, 0, 0)
        self.btn_browse = QtWidgets.QPushButton(tr("Choose a file\u2026"))
        self.btn_browse.setToolTip(tr("CSV, Excel, JSON or NumPy data"))
        layout.addWidget(self.btn_browse, 0, QtCore.Qt.AlignLeft)
        layout.addWidget(field_hint(tr("One column per input and output of the function.")))
        self._sources.addWidget(file)

        self.at_hand = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.at_hand)
        layout.setContentsMargins(0, 0, 0, 0)
        self.lbl_samples = QtWidgets.QLabel()
        self.lbl_samples.setWordWrap(True)
        layout.addWidget(self.lbl_samples)
        buttons = QtWidgets.QHBoxLayout()
        self.btn_export = QtWidgets.QPushButton(tr("Export as CSV\u2026"))
        self.btn_discard = QtWidgets.QPushButton(tr("Discard"))
        self.btn_discard.setToolTip(tr("Delete these samples and the surrogate trained with them"))
        for button in (self.btn_export, self.btn_discard):
            buttons.addWidget(button)
        buttons.addStretch()
        layout.addLayout(buttons)
        section.body_layout.addWidget(self.at_hand)
        self.show_samples("")
        return section

    def _method_section(self) -> CollapsibleSection:
        section = self.add_section(tr("Method"))
        self.combo_method = _list_box(tr("Method"))
        for method in METHODS:
            self.combo_method.addItem(tr(METHOD_LABELS[method]), method)
        section.body_layout.addWidget(self.combo_method)
        self.lbl_method = field_hint("")
        section.body_layout.addWidget(self.lbl_method)
        self.combo_method.currentIndexChanged.connect(self._describe_method)
        self._describe_method()
        return section

    def _adaptive_section(self) -> CollapsibleSection:
        section = self.add_section(tr("Adaptive sampling"), expanded=False)
        self.chk_adaptive = QtWidgets.QCheckBox(tr("Add samples until it is accurate"))
        self.chk_adaptive.setToolTip(
            tr("Run the function again where this lowers the uncertainty of the surrogate most.")
        )
        section.body_layout.addWidget(self.chk_adaptive)
        options = QtWidgets.QWidget()
        form = FormRows()
        options.setLayout(form)
        defaults = AdaptiveSamplingConfig()
        self.spin_target = QtWidgets.QDoubleSpinBox()
        self.spin_target.setRange(0.5, 0.9999)
        self.spin_target.setDecimals(4)
        self.spin_target.setSingleStep(0.005)
        self.spin_target.setValue(defaults.target_r2)
        self.spin_target.setToolTip(
            tr("1 is a perfect fit. Every output must reach it, twice in a row.")
        )
        form.addRow(tr("Target accuracy (R\u00b2)"), self.spin_target)
        self.spin_round = _number_box(1, 1000, defaults.samples_per_round)
        form.addRow(tr("Samples per round"), self.spin_round)
        self.spin_new_samples = _number_box(1, _MOST_SAMPLES, defaults.max_new_samples, step=10)
        form.addRow(tr("New samples at most"), self.spin_new_samples)
        section.body_layout.addWidget(options)
        options.setVisible(False)
        self.chk_adaptive.toggled.connect(options.setVisible)
        self._adaptive = section
        return section

    def _describe_method(self) -> None:
        own = self.method() == OWN_ARCHITECTURE
        self.lbl_method.setText(tr("Edit the layers on the Architecture tab.") if own else "")
        self.lbl_method.setVisible(own)

    # -- values --------------------------------------------------------------------
    def method(self) -> str:
        return self.combo_method.currentData()

    def runs_function(self) -> bool:
        """Whether the samples are runs of the function, and not from a file."""
        return self._sources.currentIndex() == _RUN

    def choose_source(self, runs_function: bool) -> None:
        self.seg_source.set_index(_RUN if runs_function else _FILE)
        self._sources.setCurrentIndex(_RUN if runs_function else _FILE)
        self.changed.emit()

    def wanted_runs(self) -> tuple[int, int]:
        """Samples to train and to test."""
        return self.spin_samples.value(), self.spin_test_samples.value()

    def suggest_samples(self, inputs: int) -> None:
        """Offer a number for so many inputs, unless somebody entered one."""
        if self._suggests_samples:
            self.spin_samples.setValue(max(_FEWEST_SUGGESTED, _SAMPLES_PER_INPUT * inputs))
            self._suggests_samples = True

    def _keep_samples(self) -> None:
        self._suggests_samples = False

    def run_options(self) -> RunOptions:
        return RunOptions(self.spin_parallel.value() or None, self.spin_failure_limit.value() or None)

    def adaptive_sampling(self) -> AdaptiveSamplingConfig | None:
        """Return the settings, or None if no samples are to be added."""
        return self._adaptive_config() if self.chk_adaptive.isChecked() else None

    def _adaptive_config(self) -> AdaptiveSamplingConfig:
        return AdaptiveSamplingConfig(
            target_r2=self.spin_target.value(),
            samples_per_round=self.spin_round.value(),
            max_new_samples=self.spin_new_samples.value(),
        )

    # -- state ---------------------------------------------------------------------
    def show_state(self, blocker: str, runs: int, running: bool) -> None:
        """Show what prevents a training, or else how often the function will run."""
        self.lbl_blocker.setText(blocker)
        self.lbl_blocker.setVisible(bool(blocker) and not running)
        for section in self._sections:
            section.setEnabled(not running)
        adaptive = self.adaptive_sampling()
        self._adaptive.set_summary(
            tr("Up to {extra:,} new samples", extra=adaptive.max_new_samples)
            if adaptive
            else tr("Off")
        )
        self.lbl_runs.setText(
            tr("At most {count:,} runs of the function", count=runs + adaptive.max_new_samples)
            if adaptive
            else tr_n("{count:,} run of the function", "{count:,} runs of the function", runs)
        )
        # Without added or stored samples, the number is the one that was entered.
        self.lbl_runs.setVisible(not blocker and bool(adaptive or runs not in (0, sum(self.wanted_runs()))))

    def show_samples(self, text: str) -> None:
        """Describe the samples at hand; an empty text hides them."""
        self.lbl_samples.setText(text)
        self.at_hand.setVisible(bool(text))

    # -- project -------------------------------------------------------------------
    def project_data(self) -> dict[str, Any]:
        """Return the settings that belong to a saved project."""
        return {
            "target_node_index": self.combo_function.currentIndex(),
            "data_source": "generate" if self.runs_function() else "upload",
            "n_samples": self.spin_samples.value(),
            "test_samples": self.spin_test_samples.value(),
            "algorithm": self.method(),
            "parallel_runs": self.spin_parallel.value(),
            "max_consecutive_failures": self.run_options().most_failures,
            "adaptive_sampling": {
                "enabled": self.chk_adaptive.isChecked(),
                **asdict(self._adaptive_config()),
            },
        }

    def show_project_data(self, data: Mapping[str, Any]) -> None:
        # -1 comes from a project in which this page was never opened.
        function = data.get("target_node_index", 0)
        if 0 <= function < self.combo_function.count():
            self.combo_function.setCurrentIndex(function)
        self.choose_source(data.get("data_source") == "generate")
        if "n_samples" in data:
            self.spin_samples.setValue(data["n_samples"])
        self._suggests_samples = "n_samples" not in data
        self.spin_test_samples.setValue(data.get("test_samples", 0))
        # The first versions stored the number of the method.
        index = self.combo_method.findData(data.get("algorithm"))
        index = index if "algorithm" in data else int(data.get("algorithm_index", 0))
        self.combo_method.setCurrentIndex(index if 0 <= index < self.combo_method.count() else 0)
        self.spin_parallel.setValue(data.get("parallel_runs", 0))
        self.spin_failure_limit.setValue(data.get("max_consecutive_failures") or 0)
        # Projects of earlier versions call it "active_learning".
        adaptive = data.get("adaptive_sampling") or data.get("active_learning") or {}
        self.chk_adaptive.setChecked(bool(adaptive.get("enabled", False)))
        config = AdaptiveSamplingConfig.from_mapping(adaptive)
        self.spin_target.setValue(config.target_r2)
        self.spin_round.setValue(config.samples_per_round)
        self.spin_new_samples.setValue(config.max_new_samples)


def _list_box(name: str) -> QtWidgets.QComboBox:
    box = QtWidgets.QComboBox()
    box.setAccessibleName(name)
    box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    return box


def _number_box(lowest: int, highest: int, value: int, step: int = 1) -> QtWidgets.QSpinBox:
    box = QtWidgets.QSpinBox()
    box.setRange(lowest, highest)
    box.setValue(value)
    box.setSingleStep(step)
    return box
