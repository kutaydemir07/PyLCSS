# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The controls at the right of the Optimization page."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.number_input import IntegerSpinBox
from pylcss.mdao.optimization import Settings
from pylcss.mdao.optimization.methods import METHODS, NSGA2
from pylcss.mdao.problem import DesignProblem
from pylcss.translation import tr
from pylcss.user_interface.common.choices import add_choices, choose, chosen
from pylcss.user_interface.common.ui_kit import (
    FormRows,
    Notice,
    SettingsColumn,
    field_hint,
)

from .more_settings import MoreSettings
from .objective_rows import ObjectiveRows
from .setting_fields import MAIN_FIELDS, METHOD_HINTS, method_name
from .start_choice import StartChoice

__all__ = ["SettingsPanel"]

_SMALLEST = {"nsga_popsize": 4}
_LARGEST = 100_000_000


class SettingsPanel(SettingsColumn):
    """Objectives, solver and starting point. ``settings`` is always valid."""

    objectives_edited = QtCore.Signal()
    settings_changed = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__(tr("Optimization"))
        # The check costs little and guards against the errors of a surrogate.
        self.settings = Settings(check_real_functions=True)
        self.lbl_hint = Notice()
        self.lbl_hint.hide()
        self.body.addWidget(self.lbl_hint)

        objectives = self.add_section(tr("Objectives"))
        self.objective_rows = ObjectiveRows()
        self.objective_rows.edited.connect(self.objectives_edited)
        objectives.body_layout.addWidget(self.objective_rows)

        method = self.add_section(tr("Method"))
        self._build_method(method.body_layout)

        self.sec_check = self.add_section(tr("Original functions"))
        self._build_check(self.sec_check.body_layout)
        self.sec_check.hide()
        more = self.add_section(tr("More settings"), expanded=False)
        self.more = MoreSettings(self.settings)
        self.more.edited.connect(lambda key, value: self._change(**{key: value}))
        more.body_layout.addWidget(self.more)
        self._sections = (objectives, method, self.sec_check, more)
        self._show_settings()

    def _build_method(self, layout: QtWidgets.QVBoxLayout) -> None:
        self.combo_method = QtWidgets.QComboBox()
        self.combo_method.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_method.setAccessibleName(tr("Solver"))
        add_choices(self.combo_method, METHODS, label=method_name)
        self.combo_method.currentIndexChanged.connect(
            lambda _index: self._change(method=chosen(self.combo_method))
        )
        form = FormRows()
        form.addRow(tr("Solver"), self.combo_method)
        layout.addLayout(form)
        self.lbl_method = field_hint("")
        layout.addWidget(self.lbl_method)

        self._form = FormRows()
        self.start = StartChoice()
        self._form.addRow(tr("Starting point"), self.start)
        self.main_fields: dict[str, QtWidgets.QSpinBox] = {}
        for field in MAIN_FIELDS:
            box = IntegerSpinBox()
            box.setRange(_SMALLEST.get(field.key, 1), _LARGEST)
            box.setGroupSeparatorShown(True)
            box.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
            box.setAccessibleName(field.label)
            box.valueChanged.connect(lambda value, key=field.key: self._change(**{key: value}))
            self._form.addRow(field.label, box)
            self.main_fields[field.key] = box
        layout.addLayout(self._form)

    def _build_check(self, layout: QtWidgets.QVBoxLayout) -> None:
        self.chk_real = QtWidgets.QCheckBox(tr("Check the optimum"))
        self.chk_real.setToolTip(
            tr("Runs the original functions at each optimum, trains the surrogates with them "
               "and searches again until both agree")
        )
        self.chk_real.toggled.connect(lambda on: self._change(check_real_functions=on))
        layout.addWidget(self.chk_real)
        self.spin_real_runs = IntegerSpinBox()
        self.spin_real_runs.setRange(1, 10000)
        self.spin_real_runs.valueChanged.connect(lambda count: self._change(real_runs=count))
        self._check_options = QtWidgets.QWidget()
        form = FormRows()
        self._check_options.setLayout(form)
        form.addRow(tr("Maximum runs"), self.spin_real_runs)
        layout.addWidget(self._check_options)

    # -- settings ------------------------------------------------------------------
    @property
    def pareto(self) -> bool:
        return self.settings.method == NSGA2

    def set_settings(self, settings: Settings) -> None:
        self.settings = settings
        self._show_settings()
        self.settings_changed.emit()

    def _change(self, **values: Any) -> None:
        self.set_settings(replace(self.settings, **values))

    def _show_settings(self) -> None:
        settings = self.settings
        editors = (*self.main_fields.values(), self.combo_method, self.chk_real, self.spin_real_runs)
        blockers = [QtCore.QSignalBlocker(editor) for editor in editors]
        choose(self.combo_method, settings.method)
        self.lbl_method.setText(METHOD_HINTS[settings.method])
        for field in MAIN_FIELDS:
            box = self.main_fields[field.key]
            box.setValue(getattr(settings, field.key))
            self._form.setRowVisible(box, settings.method in field.methods)
        self.chk_real.setChecked(settings.check_real_functions)
        self.spin_real_runs.setValue(settings.real_runs)
        self._check_options.setVisible(settings.check_real_functions)
        self.objective_rows.set_weighted(not self.pareto)
        self.more.show_settings(settings)
        del blockers

    # -- problem and state ---------------------------------------------------------
    def set_problem(self, problem: DesignProblem | None, *, has_surrogates: bool = False) -> None:
        self.sec_check.setVisible(has_surrogates)
        self.refresh(problem)

    def refresh(self, problem: DesignProblem | None) -> None:
        """Follow edits of the shared problem."""
        self.objective_rows.set_outputs(problem.quantities_of_interest if problem else [])
        self.start.set_variables(problem.design_variables if problem else [])

    def set_running(self, running: bool) -> None:
        """A run works on its own copy, so changes would not reach it."""
        for section in self._sections:
            section.setEnabled(not running)

    def set_hint(self, text: str) -> None:
        self.lbl_hint.setText(text)
        self.lbl_hint.setVisible(bool(text))
