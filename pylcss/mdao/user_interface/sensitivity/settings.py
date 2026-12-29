# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The settings of the Sensitivity page: which inputs vary, how, and how accurate the indices get."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.sensitivity.analysis import can_vary, nominal_value
from pylcss.mdao.sensitivity.design import DISTRIBUTIONS, runs_per_base_sample
from pylcss.mdao.user_interface.run_control import duration_text
from pylcss.translation import tr
from pylcss.user_interface.common.choices import add_choices, choose
from pylcss.user_interface.common.ui_kit import FormRows, Notice, SettingsColumn

from .labels import distribution_label

__all__ = ["SettingsPanel"]

_ACCURACIES = (0.1, 0.05, 0.02, 0.01)
_ACCURACY = 0.05
_LIMITS = tuple(2**exponent for exponent in range(6, 16))  # base samples
_LIMIT = 16_384
_SEED = 42
_VISIBLE_ROWS = 10
_DECADES = 1e3  # a range with this ratio is log-uniform by itself


class SettingsPanel(SettingsColumn):
    """Everything a person sets before a run."""

    inputs_changed = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__(tr("Sensitivity"))
        self.hint = Notice()
        self.body.addWidget(self.hint)

        inputs = self.add_section(tr("Design variables"))
        self.table = _InputTable()
        self.table.inputs_changed.connect(self._on_inputs_changed)
        inputs.body_layout.addWidget(self.table)

        accuracy = self.add_section(tr("Accuracy"))
        form = FormRows()
        self.combo_accuracy = QtWidgets.QComboBox()
        self.combo_accuracy.setToolTip(
            tr("Half the width of the 95% confidence interval of S1 and ST. The run ends when every index has it.")
        )
        for value in _ACCURACIES:
            self.combo_accuracy.addItem(f"\u00b1{value}", value)
        choose(self.combo_accuracy, _ACCURACY)
        form.addRow(tr("Index tolerance"), self.combo_accuracy)
        self.combo_limit = QtWidgets.QComboBox()
        self.combo_limit.setToolTip(tr("The run ends here even if the indices are less accurate."))
        for samples in _LIMITS:
            self.combo_limit.addItem("", samples)
        choose(self.combo_limit, _LIMIT)
        form.addRow(tr("Maximum evaluations"), self.combo_limit)
        accuracy.body_layout.addLayout(form)

        more = self.add_section(tr("More settings"), expanded=False)
        form = FormRows()
        self.spin_seed = QtWidgets.QSpinBox()
        self.spin_seed.setRange(0, 2_147_483_647)
        self.spin_seed.setValue(_SEED)
        self.spin_seed.setToolTip(tr("With the same seed, a run repeats exactly."))
        form.addRow(tr("Seed"), self.spin_seed)
        more.body_layout.addLayout(form)

        self._sections = (inputs, accuracy, more)
        self.seconds: float | None = None  # of one evaluation, if it is known
        self._write_evaluations()

    # -- what is set -------------------------------------------------------------
    @property
    def accuracy(self) -> float:
        return self.combo_accuracy.currentData()

    @property
    def base_samples(self) -> int:
        """At most."""
        return self.combo_limit.currentData()

    @property
    def seed(self) -> int:
        return self.spin_seed.value()

    @property
    def held(self) -> dict[str, float]:
        """The inputs that keep one value, and this value."""
        return self.table.held()

    @property
    def distributions(self) -> dict[str, str]:
        """The distribution of every input that varies."""
        return self.table.distributions()

    @staticmethod
    def choice_with(wanted: int) -> int:
        """The smallest choice with at least so many base samples, or the largest one."""
        return next((samples for samples in _LIMITS if samples >= wanted), _LIMITS[-1])

    def choose_base_samples(self, wanted: int) -> None:
        """Select the nearest choice; older projects can hold any number."""
        choose(self.combo_limit, min(_LIMITS, key=lambda samples: abs(math.log2(samples / max(wanted, 1)))))

    # -- what is shown -----------------------------------------------------------
    def set_variables(self, variables: Sequence[Mapping[str, Any]]) -> None:
        self.table.set_variables(variables)
        self._write_evaluations()

    def set_seconds(self, seconds: float | None) -> None:
        """Tell how long one evaluation takes, or that nobody knows."""
        self.seconds = seconds
        self._write_evaluations()

    def set_state(self, hint: str, *, running: bool) -> None:
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        for section in self._sections:  # a run works on its own copy of them
            section.setEnabled(not running)

    def evaluations(self, base_samples: int) -> str:
        """How many evaluations a run needs, and its time if that is known."""
        count = base_samples * runs_per_base_sample(len(self.distributions))
        if self.seconds is None:
            return f"{count:,}"
        return tr("{count:,} ({time})", count=count, time=duration_text(count * self.seconds))

    def _on_inputs_changed(self) -> None:
        self._write_evaluations()
        self.inputs_changed.emit()

    def _write_evaluations(self) -> None:
        for row, samples in enumerate(_LIMITS):
            self.combo_limit.setItemText(row, self.evaluations(samples))

    # -- project -------------------------------------------------------------------
    def project_data(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "n_samples": self.base_samples,
            "random_seed": self.seed,
            **self.table.project_data(),
        }

    def forget_inputs(self) -> None:
        """Start again for another model."""
        self.table.load({}, {})

    def load(self, data: Mapping[str, Any], variables: Sequence[Mapping[str, Any]]) -> None:
        """Take over the settings of a project.

        Without the second order, the older versions needed about half the evaluations for one
        base sample, so half the base samples are the same effort and accuracy.
        """
        choose(self.combo_accuracy, data.get("accuracy", _ACCURACY))
        samples = data.get("n_samples", _LIMIT)
        self.choose_base_samples(samples if data.get("calc_second_order", True) else samples // 2)
        self.spin_seed.setValue(data.get("random_seed", _SEED))
        held = data.get("held_variables", {})
        distributions = {name: key for name, key in data.get("distributions", {}).items() if key in DISTRIBUTIONS}
        if not isinstance(held, Mapping):
            # Older projects hold the names only, and used Uniform for inputs that they do not list.
            held = dict.fromkeys(held)
            distributions = {str(item["name"]): "unif" for item in variables} | distributions
        self.table.load(held, distributions)
        self.set_variables(variables)


class _InputTable(QtWidgets.QTableWidget):
    """One row per input: whether it varies, and its distribution or the value it keeps."""

    inputs_changed = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__(0, 2)
        self._variables: list[dict[str, Any]] = []
        self._held: dict[str, float | None] = {}  # None stands for the nominal value
        self._distributions: dict[str, str] = {}  # those that somebody chose
        self.setHorizontalHeaderLabels([tr("Design variable"), tr("Distribution")])
        self.horizontalHeaderItem(0).setToolTip(tr("A design variable without a tick keeps one value."))
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(48)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.setTabKeyNavigation(False)
        header = self.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Fixed)
        header.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.setColumnWidth(1, 128)
        self.itemChanged.connect(self._on_tick_changed)
        for text, vary in ((tr("Vary all design variables"), True), (tr("Hold all design variables"), False)):
            action = QtGui.QAction(text, self)
            action.triggered.connect(lambda _checked=False, vary=vary: self._vary_all(vary))
            self.addAction(action)
        self.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)

    # -- what is set -------------------------------------------------------------
    def held(self) -> dict[str, float]:
        return {item["name"]: self._held_value(item) for item in self._variables if self._is_held(item)}

    def distributions(self) -> dict[str, str]:
        return {item["name"]: self._distribution(item) for item in self._variables if self._varies(item)}

    def project_data(self) -> dict[str, Any]:
        """What somebody chose; the rest follows from the problem."""
        return {"held_variables": dict(self._held), "distributions": dict(self._distributions)}

    def _is_held(self, variable: Mapping[str, Any]) -> bool:
        return variable["name"] in self._held

    def _varies(self, variable: Mapping[str, Any]) -> bool:
        return can_vary(variable) and not self._is_held(variable)

    def _held_value(self, variable: Mapping[str, Any]) -> float:
        value = self._held.get(variable["name"])
        return nominal_value(variable if value is None else {**variable, "value": value})

    def _distribution(self, variable: Mapping[str, Any]) -> str:
        """The chosen distribution, or the usual one for the range."""
        low, high = float(variable["min"]), float(variable["max"])
        chosen = self._distributions.get(variable["name"])
        if chosen is None:
            return "logunif" if low > 0.0 and high / low >= _DECADES else "unif"
        return "unif" if chosen == "logunif" and low <= 0.0 else chosen

    # -- rows ----------------------------------------------------------------------
    def load(self, held: Mapping[str, float | None], distributions: Mapping[str, str]) -> None:
        self._held, self._distributions = dict(held), dict(distributions)

    def set_variables(self, variables: Sequence[Mapping[str, Any]]) -> None:
        self._variables = [dict(item) for item in variables]
        with QtCore.QSignalBlocker(self):
            self.setRowCount(len(self._variables))
            for row in range(len(self._variables)):
                self._write_row(row)
        shown = min(len(self._variables), _VISIBLE_ROWS)
        self.setFixedHeight(self.horizontalHeader().sizeHint().height() + sum(map(self.rowHeight, range(shown))) + 4)

    def _write_row(self, row: int) -> None:
        variable = self._variables[row]
        unit = str(variable.get("unit") or "-")
        limits = tr("{low:.4g} to {high:.4g}", low=float(variable["min"]), high=float(variable["max"]))
        if variable.get("step"):
            limits = tr("{limits}, step {step:.4g}", limits=limits, step=variable["step"])
        cell = QtWidgets.QTableWidgetItem(f"{variable['name']}\n{limits}" + ("" if unit == "-" else f" {unit}"))
        cell.setToolTip("\n".join(filter(None, (variable.get("label"), cell.text()))))
        if can_vary(variable):
            cell.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            cell.setCheckState(QtCore.Qt.Unchecked if self._is_held(variable) else QtCore.Qt.Checked)
        else:
            cell.setFlags(QtCore.Qt.ItemIsEnabled)
        self.setItem(row, 0, cell)
        previous = self.cellWidget(row, 1)
        if previous is not None:
            previous.hide()  # it lives until the next event
        if self._varies(variable):
            self.setCellWidget(row, 1, self._distribution_box(variable))
        elif can_vary(variable):
            self.setCellWidget(row, 1, self._value_field(variable))
        else:
            self.removeCellWidget(row, 1)

    def _distribution_box(self, variable: Mapping[str, Any]) -> QtWidgets.QComboBox:
        box = QtWidgets.QComboBox()
        offered = [key for key in DISTRIBUTIONS if key != "logunif" or float(variable["min"]) > 0.0]
        add_choices(box, offered, distribution_label)
        for key, tip in (("logunif", tr("Every decade of the range gets the same number of samples.")),
                         ("norm", tr("The range covers three standard deviations to both sides of its middle."))):
            if key in offered:
                box.setItemData(box.findData(key), tip, QtCore.Qt.ToolTipRole)
        choose(box, self._distribution(variable))
        box.setAccessibleName(tr("Distribution of {name}", name=variable["name"]))
        box.currentIndexChanged.connect(
            lambda _index: self._choose_distribution(variable["name"], box.currentData()))
        return box

    def _value_field(self, variable: Mapping[str, Any]) -> QtWidgets.QLineEdit:
        field = QtWidgets.QLineEdit(f"{self._held_value(variable):.6g}")
        field.setToolTip(tr("The design variable keeps this value."))
        field.setAccessibleName(tr("Value of {name}", name=variable["name"]))
        validator = QtGui.QDoubleValidator(field)
        validator.setLocale(QtCore.QLocale.c())
        field.setValidator(validator)
        field.editingFinished.connect(lambda: self._hold_at(variable, field))
        return field

    # -- edits -----------------------------------------------------------------------
    def _on_tick_changed(self, cell: QtWidgets.QTableWidgetItem) -> None:
        if cell.column() == 0:
            self._vary(cell.row(), cell.checkState() == QtCore.Qt.Checked)
            self.inputs_changed.emit()

    def _vary(self, row: int, vary: bool) -> None:
        name = self._variables[row]["name"]
        if vary:
            self._held.pop(name, None)
        else:
            self._held.setdefault(name, None)
        with QtCore.QSignalBlocker(self):
            self._write_row(row)

    def _vary_all(self, vary: bool) -> None:
        for row, variable in enumerate(self._variables):
            if can_vary(variable):
                self._vary(row, vary)
        self.inputs_changed.emit()

    def _choose_distribution(self, name: str, distribution: str) -> None:
        self._distributions[name] = distribution
        self.inputs_changed.emit()

    def _hold_at(self, variable: Mapping[str, Any], field: QtWidgets.QLineEdit) -> None:
        value = nominal_value({**variable, "value": float(field.text())})
        field.setText(f"{value:.6g}")
        if value != self._held_value(variable):
            self._held[variable["name"]] = value
            self.inputs_changed.emit()
