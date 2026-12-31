# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Choose a CAE study for a function, and what goes in and comes out."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.system_modeling.study_call import StudyCall, find_study_call, write_study_call
from pylcss.mdao.system_modeling.units import study_result_unit, study_setting_unit
from pylcss.project.links import find_study
from pylcss.translation import N_, tr, tr_message
from pylcss.user_interface.common.ui_kit import FormRows, field_hint

from .value_text import unit_text

__all__ = ["StudyPage"]

logger = logging.getLogger(__name__)

_ANALYSES = {"fea": N_("FEA study"), "impact": N_("Crash study"), "topopt": N_("Topology optimization"),
             "lattice": N_("Lattice infill"), "cfd": N_("CFD study")}
_BODY = {"mass": N_("Mass"), "volume": N_("Volume")}
_FREQUENCY = {"frequencies[0]": N_("First natural frequency")}
_BUCKLING = {"buckling_factors[0]": N_("First buckling load factor")}
_TEMPERATURES = {"max_temperature": N_("Highest temperature"), "min_temperature": N_("Lowest temperature")}
_RESULTS = {
    "fea": {
        "max_stress": N_("Maximum stress"),
        "peak_disp": N_("Maximum displacement"),
        "compliance": N_("Compliance"),
        "strain_energy": N_("Strain energy"),
        "min_safety_factor": N_("Smallest yield safety factor"),
        "reaction_magnitude": N_("Reaction force"),
        **_TEMPERATURES,
        **_BODY,
    },
    "impact": {
        "max_stress": N_("Maximum stress"),
        "peak_disp": N_("Maximum displacement"),
        "absorbed_energy_kj": N_("Absorbed energy"),
        "peak_force": N_("Peak crushing force"),
        "mean_force": N_("Mean crushing force"),
        "crush_force_efficiency": N_("Crush force efficiency"),
        "specific_energy_absorption": N_("Specific energy absorption"),
        "crush_distance": N_("Crush distance"),
        "peak_acceleration_g": N_("Peak acceleration"),
        "delta_v": N_("Velocity change"),
        "n_failed": N_("Number of deleted elements"),
    },
    "topopt": {
        "final_vol_frac": N_("Volume fraction"),
        "compliance": N_("Compliance"),
        "mass": N_("Mass"),
        "volume": N_("Volume of the optimized design"),
        "total_volume": N_("Volume of the design space"),
    },
    "lattice": {
        "volume": N_("Volume"),
        "relative_density": N_("Relative density"),
        "final_vol_frac": N_("Total relative density"),
        "member_thickness": N_("Wall thickness or strut diameter"),
        "min_member_thickness": N_("Thinnest wall or strut"),
        "surface_area": N_("Surface area"),
        "pore_diameter": N_("Pore diameter"),
        "hydraulic_diameter": N_("Hydraulic diameter"),
        "overhang_fraction": N_("Overhang area"),
        "relative_modulus": N_("Isotropic modulus"),
    },
}
_FLOW_INSIDE = {"pressure_loss": N_("Total pressure loss"), "mass_flow": N_("Mass flow")}
_FLOW_AROUND = {
    "drag": N_("Drag force"), "lift": N_("Lift force"),
    "drag_coefficient": N_("Drag coefficient"), "lift_coefficient": N_("Lift coefficient"),
}
_FLOW_SIDE = {"side_force": N_("Side force"), "side_force_coefficient": N_("Side force coefficient")}
_FLOW = {"max_velocity": N_("Highest velocity"), "min_pressure": N_("Lowest pressure")}
_FLOW_HEAT = {"heat": N_("Heat into the fluid"), **_TEMPERATURES}
_RESULTS_OF_FEA = {  # analyses that have no stress
    "Modal": {**_FREQUENCY, **_BODY},
    "Linear Buckling": {**_BUCKLING, **_BODY},
    "Heat Transfer": {**_TEMPERATURES, **_BODY},
}


@dataclass(frozen=True)
class _Study:
    """What a study offers."""

    analysis: str = ""
    parameters: Sequence[str] = ()
    settings: Mapping[str, str] = field(default_factory=dict)  # key and what the list shows
    results: Mapping[str, str] = field(default_factory=dict)
    cases: Sequence[str] = ()


def _read_study(path: Path) -> _Study:
    from pylcss.cae.studies.model import Study
    from pylcss.cae.studies.runtime import discover_override_controls, study_analysis

    data = json.loads(path.read_text(encoding="utf-8"))
    study = Study.from_dict(data, str(path.parent))
    analysis = study_analysis(data)
    results = _RESULTS.get(analysis, {})
    if analysis == "fea":
        results = _RESULTS_OF_FEA.get(str(study.solver.get_property("analysis_type")), results)
    elif analysis == "cfd":
        results = _flow_results(study)
    settings = {}
    for control in discover_override_controls(data):
        value = control["value"]
        number = f"{value:g}" if isinstance(value, float) else str(value)
        unit = unit_text(study_setting_unit(analysis, control["key"]) or "")
        settings[control["key"]] = f"{control['item']}: {tr(control['label'])} ({f'{number} {unit}'.strip()})"
    return _Study(analysis, sorted(study.geometry_parameters()), settings, results,
                  [case.name for case in study.load_cases])


def _flow_results(study: Any) -> dict[str, str]:
    """The results of the whole flow, and those of its boundary conditions."""
    from pylcss.cae.studies.flow_results import flow_result_names

    solver = study.solver
    results = {**(_FLOW_AROUND if solver.is_external else _FLOW_INSIDE),
               **(_FLOW_SIDE if solver.is_external and not solver.get_property("two_dimensional") else {}),
               **_FLOW, **(_FLOW_HEAT if solver.has_heat else {})}
    return results | {key: f"{subject}: {tr(title)}" for key, (title, subject) in flow_result_names(study).items()}


class StudyPage(QtWidgets.QScrollArea):
    """Fields that write the lines of the function that run a study."""

    code_ready = QtCore.Signal(str)

    def __init__(self, studies: Sequence[tuple[str, str]], units: Mapping[str, str]) -> None:
        super().__init__()
        self._units = units  # of the variables
        self._study = _Study()
        self._known: StudyCall | None = None  # what the code says
        self._names: tuple[list[str], list[str]] = ([], [])
        self._fields: tuple[dict[str, QtWidgets.QComboBox], ...] = ({}, {})

        self.files = _choices(tr("CAE study"), tr("Choose a study"))
        for name, path in studies:
            self.files.addItem(name, path)
        self.files.activated.connect(lambda _index: self._open(self.files.currentData()))
        browse = QtWidgets.QPushButton(tr("Browse\u2026"))
        browse.clicked.connect(self._browse)
        self.state = field_hint("")
        self._cases = _choices(tr("Load case"), "")
        self._forms = (FormRows(), FormRows())
        self._write = QtWidgets.QPushButton()
        self._write.clicked.connect(self._write_code)
        for button in (browse, self._write):  # Return means OK in this window
            button.setAutoDefault(False)

        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.files, 1)
        row.addWidget(browse)
        layout.addLayout(row)
        layout.addWidget(self.state)
        self._case_form = FormRows()
        self._case_form.addRow(tr("Load case"), self._cases)
        layout.addLayout(self._case_form)
        self._titles = []
        for title, form in ((tr("Inputs"), self._forms[0]), (tr("Outputs"), self._forms[1])):
            label = QtWidgets.QLabel(title)
            label.setObjectName("GroupTitle")
            self._titles.append(label)
            layout.addWidget(label)
            layout.addLayout(form)
        layout.addWidget(self._write, 0, QtCore.Qt.AlignLeft)
        layout.addStretch()
        self.setWidget(page)
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._show_study()

    # -- from the function -------------------------------------------------------
    def is_used(self) -> bool:
        """Whether the function runs a study already."""
        return self._known is not None

    def read(self, code: str) -> None:
        """Show what the code of the function says."""
        found = find_study_call(code)
        call = found[0] if found else None
        if call == self._known:
            return
        self._known = call
        if call is not None:
            self._open(call.path, call)
        self._show_study()

    def set_ports(self, inputs: Sequence[str], outputs: Sequence[str]) -> None:
        if self._names != (list(inputs), list(outputs)):
            self._names = (list(inputs), list(outputs))
            self._show_study()

    # -- study -------------------------------------------------------------------
    def _browse(self) -> None:
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, tr("Choose a study"), str(self.files.currentData() or ""), tr("PyLCSS studies (*.study);;All files (*)")
        )
        if path:
            self._open(QtCore.QDir.toNativeSeparators(path))

    def _open(self, path: str, call: StudyCall | None = None) -> None:
        """Show what a study offers; ``call`` says what is chosen already."""
        if self.files.findData(path) < 0:
            self.files.addItem(Path(path).stem, path)
        self.files.setCurrentIndex(self.files.findData(path))
        self._study, problem = _Study(), ""
        file = find_study(path) or Path(path)
        if not file.is_file():
            problem = tr("This file does not exist.")
        else:
            try:
                self._study = _read_study(file)
            except Exception as exc:
                logger.debug("A study could not be read.", exc_info=True)
                problem = tr("This study cannot be read: {exc}", exc=tr_message(exc))
        self._say(problem or tr(_ANALYSES.get(self._study.analysis, "")), problem=bool(problem))
        self._show_study(call)

    def _say(self, text: str, *, problem: bool = False) -> None:
        self.state.setText(text)
        self.state.setObjectName("EntryNotice" if problem else "FieldHint")
        self.state.style().unpolish(self.state)
        self.state.style().polish(self.state)

    def _show_study(self, call: StudyCall | None = None) -> None:
        """Offer the study's settings to every input and its results to every output."""
        chosen = [{name: box.currentData() for name, box in fields.items()} for fields in self._fields]
        if call is not None:
            chosen = [
                {**{name: ("parameter", key) for key, name in call.parameters.items()},
                 **{name: ("setting", key) for key, name in call.settings.items()}},
                dict(call.results),
            ]
        study, ready = self._study, bool(self._study.analysis)
        sources = [(tr("Geometry: {name}", name=name), ("parameter", name)) for name in study.parameters]
        sources += [(text, ("setting", key)) for key, text in study.settings.items()]
        results = []
        for result, label in study.results.items():
            unit = unit_text(study_result_unit(result) or "")
            results.append((f"{tr(label)} [{unit}]" if unit else tr(label), result))
        sides = ((sources, tr("Not used by the study")), (results, tr("Calculated in the code")))
        self._fields = ({}, {})
        for side, (offers, nothing) in enumerate(sides):
            form = self._forms[side]
            while form.rowCount():
                form.removeRow(0)
            self._titles[side].setVisible(ready and bool(self._names[side]))
            for name in self._names[side] if ready else ():
                box = _choices(name, tr("Choose\u2026"))
                for text, value in [(nothing, ""), *offers]:
                    box.addItem(text, value)
                by_name = ("parameter", name) if side == 0 else name
                wanted = chosen[side].get(name)
                if call is not None and wanted is None:
                    wanted = ""  # the code leaves it out on purpose
                box.setCurrentIndex(box.findData(wanted if wanted is not None else by_name))
                form.addRow(name, box)
                self._fields[side][name] = box
        self._cases.clear()
        self._cases.addItems(list(study.cases))
        if call is not None and call.case:
            self._cases.setCurrentText(call.case)
        self._case_form.setRowVisible(0, len(study.cases) > 1)
        self._write.setVisible(ready)
        self._write.setText(tr("Update the code") if self.is_used() else tr("Insert the code"))

    # -- code --------------------------------------------------------------------
    def _write_code(self) -> None:
        inputs, outputs = ({name: box.currentData() for name, box in fields.items()} for fields in self._fields)
        open_names = [name for name, value in (*inputs.items(), *outputs.items()) if value is None]
        if open_names:
            self._say(tr("Choose something for {names}.", names=", ".join(open_names)), problem=True)
            return
        self._say(tr(_ANALYSES[self._study.analysis]))
        targets = {name: value for name, value in inputs.items() if value}
        call = StudyCall(
            self._study.analysis,
            str(self.files.currentData()).replace("\\", "/"),
            self._cases.currentText() if len(self._study.cases) > 1 and self._cases.currentIndex() else "",
            {key: name for name, (kind, key) in targets.items() if kind == "parameter"},
            {key: name for name, (kind, key) in targets.items() if kind == "setting"},
            {name: result for name, result in outputs.items() if result},
        )
        self.code_ready.emit(write_study_call(call, self._units))


def _choices(name: str, hint: str) -> QtWidgets.QComboBox:
    """A list box that may be narrower than its entries."""
    box = QtWidgets.QComboBox()
    box.setAccessibleName(name)
    box.setPlaceholderText(hint)
    box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(12)
    box.setMaxVisibleItems(16)
    box.setStyleSheet("QComboBox { combobox-popup: 0; }")  # a list that scrolls, not one over the whole screen
    box.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
    return box
