# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Saving and loading of the solution-space page."""

from __future__ import annotations

import dataclasses
import logging
import os
import tempfile
from itertools import repeat
from pathlib import Path

import h5py
import numpy as np

from pylcss.io_manager.project_io import atomic_json_dump, load_json_object
from pylcss.mdao.problem import DesignProblem
from pylcss.mdao.system_modeling.model import SystemModel
from pylcss.project.records import read_record, write_record
from pylcss.translation import stored, tr, tr_message

from .results import RunOrigin, SolutionResult
from .settings import FAMILY, SEVERAL_BOXES
from .stored_results import (
    boxes_from_record,
    boxes_to_record,
    family_from_record,
    family_to_record,
    solution_from_record,
)

logger = logging.getLogger(__name__)

__all__ = ["PersistenceMixin"]

_JSON_NAME = "solution_space.json"
_H5_NAME = "solution_space.h5"
_RESULT_NAME = "solution_space_results.npz"  # several boxes and the product family
_SAMPLE_KEYS = ("points", "qoi_values", "is_good", "is_bad", "violation_idx")


def _to_json(value):
    """Plain JSON data; infinite and missing numbers become text such as "-inf"."""
    if isinstance(value, dict):
        return {key: _to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_json(value.tolist())
    if isinstance(value, np.generic):
        return _to_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _with_numbers(items, keys):
    """Copies of saved variables with ``keys`` read back as numbers."""
    return [
        {**item, **{key: float(item[key]) for key in keys if key in item}}
        for item in items
    ]


def _stored_problem(stored: dict) -> DesignProblem:
    """Recreate a problem from its saved description, without a system model."""
    try:
        problem = DesignProblem(stored["name"])
        problem.design_variables = _with_numbers(
            stored["design_variables"], ("min", "max")
        )
        problem.parameters = _with_numbers(stored.get("parameters", []), ("value",))
        problem.quantities_of_interest = _with_numbers(
            stored["quantities_of_interest"], ("min", "max", "weight")
        )
        problem.requirement_sets = {
            variant: {
                output: {key: float(value) for key, value in limits.items()}
                for output, limits in overrides.items()
            }
            for variant, overrides in stored.get("requirement_sets", {}).items()
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"{_JSON_NAME} is damaged: the design problem cannot be read "
            f"({type(exc).__name__}: {exc})."
        ) from exc
    return problem


class PersistenceMixin:
    def project_data(self) -> dict:
        """Return what belongs to a saved project, without the sampled points."""
        problem_data = None
        if self.problem:
            problem_data = {
                "name": self.problem.name,
                "design_variables": self.problem.design_variables,
                "parameters": self.problem.parameters,
                "quantities_of_interest": self.problem.quantities_of_interest,
                "requirement_sets": self.problem.requirement_sets,
                # Large numerical arrays live only in the HDF5 companion.
                "samples": {},
                "results": {},
                "n_samples": self.settings_panel.sample_size_spin.value(),
            }
        # Several boxes are stored with the results; none may pass for the single box.
        boxes = self.boxes
        several = boxes.found is not None and bool(boxes.found.boxes)
        data = {
            "version": "1.0",
            "code": self.system_code,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "problem_data": problem_data,
            "model_ranges": self._model_ranges,
            "model_colors": self._model_colors,
            "variant_descriptions": self.variants.descriptions,
            "qoi_colors": self.qoi_colors,
            "design_plots": [list(card.axis_names) for card in self.plots_page.cards],
            "settings": self.settings_panel.values(),
            "held_ranges": boxes.held,
            "dv_par_box": None if several or self.problem is None else boxes.bounds,
            "result": None if several or boxes.result is None else dataclasses.asdict(boxes.result),
            "several_boxes": [box.bounds for box in boxes.found.boxes] if several else [],
            "optimal_point": boxes.optimum,
        }
        return _to_json(data)

    def result_identity(self) -> tuple:
        """What makes up the box or boxes on display; empty without a result."""
        return self.boxes.identity()

    def family_identity(self) -> tuple:
        """What makes up the product family on display; empty without one."""
        return () if self.family is None else (self.family,)

    def save_result(self, folder_path) -> None:
        """Save several boxes and the product family; a single box is in the JSON."""
        record = {}
        if self.boxes.found is not None:
            record["several_boxes"] = {"found": boxes_to_record(self.boxes.found), **self.boxes.record()}
        if self.family is not None:
            record["family"] = {
                "results": family_to_record(self.family),
                "origin": dataclasses.astuple(self.family_answer.origin),
            }
        if record:
            write_record(Path(folder_path) / _RESULT_NAME, record)

    def load_result(self, folder_path) -> None:
        """Show what ``save_result`` saved, for the problem that was loaded before."""
        path = Path(folder_path) / _RESULT_NAME
        if self.problem is None or not path.is_file():
            return
        record = read_record(path)
        if "family" in record:
            self._show_family(family_from_record(record["family"]["results"]), RunOrigin(*record["family"]["origin"]))
            self.settings_panel.show_method(FAMILY)
        if "several_boxes" in record:
            several = record["several_boxes"]
            self.boxes.use_several(
                boxes_from_record(several["found"]), RunOrigin(*several["origin"]), several["computed_bounds"]
            )
            self._offer_boxes()
            self.boxes.select(self.settings_panel.boxes_table.choose(several["view"]))
            self.settings_panel.show_method(SEVERAL_BOXES)
            self.refresh_result_state()
            self.plots_page.draw()

    def save_to_folder(self, folder_path):
        """Save the page with its sampled points into a project folder."""
        folder = Path(folder_path)
        data = self.project_data()
        data["plot_sample_ranges"] = [
            card.sample_range and [card.sample_range.start, card.sample_range.stop]
            for card in self.plots_page.cards
        ]

        # The companion is always replaced, also when it is empty: a state without
        # samples must not pick up arrays of an older save. Both files are complete
        # before either old one is touched.
        fd, temporary_h5 = tempfile.mkstemp(
            prefix=".solution_space.", suffix=".h5.tmp", dir=folder
        )
        os.close(fd)
        try:
            with h5py.File(temporary_h5, "w") as h5f:
                h5f.attrs["format"] = "pylcss-solution-space"
                h5f.attrs["version"] = 1
                if self.last_samples is not None:
                    group = h5f.create_group("last_samples")
                    for key in _SAMPLE_KEYS:
                        group.create_dataset(key, data=self.last_samples[key])
            atomic_json_dump(data, folder / _JSON_NAME)
            os.replace(temporary_h5, folder / _H5_NAME)
        finally:
            Path(temporary_h5).unlink(missing_ok=True)

    def load_from_folder(self, folder_path, run_code=True) -> list[str]:
        """Load the problem, a single box, and the sampled points from a folder.

        Returns one sentence per part that could not be restored; the page shows
        them too. With ``run_code=False`` nothing from the project is executed:
        variables, limits, and results are restored, but the model is not started.
        Raises ``ValueError`` when the saved state cannot be read at all.
        """
        folder = Path(folder_path)
        self.forget_problem()
        if not (folder / _JSON_NAME).is_file():
            return self._report_missing(
                [tr("{json_name} is missing: variables, limits and results were not restored.",
                    json_name=_JSON_NAME)]
            )
        data = load_json_object(folder / _JSON_NAME, required_keys=("version",))
        self.settings_panel.set_values(data.get("settings", {}))
        if not data.get("problem_data"):
            return []  # saved before a model was built

        missing = []
        problem = _stored_problem(data["problem_data"])
        code = data.get("code")
        if code:
            problem.set_system_code(code)
            if run_code:
                missing += self._start_stored_model(problem, code)
        else:
            missing.append(
                tr("The project holds no model code. Compute starts the model again.")
            )

        self.problem = problem
        self.system_code = code
        self._model_ranges = data.get("model_ranges", {})
        self._model_colors = data.get("model_colors", {})
        self.variants.descriptions = data.get("variant_descriptions", {})
        self.qoi_colors = data.get("qoi_colors", {})
        sample_size = int(data["problem_data"].get("n_samples", 0))
        if sample_size:
            self.settings_panel.sample_size_spin.setValue(sample_size)
        self._has_sampled = False
        self._show_new_problem(keep_plots=False, keep_result=False)

        self._restore_box(data)
        if data.get("unsaved_boxes"):
            missing.append(
                tr("An earlier version did not store several boxes. Compute them again.")
            )
        self._restore_plots(data.get("design_plots", []))
        missing += self._load_samples(
            folder / _H5_NAME, data.get("plot_sample_ranges")
        )
        self._drawn_state = None
        self._report_missing(missing)
        self.refresh_result_state()
        return missing

    def _start_stored_model(self, problem, code) -> list[str]:
        """Import the saved model code; returns what went wrong."""
        outputs = [
            {**item, "req_min": item["min"], "req_max": item["max"]}
            for item in problem.quantities_of_interest
        ]
        try:
            model = SystemModel.from_code_string(
                problem.name, code, problem.design_variables, outputs
            )
        except Exception as exc:
            logger.warning("The saved system model could not be started", exc_info=True)
            return [
                tr("The saved model could not be started ({exc}). "
                "Compute starts the model again.", exc=tr_message(exc))
            ]
        problem.set_system_model(model.system_function)
        return []

    def _restore_box(self, data):
        """Restore the box and, when there was a run, what is known about it."""
        for name, sides in data.get("held_ranges", {}).items():
            self.boxes.hold(self.inputs.index(name), tuple(map(float, sides)))
        if data.get("dv_par_box") is None:
            return
        box = np.array(data["dv_par_box"], dtype=float)
        if box.shape != (len(self.inputs), 2):
            raise ValueError(f"{_JSON_NAME} is damaged: the box does not fit.")
        result = None
        if data.get("result") is not None:
            result = solution_from_record(data["result"])
        elif "result" not in data and not np.allclose(box, self.boxes.bounds, rtol=1e-9):
            # Earlier versions stored the box alone.
            result = SolutionResult(
                fingerprint=self.problem.fingerprint(),
                tone="warning",
                headline=stored("Box from an earlier project file"),
                detail=stored(
                    "Its share of good designs was not stored. Compute again to "
                    "test it."
                ),
                boxes=[("", box.copy())],
            )
        optimum = data.get("optimal_point")
        self.boxes.restore(box, result, None if optimum is None else np.array(optimum, dtype=float))

    def _restore_plots(self, design_plots):
        if not design_plots:
            return
        self.plots_page.clear()
        for names in design_plots:
            # An earlier version filled the axes that a plot does not have with None.
            self.plots_page.add([name for name in names if name], sample=False)

    def _load_samples(self, path, ranges) -> list[str]:
        """Restore the evaluated designs; returns what is missing."""
        if not path.is_file():
            return [tr("{name} is missing: the evaluated designs were not restored.", name=path.name)]
        try:
            with h5py.File(path, "r") as h5f:
                if "last_samples" not in h5f:
                    return []
                group = h5f["last_samples"]
                pooled = {key: group[key][()] for key in _SAMPLE_KEYS}
        except (OSError, KeyError) as exc:
            logger.warning("Saved samples are unreadable", exc_info=True)
            return [tr("{name} is damaged: designs were not restored ({exc}).",
                       name=path.name, exc=tr_message(exc))]
        if (len(pooled["points"]), len(pooled["qoi_values"])) != (
            len(self.inputs),
            len(self.outputs),
        ):
            return [tr("{name} belongs to another model: designs not restored.", name=path.name)]
        # Earlier versions stored no ranges and showed all points in every plot.
        for card, limits in zip(self.plots_page.cards, ranges or repeat([None])):
            card.sample_range = slice(*limits) if limits else None
        self.last_samples = pooled
        self._judged_limits = None
        self._judge_samples()
        self._publish_samples()
        self._has_sampled = True
        return []

    def _report_missing(self, missing) -> list[str]:
        self._run_note = " ".join(missing)
        self._show_card()
        return missing
