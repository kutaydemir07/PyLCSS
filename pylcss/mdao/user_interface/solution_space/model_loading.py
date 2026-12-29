# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Take a built system model into the solution-space page."""

from __future__ import annotations

import logging

from PySide6 import QtWidgets

from pylcss.mdao.problem import DesignProblem
from pylcss.translation import tr

from .color_dialog import ColorDialog
from .colors import color_of_limit

logger = logging.getLogger(__name__)

__all__ = ["ModelLoadingMixin"]

# Entries of a variable that the analysis pages let the user change.
_USER_KEYS = ("min", "max", "minimize", "maximize", "weight", "scale", "value")


def _range_of(item) -> list:
    """Unit, limits, and role of one variable in a form that survives JSON."""
    return [
        item.get("unit"),
        repr(float(item["min"])),
        repr(float(item["max"])),
        bool(item.get("minimize")),
        bool(item.get("maximize")),
    ]


def _variables(problem: DesignProblem) -> list[dict]:
    return problem.design_variables + problem.quantities_of_interest


def _keep_user_edits(
    old: DesignProblem, new: DesignProblem, old_ranges: dict, new_ranges: dict
) -> list[str]:
    """Copy edits from ``old`` for variables the model still describes the same way.

    Returns the variables whose edits were dropped because the model changed.
    """
    before = {item["name"]: item for item in _variables(old)}
    dropped = []
    for item in _variables(new):
        name = item["name"]
        edited = before.get(name)
        if edited is None:
            continue
        if old_ranges.get(name) == new_ranges[name]:
            item.update({key: edited[key] for key in _USER_KEYS if key in edited})
        elif _range_of(edited) not in (old_ranges.get(name), new_ranges[name]):
            dropped.append(name)
    units = {item["name"]: item["unit"] for item in new.quantities_of_interest}
    new.requirement_sets = {
        variant: {
            output: limits
            for output, limits in overrides.items()
            if output in units
            and before.get(output, {}).get("unit") == units[output]
        }
        for variant, overrides in old.requirement_sets.items()
    }
    return dropped


def _quantities(problem: DesignProblem) -> list[tuple]:
    """What the sides of a box and the values of its points mean."""
    return [(item["name"], item.get("unit"))
            for item in (*problem.design_variables, *problem.quantities_of_interest)]


class ModelLoadingMixin:
    def load_models(self, models):
        """Take over the built model; a project has one."""
        (model,) = models
        self._load_model(model)

    def _load_model(self, model):
        """Replace the problem; edits survive if the model has not changed there."""
        previous, previous_ranges = self.problem, self._model_ranges
        previous_colors = self._model_colors
        try:
            problem = DesignProblem.from_model(model)
        except Exception:
            self.forget_problem()
            raise
        ranges = {item["name"]: _range_of(item) for item in _variables(problem)}
        colors = {item["name"]: item.get("color") for item in model.outputs}
        same_system = previous is not None and previous.name == problem.name
        dropped = []
        if same_system:
            dropped = _keep_user_edits(previous, problem, previous_ranges, ranges)
        same_model = previous is not None and previous.model_fingerprint() == problem.model_fingerprint()
        # A result for the same quantities stays and is marked as outdated.
        keep_result = same_model or (same_system and _quantities(previous) == _quantities(problem))
        if not same_model:
            self._has_sampled = False  # sampling can be expensive, so a new model waits for Compute or Resample

        self.problem = problem
        self.system_code = model.source_code
        self._model_ranges = ranges
        self._model_colors = colors
        chosen = {
            name: color for name, color in self.qoi_colors.items()
            if same_system and name in colors and previous_colors.get(name) == colors[name]
        }
        self.qoi_colors = {**self._usual_colors(), **chosen}
        note = ""
        if dropped:
            note = (
                tr("The model has new values for "
                "{dropped}; they replace your edits.", dropped=', '.join(dropped))
            )
        self._show_new_problem(
            keep_plots=same_system, keep_result=keep_result, note=note
        )

    def _show_new_problem(self, *, keep_plots, keep_result, note=""):
        """Bring the page in line with a new ``self.problem``."""
        inputs = self.problem.design_variables
        outputs = self.problem.quantities_of_interest
        self.inputs = [item["name"] for item in inputs]
        self.outputs = [item["name"] for item in outputs]
        self.units = {item["name"]: item.get("unit") or "-" for item in (*inputs, *outputs)}
        names = set(self.inputs + self.outputs)
        self.inputs_table.fill(inputs, anew=True)
        self.outputs_table.fill(outputs, anew=True)
        self._run_note, self._slow_note = note, ""
        if not keep_result:
            self._forget_run()
            self._forget_family()
        self.plots_page.keep_known(names if keep_plots else set())
        self.plots_page.offer(self.inputs, self.outputs)
        self.variants.show_problem(self.problem)
        if not self.plots_page.cards:
            self._add_first_plot()
        self.refresh_result_state()
        self.plots_page.draw()

    def _add_first_plot(self):
        names = [*self.inputs, *self.outputs]
        self.plots_page.add(names[:2], sample=False)

    def forget_problem(self):
        """Return to the state before any model was built or loaded."""
        self.problem = None
        self.system_code = None
        self.inputs, self.outputs, self.units = [], [], {}
        self.qoi_colors = {}
        self._model_ranges, self._model_colors = {}, {}
        self._run_note = self._slow_note = ""
        self._has_sampled = False
        self.boxes.held = {}
        self._forget_run()
        self._forget_family()
        self.plots_page.clear()
        self.plots_page.offer([], [])
        self.plots_page.legend.refresh()
        self.inputs_table.fill([], anew=True)
        self.outputs_table.fill([], anew=True)
        self.variants.show_problem(None)
        self.show_box()
        self._update_run_controls()

    def configure_colors(self):
        dialog = ColorDialog(self.qoi_colors, self._usual_colors(), self)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            self.qoi_colors = dialog.colors
            self.plots_page.draw()

    def _usual_colors(self) -> dict[str, str]:
        """The colors that the model or the program gives to the outputs."""
        return {name: color_of_limit(index, color) for index, (name, color) in enumerate(self._model_colors.items())}
