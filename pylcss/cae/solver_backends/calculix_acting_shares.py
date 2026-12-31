# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How much of each support and load acts at an increment of a result, for the symbols of the 3D view.

A share multiplies the entered value. None means that the support or load does not act in the step.
"""

from __future__ import annotations

from typing import Any

from pylcss.cae.solver_backends.acting_loads import acts_in, support_acts_in
from pylcss.cae.solver_backends.calculix_increments import STATIC, TIME
from pylcss.cae.solver_backends.calculix_step_cards import StepFragment
from pylcss.cae.solver_backends.calculix_steps import STATIC_STEPS, THERMAL_STEPS, Step
from pylcss.cae.solver_backends.calculix_study_loads import load_type


def attach_acting_shares(
    result: dict[str, Any], steps: list[Step], basis_steps: int,
    supports: list[StepFragment], loads: list[StepFragment],
) -> None:
    """Give every increment ``acting_shares``: ``{"supports": {name: share}, "loads": {name: share}}``.

    *basis_steps* counts the steps the deck runs before the first of *steps*.
    """
    periods = [float(step["period"]) for step in result["deck_steps"]]
    for snap in result["increments"]:
        deck_step = int(snap.get("deck_step") or 1)
        number = deck_step - basis_steps
        if not 1 <= number <= len(steps):
            continue
        time = period = periods[deck_step - 1]
        if snap.get("kind") in (STATIC, TIME):
            # The time of a result counts through all steps. The status file has no rows for a modal dynamic step.
            time = min(max(float(snap.get("time", 0.0)) - sum(periods[:deck_step - 1]), 0.0), period)
        snap["acting_shares"] = {
            "supports": {_name(item): _support_share(item, steps, number, time) for item in supports},
            "loads": {_name(item): _load_share(item, steps, number, time) for item in loads},
        }


def _name(fragment: StepFragment) -> str:
    """The name in the study; a condition on several bodies has a fragment for each of them."""
    return str(fragment.condition.get("condition_name") or fragment.label)


def _grows(step: Step) -> bool:
    """Whether a new value without a time curve grows over the step instead of acting from its start."""
    return step.step_type in STATIC_STEPS or (step.step_type in THERMAL_STEPS and step.steady_state)


def _covered(step: Step, time: float) -> float:
    return time / step.time_period if step.time_period > 0.0 else 1.0


def _share(fragment: StepFragment, step: Step, time: float, acted_before: bool) -> float:
    return fragment.share_at(time, _covered(step, time) if _grows(step) and not acted_before else 1.0)


def _removed_share(load: StepFragment, steps: list[Step], number: int, time: float) -> float | None:
    """CalculiX takes a load of the step before away evenly over a static step, and at once in a dynamic one."""
    step = steps[number - 1]
    if number == 1 or not _grows(step):
        return None
    left = 1.0 - _covered(step, time)
    before = _load_share(load, steps, number - 1, steps[number - 2].time_period)
    return None if before is None or left <= 1e-6 else left * before


def _load_share(load: StepFragment, steps: list[Step], number: int, time: float) -> float | None:
    step, kind = steps[number - 1], load_type(load.condition)
    if kind == "bolt_pretension":  # Pulls from the first step on, and is locked at its length later.
        return _share(load, step, time, number > 1)
    if not acts_in(kind, step.step_type):
        if kind == "body_temperature" and number > 1:
            # A step that takes no temperature keeps that of the step before it.
            return _load_share(load, steps, number - 1, steps[number - 2].time_period)
        return None
    if not load.active_in(step.name):
        return _removed_share(load, steps, number, time)
    before = steps[number - 2] if number > 1 else None
    return _share(load, step, time, before is not None and load.active_in(before.name)
                  and acts_in(kind, before.step_type))


def _support_share(support: StepFragment, steps: list[Step], number: int, time: float) -> float | None:
    step, kind = steps[number - 1], str(support.condition.get("support_type") or "")
    if not support.active_in(step.name) or not support_acts_in(kind, step.step_type):
        return None
    if step.supports_at_rest:
        return 0.0
    before = steps[number - 2] if number > 1 else None
    return _share(support, step, time, before is not None and not before.supports_at_rest
                  and support.active_in(before.name) and support_acts_in(kind, before.step_type))
