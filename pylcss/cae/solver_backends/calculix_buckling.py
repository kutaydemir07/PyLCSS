# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Buckling factors of any size from CalculiX.

``*BUCKLE`` looks for the factors around a fixed shift of 1 (``sigma`` in
``arpackbu.c``). It passes over factors below 0.5, so a part that buckles under a
third of its load gets the factor of a higher mode, and factors above 50000 lose
their accuracy. The buckling step is therefore solved with a share of the load
that puts the lowest factor between 5 and 50000, the range the CalculiX manual
asks for (section on the program structure of ``arpackbu.c``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from pylcss.cae.solver_backends.calculix_increments import BUCKLING_PRELOAD
from pylcss.cae.solver_backends.calculix_steps import Step

_FIRST_SHARE = 1e-3
_LOWEST, _HIGHEST, _WANTED = 5.0, 5e4, 500.0
_ATTEMPTS = 4


def solve_buckling(
    solve: Callable[[list[Step]], dict[str, Any]],
    steps: list[Step],
    reference_temperature: float,
) -> dict[str, Any]:
    """Result of *steps* with the buckling factors of the loads as they were given.

    *solve* runs a list of steps. The last buckling step decides the share.
    """
    share = _FIRST_SHARE
    for _attempt in range(_ATTEMPTS):
        result = solve([
            _with_share_of_load(step, share, reference_temperature) if step.step_type == "Buckling" else step
            for step in steps
        ])
        found = [float(row["factor"]) for row in result.get("buckling_factors") or [] if float(row["factor"]) > 0.0]
        if not found or _LOWEST <= min(found) <= _HIGHEST:
            break
        share *= min(found) / _WANTED
    for row in result.get("buckling_factors") or []:
        row["factor"] = float(row["factor"]) * share
    if "increments" in result:
        # The displacement under the share of the load is of no use to anybody.
        result["increments"] = [snap for snap in result["increments"] if snap.get("kind") != BUCKLING_PRELOAD]
    return result


def _with_share_of_load(step: Step, share: float, reference_temperature: float) -> Step:
    def scaled(line: str, column: int, zero: float = 0.0) -> str:
        fields = [field.strip() for field in line.split(",")]
        fields[column] = f"{zero + share * (float(fields[column]) - zero):.12g}"
        return ", ".join(fields)

    def scaled_blocks(blocks: list[list[str]], column: int, zero: float = 0.0) -> list[list[str]]:
        return [[line if line.startswith("*") else scaled(line, column, zero) for line in block] for block in blocks]

    return replace(
        step,
        boundary_lines=[scaled(line, 3) for line in step.boundary_lines],
        boundary_blocks=scaled_blocks(step.boundary_blocks, 3),
        cload_lines=[scaled(line, 2) for line in step.cload_lines],
        cload_blocks=scaled_blocks(step.cload_blocks, 2),
        dload_lines=[scaled(line, 2) for line in step.dload_lines],
        dload_blocks=scaled_blocks(step.dload_blocks, 2),
        thermal_blocks=scaled_blocks(step.thermal_blocks, 1, reference_temperature),
        pretension_actions=[
            {**action, "force": share * action["force"]} if "force" in action else action
            for action in step.pretension_actions
        ],
    )
