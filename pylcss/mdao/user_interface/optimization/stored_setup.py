# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What the user entered on the Optimization page, in a project file and in a new problem.

Ranges, limits and goals belong to the shared problem, which the solution space saves.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.io_manager.project_io import atomic_json_dump, load_json_object
from pylcss.mdao.optimization import Settings
from pylcss.mdao.problem import DesignProblem

__all__ = ["carry_over", "read_setup", "same_names", "setup_data", "write_setup"]

_FILE = "optimization_setup.json"
_USER_KEYS = ("weight", "scale")


def setup_data(
    problem: DesignProblem | None, settings: Settings, start: Mapping[str, Any]
) -> dict[str, Any]:
    outputs = problem.quantities_of_interest if problem else []
    return {
        "variables": _json_items(problem.design_variables if problem else []),
        "objectives": _json_items(
            [item for item in outputs if item.get("minimize") or item.get("maximize")]
        ),
        "settings": settings.stored(),
        "start": dict(start),
    }


def write_setup(folder: str | Path, data: Mapping[str, Any]) -> None:
    atomic_json_dump(data, str(Path(folder) / _FILE), indent=4)


def read_setup(
    folder: str | Path, problem: DesignProblem | None
) -> tuple[Settings, Mapping[str, Any] | None] | None:
    """Settings and start of a project folder. Weights, scales and values go to ``problem``."""
    path = Path(folder) / _FILE
    if not path.is_file():
        return None
    data = load_json_object(str(path))
    if problem is not None:
        _copy_values(problem.design_variables, data.get("variables", []), ("value",))
        _copy_values(problem.quantities_of_interest, data.get("objectives", []), _USER_KEYS)
    settings = Settings.read({"check_real_functions": True, **data.get("settings", {})})
    return settings, data.get("start")


def same_names(first: DesignProblem, second: DesignProblem) -> bool:
    """Whether both problems have the same variables and outputs."""
    return _names(first) == _names(second)


def carry_over(previous: DesignProblem, problem: DesignProblem) -> None:
    """Keep the user's entries when a rebuilt problem has only default ones."""
    new_values = [item for item in problem.design_variables if "value" not in item]
    _copy_values(new_values, previous.design_variables, ("value",))
    untouched = [
        item
        for item in problem.quantities_of_interest
        if item.get("weight", 1.0) == 1.0 and item.get("scale") is None
    ]
    _copy_values(untouched, previous.quantities_of_interest, _USER_KEYS)


def _names(problem: DesignProblem) -> list[list[str]]:
    return [
        [item["name"] for item in items]
        for items in (problem.design_variables, problem.quantities_of_interest)
    ]


def _copy_values(
    items: Sequence[dict[str, Any]], sources: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> None:
    by_name = {source["name"]: source for source in sources}
    for item in items:
        source = by_name.get(item["name"])
        if source is None:
            continue
        for key in keys:
            if key in source:
                item[key] = source[key]
            else:
                item.pop(key, None)


def _json_items(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Write infinite limits as text, because JSON has no infinite numbers."""
    return [
        {
            key: str(value) if isinstance(value, float) and np.isinf(value) else value
            for key, value in item.items()
        }
        for item in items
    ]
