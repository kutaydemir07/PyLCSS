# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Group evaluated samples for plots, legend, and exports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.ScatterPlotItem import renderSymbol
from PySide6 import QtGui

from pylcss.mdao.problem import DesignProblem
from pylcss.mdao.solution_space import Limits
from pylcss.mdao.solution_space.contracts import SampleBatch
from pylcss.translation import tr, tr_n
from pylcss.user_interface.common.text_utils import format_html

from ..limits import short_number

__all__ = [
    "FAILED_KEY",
    "GOOD_KEY",
    "PointGroup",
    "describe_design",
    "judge_samples",
    "marker_image",
    "point_groups",
]

GOOD_KEY = "__good__"
FAILED_KEY = "__failed__"

_GOOD_COLOR = "#00aa00"
_FAILED_COLOR = "#57606a"
_UNKNOWN_COLOR = "#ff0000"
_DESCRIBED = 5  # violated limits that are listed for one design


@dataclass(frozen=True)
class PointGroup:
    """Samples that share one legend entry, color, and marker shape."""

    key: str
    label: str  # rich text
    color: str
    symbol: str  # pyqtgraph symbol name
    size: int
    mask: np.ndarray


def judge_samples(samples: SampleBatch, limits: Limits) -> SampleBatch:
    """Classify evaluated samples against new limits without calling the model."""
    return limits.judge(samples["points"], samples["qoi_values"])


def point_groups(
    quantities: Sequence[Mapping[str, Any]],
    colors: Mapping[str, str],
    samples: Mapping[str, np.ndarray],
) -> list[PointGroup]:
    """Split samples into good designs, one group per violated output, and failures.

    ``violation_idx`` counts the upper limits first and the lower limits after
    them, so its remainder is the output; ``-1`` marks a failed evaluation.
    """
    good = np.asarray(samples["is_good"], dtype=bool).ravel()
    violated = np.asarray(samples["violation_idx"], dtype=int).ravel()
    failed = ~good & (violated < 0)
    violating = ~good & ~failed
    groups = [PointGroup(GOOD_KEY, tr("Good design"), _GOOD_COLOR, "o", 6, good)]
    for index, quantity in enumerate(quantities):
        name = quantity["name"]
        groups.append(
            PointGroup(
                name,
                tr("Violates {format_html}", format_html=format_html(quantity.get('display_name') or name)),
                colors.get(name, _UNKNOWN_COLOR),
                "x",
                9,
                violating & (violated % len(quantities) == index),
            )
        )
    groups.append(
        PointGroup(FAILED_KEY, tr("Evaluation failed"), _FAILED_COLOR, "s", 6, failed)
    )
    return groups


def describe_design(
    problem: DesignProblem, samples: Mapping[str, np.ndarray], row: int, names: Sequence[str]
) -> str:
    """The values that a plot shows for one design, and which limits it violates."""
    values = {
        item["name"]: (float(column[row]), item)
        for items, columns in (
            (problem.design_variables, samples["points"]), (problem.quantities_of_interest, samples["qoi_values"])
        )
        for item, column in zip(items, columns)
    }
    lines = [f"{name} = {_with_unit(*values[name])}" for name in names]
    outputs = [values[item["name"]] for item in problem.quantities_of_interest]
    if not all(np.isfinite(value) for value, _item in outputs):
        return "\n".join([*lines, tr("Evaluation failed")])
    violated = []
    for value, item in outputs:
        name, shown = item["name"], _with_unit(value, item)
        if value > item["max"]:
            violated.append(tr("{name} = {value} is above the limit of {limit}", name=name, value=shown,
                               limit=_with_unit(item["max"], item)))
        elif value < item["min"]:
            violated.append(tr("{name} = {value} is below the limit of {limit}", name=name, value=shown,
                               limit=_with_unit(item["min"], item)))
    if not violated:
        return "\n".join([*lines, tr("Good design")])
    more = len(violated) - _DESCRIBED
    lines += violated[:_DESCRIBED]
    if more > 0:
        lines.append(tr_n("{count} more limit is violated", "{count} more limits are violated", more))
    return "\n".join(lines)


def _with_unit(value: float, item: Mapping[str, Any]) -> str:
    unit = item.get("unit") or "-"
    return short_number(value) if unit == "-" else f"{short_number(value)} {unit}"


def marker_image(symbol: str, color: str, size: int = 14) -> QtGui.QImage:
    """Picture of a plot marker for the legend."""
    return renderSymbol(symbol, size, pg.mkPen("w", width=0.5), pg.mkBrush(color))
