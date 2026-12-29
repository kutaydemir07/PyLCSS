# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""How the page and its report write the indices of a result."""

from __future__ import annotations

from pylcss.mdao.sensitivity import SobolResult
from pylcss.translation import tr, tr_n

__all__ = [
    "STRONGEST", "distribution_label", "extremes_text", "index_text", "influence_title", "output_label", "trend_label",
]

STRONGEST = 10  # inputs in a chart; the tables list every one


def distribution_label(key: str) -> str:
    return {"unif": tr("Uniform"), "logunif": tr("Log-uniform"), "norm": tr("Normal")}[key]


def trend_label(trend: str) -> str:
    """How the mean of the output changes while an input increases."""
    return {
        "rising": tr("\u2191 Rising"),
        "falling": tr("\u2193 Falling"),
        "mixed": tr("\u2195 Changing"),
        "flat": tr("\u2192 Constant"),
    }[trend]


def index_text(value: float, spread: float | None = None) -> str:
    """An index and half its interval. The scatter of the samples can make a small one negative."""
    text = f"{max(value, 0.0):.3f}"
    return text if spread is None else f"{text} \u00b1 {spread:.3f}"


def influence_title(result: SobolResult) -> str:
    """The title of the chart with the inputs that matter."""
    shown, count = min(len(result.influential), STRONGEST), len(result.inputs)
    if shown == count:
        return tr("Influence of each design variable")
    return tr_n("The strongest of {all} design variables", "The {count} strongest of {all} design variables", shown, all=count)


def output_label(name: str, unit: str) -> str:
    return f"{name} ({unit})" if unit not in ("", "-") else name


def extremes_text(output: str, result: SobolResult) -> str:
    """Why the indices of an output with a few extreme values cannot be trusted."""
    return tr("The indices of {output} are not reliable: a few extreme values make up {share:.0f}% of its variance.",
              output=output, share=100.0 * result.extreme_share)
