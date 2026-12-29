# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What a mesh convergence check found: beside the model, in the tables and in the report."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pylcss.cae.studies.mesh_convergence import convergence_note, result_error, sufficient_level
from pylcss.cae.user_interface.cad.fea_quantities import Quantity
from pylcss.cae.user_interface.cad.result_presentation import metric_value
from pylcss.translation import percentage, tr, tr_message
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.report import Table
from pylcss.user_interface.report.charts import Chart, Curve


def followed_label(entry: Mapping[str, Any]) -> str:
    """The name of a followed result, with its mode or its point."""
    name = shown_value(entry["name"])
    if entry.get("mode"):
        return tr("{result}, mode {mode}", result=name, mode=entry["mode"])
    if entry.get("point"):
        return tr("{result} at {point} mm", result=name, point=", ".join(f"{x:.4g}" for x in entry["point"]))
    return name


def _with_unit(entry: Mapping[str, Any]) -> str:
    return f"{followed_label(entry)} ({entry['unit']})" if entry["unit"] else followed_label(entry)


def size_text(size_mm: float) -> str:
    return f"{size_mm:.3g} mm"


def convergence_quantity(record: Mapping[str, Any]) -> Quantity:
    """The error of the followed result on the mesh of the study."""
    index = record["followed"]
    found = result_error(record, index)
    text = {"singular": tr("No limit"), "open": tr("Unknown")}.get(found.state, tr("Not converged"))
    if found.errors:
        text = metric_value(100.0 * found.errors[record["own"]], "%")
    return Quantity(
        tr("Error from the mesh"), text, followed_label(record["results"][index]),
        tr_message(convergence_note(record, index)), alert=sufficient_level(record, index) != record["own"])


def better_level(record: Mapping[str, Any]) -> int | None:
    """The finer mesh to continue with when that of the study is too coarse."""
    index, last = record["followed"], len(record["levels"]) - 1
    if result_error(record, index).state == "singular" or last <= record["own"]:
        return None
    level = sufficient_level(record, index)
    return last if level is None else level if level > record["own"] else None


def convergence_notice(record: Mapping[str, Any]) -> str:
    """Why the mesh of the study is not good enough, or an empty text."""
    index = record["followed"]
    if sufficient_level(record, index) == record["own"]:
        return ""
    found = convergence_quantity(record)
    return f"{found.label}: {found.text} ({found.note}). {found.meaning}".rstrip()


def convergence_table(record: Mapping[str, Any]) -> Table:
    """The results on every mesh, one row each."""
    levels, own = record["levels"], record["own"]
    errors_of = [own] if own == len(levels) - 1 else [own, len(levels) - 1]
    empty = [""] * len(errors_of)
    rows = [
        [tr("Elements"), *empty, *(f"{level['elements']:,}" for level in levels)],
        [tr("Run time"), *empty, *(f"{level['seconds']:,.1f} s" for level in levels)],
    ]
    for index, entry in enumerate(record["results"]):
        found = result_error(record, index)
        rows.append([
            _with_unit(entry),
            *("—" if not found.errors else metric_value(100.0 * found.errors[level], "%") for level in errors_of),
            *(metric_value(level["values"][index]) for level in levels)])
    return Table(
        tr("Mesh convergence"),
        [tr("Element size"), *(tr("Error, {size}", size=size_text(levels[level]["size_mm"])) for level in errors_of),
         *(size_text(level["size_mm"]) for level in levels)],
        rows, note=tr_message(convergence_note(record, record["followed"])))


def convergence_chart(record: Mapping[str, Any]) -> Chart:
    """The followed result over the number of elements, with the band of the allowable error."""
    index, own = record["followed"], record["own"]
    entry, found = record["results"][index], result_error(record, index)
    points = [(level["elements"], level["values"][index]) for level in record["levels"]
              if level["values"][index] is not None]
    target = 0.01 * record["target_pct"]
    lines, y_range = [], None
    if found.limit is not None:
        band = target * (entry.get("scale") or abs(found.limit))
        lines = [(percentage(f"+{record['target_pct']:g}%"), found.limit + band), (tr("Extrapolated"), found.limit),
                 (percentage(f"−{record['target_pct']:g}%"), found.limit - band)]
        values = [value for _count, value in points] + [found.limit - band, found.limit + band]
        margin = 0.15 * (max(values) - min(values))
        y_range = (min(values) - margin, max(values) + margin)
    curves = [Curve("", *zip(*points), style="marked")]
    if record["levels"][own]["values"][index] is not None:
        curves.append(Curve(tr("Mesh of the study"), [record["levels"][own]["elements"]],
                            [record["levels"][own]["values"][index]], color=1, style="points"))
    return Chart(tr("Mesh convergence"), tr("Number of elements"), _with_unit(entry), curves,
                 levels=lines, y_range=y_range)
