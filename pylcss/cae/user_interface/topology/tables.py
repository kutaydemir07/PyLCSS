# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The tables and charts of a topology or lattice result, on the screen and in the report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pylcss.cae.user_interface.cad.result_presentation import fea_result, format_number, metric_value
from pylcss.cae.user_interface.lattice.results import is_lattice, lattice_sections
from pylcss.translation import mid_sentence, tr, tr_c, tr_name
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.report import Table, typeset
from pylcss.user_interface.report.charts import Chart, Curve

from .histories import run_histories
from .results import cad_text, design_rows, fea_rows, fea_state, objective, run_outcome

_Cases = Sequence[Mapping[str, Any]]


def _optimized(result: Mapping[str, Any]) -> Mapping[str, Any]:
    """The optimization behind a result; a generated lattice keeps it as its source."""
    return result.get("topology_source") or result


def result_sections(result: Mapping[str, Any]) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Titled rows of a name, a value and, where the name does not say it, a meaning."""
    sections = []
    if not result.get("lattice_infill"):
        run = _optimized(result)
        # A generative study has the values of its designs in a list of their own.
        rows = [*([] if result.get("design") else (objective(run), *design_rows(run))),
                (tr("Iterations"), listed((str(int(run.get("iterations") or 0)), mid_sentence(run_outcome(run)[0]))))]
        if not is_lattice(result):
            rows.append((tr("CAD body"), cad_text(result)))
        sections = [(tr("Optimized design"), [(name, value, "") for name, value in rows if value])]
    sections += lattice_sections(result)
    rows = fea_rows(result)
    if rows:
        rows.insert(0, (tr("Result"), fea_state(result)[0]))
        sections.append((tr("FEA verification"), [(name, value, "") for name, value in rows]))
    return sections


def case_tables(result: Mapping[str, Any]) -> list[Table]:
    """The load cases of the optimization, of the generated cells and of the FEA, if there are several."""
    generated = (result.get("generated_lattice") or {}).get("stiffness") or {}
    analysis = fea_result(dict(result))
    checks = analysis.get("case_checks") or []
    tables = [
        _case_table(tr("Load cases of the optimization"), _optimized(result).get("structural_cases") or []),
        _case_table(tr("Load cases of the generated lattice"), generated.get("structural_cases") or []),
    ]
    if len(checks) > 1:
        tables.append(Table(tr("Load cases of the FEA"), [
            tr("Load case"), tr("Compliance"), tr("Maximum displacement"), tr("Maximum von Mises stress")], [
            [tr_name(case["name"]), _text(case.get("compliance"), "N·mm"), _text(case.get("peak_displacement"), "mm"),
             _text(case.get("peak_stress"), "MPa")] for case in checks]))
    levels = (analysis.get("convergence_study") or {}).get("levels") or []
    if len(levels) > 1:
        tables.append(Table(tr("Meshes of the FEA"), [
            tr("Elements"), tr("Element size"), tr("Compliance"), tr("Maximum von Mises stress")], [
            [f"{int(level['n_elements']):,}", _text(level.get("maximum_element_size"), "mm"),
             _text(level.get("compliance"), "N·mm"), _text(level.get("peak_von_mises"), "MPa")] for level in levels]))
    return [table for table in tables if table.rows]


def _case_table(title: str, cases: _Cases) -> Table:
    """The values of a single load case are already those of the design."""
    return Table(title, [tr("Load case"), tr("Compliance"), tr("Maximum displacement")], [
        [tr_name(case.get("name") or ""), _text(case.get("compliance"), "N·mm"),
         _text(case.get("maximum_displacement"), "mm")] for case in cases] if len(cases) > 1 else [])


def _text(value: Any, unit: str) -> str:
    return typeset(metric_value(value, unit))


def iteration_tables(result: Mapping[str, Any]) -> list[Table]:
    """The curves of the run as numbers. For the screen only."""
    curves = run_histories(_optimized(result))
    if not curves:
        return []
    count = max(curve.values.size for curve in curves)
    columns = [[format_number(value) if np.isfinite(value) else "" for value in curve.values] for curve in curves]
    return [Table(tr_c("heading", "Iterations"), [tr("Iteration"), *(curve.label for curve in curves)], [
        [str(row + 1), *(column[row] if row < len(column) else "" for column in columns)] for row in range(count)])]


def iteration_charts(result: Mapping[str, Any]) -> list[Chart]:
    charts = []
    for curve in run_histories(_optimized(result)):
        limit = [(tr("Allowable, {value} {unit}", value=format_number(curve.limit), unit=curve.unit), curve.limit)] if (
            curve.limit) else []
        charts.append(Chart(curve.name, tr("Iteration"), curve.label, [
            Curve(curve.name, np.arange(1, curve.values.size + 1), curve.values)], levels=limit, whole_x=True))
    return charts


__all__ = ["case_tables", "iteration_charts", "iteration_tables", "result_sections"]
