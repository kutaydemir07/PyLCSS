# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The PDF report of a sensitivity analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pylcss.mdao.sensitivity import SobolResult
from pylcss.mdao.user_interface.report_text import labelled_name, limit_number, printed_name, printed_unit, with_unit
from pylcss.translation import percentage, tr, tr_c, tr_message
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.report import Card, Facts, Html, Report, Section, Table, printed_number
from pylcss.user_interface.report.charts import Bars, Chart, Curve, draw_charts

from .labels import STRONGEST, distribution_label, extremes_text, index_text, influence_title, trend_label

__all__ = ["sensitivity_report"]

_PAIRS = 10
_CLEAR = 0.01  # smaller interactions of two inputs are not worth a chart
_CURVES = 4
_COMPARED_OUTPUTS = 6  # that fit beside each other on a page


def sensitivity_report(
    name: str,
    results: Mapping[str, SobolResult],
    errors: Mapping[str, str],
    shown: str,
    variables: Sequence[Mapping[str, Any]],
    held: Mapping[str, float],
    parameters: Sequence[Mapping[str, Any]],
    *,
    seed: int | None = None,
) -> Report:
    """The indices of every output, *shown* first; *held* has the values of the inputs that did not vary."""
    results = dict(sorted(results.items(), key=lambda item: item[0] != shown))
    some = next(iter(results.values()))
    limits = {str(item["name"]): (float(item["min"]), float(item["max"])) for item in variables}
    extreme = [output for output, result in results.items() if result.ruled_by_extremes]
    uncertain = [output for output, result in results.items() if not result.converged and output not in extreme]
    sections = [Section(tr("Quantities of interest"), [_output_table(results), *(_total_orders(results) if len(results) > 1 else [])])]
    sections += [
        Section(Html(tr("Quantity of interest {output}", output=_output(output, result))), _output_blocks(result, limits))
        for output, result in results.items()
    ]
    sections += [
        Section(tr("Design variables"), [_input_table(variables, some, held)]),
        Section(tr("Computation"), [Facts("", _computation(results, seed)),
                                    *([Facts(tr("Fixed parameters"), _fixed(parameters))] if parameters else [])]),
    ]
    return Report(
        tr("Sensitivity analysis"),
        name,
        facts=[
            (tr("Status"), tr("Not converged") if uncertain or extreme else tr("Converged")),
            (tr("Method"), tr("Sobol indices")),
            (tr("Quantities of interest"), str(len(results))),
            (tr("Varied design variables"), str(len(some.inputs))),
        ],
        cards=_cards(some) if len(results) == 1 else [],
        warnings=[
            *([tr("Indices less accurate than \u00b1{accuracy}: {outputs}.",
                  accuracy=some.accuracy, outputs=listed(uncertain))] if uncertain else []),
            *(extremes_text(output, results[output]) for output in extreme),
            *(tr("No result for {output}: {error}", output=output, error=tr_message(error))
              for output, error in errors.items()),
        ],
        sections=sections,
    )


def _output(name: str, result: SobolResult) -> Html:
    unit = printed_unit({"unit": result.unit}, "")
    label = printed_name({"name": name})
    return Html(f"{label} ({unit})") if unit else label


def _share(value: float) -> str:
    return percentage(f"{100.0 * min(max(value, 0.0), 1.0):.0f}%")


def _cards(result: SobolResult) -> list[Card]:
    cards = [
        Card(label, printed_name({"name": result.inputs[index]}),
             tr("Total order {total:.2f}, alone {alone:.2f}",
                total=result.total[index], alone=max(result.first[index], 0.0)))
        for label, index in zip((tr("Strongest design variable"), tr("Second strongest design variable")), result.order)
    ]
    alone = float(np.sum(result.first))
    return [
        *cards,
        Card(tr("Effect of single design variables"), _share(alone), tr("Of the variance, sum of the first orders")),
        Card(tr("Interactions"), _share(1.0 - alone), tr("Of the variance, only from design variables together")),
    ]


def _output_table(results: Mapping[str, SobolResult]) -> Table:
    rows = []
    for output, result in results.items():
        strongest = result.order[0]
        rows.append([
            _output(output, result), _number(result.mean), _number(result.deviation),
            _number(result.lowest), _number(result.highest),
            printed_name({"name": result.inputs[strongest]}),
            index_text(result.total[strongest], result.total_spread[strongest]),
        ])
    headers = [tr("Quantity of interest"), tr("Mean"), tr("Standard deviation"), tr("Minimum"), tr("Maximum"),
               tr("Strongest design variable"), tr("Total order (ST)")]
    return Table("", headers, rows)


def _number(value: float) -> str:
    return printed_number(value if np.isfinite(value) else None)


def _total_orders(results: Mapping[str, SobolResult]) -> list[Table]:
    """Total order of every input on every output."""
    names, outputs = next(iter(results.values())).inputs, list(results)
    parts = [outputs[start:start + _COMPARED_OUTPUTS] for start in range(0, len(outputs), _COMPARED_OUTPUTS)]
    return [
        Table(tr("Total order (ST)") if number == 0 else "", [tr("Design variable"), *part], [
            [printed_name({"name": name}), *(index_text(results[output].total[index]) for output in part)]
            for index, name in enumerate(names)])
        for number, part in enumerate(parts)
    ]


def _output_blocks(result: SobolResult, limits: Mapping[str, tuple[float, float]]) -> list:
    pairs = _strongest_pairs(result)
    charts = [_influence_chart(result)]
    if result.effects is not None:
        charts.append(_effect_chart(result, limits))
    if pairs:
        charts.append(_pair_chart(result, pairs))
    return [*draw_charts(charts), _index_table(result)]


def _influence_chart(result: SobolResult) -> Chart:
    strongest = result.influential[:STRONGEST]
    return Chart(
        influence_title(result), tr("Share of the variance"), "",
        names=[result.inputs[index] for index in strongest], lying=True,
        bars=[
            Bars(tr("Total order (ST)"), np.maximum(result.total[strongest], 0.0), 0, result.total_spread[strongest]),
            Bars(tr("First order (S1)"), np.maximum(result.first[strongest], 0.0), 1, result.first_spread[strongest]),
        ],
    )


def _effect_chart(result: SobolResult, limits: Mapping[str, tuple[float, float]]) -> Chart:
    curves = []
    for color, index in enumerate(result.influential[:_CURVES]):
        ends, positions = np.array(limits[result.inputs[index]]), result.effects.positions[index]
        if result.distributions[index] == "logunif":
            ends, positions = np.log(ends), np.log(positions)
        curves.append(Curve(result.inputs[index], 100.0 * (positions - ends[0]) / np.ptp(ends),
                            result.effects.mean[index], color))
    unit = printed_unit({"unit": result.unit}, "")
    return Chart(tr("Main effect"), tr("Position in the range of the design variable (%)"),
                 tr("Mean ({unit})", unit=unit) if unit else tr("Mean"), curves)


def _strongest_pairs(result: SobolResult) -> list[tuple[int, int]]:
    """The inputs of the largest second-order indices that are not only scatter."""
    if result.second is None:
        return []
    least = np.fmax(result.second_spread, _CLEAR) if result.second_spread is not None else _CLEAR
    pairs = zip(*np.nonzero(np.triu(result.second > least, k=1)))
    return sorted(pairs, key=lambda pair: -result.second[pair])[:_PAIRS]


def _pair_chart(result: SobolResult, pairs: Sequence[tuple[int, int]]) -> Chart:
    spreads = result.second_spread
    return Chart(
        tr("Interactions of two design variables"), tr("Share of the variance"), "",
        names=[f"{result.inputs[one]} \u2013 {result.inputs[two]}" for one, two in pairs], lying=True,
        bars=[Bars(tr("Second order (S2)"), [result.second[pair] for pair in pairs], 2,
                   [spreads[pair] for pair in pairs] if spreads is not None else None)],
    )


def _index_table(result: SobolResult) -> Table:
    headers = [tr("Design variable"), tr("Total order (ST)"), tr("First order (S1)"), tr("Interactions (ST \u2212 S1)")]
    trends = result.effects.trends if result.effects is not None else None
    rows = []
    for index in result.order:
        row = [printed_name({"name": result.inputs[index]}),
               index_text(result.total[index], result.total_spread[index]),
               index_text(result.first[index], result.first_spread[index]),
               index_text(result.total[index] - result.first[index])]
        rows.append(row + ([trend_label(trends[index])] if trends else []))
    return Table(tr("Sobol indices"), headers + ([tr("Trend")] if trends else []), rows,
                 note=tr("\u00b1 is half the width of the 95% confidence interval."))


def _input_table(variables: Sequence[Mapping[str, Any]], result: SobolResult, held: Mapping[str, float]) -> Table:
    distributions = dict(zip(result.inputs, result.distributions))
    stepped = any(item.get("step") for item in variables)
    rows = []
    for item in variables:
        name = item["name"]
        text = (distribution_label(distributions[name]) if name in distributions
                else tr("Held at {value}", value=with_unit(item, held.get(name, item["min"]))))
        rows.append([labelled_name(item), printed_unit(item), limit_number(item["min"]), limit_number(item["max"]),
                     *([limit_number(item["step"]) if item.get("step") else ""] if stepped else []), text])
    headers = [tr("Design variable"), tr("Unit"), tr("Minimum"), tr("Maximum"),
               *([tr_c("variable", "Step")] if stepped else []), tr("Distribution")]
    return Table("", headers, rows)


def _fixed(parameters: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    return [(printed_name(item), with_unit(item, item["value"], digits=6)
             if isinstance(item["value"], (int, float)) else str(item["value"])) for item in parameters]


def _computation(results: Mapping[str, SobolResult], seed: int | None) -> list[tuple[str, str]]:
    some = next(iter(results.values()))
    rows = [(tr("Base samples"), f"{some.base_samples:,}"), (tr("Evaluations"), f"{some.model_runs:,}")]
    failed = max(result.failed_runs for result in results.values())
    if failed:
        rows.append((tr("Failed evaluations"), f"{failed:,}"))
    if seed is not None:
        rows.append((tr("Seed"), printed_number(seed, digits=12)))
    rows.append((tr("Largest uncertainty of an index"),
                 f"\u00b1 {max(result.uncertainty for result in results.values()):.2g}"))
    return rows
