# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The PDF report of the Solution space page."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.ScatterPlotItem import drawSymbol
from PySide6 import QtCore, QtGui

from pylcss.mdao.user_interface.report_text import (
    labelled_name,
    limit_number,
    printed_name,
    printed_unit,
    with_unit,
)
from pylcss.translation import percentage, tr, tr_c, tr_message
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.common.text_utils import format_html
from pylcss.user_interface.report import (
    Card,
    Facts,
    Figure,
    Html,
    Legend,
    Painting,
    Report,
    Section,
    Table,
    printed_number,
    typeset,
)

from .limits import range_text
from .plots.export import plot_painting
from .results import SolutionResult, good_share, mean_range, shares_of_design_ranges

__all__ = ["solution_space_report"]



def solution_space_report(page, *, tables: bool = True) -> Report:
    """What the page shows: the answer, the plots, all ranges and the requirements.

    *tables* = False keeps to the plots and their legend.
    """
    problem, state = page.problem, page.boxes
    edited = state.is_edited()
    sections = [Section(tr("Plots"), _plots(page))]
    if tables:
        sections += [
            Section(tr("Allowed ranges"), _ranges(page, None if edited else state.result)),
            Section(tr("Quantities of interest"), [_requirements(problem.quantities_of_interest)]),
            Section(tr("Product family"), _family(page)),
            Section(tr("Computation"), [Facts("", _settings(page))]),
        ]
    return Report(
        tr("Solution space"),
        problem.name,
        facts=_header(page, edited),
        cards=_cards(page, edited) if tables and state.has_answer else (),
        warnings=_warnings(page, edited),
        sections=[section for section in sections if section.blocks],
    )


def _share(value: float) -> str:
    return percentage(f"{printed_number(100.0 * value, digits=3)}%")


# -- the answer -----------------------------------------------------------------

def _header(page, edited: bool) -> list[tuple[str, str]]:
    result = page.boxes.result
    if result is None:
        return [(tr("Status"), tr("No solution space computed yet"))]
    return [(tr("Status"), tr("Box changed by hand") if edited else tr_message(result.headline)), *_run(result)]


def _run(result: SolutionResult) -> list[tuple[str, str]]:
    facts = []
    if result.evaluations:
        facts.append((tr("Evaluations"), f"{result.evaluations:,}"))
    if result.elapsed:
        facts.append((tr("Run time"), printed_number(result.elapsed, "s", digits=3)))
    if result.seed is not None:
        facts.append((tr("Seed"), str(result.seed)))
    return facts


def _required(result: SolutionResult) -> list[tuple[str, str]]:
    """What the run was asked for; earlier versions did not store it."""
    facts = []
    if result.required_share is not None:
        facts.append((tr("Required good designs"), _share(result.required_share)))
    if result.held:
        ranges = [f"{format_html(name)}: {escape(range_text(*sides, limit_number))}" for name, sides in result.held.items()]
        facts.append((tr("Held ranges"), Html(listed(ranges))))
    return facts


def _warnings(page, edited: bool) -> list[str]:
    result = page.boxes.result
    if result is None:
        return []
    if edited:
        return [tr("The box was changed by hand. Its share of good designs has not been tested.")]
    return [typeset(tr_message(result.detail))] if result.detail and result.tone != "good" else []


def _widths(page, bounds: np.ndarray) -> np.ndarray:
    """Width of every range of a box as a share of its design range."""
    return shares_of_design_ranges(bounds, page.problem.design_variables)


def _cards(page, edited: bool) -> list[Card]:
    result, variables = page.boxes.result, page.problem.design_variables
    boxes = [(name, bounds) for name, _color, bounds in page.boxes.shown()]
    if len(boxes) > 1:
        sizes = [mean_range(bounds, variables) for _label, bounds in boxes]
        largest = int(np.argmax(sizes))
        shares = [box.good_share for box in page.boxes.displayed()]
        cards = [
            Card(tr("Solution spaces"), str(len(boxes)), tr("Separate boxes of good designs")),
            Card(tr("Mean range of the largest box"), _share(sizes[largest]),
                 tr("{box}, relative to the design ranges", box=boxes[largest][0])),
        ]
        if not edited:
            cards.insert(1, Card(tr("Good designs in every box"), f"≥ {good_share(min(shares))}",
                                 tr("Lowest value of all boxes")))
        return cards
    cards = []
    if result.share is not None and not edited:
        cards.append(Card(tr("Good designs in the box"), f"≥ {good_share(result.share)}",
                          tr("{confidence:.0f}% confidence, {checks:,} checks",
                             confidence=100.0 * result.confidence, checks=result.checks)))
    widths = _widths(page, boxes[0][1])
    narrowest = int(np.argmin(widths))
    cards.append(Card(tr("Mean range"), _share(mean_range(boxes[0][1], variables)),
                      tr("Geometric mean, relative to the design ranges")))
    cards.append(Card(tr("Narrowest range"), _share(float(widths[narrowest])),
                      Html(tr("Of the design range of {name}", name=printed_name(variables[narrowest])))))
    return cards


# -- plots ----------------------------------------------------------------------

def _plots(page) -> list[Figure | Legend]:
    figures = [
        Figure(Html(card.title_text), paint=plot_painting(card.plot_widget),
               aspect={1: 2.0, 2: 1.45, 3: 1.2}[len(card.axis_names)])
        for card in page.plots_page.cards
    ]
    items = _legend(page)
    return [Legend(items), *figures] if figures and items else figures


def _legend(page) -> list[tuple[str, Painting]]:
    """All marks on the plots; the page itself folds a long list."""
    areas, legend = page.shows_areas(), page.plots_page.legend
    items = []
    for group in legend.groups():
        count, total = int(group.mask.sum()), group.mask.size
        if not count or group.key in page.hidden_legend_keys:
            continue
        share = percentage(f"{100.0 * count / total:.0f}%") if 200 * count >= total else "<" + percentage("1%")
        label = Html(f"{group.label}, {count:,} ({escape(share)})")
        items.append((label, _square(group.color) if areas else _symbol(group.symbol, group.color)))
    boxes, state = legend.boxes(), page.boxes
    items += [(Html(name), _square(color)) for name, color in boxes]
    plotted = {name for card in page.plots_page.cards for name in card.axis_names}
    if not boxes and plotted & set(page.inputs):
        shown = tr_c("solution space", "Design space") if state.is_start() else tr("Solution box")
        items.append((shown, _outline(page.box_pen())))
    if any(item["name"] in plotted and np.isfinite([item["min"], item["max"]]).any()
           for item in page.problem.quantities_of_interest):
        items.append((tr("Limit of a quantity of interest, in its color"), _line("#57606a")))
    if state.optimum is not None and plotted & set(page.inputs):
        items.append((tr("Best design found"), _symbol("star", "#ffd700", outline="#000000")))
    return items


def _symbol(symbol: str, color: str, *, outline: str | None = None) -> Painting:
    def paint(painter: QtGui.QPainter, place: QtCore.QRectF) -> None:
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.translate(place.center())
        size = 0.85 * place.width()
        pen = QtGui.QPen(QtGui.QColor(outline), 0.08) if outline else QtGui.QPen(QtCore.Qt.PenStyle.NoPen)
        drawSymbol(painter, symbol, size, pen, pg.mkBrush(color))
    return paint


def _square(color: str) -> Painting:
    def paint(painter: QtGui.QPainter, place: QtCore.QRectF) -> None:
        painter.fillRect(place, QtGui.QColor(color))
    return paint


def _outline(look: Mapping[str, Any]) -> Painting:
    def paint(painter: QtGui.QPainter, place: QtCore.QRectF) -> None:
        width = place.width() / 8.0
        painter.setPen(QtGui.QPen(QtGui.QColor(look["color"]), width, look["style"]))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRect(place.adjusted(width, width, -width, -width))
    return paint


def _line(color: str) -> Painting:
    def paint(painter: QtGui.QPainter, place: QtCore.QRectF) -> None:
        painter.setPen(QtGui.QPen(QtGui.QColor(color), place.width() / 8.0, QtCore.Qt.PenStyle.DashLine))
        painter.drawLine(QtCore.QPointF(place.left(), place.center().y()), QtCore.QPointF(place.right(), place.center().y()))
    return paint


# -- tables ---------------------------------------------------------------------

def _limits(item: Mapping[str, Any]) -> list[str]:
    return [labelled_name(item), printed_unit(item), limit_number(item["min"]), limit_number(item["max"])]


def _ranges(page, result) -> list[Table | Facts]:
    """The ranges of every box, how they differ between seeds, and the inputs without a range."""
    variables, state = page.problem.design_variables, page.boxes
    boxes = [(name, bounds) for name, _color, bounds in state.shown()] if state.has_answer else []
    fixed = [Facts(tr("Fixed parameters"), [_parameter(item) for item in page.problem.parameters])]
    fixed = fixed if page.problem.parameters else []
    if not boxes:
        return [*fixed, Table(tr("Design variables"), [tr("Design variable"), tr("Unit"), tr("Design min"), tr("Design max")], list(map(_limits, variables)))]
    tables = []
    if len(boxes) > 1:
        tables.append(Table(tr("Boxes"), [tr_c("solution space", "Box"), tr("Mean range"), tr("Good designs"), tr("Checks")], [
            [label, _share(mean_range(bounds, variables)),
             f"≥ {typeset(good_share(box.good_share))}", f"{box.checks:,}"]
            for (label, bounds), box in zip(boxes, state.displayed())]))
    for label, bounds in boxes:
        tables.append(Table(
            label, [tr("Design variable"), tr("Unit"), tr("Design min"), tr("Design max"), tr("Solution min"), tr("Solution max"), tr("Share of the design range")],
            [[*_limits(item), limit_number(low), limit_number(high), _share(width)]
             for item, (low, high), width in zip(variables, bounds, _widths(page, bounds))]))
    if result is not None and result.spread is not None:
        tables.append(Table(
            tr("Spread over the seeds"),
            [tr("Design variable"), tr("Unit"), tr("Lowest solution min"), tr("Highest solution min"), tr("Lowest solution max"),
             tr("Highest solution max")],
            [[printed_name(item), printed_unit(item), *map(limit_number, row)] for item, row in zip(variables, result.spread)],
            note=typeset(tr_message(result.spread_note))))
    return tables + fixed


def _parameter(item: Mapping[str, Any]) -> tuple[str, str]:
    return printed_name(item), with_unit(item, item["value"], digits=6)


def _requirements(quantities: Sequence[Mapping[str, Any]]) -> Table:
    headers = [tr("Quantity of interest"), tr("Unit"), tr("Lower limit"), tr("Upper limit")]
    rows = [_limits(item) for item in quantities]
    if any(item.get("minimize") or item.get("maximize") for item in quantities):
        headers += [tr("Objective"), tr("Weight")]
        for row, item in zip(rows, quantities):
            goal = tr("Minimize") if item.get("minimize") else tr("Maximize") if item.get("maximize") else "—"
            row += [goal, printed_number(float(item.get("weight", 1.0))) if goal != "—" else "—"]
    return Table("", headers, rows)


def _family(page) -> list[Figure | Table]:
    """The ranges of all variants, unless the problem has changed since."""
    results, answer = page.family, page.family_answer
    if results is None or answer.fingerprint != page._family_fingerprint():
        return []
    variables = page.problem.design_variables

    def span(box: np.ndarray, index: int) -> str:
        low, high = box[index]
        return range_text(low, high, limit_number) if high >= low else tr("None")

    agreement = results.commonality
    rows = [[printed_name(item), printed_unit(item), *(span(box, index) for box in results.variants.values()),
             span(results.common, index), f"{agreement[index]:.2f}"]
            for index, item in enumerate(variables)]
    return [
        Table("", [tr("Design variable"), tr("Unit"), *results.variants, tr("Common range"), tr("Commonality")], rows,
              note=typeset(" ".join(filter(None, map(tr_message, (answer.headline, answer.detail)))))),
        *(Figure(printed_name(item), paint=plot_painting(card.view), aspect=410 / card.view.maximumHeight())
          for item, card in zip(variables, page.family_page.cards)),
        Facts("", [*_run(answer), *_required(answer)]),
    ]


def _settings(page) -> list[tuple[str, str]]:
    problem, state = page.problem, page.boxes
    rows = [
        (tr("Design variables"), str(len(problem.design_variables))),
        (tr("Quantities of interest"), str(len(problem.quantities_of_interest))),
    ]
    if state.result is not None:
        several = state.found is not None
        rows = [(tr("Method"), tr("Multiple boxes") if several else tr("Single box")), *_required(state.result), *rows]
        if not several:
            rows.append((tr("Objectives included"), tr("Yes") if state.optimum is not None else tr("No")))
    if page.last_samples is not None:
        rows.append((tr("Points per plot"), f"{page.last_samples['is_good'].size:,}"))
        rows.append((tr("Variables that a plot does not show"),
                     tr("At the middle of the box") if page.shows_slice() else tr("Random within the box")))
    return rows
