# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Charts of a report. They use the colors of the charts on the screen."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from pylcss.user_interface.common.language import interface_fonts
from pylcss.user_interface.common.theme_manager import FONT_FAMILIES, series_color

from .content import Figure

__all__ = ["Bars", "Chart", "Curve", "draw_charts"]

# Inches. A chart is drawn in the size that it has on the page, so its text has the size
# of the text beside it.
_HALF, _WHOLE = (3.5, 2.25), (7.1, 2.75)
_DPI = 260
_BAR = 0.24
_TEXT = 7.0
_INK, _SOFT, _GRID, _QUIET = "#15181b", "#5f686f", "#e4e7ea", "#9aa3ab"

# Matplotlib takes a sign that the first font lacks from the next one in its list.
_OTHER_SCRIPTS = (
    "Microsoft YaHei", "Yu Gothic", "Malgun Gothic", "Nirmala UI", "PingFang SC", "Hiragino Sans",
    "Apple SD Gothic Neo", "Arial Unicode MS", "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans Arabic",
)


@dataclass(frozen=True)
class Curve:
    """Values over x. ``style`` is line, steps, marked, quiet, points, hollow or star."""

    name: str
    x: Any
    y: Any
    color: int = 0
    style: str = "line"


@dataclass(frozen=True)
class Bars:
    """One value for each name of the chart."""

    name: str
    values: Sequence[float]
    color: int = 0
    errors: Sequence[float] | None = None


@dataclass(frozen=True)
class Chart:
    title: str
    x_label: str
    y_label: str
    curves: Sequence[Curve] = ()
    bars: Sequence[Bars] = ()
    names: Sequence[str] = ()  # of the bars
    lying: bool = False  # the bars lie, so that long names have room
    levels: Sequence[tuple[str, float]] = ()  # dashed lines across the chart
    y_range: tuple[float, float] | None = None
    log_y: bool = False
    falling_x: bool = False  # large values are on the left
    whole_x: bool = False  # x counts something
    caption: str = ""


@lru_cache(maxsize=1)
def _font_families() -> list[str]:
    """The fonts of the program that this computer has, and those for other scripts."""
    from matplotlib.font_manager import fontManager

    installed = {font.name for font in fontManager.ttflist}
    return [name for name in (*FONT_FAMILIES, *interface_fonts(), *_OTHER_SCRIPTS) if name in installed] + ["DejaVu Sans"]


def draw_charts(charts: Sequence[Chart]) -> list[Figure]:
    """Pictures of the charts. With an odd number the first is as wide as the page."""
    odd = len(charts) % 2
    sizes = [_size(chart, _WHOLE if odd and not index else _HALF) for index, chart in enumerate(charts)]
    for left in range(odd, len(charts), 2):  # charts side by side have the same height
        height = max(size[1] for size in sizes[left:left + 2])
        sizes[left:left + 2] = [(_HALF[0], height)] * 2
    return [Figure(chart.title, _png(chart, size), chart.caption) for chart, size in zip(charts, sizes)]


def _size(chart: Chart, size: tuple[float, float]) -> tuple[float, float]:
    """The size of a chart in inches. Lying bars need a height that fits their number."""
    if not chart.lying:
        return size
    rows = len(chart.names) * max(len(chart.bars), 1)
    return size[0], max(size[1] if size == _HALF else 0.0, 0.7 + 0.2 * rows)


def _png(chart: Chart, size: tuple[float, float]) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure as Canvas
    from matplotlib.text import Text

    figure = Canvas(figsize=size, facecolor="white", layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    axes.grid(True, axis="x" if chart.lying else "y" if chart.bars else "both", color=_GRID, linewidth=0.5)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(_QUIET)
        axes.spines[side].set_linewidth(0.6)
    axes.set_xlabel(chart.x_label, fontsize=_TEXT + 0.5, color=_INK)
    axes.set_ylabel(chart.y_label, fontsize=_TEXT + 0.5, color=_INK)

    for curve in chart.curves:
        _draw_curve(axes, curve)
    if chart.bars:
        _draw_bars(axes, chart, (size[1] if chart.lying else size[0]) - 0.7)
    for name, value in chart.levels:
        draw = axes.axvline if chart.lying else axes.axhline
        draw(value, color=_SOFT, linewidth=1.0, linestyle=(0, (5, 3)), label=name, zorder=1.8)

    if chart.curves:
        axes.margins(x=0.02)
    if chart.log_y:
        axes.set_yscale("log")
    if chart.y_range:
        (axes.set_xlim if chart.lying else axes.set_ylim)(*chart.y_range)
    if chart.falling_x:
        axes.invert_xaxis()
    _write_ticks(axes, chart, narrow=size[0] < 5)
    axes.tick_params(which="both", colors=_SOFT, labelsize=_TEXT, length=2.5, width=0.6)
    for text in (axes.xaxis.get_offset_text(), axes.yaxis.get_offset_text()):
        text.set_fontsize(_TEXT)
    families = _font_families()
    if len(axes.get_legend_handles_labels()[0]) > 1 or chart.levels:
        _add_legend(figure, families)
    for text in figure.findobj(Text):
        text.set_fontfamily(families)
    picture = io.BytesIO()
    figure.savefig(picture, format="png", dpi=_DPI)
    return picture.getvalue()


def _write_ticks(axes: Any, chart: Chart, *, narrow: bool) -> None:
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    numbers = [axes.xaxis] if chart.lying else [axes.yaxis] if chart.bars else [axes.xaxis, axes.yaxis]
    for axis in numbers:
        if axis is axes.yaxis and chart.log_y:
            low, high = axes.get_ylim()
            decades = np.log10(high / low)
            axis.set_major_formatter(FuncFormatter(lambda value, _place: f"{value:,.6g}"))
            axis.set_minor_formatter(FuncFormatter(
                lambda value, _place: f"{value:,.6g}" if decades < 2.0 and f"{value:e}"[0] in "25" else ""))
            continue
        counted = axis is axes.xaxis and chart.whole_x
        axis.set_major_locator(MaxNLocator(6 if narrow else 9, steps=[1, 2, 2.5, 5, 10], integer=counted))
        if 1e4 <= max(map(abs, axis.get_view_interval())) < 1e7:
            axis.set_major_formatter(FuncFormatter(lambda value, _place: f"{value:,.0f}"))
        else:
            axis.get_major_formatter().set_useMathText(True)  # "x 10^8" and not "1e8"


def _add_legend(figure: Any, families: list[str]) -> None:
    """Above the chart, in as few rows as its width allows."""
    from matplotlib.font_manager import FontProperties

    count = sum(len(axes.get_legend_handles_labels()[0]) for axes in figure.axes)
    for columns in range(min(count, 6), 0, -1):
        legend = figure.legend(
            loc="outside upper left", ncols=columns, prop=FontProperties(family=families, size=_TEXT), frameon=False,
            labelcolor=_INK, handlelength=1.6, columnspacing=1.4, borderaxespad=0.0,
        )
        if columns == 1 or legend.get_window_extent(figure.canvas.get_renderer()).width <= figure.bbox.width:
            return
        legend.remove()


def _draw_curve(axes: Any, curve: Curve) -> None:
    color = series_color(curve.color)
    looks = {
        "line": {"color": color, "linewidth": 1.4},
        "steps": {"color": color, "linewidth": 1.4, "drawstyle": "steps-post"},
        "marked": {"color": color, "linewidth": 1.4, "marker": "o", "markersize": 4,
                   "markeredgecolor": "white", "markeredgewidth": 0.6},
        "quiet": {"color": _QUIET, "linewidth": 0.7, "zorder": 1.9},
        "points": {"color": color, "linestyle": "none", "marker": "o", "markersize": 4.5,
                   "markeredgecolor": "white", "markeredgewidth": 0.5, "zorder": 3},
        "hollow": {"color": _SOFT, "linestyle": "none", "marker": "o", "markersize": 4,
                   "markerfacecolor": "white", "markeredgewidth": 0.8, "zorder": 2.8},
        "star": {"color": color, "linestyle": "none", "marker": "*", "markersize": 10,
                 "markeredgecolor": "white", "markeredgewidth": 0.6, "zorder": 4},
    }
    axes.plot(np.asarray(curve.x, dtype=float), np.asarray(curve.y, dtype=float),
              label=curve.name, **looks[curve.style])


def _bar_text(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def _draw_bars(axes: Any, chart: Chart, room: float) -> None:
    """Bars at most ``_BAR`` inches thick in *room* inches; their values if there are few."""
    places = np.arange(len(chart.names), dtype=float)
    each = min(0.75 / len(chart.bars), _BAR * max(len(places), 1) / room)
    for index, bars in enumerate(chart.bars):
        where = places + (index - (len(chart.bars) - 1) / 2) * each
        look = {"color": series_color(bars.color), "label": bars.name,
                "error_kw": {"ecolor": _INK, "elinewidth": 0.7, "capsize": 1.5}}
        if chart.lying:
            drawn = axes.barh(where, bars.values, height=0.9 * each, xerr=bars.errors, **look)
        else:
            drawn = axes.bar(where, bars.values, width=0.9 * each, yerr=bars.errors, **look)
        if len(chart.bars) == 1 and len(places) <= 12 and bars.errors is None:
            axes.bar_label(drawn, fmt=_bar_text, padding=2, fontsize=_TEXT, color=_INK)
            # The number of a negative bar stands between the bar and its name.
            axes.margins(**{"x" if chart.lying else "y": 0.25 if chart.lying and min(bars.values) < 0 else 0.1})
    if chart.lying:
        axes.set_yticks(places, chart.names)
        axes.set_ylim(len(places) - 0.4, -0.6)
    else:
        long = max(map(len, chart.names)) * len(chart.names) > 60
        axes.set_xticks(places, chart.names, rotation=25 if long else 0, ha="right" if long else "center")
        axes.set_xlim(-0.6, len(places) - 0.4)
