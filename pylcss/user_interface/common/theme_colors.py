# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The colors of the dark and the light theme."""

from __future__ import annotations

FONT_FAMILIES = ("Segoe UI", "Inter", "Noto Sans")

THEMES = {
    "dark": {
        # Window, panels and fields.  ``bg_input`` is the quiet fill of hovered
        # rows and pressed buttons; ``selected`` marks the current row.
        "bg_dark": "#101214",
        "bg_panel": "#181b1e",
        "bg_input": "#23272b",
        "selected": "#2d3237",
        # Behind the 3D view, the blocks and pictures.
        "canvas": "#202428",
        # The one filled button of a page, and marks such as a ticked box.
        "primary": "#eceef0",
        "primary_hover": "#ffffff",
        "on_primary": "#101214",
        # Keyboard focus, links, progress and selected text.
        "focus": "#78b0ff",
        "selection": "#2f5486",
        "text_main": "#eceef0",
        "text_soft": "#b9c0c6",
        "text_dim": "#98a1a8",
        "text_disabled": "#6f787f",
        "border": "#2c3136",
        # Edges that show where a control is; at least 3:1 on every surface.
        "outline": "#737c84",
        "success": "#5cc98a",
        "danger": "#ff8078",
        "warn_bg": "#33270f",
        "warn_text": "#f3c677",
        # Charts have a white background in both themes, so that exported figures look like the
        # plots on screen.
        "chart_bg": "#ffffff",
        "chart_fg": "#24292f",
    },
    "light": {
        "bg_dark": "#f3f4f5",
        "bg_panel": "#ffffff",
        "bg_input": "#eceef0",
        "selected": "#e4e7ea",
        "canvas": "#e9ebed",
        "primary": "#15181b",
        "primary_hover": "#2c3238",
        "on_primary": "#ffffff",
        "focus": "#1a62c0",
        "selection": "#cfe0f7",
        "text_main": "#15181b",
        "text_soft": "#444c53",
        "text_dim": "#5f686f",
        "text_disabled": "#8d959b",
        "border": "#dcdfe2",
        "outline": "#7f878e",
        "success": "#1d7a46",
        "danger": "#b3261e",
        "warn_bg": "#fff4df",
        "warn_text": "#7a4600",
        "chart_bg": "#ffffff",
        "chart_fg": "#24292f",
    },
}

# Hues that stay apart for color-blind readers, in this fixed order.
_SERIES_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)


def series_color(index: int) -> str:
    """The color of one series of a chart; the names in the legend tell repeats apart."""
    return _SERIES_COLORS[index % len(_SERIES_COLORS)]
