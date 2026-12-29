# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Switches between the dark and the light theme.

The style sheet of the application covers the controls. What it cannot reach, such as charts and
the 3D view, has an ``apply_theme`` that its window calls.
"""

from __future__ import annotations

import logging

from PySide6 import QtCore, QtGui, QtWidgets

from .language import interface_fonts
from .style_sheet import application_style_sheet
from .theme_colors import FONT_FAMILIES, THEMES, series_color

__all__ = [
    "COLORS",
    "FONT_FAMILIES",
    "THEMES",
    "apply_saved_theme",
    "apply_theme",
    "current_theme",
    "is_theme_applied",
    "make_primary",
    "series_color",
    "set_look",
]

logger = logging.getLogger(__name__)

# The colors of the active theme. It is changed in place, because several modules import it.
COLORS = dict(THEMES["dark"])
_current_theme = "dark"


def current_theme() -> str:
    return _current_theme


def is_theme_applied() -> bool:
    """Whether the application already has a theme."""
    app = QtWidgets.QApplication.instance()
    return app is not None and bool(app.styleSheet())


def set_look(widget: QtWidgets.QWidget, **properties: object) -> None:
    """Set the properties by which the style sheet recognizes a look, such as ``tone="warning"``."""
    changed = {name: value for name, value in properties.items() if widget.property(name) != value}
    for name, value in changed.items():
        widget.setProperty(name, value)
    if changed:
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def make_primary(button: QtWidgets.QAbstractButton) -> QtWidgets.QAbstractButton:
    """Fill the button that does the main action of its page or dialog."""
    set_look(button, primary=True)
    return button


def apply_theme(theme: str, *, persist: bool = True) -> str:
    """Set the ``dark`` or ``light`` theme for the application."""
    global _current_theme
    chosen = str(theme or "").strip().lower()
    if chosen not in THEMES:
        raise ValueError("Theme must be 'dark' or 'light'.")
    app = QtWidgets.QApplication.instance()
    if app is None:
        return chosen
    _current_theme = chosen
    COLORS.update(THEMES[chosen])
    # Installing the style re-polishes every widget, which takes seconds in a
    # large window. It does not depend on the theme, so once is enough.
    if not app.property("_pylcss_fusion_style"):
        app.setStyle("Fusion")
        app.setProperty("_pylcss_fusion_style", True)
    # Font size and spacing are the same in both themes. A change of the size with the theme would clip texts.
    font = QtGui.QFont("Segoe UI", 10)
    font.setFamilies([*FONT_FAMILIES, *interface_fonts()] if interface_fonts() else ["Segoe UI"])
    font.setStyleHint(QtGui.QFont.SansSerif)
    if app.font() != font:
        app.setFont(font)
    # Windows draws the title bars in this scheme, whatever its own setting is.
    app.styleHints().setColorScheme(
        QtCore.Qt.ColorScheme.Dark if chosen == "dark" else QtCore.Qt.ColorScheme.Light
    )
    app.setPalette(_palette(COLORS))
    app.setStyleSheet("")  # Qt sets a first style sheet four times faster than it replaces one
    app.setStyleSheet(application_style_sheet(chosen))
    if persist:
        QtCore.QSettings("PyLCSS", "PyLCSS").setValue("ui/theme", chosen)
    for window in app.topLevelWidgets():
        if callable(getattr(window, "apply_theme", None)):
            try:
                window.apply_theme(chosen)
            except Exception:
                logger.warning("%s could not take the %s theme.", type(window).__name__, chosen, exc_info=True)
    return chosen


def apply_saved_theme() -> str:
    """Use the theme of the last time."""
    saved = str(QtCore.QSettings("PyLCSS", "PyLCSS").value("ui/theme", "dark")).lower()
    return apply_theme(saved if saved in THEMES else "dark", persist=False)


def _palette(colors: dict[str, str]) -> QtGui.QPalette:
    palette = QtGui.QPalette()
    for role, name in (
        (QtGui.QPalette.Window, "bg_dark"),
        (QtGui.QPalette.WindowText, "text_main"),
        (QtGui.QPalette.Base, "bg_panel"),
        (QtGui.QPalette.AlternateBase, "bg_dark"),
        (QtGui.QPalette.ToolTipBase, "bg_input"),
        (QtGui.QPalette.ToolTipText, "text_main"),
        (QtGui.QPalette.Text, "text_main"),
        (QtGui.QPalette.Button, "bg_panel"),
        (QtGui.QPalette.ButtonText, "text_main"),
        (QtGui.QPalette.BrightText, "danger"),
        (QtGui.QPalette.Link, "focus"),
        (QtGui.QPalette.Highlight, "selection"),
        (QtGui.QPalette.HighlightedText, "text_main"),
        (QtGui.QPalette.PlaceholderText, "text_dim"),
    ):
        palette.setColor(role, QtGui.QColor(colors[name]))
    for role in (QtGui.QPalette.Text, QtGui.QPalette.WindowText, QtGui.QPalette.ButtonText):
        palette.setColor(QtGui.QPalette.Disabled, role, QtGui.QColor(colors["text_disabled"]))
    return palette
