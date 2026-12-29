# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Line icons in the colors of the active theme."""

from __future__ import annotations

import logging

from PySide6 import QtGui, QtWidgets

from pylcss.user_interface.common.theme_manager import COLORS

logger = logging.getLogger(__name__)

_NAME = "_pylcss_theme_icon"
_ROLE = "_pylcss_theme_icon_role"


def shell_icon(name: str, role: str = "text_main") -> QtGui.QIcon:
    """Return the icon *name* in the color that *role* has in the active theme."""
    colors = COLORS
    try:
        import qtawesome as qta

        return qta.icon(name, color=colors[role], color_disabled=colors["text_disabled"])
    except Exception:
        logger.debug("Icon %s is unavailable.", name, exc_info=True)
        return QtGui.QIcon()


def set_icon(
    target: QtGui.QAction | QtWidgets.QAbstractButton, name: str, role: str = "text_main"
) -> None:
    """Give *target* an icon that :func:`refresh_icons` colors again; "" removes it."""
    target.setProperty(_NAME, name)
    target.setProperty(_ROLE, role)
    target.setIcon(shell_icon(name, role) if name else QtGui.QIcon())


def refresh_icons(root: QtWidgets.QWidget) -> None:
    """Color every icon below *root* for the active theme."""
    for kind in (QtGui.QAction, QtWidgets.QAbstractButton):
        for target in root.findChildren(kind):
            name = target.property(_NAME)
            if name:
                target.setIcon(shell_icon(name, target.property(_ROLE) or "text_main"))
