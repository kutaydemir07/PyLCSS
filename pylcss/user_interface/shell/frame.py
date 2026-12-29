# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The three columns below the top bar: steps, work area and settings."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr

from .step_list import StepList
from .top_bar import TopBar

__all__ = ["WorkspaceFrame"]


class WorkspaceFrame(QtWidgets.QWidget):
    """Top bar, step list at the left, work area in the middle, settings at the right."""

    next_clicked = QtCore.Signal()
    panels_changed = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkspaceFrame")
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.top_bar = TopBar()
        outer.addWidget(self.top_bar)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.splitter.setHandleWidth(1)
        outer.addWidget(self.splitter, 1)

        self.steps_panel = QtWidgets.QWidget()
        self.steps_panel.setObjectName("StepsPanel")
        self.steps_panel.setAttribute(QtCore.Qt.WA_StyledBackground)
        steps_layout = QtWidgets.QVBoxLayout(self.steps_panel)
        steps_layout.setContentsMargins(0, 8, 0, 8)
        steps_layout.setSpacing(0)
        self.steps = StepList()
        steps_layout.addWidget(self.steps, 1)
        self.steps_panel.setMinimumWidth(160)
        self.steps_panel.setMaximumWidth(360)
        self.splitter.addWidget(self.steps_panel)

        self.center = QtWidgets.QWidget()
        self.center.setObjectName("WorkArea")
        self.center_layout = QtWidgets.QVBoxLayout(self.center)
        self.center_layout.setContentsMargins(0, 0, 0, 0)
        self.center_layout.setSpacing(0)
        self.splitter.addWidget(self.center)

        self.settings_panel = QtWidgets.QWidget()
        self.settings_panel.setObjectName("SettingsPanel")
        self.settings_panel.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.settings_layout = QtWidgets.QVBoxLayout(self.settings_panel)
        self.settings_layout.setContentsMargins(0, 0, 0, 0)
        self.settings_layout.setSpacing(0)
        self.settings_panel.setMinimumWidth(320)
        self.next_button = QtWidgets.QPushButton()
        self.next_button.setObjectName("NextStep")
        self.next_button.clicked.connect(self.next_clicked)
        footer = QtWidgets.QWidget()
        footer.setObjectName("SettingsFooter")
        footer_layout = QtWidgets.QVBoxLayout(footer)
        footer_layout.setContentsMargins(14, 10, 14, 12)
        footer_layout.setSpacing(6)
        footer_layout.addWidget(self.next_button)
        self._footer = footer
        self.settings_layout.addWidget(footer)
        self.splitter.addWidget(self.settings_panel)

        for index in range(3):
            self.splitter.setCollapsible(index, False)
            self.splitter.setStretchFactor(index, 1 if index == 1 else 0)
        self.splitter.setSizes([232, 1000, 324])
        self._has_settings = True
        self._steps_wanted = self._settings_wanted = True
        self.steps_toggle = self._toggle_button()
        self.settings_toggle = self._toggle_button()
        self.steps_toggle.clicked.connect(lambda: self.show_steps(not self._steps_wanted))
        self.settings_toggle.clicked.connect(lambda: self.show_settings(not self._settings_wanted))
        self._apply_panels()

    def _toggle_button(self) -> QtWidgets.QToolButton:
        # Without a parent, setVisible would open the button as a small window of its own.
        button = QtWidgets.QToolButton(self)
        button.setObjectName("PanelToggle")
        button.setCursor(QtCore.Qt.PointingHandCursor)
        return button

    def set_settings_widget(self, widget: QtWidgets.QWidget) -> None:
        self.settings_layout.insertWidget(0, widget, 1)

    def set_next(self, title: str | None) -> None:
        """Name the step that the button below the settings opens."""
        self._footer.setVisible(bool(title))
        if title:
            self.next_button.setText(tr("Next: {title}", title=title))

    # -- keyboard --------------------------------------------------------------
    def take_focus(self) -> None:
        """Let the arrow keys move through the steps."""
        (self.steps if self.steps.isVisible() else self).setFocus()

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802 - Qt API
        # Qt also calls this when the focused field goes away, as after Undo. The focus
        # would then move to the first button of the window, which opens Home.
        focused = QtWidgets.QApplication.focusWidget()
        if focused is not None and not (focused.isVisible() and focused.isEnabled()):
            self.take_focus()
            return True
        return super().focusNextPrevChild(forward)

    # -- panels ----------------------------------------------------------------
    def show_steps(self, visible: bool) -> None:
        self._steps_wanted = bool(visible)
        self._apply_panels()

    def steps_wanted(self) -> bool:
        """Whether the person wants to see the steps; a page may have none."""
        return self._steps_wanted

    def show_settings(self, visible: bool) -> None:
        self._settings_wanted = bool(visible)
        self._apply_panels()

    def set_has_settings(self, has_settings: bool) -> None:
        """Hide the right column on pages that have nothing to set."""
        self._has_settings = bool(has_settings)
        self._apply_panels()

    def _apply_panels(self) -> None:
        self.steps_panel.setVisible(self._steps_wanted)
        self.settings_panel.setVisible(self._settings_wanted and self._has_settings)
        self.steps_toggle.setText(tr("Hide steps") if self._steps_wanted else tr("Show steps"))
        self.settings_toggle.setText(tr("Hide settings") if self._settings_wanted else tr("Show settings"))
        self.settings_toggle.setVisible(self._has_settings)
        self.panels_changed.emit()
