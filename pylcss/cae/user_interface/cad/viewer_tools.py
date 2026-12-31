# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The row of tools below the 3D view."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr

__all__ = ["ViewerToolsMixin"]

# Camera position relative to the model and the direction that points up. The keys 1 to 7
# choose them, in the order of SolidWorks.
_VIEWS = (
    (tr("Front"), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    (tr("Back"), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    (tr("Left"), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    (tr("Right"), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    (tr("Top"), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    (tr("Bottom"), (0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    (tr("Isometric"), (1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
)


class ViewerToolsMixin:
    """Builds the view tools and keeps their switches in one Display menu."""

    def _build_view_toolbar(self) -> QtWidgets.QWidget:
        """The row of view tools below the model."""
        bar = QtWidgets.QWidget(self)
        bar.setObjectName("view_toolbar")
        bar.setAttribute(QtCore.Qt.WA_StyledBackground)
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(10, 4, 10, 10)
        row.addStretch(1)
        tools = QtWidgets.QWidget()
        tools.setObjectName("view_tools")
        tools.setAttribute(QtCore.Qt.WA_StyledBackground)
        self._tools_row = QtWidgets.QHBoxLayout(tools)
        self._tools_row.setContentsMargins(5, 4, 5, 4)
        self._tools_row.setSpacing(2)
        row.addWidget(tools)
        row.addStretch(1)

        self._btn_fit = self._tool(tr("Fit"), tr("Show the whole model (F)"))
        self._btn_fit.clicked.connect(self._fit_visible_geometry)
        self._tools_row.addWidget(self._btn_fit)
        self._fit_action = self._view_command(tr("Fit"), "F", self._fit_visible_geometry)

        self._btn_views = self._tool(tr("Views"), tr("Look at the model from one side"))
        self.views_menu = QtWidgets.QMenu(tr("Views"), self._btn_views)
        for key, (name, position, up) in enumerate(_VIEWS, start=1):
            self.views_menu.addAction(self._view_command(
                name, str(key), lambda p=position, u=up: self._set_camera_view(p, u)))
        self._btn_views.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self._btn_views.setMenu(self.views_menu)
        self._tools_row.addWidget(self._btn_views)

        self._build_section_tools()

        self._btn_measure = self._tool(
            tr("Measure"),
            tr("Click a point, an edge or a face for its size, and a second one for "
               "the distance and the angle between them."),
            checkable=True,
        )
        self._btn_measure.toggled.connect(self._toggle_measuring)
        self._tools_row.addWidget(self._btn_measure)

        self._btn_probe = self._tool(
            tr("Probe"), tr("Read the result under the pointer and pin its value with a click"), checkable=True)
        self._btn_probe.toggled.connect(self._toggle_probing)
        self._tools_row.addWidget(self._btn_probe)
        self._btn_probe.hide()

        self._btn_animate = self._tool(
            tr("Animate"),
            tr("Animate the deformed shape: a mode shape swings between its two "
               "extremes, a static result grows from no load to the full load. "
               "In a flow, particles follow the streamlines."),
            checkable=True,
        )
        self._btn_animate.toggled.connect(self._play_animation)
        self._tools_row.addWidget(self._btn_animate)
        self._btn_animate.hide()

        self._btn_display = self._tool(tr("Display"), tr("Choose what is drawn"))
        self.display_menu = QtWidgets.QMenu(self._btn_display)
        self.display_menu.setToolTipsVisible(True)
        self._btn_display.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self._btn_display.setMenu(self.display_menu)
        self._tools_row.addWidget(self._btn_display)

        self._btn_edges = self._switch(
            tr("Edges"), tr("Show the edges of the CAD model and of the mesh elements."),
            self._toggle_edges, checked=True)
        self._btn_bc_overlay = self._switch(
            tr("Supports and loads"),
            tr("Show the symbols, highlighted faces, names and the legend of the "
               "supports and loads. The study itself does not change."),
            self._toggle_bc_overlay, checked=True)
        self._btn_bc_labels = self._switch(
            tr("Names of supports and loads"),
            tr("Show the names only. Symbols, arrows and highlighted faces stay."),
            self._toggle_bc_labels, checked=True)
        self.display_menu.addSeparator()
        self._btn_undeformed = self._switch(
            tr("Undeformed outline"), tr("Draw the mesh before the deformation as thin lines."),
            self._toggle_undeformed_overlay)
        self._btn_extrema = self._switch(
            tr("Lowest and highest value"),
            tr("Mark where the shown result is smallest and largest. "
               "The marks follow the animation when one plays."),
            self._toggle_result_extrema)
        self._contour_menus = []
        self._contour_bands_choice = self._choice(
            tr("Contour bands"), tr("Draw a result in steps of one color each, or as a smooth blend."),
            ((tr("Smooth"), None), ("8", 8), ("10", 10), ("12", 12), ("16", 16)), self._contour_bands)
        self._contour_colors_choice = self._choice(
            tr("Contour colors"), tr("The colors that stand for low and high values."),
            ((tr("Blue to red"), False), (tr("Uniform, color-blind safe"), True)), self._uniform_colors)
        self.display_menu.aboutToShow.connect(self._refresh_contour_choices)
        self.display_menu.addSeparator()
        self._switch(
            tr("Parallel projection"),
            tr("Show the model as in a drawing. When this is off, parts farther away look smaller "
               "(perspective)."),
            self.set_parallel_view)
        return bar

    def _play_animation(self, playing: bool) -> None:
        if self._flow_scene is not None:
            self.animate_particles(playing)
        else:
            self.set_result_animation(playing)

    # -- helpers ---------------------------------------------------------------
    def _view_command(self, text: str, key: str, slot) -> QtGui.QAction:
        """An action whose key works while the 3D view or one of its rows has the focus."""
        action = QtGui.QAction(text, self)
        action.setShortcut(key)
        action.setShortcutContext(QtCore.Qt.WidgetWithChildrenShortcut)
        action.triggered.connect(lambda _checked=False: slot())
        self.addAction(action)
        return action

    @staticmethod
    def _tool(text: str, tooltip: str, *, checkable: bool = False) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        button.setCheckable(checkable)
        return button

    def _switch(self, text: str, tooltip: str, slot, *, checked: bool = False) -> QtGui.QAction:
        """An on/off entry of the Display menu."""
        action = self.display_menu.addAction(text)
        action.setToolTip(tooltip)
        action.setCheckable(True)
        action.setChecked(checked)
        action.toggled.connect(slot)
        return action

    def _choice(self, text: str, tooltip: str, entries, chosen) -> QtGui.QActionGroup:
        """A submenu of the Display menu with one checked entry, which sets the look of the contours."""
        menu = self.display_menu.addMenu(text)
        menu.menuAction().setToolTip(tooltip)
        self._contour_menus.append(menu)
        group = QtGui.QActionGroup(self)
        for label, value in entries:
            action = group.addAction(label)
            action.setCheckable(True)
            action.setData(value)
            action.setChecked(value == chosen)
            menu.addAction(action)
        group.triggered.connect(lambda _action: self.set_contour_style(
            self._contour_bands_choice.checkedAction().data(),
            self._contour_colors_choice.checkedAction().data()))
        return group

    def _refresh_contour_choices(self) -> None:
        """The look of the contours can be chosen only while there are contours."""
        for menu in self._contour_menus:
            menu.setEnabled(self.legend.shown)
