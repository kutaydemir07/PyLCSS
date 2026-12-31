# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How a result is drawn: its field, the deformation, the colors and what is marked."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.number_input import NumberFormatError, announce, parse_decimal
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.choices import add_choices, choose, chosen

from .result_colors import CONTOUR_BANDS
from .result_fields import (
    DEFORMATION_CHOICES, MODE_SHAPE_CHOICES, activate_modal_mode, available_result_fields, chosen_deformation_scale,
    deformation_choices, deformation_label, ply_choices, result_deformation_scale,
)

__all__ = ["ResultSettingsMixin"]

_STATIC = frozenset({"fea", "external_solver"})
_WITHOUT_LIMITS = frozenset({"Safety Factor", "Failed Elements", "Deformed Shape", "Default View"})
_FULL_RANGE = None, None


def _scale_ends(limits: tuple[float | None, float | None], lowest: float, highest: float) -> tuple[float, float]:
    """The entered ends of a color scale; the lowest or highest value where there is none."""
    low, high = limits
    return lowest if low is None else low, highest if high is None else high


class ResultSettingsMixin:
    """``_last_result_data`` is the result on the screen, or None while a part or a mesh is shown."""

    def _init_result_settings(self) -> None:
        self._last_result_data: dict[str, Any] | None = None
        self._active_result_mode: str | None = None
        self._hidden_result_parts: set[str] = set()
        self._shown_ply = 0  # of a laminate; 0 for all
        self._contour_bands: int | None = CONTOUR_BANDS  # None for a continuous color scale
        self._uniform_colors = False
        # Lower and upper end of the colors that were entered for a field; None for its own lowest or highest value.
        self._color_limits: dict[str, tuple[float | None, float | None]] = {}
        self._limited_field = ""  # the field that they are entered for now, "" for none
        self._limits_on_screen: tuple | None = None
        self._limited_values = "", 0.0, 1.0  # unit, lowest and highest value of that field
        self._show_undeformed = False
        self._undeformed_actor = None
        self._last_simulation_mesh = None
        self._last_simulation_visible_cells = None
        self._show_extrema = False
        self._result_extrema_cache = []
        self._result_extrema_actors = []
        self._extrema_layer = None  # keeps the lowest and highest value readable

    # -- the row above the model ------------------------------------------------------
    def _build_result_bar(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QWidget(self)
        bar.setObjectName("result_bar")
        bar.setAttribute(QtCore.Qt.WA_StyledBackground)
        self._result_row = QtWidgets.QHBoxLayout(bar)
        self._result_row.setContentsMargins(12, 8, 12, 4)
        self._result_row.setSpacing(8)

        self._scale_label = QtWidgets.QLabel(tr("Deformation"))
        self._scale_combo = QtWidgets.QComboBox()
        self._scale_combo.setAccessibleName(tr("Deformation scale"))
        self._scale_combo.setToolTip(tr("How much the drawn movement is enlarged."))
        add_choices(self._scale_combo, DEFORMATION_CHOICES, deformation_label)
        self._scale_combo.setMinimumContentsLength(9)
        self._scale_combo.setMaximumWidth(150)
        self._scale_combo.currentIndexChanged.connect(
            lambda _index: self.set_deformation_scale(chosen(self._scale_combo)))

        self._color_limits_label = QtWidgets.QLabel(tr("Color scale"))
        self._color_limit_edits = []
        for name, hint in ((tr("Lower end of the color scale"), tr("Minimum")),
                           (tr("Upper end of the color scale"), tr("Maximum"))):
            edit = QtWidgets.QLineEdit()
            edit.setAccessibleName(name)
            edit.setPlaceholderText(hint)
            edit.setToolTip(tr("{name}. Leave it empty for the full range. Values outside the scale get a color of "
                               "their own, and the legend still names the lowest and highest value.", name=name))
            edit.setMaximumWidth(84)
            edit.editingFinished.connect(partial(self._color_limits_entered, edit))
            self._color_limit_edits.append(edit)

        self._ply_combo = QtWidgets.QComboBox()
        self._ply_combo.setAccessibleName(tr("Ply"))
        self._ply_combo.setToolTip(tr("Ply 1 is at the bottom of the shell."))
        self._ply_combo.setMaxVisibleItems(20)
        self._ply_combo.currentIndexChanged.connect(lambda _index: self._show_ply(self._ply_combo.currentData()))
        self._ply_combo.hide()

        self._workbench_field_combo = None
        self._result_row.addWidget(self._ply_combo)
        self._result_row.addStretch(1)
        for widget in (self._scale_label, self._scale_combo, self._color_limits_label, *self._color_limit_edits):
            self._result_row.addWidget(widget)
            widget.hide()
        bar.hide()
        return bar

    def add_result_field_combo(self, combo: QtWidgets.QComboBox) -> None:
        """Put the choice of the drawn result at the left of the row."""
        combo.setMinimumContentsLength(16)
        combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        combo.setAccessibleName(tr("Result drawn on the model"))
        self._result_row.insertWidget(0, combo)
        self._workbench_field_combo = combo
        self._refresh_result_bar()

    def show_result_field_combo(self, visible: bool) -> None:
        self._workbench_field_combo.setVisible(bool(visible))
        self._refresh_result_bar()

    def _refresh_result_bar(self) -> None:
        entries = (self._scale_combo, *self._color_limit_edits, self._workbench_field_combo)
        self.result_bar.setVisible(any(entry is not None and not entry.isHidden() for entry in entries))

    def _offer_result_settings(self, data: Any) -> None:
        """Show the settings that change something for *data*, which is drawn next."""
        self._offer_increments(data)
        result = data if isinstance(data, dict) else {}
        kind = result.get("type")
        self._offer_color_limits(result)
        if kind == "crash_frame":
            return
        if available_result_fields(result) in ([], ["Default View"]):
            result = {}
        self._last_result_data = dict(result) or None
        envelope = bool(result.get("is_envelope"))
        moves = result.get("displacement") is not None and not envelope
        # The player shows the way to the load; the cycle of a harmonic response has no other view.
        animated = moves and kind in _STATIC | {"modal"} and (
            self._played_result is None or result.get("harmonic_phase_deg") is not None)
        for widget, shown in ((self._scale_label, moves), (self._scale_combo, moves),
                              (self._btn_animate, animated)):
            widget.setVisible(shown)
        self._list_plies(result)
        self._refresh_result_bar()
        if not animated:
            self.set_result_animation(False)
        if moves and kind in _STATIC | {"modal", "crash"}:
            self._list_deformation_scales(result)

    def _offer_color_limits(self, result: dict[str, Any]) -> None:
        """Show the ends of the color scale if the field of *result* has a scale of its own."""
        kind = result.get("type")
        field = self._field_to_draw(result) if kind in _STATIC | {"crash", "crash_frame"} else ""
        # Views that are compared with each other share a given scale.
        given = "_scalar_range" in result and kind != "crash_frame"
        self._limited_field = "" if given or field in _WITHOUT_LIMITS else field
        for widget in (self._color_limits_label, *self._color_limit_edits):
            widget.setVisible(bool(self._limited_field))

    def _limited_range(self, field: str, unit: str, lowest: float, highest: float) -> tuple[float, float]:
        """The ends of the colors of a drawn field with values from *lowest* to *highest*."""
        if field != self._limited_field:
            return lowest, highest
        self._limited_values = unit, lowest, highest
        limits = self._color_limits.get(field, _FULL_RANGE)
        if (field, limits) != self._limits_on_screen:  # an animation leaves alone what is being typed
            self._show_color_limits(limits)
        low, high = _scale_ends(limits, lowest, highest)
        return (low, high) if low < high else (lowest, highest)

    def _show_color_limits(self, limits: tuple[float | None, float | None]) -> None:
        self._limits_on_screen = self._limited_field, limits
        for edit, limit in zip(self._color_limit_edits, limits):
            edit.setText("" if limit is None else f"{limit:.10g} {self._limited_values[0]}".strip())

    def _list_plies(self, data: dict[str, Any]) -> None:
        plies, combo = ply_choices(data), self._ply_combo
        combo.setVisible(len(plies) > 1)
        if len(plies) < 2:
            self._shown_ply = 0
        elif [label for _ply, label in plies] != [combo.itemText(row) for row in range(1, combo.count())]:
            self._shown_ply = 0
            with QtCore.QSignalBlocker(combo):
                combo.clear()
                combo.addItem(tr("All plies"), 0)
                for ply, label in plies:
                    combo.addItem(label, ply)

    def _show_ply(self, ply: int) -> None:
        """Draw one ply of a laminate, or all with 0."""
        self._shown_ply = ply
        self._redraw_result(_reset_camera=False)

    def _list_deformation_scales(self, data: dict[str, Any]) -> None:
        # A crash moves far enough to be drawn as it is.
        scale = float(data.get("disp_scale", 1.0)) if data["type"] == "crash" else result_deformation_scale(data)
        auto = data.get("auto_deformation_scale", 1.0)
        choices, choice = deformation_choices(data), data.get("_scale_choice", "Auto")
        if choice not in choices or not np.isclose(scale, chosen_deformation_scale(choice, auto)):
            choice = "True (1x)" if scale == 1.0 else f"{scale:g}x"
        combo = self._scale_combo
        with QtCore.QSignalBlocker(combo):
            combo.clear()
            add_choices(combo, choices, deformation_label)
            if choices is not MODE_SHAPE_CHOICES:
                combo.setItemText(0, tr("Auto ({scale:.3g}×)", scale=float(auto)))
            if not choose(combo, choice):
                add_choices(combo, [choice], deformation_label)
                choose(combo, choice)

    # -- changes ------------------------------------------------------------------------
    def _redraw_result(self, **changes) -> None:
        """Draw the result on the screen again, with *changes* to its data."""
        if self._crash_frames:
            self._render_crash_frame(self.player.index())
        elif self._flow_scene is not None:
            self._flow_scene.recolor()
            self._request_render()
        elif self._last_result_data:
            field = self._active_result_mode or self._last_result_data.get("visualization_mode")
            self.render_simulation({**self._last_result_data, "visualization_mode": field, **changes})

    def set_result_field(self, field: str) -> None:
        """Draw another field of the result."""
        if self._crash_frames:
            self._crash_base_data["visualization_mode"] = field
            self._set_crash_colors(field)
        elif self._last_result_data:
            activate_modal_mode(self._last_result_data, field)
        else:
            return
        # The settings and the summary show the same field.
        self.result_field_changed.emit(field)
        self._redraw_result(visualization_mode=field)

    def set_deformation_scale(self, choice: str) -> None:
        """Draw the deformation enlarged by *choice*, such as "Auto", "True (1x)" or "5x"."""
        data = self._last_result_data
        scale = None if not data or data.get("is_envelope") else chosen_deformation_scale(
            choice, data.get("auto_deformation_scale"))
        if scale is None:
            return
        if self._crash_frames:
            self._set_crash_scale(scale)
        else:
            self._redraw_result(_scale_choice=str(choice).strip(), deformation_scale=scale, disp_scale=scale)

    def _color_limits_entered(self, edit: QtWidgets.QLineEdit) -> None:
        """Draw the field with the entered ends of the color scale."""
        kept = self._color_limits.get(self._limited_field, _FULL_RANGE)
        unit, lowest, highest = self._limited_values
        try:
            limits = tuple(parse_decimal(entry.text(), unit) if entry.text().strip() else None
                           for entry in self._color_limit_edits)
            low, high = _scale_ends(limits, lowest, highest)
            if limits != _FULL_RANGE and low >= high:
                raise NumberFormatError("The lower end of the color scale must be below the upper end.")
        except NumberFormatError as exc:
            announce(edit, tr_message(exc))
            limits = kept
        self._show_color_limits(limits)
        if limits != kept:
            self._color_limits[self._limited_field] = limits
            self._redraw_result()

    def set_contour_style(self, bands: int | None, uniform_colors: bool) -> None:
        """Draw contours in *bands* steps (None: smooth)."""
        self._contour_bands = int(bands) if bands else None
        self._uniform_colors = bool(uniform_colors)
        self._redraw_result()

    def set_hidden_result_parts(self, hidden_parts, *, rerender: bool = True) -> None:
        """Hide the named parts of an assembly result."""
        hidden = {str(name) for name in hidden_parts}
        if hidden == self._hidden_result_parts:
            return
        self._hidden_result_parts = hidden
        if rerender:
            self._redraw_result(_reset_camera=False)

    def shows_result(self) -> bool:
        """Whether a result is drawn, and not a part or a mesh of the setup."""
        return bool(self._crash_frames or self._last_result_data or (
            self._flow_scene is not None and self._flow_scene.is_result))

    def shown_increment(self) -> int | None:
        """Index of the stored increment that is drawn; None when the result names none."""
        return (self._last_result_data or {}).get("active_increment")

    # -- outline and marks ---------------------------------------------------------------
    def _toggle_undeformed_overlay(self, visible: bool) -> None:
        """Show or hide the mesh before the deformation."""
        self._show_undeformed = bool(visible)
        if self._show_undeformed and self._undeformed_actor is None and self._last_simulation_mesh is not None:
            self._render_undeformed_overlay(
                self._last_simulation_mesh, visible_cells=self._last_simulation_visible_cells)
        if self._undeformed_actor is not None:
            self._undeformed_actor.SetVisibility(self._show_undeformed)
        self._request_render()

    def _toggle_result_extrema(self, visible: bool) -> None:
        """Show or hide the marks at the minimum and maximum."""
        self._show_extrema = bool(visible)
        if self._show_extrema:
            self._render_result_extrema()
        for actor in self._result_extrema_actors:
            actor.SetVisibility(self._show_extrema)
        self._request_render()
