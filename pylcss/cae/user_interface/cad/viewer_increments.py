# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The stored increments of a finite element result, one after the other in the 3D view."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import SHORT_TIME_S

from .playback_bar import PlaybackBar
from .result_fields import STRESS_ERROR_FIELD, increment_choices, increment_view
from .result_values import nodal_values

__all__ = ["IncrementPlaybackMixin", "increment_axis"]

_UNITS = {"time": "s", "frequency": "Hz"}


def increment_axis(data: dict[str, Any], choices: list[tuple[int, str]]) -> tuple[list[float], str, list[str]]:
    """``(places, unit, names)`` of the increments for the player; without a unit it shows the names."""
    snaps = [data["increments"][index] for index, _label in choices]
    kinds = {snap.get("kind") for snap in snaps}
    unit = _UNITS.get(kinds.pop(), "") if len(kinds) == 1 else ""
    if unit:
        places = [float(snap["time"]) for snap in snaps]
        if unit == "s" and max(places) < SHORT_TIME_S:
            return [1000.0 * place for place in places], "ms", []
        return places, unit, []
    return [float(place) for place in range(len(snaps))], "", [label for _index, label in choices]


class IncrementPlaybackMixin:
    """The player shows a crash, a flow or, with ``_played_result``, the increments of another result."""

    def _build_player(self) -> PlaybackBar:
        """The player below the view, hidden until a result has something to play."""
        self._played_result: dict[str, Any] | None = None
        self._played_increments: list[int] = []
        self._increment_ranges: dict[tuple, tuple] = {}
        player = PlaybackBar(self)
        player.frame_changed.connect(self._show_player_frame)
        player.hide()
        return player

    def _show_player_frame(self, frame: int) -> None:
        if self._crash_frames:
            self._render_crash_frame(frame)
        elif self._flow_times:
            self._show_flow_frame(frame)
        elif self._played_result is not None:
            self._show_increment(self._played_increments[frame])

    def _offer_increments(self, data: Any) -> None:
        """Bring the player for a result with several increments, and put it away for anything else."""
        if self._crash_frames or self._flow_times:
            return
        result = data.get("_whole_result", data) if isinstance(data, dict) else {}
        mode_shape = str((data if result else {}).get("visualization_mode") or "").startswith("Mode ")
        choices = [] if result.get("type") not in {"fea", "external_solver"} or result.get("is_envelope") or (
            mode_shape) else increment_choices(result)
        if len(choices) < 2:
            self.player.pause()
            self.player.hide()
            self._played_result = None
            return
        if self._played_result is None or self._played_result["increments"] is not result["increments"]:
            self._increment_ranges = {}
            self._played_increments = [index for index, _label in choices]
            places, unit, names = increment_axis(result, choices)
            self.player.set_times(places, unit, names, shortest_run_s=3.0)
        self._played_result = result
        shown = data.get("active_increment")
        self.player.mark_frame(
            self._played_increments.index(shown) if shown in self._played_increments else len(choices) - 1)
        self.player.show()

    def _show_increment(self, index: int) -> None:
        result, drawn = self._played_result, self._last_result_data or {}
        kept = {key: drawn[key] for key in ("_scale_choice", "deformation_scale", "disp_scale") if key in drawn}
        view = dict(result, visualization_mode=self._active_result_mode or result.get("visualization_mode"), **kept)
        if index != result.get("active_increment"):
            view = dict(increment_view(view, index), _whole_result=result)
        self.render_simulation(dict(view, _reset_camera=False))

    def _range_over_time(self, field: str, shown: np.ndarray) -> tuple[float, float] | None:
        """The lowest and the highest value of all increments, so that a color means the same at every time.

        A harmonic response is no course of time: next to a resonance every other frequency would be blue.
        The error estimate would take a second for each increment of a large model.
        """
        result = self._played_result
        snaps = [result["increments"][index] for index in self._played_increments]
        if field.startswith("Mode ") or field == STRESS_ERROR_FIELD or any(snap.get("kind") == "frequency" for snap in snaps):
            return None
        key = field, frozenset(self._hidden_result_parts), self._shown_ply
        if key not in self._increment_ranges:
            views = (nodal_values(increment_view(result, index), field) for index in self._played_increments)
            ranges = [self._field_range(view.values, shown) for view in views if view is not None]
            self._increment_ranges[key] = None if not ranges else (
                min(low for low, _high in ranges), max(high for _low, high in ranges))
        return self._increment_ranges[key]
