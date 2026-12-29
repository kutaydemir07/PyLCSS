# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Marks at the lowest and the highest value of the shown result."""

from __future__ import annotations

import numpy as np

from pylcss.translation import tr

from .condition_symbols import ConditionSymbolLayer

__all__ = ["ResultExtremaMixin", "extreme_nodes"]


def extreme_nodes(values: np.ndarray, skin: np.ndarray, shown: np.ndarray) -> list[tuple[str, int, bool]]:
    """``(kind, node, inside)`` of the lowest and the highest value.

    *skin* are the nodes on the outside and *shown* those of all drawn elements. An extreme value
    is inside if no node on the outside reaches it.
    """
    skin, shown = (nodes[np.isfinite(values[nodes])] for nodes in (skin, shown))
    if not skin.size:
        return []
    found = []
    for kind, pick, sign in (("MIN", np.argmin, -1.0), ("MAX", np.argmax, 1.0)):
        outer, inner = skin[pick(values[skin])], shown[pick(values[shown])]
        inside = bool(sign * values[inner] > sign * values[outer])
        found.append((kind, int(inner if inside else outer), inside))
    return found if found[0][1] != found[1][1] else [("VALUE", found[0][1], found[0][2])]


class ResultExtremaMixin:
    def _clear_result_extrema(self) -> None:
        """Remove the marks at the minimum and maximum."""
        for actor in self._result_extrema_actors:
            self.bc_renderer.RemoveViewProp(actor)
        self._result_extrema_actors = []
        self._result_extrema_cache = []
        self._extrema_layer = None

    def _find_result_extrema(self, values, unit, places, skin, shown) -> None:
        """Keep the extreme nodal *values* with their *places* (N, 3), and mark them if that is asked for."""
        captions = {"MIN": tr("MIN"), "MAX": tr("MAX"), "VALUE": tr("VALUE")}
        self._result_extrema_cache = []
        for kind, node, inside in extreme_nodes(values, skin, shown):
            value = f"{values[node]:.5g} {unit}".rstrip()
            self._result_extrema_cache.append({
                "kind": kind, "position": places[node], "nodes": np.array([node]), "weights": np.ones(1),
                "label": tr("{caption}  {value} (inside)", caption=captions[kind], value=value) if inside
                else f"{captions[kind]}  {value}"})
        if self._show_extrema:
            self._render_result_extrema()

    def _render_result_extrema(self) -> None:
        """Mark where the result is lowest and highest."""
        if self._result_extrema_actors:
            return
        self._extrema_layer = ConditionSymbolLayer()
        for item in self._result_extrema_cache:
            low = item["kind"] == "MIN"
            color = (0.10, 0.78, 1.0) if low else (1.0, 0.33, 0.16)
            mark = self._dots([item["position"]], color)
            self._cut_with_section(mark.GetMapper())
            label = self._text_label(item["label"], color)
            item["actors"] = mark, self._extrema_layer.add_label(
                label, item["position"], offset=(0.0, -20.0 if low else 20.0))
            for actor in (mark, label):
                self.bc_renderer.AddViewProp(actor)
                self._result_extrema_actors.append(actor)
