# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The legend of the shown colors."""

from __future__ import annotations

from pylcss.user_interface.report import ColorScale

from .color_legend import color_scale
from .result_fields import shown_field

__all__ = ["LegendMixin"]


class LegendMixin:
    def _show_legend(self, title, low, high, lut, *, lowest=None, highest=None, strength=0.0):
        """Show the colors of *lut*, which run from *low* to *high*. See ``color_scale`` for the rest."""
        first, *rest = str(title).split("\n")
        self.legend.show(color_scale(
            "\n".join([shown_field(first), *rest]), low, high, lut,
            lowest=lowest, highest=highest, strength=strength))

    def color_scale(self) -> ColorScale | None:
        """The shown legend, for a report that draws it beside the picture."""
        return self.legend.scale
