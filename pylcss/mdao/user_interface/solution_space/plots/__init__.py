# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The plots of the Solution space page, one card each."""

from __future__ import annotations

from collections.abc import Sequence

from .card import PlotCard
from .plot_1d import Plot1D
from .plot_2d import Plot2D
from .plot_3d import Plot3D

__all__ = ["PlotCard", "make_plot"]


def make_plot(page, names: Sequence[str]) -> PlotCard:
    """A plot with one axis per variable."""
    return {1: Plot1D, 2: Plot2D, 3: Plot3D}[len(names)](page, names)
