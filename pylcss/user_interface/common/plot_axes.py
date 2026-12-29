# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The axis of the charts on the screen: numbers as in the tables and the PDF report."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg


class NumberAxis(pg.AxisItem):
    """Writes 20,000 and not 2e+04, and on a logarithmic axis only 1, 2 and 5 of a decade."""

    def tickStrings(self, values, scale, spacing):  # noqa: N802 - pyqtgraph API
        if self.logMode:
            return self.logTickStrings(values, scale, spacing)
        numbers = np.asarray(values, dtype=float) * scale
        if not len(numbers) or np.abs(numbers).max() >= 1e7 or 0.0 < np.abs(numbers).max() < 1e-3:
            return super().tickStrings(values, scale, spacing)
        places = max(0, math.ceil(-math.log10(spacing * scale)))
        return [f"{number:,.{places}f}" for number in numbers]

    def logTickStrings(self, values, scale, spacing):  # noqa: N802 - pyqtgraph API
        low, high = self.range
        decades, pixels = high - low, max(self.size().height(), self.size().width())
        between = "25" if pixels > 60.0 * decades else ""
        numbers = 10.0 ** np.asarray(values, dtype=float) * scale
        return [_plain(number) if f"{number:.0e}"[0] in f"1{between}" else "" for number in numbers]


def _plain(number: float) -> str:
    return f"{number:,.6g}" if 1e-4 <= number < 1e6 else f"{number:.0e}"
