# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The curves of an optimization run: what is minimized, and the limited stress."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pylcss.translation import tr


@dataclass(frozen=True)
class History:
    """One value for every iteration."""

    name: str
    unit: str
    values: np.ndarray
    limit: float | None = None

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})"


def run_histories(run: Mapping[str, Any]) -> list[History]:
    """The curves of a finished or a running optimization, the objective first."""
    allowable = (run.get("stress_aggregation") or {}).get("allowable_stress")
    curves = [
        History(tr("Compliance"), "N·mm", _values(run, "compliance_history")),
        History(tr("Maximum von Mises stress"), "MPa", _values(run, "stress_history"), allowable),
    ]
    if run.get("objective_mode") == "minimum_mass":
        curves.insert(0, History(tr("Volume fraction"), "%", 100.0 * _values(run, "objective_history")))
    return [curve for curve in curves if np.count_nonzero(np.isfinite(curve.values)) > 1]


def _values(run: Mapping[str, Any], key: str) -> np.ndarray:
    values = run.get(key)
    return np.asarray([] if values is None else values, dtype=float).reshape(-1)


__all__ = ["History", "run_histories"]
