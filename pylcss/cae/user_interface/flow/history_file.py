# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The monitored values and residuals of a run as a CSV file."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.translation import tr

from .tables import RESIDUAL_NAMES
from .texts import quantity_name

__all__ = ["write_history"]


def write_history(path: Path, payload: Mapping[str, Any]) -> None:
    """One row for each iteration or time step, one column for each value."""
    columns = [(f"{quantity_name(item)} ({item['unit']})" if item["unit"] else quantity_name(item), item["values"])
               for item in payload["quantities"]]
    columns += [(f"{tr('Residual')} {RESIDUAL_NAMES.get(name, name)}", rows)
                for name, rows in payload["residuals"].items()]
    columns = [(title, np.asarray(rows, dtype=float).reshape(-1, 2)) for title, rows in columns if len(rows)]
    steps = np.unique(np.concatenate([rows[:, 0] for _title, rows in columns])) if columns else np.empty(0)
    table = []
    for _title, rows in columns:
        values = dict(zip(rows[:, 0].tolist(), rows[:, 1].tolist()))
        table.append([values.get(step, "") for step in steps.tolist()])
    with Path(path).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([tr("Iteration") if payload["steady"] else tr("Time (s)"), *(title for title, _rows in columns)])
        writer.writerows(zip((f"{step:.9g}" for step in steps), *table))
