# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Write the indices to a CSV or JSON file, in English in every language."""

from __future__ import annotations

from collections.abc import Mapping
import csv
import json
from pathlib import Path

import numpy as np

from pylcss.mdao.sensitivity import SobolResult
from pylcss.translation import in_english

from .labels import distribution_label

__all__ = ["write_results"]


def write_results(path: Path, results: Mapping[str, SobolResult]) -> None:
    """Write JSON if *path* asks for it, and CSV otherwise."""
    if path.suffix.lower() == ".json":
        stored = {name: result.stored() for name, result in results.items()}
        path.write_text(json.dumps(stored, indent=2, default=_plain), encoding="utf-8")
        return
    with in_english(), path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Quantity_of_interest", "Unit", "Design_variable", "Distribution", "ST", "ST_CI95", "S1", "S1_CI95", "ST_minus_S1", "Trend",
            "Evaluations", "Failed_evaluations",
        ])
        for name, result in results.items():
            trends = result.effects.trends if result.effects is not None else [""] * len(result.inputs)
            for index in result.order:
                writer.writerow([
                    name, result.unit, result.inputs[index], distribution_label(result.distributions[index]),
                    *(f"{value:.6f}" for value in (
                        result.total[index], result.total_spread[index], result.first[index],
                        result.first_spread[index], result.total[index] - result.first[index],
                    )),
                    trends[index], result.model_runs, result.failed_runs,
                ])


def _plain(array: np.ndarray) -> list:
    """JSON has no sign for a number that is missing, such as the second order of an input with itself."""
    return np.where(np.isfinite(array), array, None).tolist()
