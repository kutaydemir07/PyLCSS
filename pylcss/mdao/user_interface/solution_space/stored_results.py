# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Results of the Solution space page in the form in which a project stores them."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np

from pylcss.mdao.solution_space import FamilyResult, MultipleBoxResult, SolveSummary
from pylcss.mdao.solution_space.multiple_boxes import CommonRanges, RegionBox

from .results import SolutionResult

__all__ = [
    "boxes_from_record",
    "boxes_to_record",
    "family_from_record",
    "family_to_record",
    "solution_from_record",
]


def solution_from_record(record: Mapping[str, Any]) -> SolutionResult:
    fields = dict(record)
    fields["boxes"] = [(name, np.array(b, float)) for name, b in fields["boxes"]]
    for name in ("spread", "reached"):
        if fields.get(name) is not None:
            fields[name] = np.array(fields[name], float)
    return _restored(SolutionResult, fields)


def boxes_to_record(found: MultipleBoxResult) -> dict[str, Any]:
    return dataclasses.asdict(found)


def boxes_from_record(record: Mapping[str, Any]) -> MultipleBoxResult:
    if "decoupled_form" in record:
        record = _boxes_of_version_3(record)
    fields = dict(record)
    fields["boxes"] = [_restored(RegionBox, box) for box in fields["boxes"]]
    if fields["common_ranges"] is not None:
        common = dict(fields["common_ranges"])
        common["boxes"] = [_restored(RegionBox, box) for box in common["boxes"]]
        fields["common_ranges"] = _restored(CommonRanges, common)
    fields["summary"] = _restored(SolveSummary, fields["summary"])
    return _restored(MultipleBoxResult, fields)


def family_to_record(result: FamilyResult) -> dict[str, Any]:
    return dataclasses.asdict(result)


def family_from_record(record: Mapping[str, Any]) -> FamilyResult:
    if "Platform" not in record:
        return _restored(FamilyResult, record)
    # Version 3 put the common range next to the variants, under names of its own.
    variants = {
        name: np.array(box, float)
        for name, box in record.items()
        if name not in ("Platform", "Platform_Infeasible", "Communality")
    }
    common = np.array(record["Platform"], float)
    common[common[:, 1] < common[:, 0]] = np.nan
    return FamilyResult(variants, common, verified=not record["Platform_Infeasible"])


def _boxes_of_version_3(record: Mapping[str, Any]) -> dict[str, Any]:
    """Rename the fields; a common range without its own boxes was not stored."""

    def box(old: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "index": old["box_id"],
            "bounds": old["bounds"],
            "good_share": old["good_fraction_lower_bound"],
            "confidence": old["good_fraction_confidence"],
            "checks": old["validation_samples"],
            "volume": old["volume"],
            "region": old.get("region_id", 0),
        }

    form = record["decoupled_form"]
    common = None
    if form is not None and len(form["mode_boxes"]) > 1:
        common = {
            "boxes": [box(old) for old in form["mode_boxes"]],
            "common": form["common_variable_indices"],
            "separating": form["separating_variable_indices"],
            "note": form.get("note", ""),
        }
    return {
        "boxes": [box(old) for old in record["boxes"]],
        "common_ranges": common,
        "region_count": record.get("n_regions", 1),
        "total_volume": record["total_volume"],
        "elapsed": record["computation_time"],
        "summary": record["summary"],
    }


def _restored(kind: type, record: Mapping[str, Any]) -> Any:
    """Build a dataclass; fields that only other versions have are left out."""
    names = {field.name for field in dataclasses.fields(kind)}
    return kind(**{name: value for name, value in record.items() if name in names})
