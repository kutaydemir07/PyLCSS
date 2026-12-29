# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Fields and common cards of a keyword file."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def _field(value: object) -> str:
    """One field of ten characters: a blank and as many digits as fit; None leaves it empty."""
    if value is None:
        return " " * 10
    if isinstance(value, (int, np.integer)):
        text = str(int(value))
    else:
        text = next(text for digits in range(9, 0, -1) if len(text := f"{float(value):.{digits}g}") <= 9)
    if len(text) > 10:
        raise ValueError(f"The number {value!r} does not fit a field of ten characters.")
    return text.rjust(10)


def card(*values: object) -> str:
    """A card with fields of ten characters."""
    return "".join(_field(value) for value in values)


def curve_cards(curve_id: int, rows: Iterable[Sequence[float]], title: str) -> list[str]:
    return ["*DEFINE_CURVE_TITLE", title, "$#    lcid      sidr       sfa       sfo", card(curve_id, 0, 1.0, 1.0),
            *(f"{float(x):20.10g}{float(y):20.10g}" for x, y in rows)]


def node_set_cards(set_id: int, node_ids: Any) -> list[str]:
    ids = [str(int(node)) for node in node_ids]
    return ["*SET_NODE_LIST", "$#     sid", str(set_id),
            *(", ".join(ids[start:start + 8]) for start in range(0, len(ids), 8))]


def part_set_cards(set_id: int, part_ids: Iterable[int]) -> list[str]:
    return ["*SET_PART_LIST", str(set_id), ", ".join(map(str, part_ids))]
