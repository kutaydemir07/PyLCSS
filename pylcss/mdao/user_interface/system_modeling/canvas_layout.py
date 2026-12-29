# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Place the blocks of a model in columns that follow the flow of the data."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import NamedTuple

from pylcss.mdao.system_modeling.flow import without_feedback

__all__ = ["Wire", "tidy_positions"]

_COLUMN_GAP = 110.0
_ROW_GAP, _SMALL_ROW_GAP, _MANY = 28.0, 12.0, 8  # columns with more blocks are packed closer
_SWEEPS = 12


class Wire(NamedTuple):
    """A connection, and how far its ends are below the middle of their blocks."""

    source: Hashable
    target: Hashable
    start: float = 0.0
    end: float = 0.0


def tidy_positions(
    sizes: Mapping[Hashable, tuple[float, float]],
    wires: Iterable[Wire],
) -> dict[Hashable, tuple[float, float]]:
    """Return the top left corner of every block.

    ``sizes`` holds width and height by block, in the order in which equal blocks
    stay. A loop is drawn from where it is entered, with a wire that leads back.
    """
    wires = [wire for wire in wires if wire.source in sizes and wire.target in sizes]
    after: dict[Hashable, list[Hashable]] = {block: [] for block in sizes}
    before: dict[Hashable, list[Hashable]] = {block: [] for block in sizes}
    # Where a block would have to be for a straight wire: the other block and the distance.
    straight: dict[bool, dict[Hashable, list[tuple[Hashable, float]]]] = {
        forward: {block: [] for block in sizes} for forward in (True, False)}
    forward_pairs = set(without_feedback(sizes, [wire[:2] for wire in wires]))
    for source, target, start, end in wires:
        if (source, target) in forward_pairs:
            after[source].append(target)
            before[target].append(source)
            straight[True][target].append((source, start - end))
            straight[False][source].append((target, end - start))

    column = _columns(list(sizes), before, after)
    columns = [[block for block in sizes if column[block] == index]
               for index in range(max(column.values(), default=-1) + 1)]

    middle: dict[Hashable, float] = {}
    for blocks in columns:
        _stack(blocks, sizes, middle, {block: 0.0 for block in blocks})
    for sweep in range(_SWEEPS):
        forward = sweep % 2 == 0
        near = straight[forward]
        for blocks in columns if forward else reversed(columns):
            wanted = {
                block: _mean([middle[other] + distance for other, distance in near[block]], middle[block])
                for block in blocks
            }
            _stack(sorted(blocks, key=wanted.__getitem__), sizes, middle, wanted)

    positions: dict[Hashable, tuple[float, float]] = {}
    left = 0.0
    for blocks in columns:
        for block in blocks:
            positions[block] = (left, middle[block] - sizes[block][1] / 2)
        left += max(sizes[block][0] for block in blocks) + _COLUMN_GAP
    return positions


def _columns(blocks, before, after) -> dict[Hashable, int]:
    """Column of each block: right of everything it needs, inputs next to their user."""
    column = dict.fromkeys(blocks, 0)
    for _round in blocks:
        moved = False
        for block in blocks:
            needed = max((column[source] + 1 for source in before[block]), default=0)
            if column[block] < needed:
                column[block] = needed
                moved = True
        if not moved:
            break
    for block in blocks:
        if not before[block] and after[block]:
            column[block] = max(0, min(column[target] for target in after[block]) - 1)
    used = sorted(set(column.values()))
    return {block: used.index(index) for block, index in column.items()}


def _stack(ordered, sizes, middle, wanted) -> None:
    """Stack a column without overlaps, as near to the wanted heights as one shift allows."""
    placed: dict[Hashable, float] = {}
    gap = _ROW_GAP if len(ordered) <= _MANY else _SMALL_ROW_GAP
    bottom = None
    for block in ordered:
        half = sizes[block][1] / 2
        center = wanted[block] if bottom is None else max(wanted[block], bottom + gap + half)
        placed[block] = center
        bottom = center + half
    shift = _mean([wanted[block] - placed[block] for block in ordered], 0.0)
    for block in ordered:
        middle[block] = placed[block] + shift


def _mean(values: list[float], default: float) -> float:
    return sum(values) / len(values) if values else default
