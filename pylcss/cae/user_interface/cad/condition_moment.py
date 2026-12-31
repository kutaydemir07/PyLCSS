# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What a support or load is worth at the moment that is shown.

In the setup an entry is drawn at its peak, with the range of its time curve and its steps. In a result
it is drawn with the share that CalculiX applied at the shown increment.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pylcss.cae.solver_backends.calculix_increments import FREQUENCY, STATIC, TIME, increment_label
from pylcss.translation import percentage, tr

from .condition_marks import load_label, support_label

__all__ = ["Moment", "curve_peak", "entries_at", "moment_of"]

# Supports with a value that grows or follows a curve. The others only hold.
_MOVING_SUPPORTS = frozenset({"displacement", "fixed temperature"})
# The arrow of a load near zero keeps this part of its length, so that its direction can still be seen.
_SHORTEST = 0.3
_NOTHING = 1e-6


@dataclass(frozen=True)
class Moment:
    """The increment that a result shows: the share of each condition by its name, and the time."""

    shares: dict[str, dict[str, float | None]]
    time: str


def moment_of(result: dict[str, Any], field: str = "") -> Moment | None:
    """None for a result without one moment: a mode shape, an envelope or a file of an earlier version."""
    increments, index = result.get("increments") or [], result.get("active_increment")
    if field.startswith("Mode ") or result.get("is_envelope") or index is None or not 0 <= index < len(increments):
        return None
    shares = increments[index].get("acting_shares")
    return Moment(shares, _time_text(increments[index])) if shares else None


def _time_text(snap: dict[str, Any]) -> str:
    if snap.get("kind") == STATIC:
        return tr("{share} of the step", share=percentage(f"{100.0 * float(snap.get('step_share', 1.0)):.3g}%"))
    return increment_label(snap) if snap.get("kind") in (TIME, FREQUENCY) else ""


def curve_peak(curve: Any) -> float:
    """The factor of a time curve that is farthest from zero, with its sign; 1 without a curve."""
    return max((float(factor) for _time, factor in curve), key=abs) if curve else 1.0


def entries_at(entries: Iterable[dict[str, Any]], moment: Moment | None) -> list[dict[str, Any]]:
    """The entries as they are at *moment*, without those that do not act then; None is the setup."""
    shown = (_entry_at(entry, moment) if entry.get("acts") else entry for entry in entries)
    return [entry for entry in shown if entry is not None]


def _entry_at(entry: dict[str, Any], moment: Moment | None) -> dict[str, Any] | None:
    group, name = entry["acts"]
    shares = moment.shares.get(group, {}) if moment is not None else {}
    if name not in shares:  # The setup, or a condition that was added after the solve.
        return _over_time(entry)
    share = shares[name]
    if share is None:
        return None
    curve = entry.get("time_curve")
    changes = entry["kind"].lower() in _MOVING_SUPPORTS if group == "supports" else (
        entry["kind"] != "exchange" or bool(curve))
    if not changes or (share == 1.0 and not curve):
        return _labelled(entry)
    peak = abs(curve_peak(curve))
    size = min(abs(share) / peak, 1.0) if peak else 0.0
    return _labelled(_turned(entry, share), factors=(share, share), note=f", {moment.time}" if moment.time else "",
                     length=_SHORTEST + (1.0 - _SHORTEST) * size, faint=size <= _NOTHING)


def _over_time(entry: dict[str, Any]) -> dict[str, Any]:
    steps = f" ({', '.join(entry['steps'])})" if entry.get("steps") else ""
    curve = entry.get("time_curve")
    if not curve:
        return _labelled(entry, note=steps)
    factors = [float(factor) for _time, factor in curve]
    low, high = min(factors), max(factors)
    return _labelled(_turned(entry, curve_peak(curve)), factors=(low, high), over_time=high > low, note=steps)


def _turned(entry: dict[str, Any], factor: float) -> dict[str, Any]:
    # A centrifugal load has no direction to turn.
    if factor >= 0.0 or entry["kind"] == "rotation":
        return entry
    return {**entry, "reversed": not entry.get("reversed")}


def _labelled(entry: dict[str, Any], *, note: str = "", over_time: bool = False, **values: Any) -> dict[str, Any]:
    entry = {**entry, **values}
    text = support_label(entry) if entry["acts"][0] == "supports" else load_label(entry)
    entry["label"] = (tr("{value} over time", value=text) if over_time else text) + note
    return entry
