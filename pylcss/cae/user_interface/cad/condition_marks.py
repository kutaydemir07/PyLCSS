# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Which symbols a support or load gets, where they stand and what they say.

An entry describes one condition of the study: its kind, its values and the patches it acts on. The
functions here turn it into marks: small shapes with positions and directions. A mark points the way
the solver pushes or holds the part.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_supports import node_local_basis_matrices
from pylcss.translation import tr

from .boundary_visuals import (
    dof_caption, format_force, format_moment, format_number, merge_magnitude_range, value_range,
)
from .condition_patches import Patch, sample_patch

__all__ = [
    "Mark", "field_pressures", "load_label", "load_marks", "merge_alternative_forces",
    "support_label", "support_marks",
]

# Arrows of a load share at most this many faces; every face is still painted.
_MOST_MARKED_FACES = 80
_GLOBAL_AXES = np.eye(3)


@dataclass(frozen=True)
class Mark:
    """Symbols of one kind that point along *directions* from *points*."""

    kind: str
    points: np.ndarray
    directions: np.ndarray
    lift: np.ndarray | None = None  # shift off the surface, in symbol lengths
    ratio: Any = 1.0
    on_top: bool = False
    faint: bool = False  # a load that is zero at the shown time


def _unit(vector: Any) -> np.ndarray:
    vector = np.asarray(vector, dtype=float).reshape(3)
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-300 else np.zeros(3)


# ---------------------------------------------------------------------------
# where symbols stand
# ---------------------------------------------------------------------------

def _outwards(points: np.ndarray, normals: np.ndarray, entry: dict[str, Any]) -> np.ndarray:
    """Outward normals; an edge or a vertex points away from the body's center."""
    missing = np.linalg.norm(normals, axis=1) < 0.5
    if not missing.any():
        return normals
    away = points[missing] - np.asarray(entry["body_center"], dtype=float)
    lengths = np.linalg.norm(away, axis=1, keepdims=True)
    away = np.where(lengths > 1e-9 * max(entry["body_size"], 1e-300), away / np.maximum(lengths, 1e-300),
                    np.array([0.0, 0.0, 1.0]))
    normals = normals.copy()
    normals[missing] = away
    return normals


def _places(entry: dict[str, Any], most: int):
    """Yield the points and outward normals of the symbols on each patch.

    A large face gets up to *most* symbols, a small one or one of many fewer.
    Conditions that share a face take turns, so their symbols stand side by side.
    """
    patches: list[Patch] = list(entry["patches"])
    turns = entry.get("turns") or [(0, 1)] * len(patches)
    if len(patches) > _MOST_MARKED_FACES:
        largest = np.sort(np.argsort([-patch.extent for patch in patches], kind="stable")[:_MOST_MARKED_FACES])
        patches, turns = [patches[i] for i in largest], [turns[i] for i in largest]
    most = int(np.clip(round(2.5 * most / max(len(patches), 1)), 1, most))
    for patch, (turn, sharing) in zip(patches, turns):
        share = patch.extent / max(float(entry["body_size"]), 1e-300)
        count = int(np.clip(round(14.0 * share), 1, most))
        points, normals = sample_patch(patch, count * sharing)
        if not len(points):
            continue
        if sharing > 1 and len(points) > 1:
            points, normals = points[turn % len(points)::sharing], normals[turn % len(points)::sharing]
        yield points, _outwards(points, normals, entry)


def _center(entry: dict[str, Any]) -> np.ndarray:
    """Point of a body load, moved aside when several act on the body."""
    turn, _ = entry.get("body_turn") or (0, 1)
    step = 0.09 * float(entry["body_size"]) * ((turn + 1) // 2) * (-1 if turn % 2 else 1)
    direction = _unit(entry.get("vector") or (0.0, 0.0, 1.0))
    aside = np.cross(direction, _GLOBAL_AXES[int(np.argmin(np.abs(direction)))])
    return np.asarray(entry["body_center"], dtype=float) + step * _unit(aside)


# ---------------------------------------------------------------------------
# supports
# ---------------------------------------------------------------------------

def _held_marks(entry: dict[str, Any], points: np.ndarray, normals: np.ndarray) -> list[Mark]:
    """Stops along the directions the solver holds, arrows along the prescribed ones."""
    dofs = [int(dof) for dof in entry.get("fixed_dofs") or []]
    values = np.zeros(6)
    given = np.asarray(entry.get("displacement") or [], dtype=float)
    values[: len(given)] = given
    frame = entry.get("frame")
    basis = (node_local_basis_matrices(frame, points) if frame is not None
             else np.broadcast_to(_GLOBAL_AXES, (len(points), 3, 3)))
    marks = []
    for dof in dofs:
        if values[dof] != 0.0:
            continue
        axis = basis[:, :, dof % 3]
        along = np.einsum("ij,ij->i", axis, normals)
        # A stop stands outside the material; one along the surface is lifted off it.
        direction = np.where(along < -1e-6, -1.0, 1.0)[:, None] * axis
        lift = np.where(np.abs(along) < 0.35, 0.45, 0.0)[:, None] * normals
        if dof < 3:
            marks.append(Mark(entry.get("stop") or "stop", points, direction, lift))
        else:
            marks.append(Mark("turn_stop", points, direction, lift + 0.55 * direction))
    held = np.isin(np.arange(6), dofs)
    for kind, part in (("arrow", slice(0, 3)), ("moment", slice(3, 6))):
        local = np.where(held[part], values[part], 0.0)
        if np.any(local != 0.0):
            marks.extend(_at_shown_time(entry, _vector_marks(
                points, normals, (-1.0 if entry.get("reversed") else 1.0) * (basis @ local), kind)))
    return marks


def _at_shown_time(entry: dict[str, Any], marks: list[Mark]) -> list[Mark]:
    """The marks in the length that the load has at the shown time."""
    length, faint = float(entry.get("length", 1.0)), bool(entry.get("faint"))
    if length == 1.0 and not faint:
        return marks
    return [replace(mark, ratio=length * np.asarray(mark.ratio, dtype=float), faint=faint) for mark in marks]


def support_marks(entry: dict[str, Any]) -> list[Mark]:
    """The symbols of a support."""
    kind = str(entry.get("kind") or "").lower()
    marks: list[Mark] = []
    for points, normals in _places(entry, 3):
        if kind == "elastic support":
            marks.append(Mark("spring", points, normals))
        elif kind == "compression-only":
            marks.append(Mark("gap", points, normals))
        elif kind == "fixed temperature":
            marks.append(Mark("bulb", points, normals))
        elif kind == "submodel":
            marks.append(Mark("cube", points, normals))
        else:
            marks.extend(_held_marks(entry, points, normals))
    return marks


def _axis_names(frame: Any) -> tuple[str, str, str]:
    """The axes a support is given in: global, turned (primed) or radial, tangential and axial."""
    if frame is None:
        return "X", "Y", "Z"
    return ("R", "T", "A") if frame[0] == "C" else ("X'", "Y'", "Z'")


def support_label(entry: dict[str, Any]) -> str:
    """A short name; the detailed values are in the inspector."""
    kind = str(entry.get("kind") or "Support").strip()
    lowered = kind.lower()
    dofs = [int(dof) for dof in entry.get("fixed_dofs") or []]
    axes = _axis_names(entry.get("frame"))
    if lowered == "displacement":
        given = list(entry.get("displacement") or [])
        parts = []
        for dof in dofs:
            low, high = _values_over_time(entry, float(given[dof]) if dof < len(given) else 0.0)
            name = ("U" if dof < 3 else "R") + axes[dof % 3]
            unit = "mm" if dof < 3 else "rad"
            parts.append(f"{name} " + (value_range(low, high, lambda value: f"{format_number(value)} {unit}")
                                       if low or high else "0"))
        return "  ".join(parts)
    if lowered == "cylindrical":
        directions = (tr("RADIAL"), tr("TANGENTIAL"), tr("AXIAL"))
        return tr("CYLINDRICAL {directions}", directions=" + ".join(directions[dof] for dof in dofs))
    if lowered.startswith("roller"):
        return tr("FRICTIONLESS")
    if lowered.startswith("symmetry "):
        return tr("SYM {axis}", axis=axes["xyz".index(lowered[-1])])
    if lowered.startswith("constrained "):
        if entry.get("frame") is None:
            return f"{dof_caption(dofs)} = 0"
        return " ".join(("U" if dof < 3 else "R") + axes[dof % 3] for dof in dofs) + " = 0"
    if lowered == "elastic support":
        return tr("ELASTIC")
    if lowered == "fixed temperature":
        low, high = _values_over_time(entry, float(entry.get("temperature") or 0.0))
        return f"T {value_range(low, high, format_number)} °C"
    return tr(kind.upper())


# ---------------------------------------------------------------------------
# loads
# ---------------------------------------------------------------------------

def _vector_marks(points: np.ndarray, normals: np.ndarray, vectors: Any, kind: str = "arrow",
                  ratio: float = 1.0) -> list[Mark]:
    """Arrows that touch the face with the tip when they push and with the tail when they pull."""
    vectors = np.broadcast_to(np.asarray(vectors, dtype=float), points.shape)
    directions = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-300)
    along = np.einsum("ij,ij->i", directions, normals)
    pulls = float(along.mean()) > 0.05
    # An arrow along the face would sink into it.
    lift = np.where(np.abs(along) < 0.2, 0.14, 0.0)[:, None] * normals
    if kind == "arrow":
        return [Mark("pull" if pulls else "arrow", points, directions, lift, ratio)]
    return [Mark(kind, points, directions, lift if pulls else lift - directions, ratio)]


def field_pressures(entry: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """Pressure at *points*, positive into the part, by the formula of the solver input."""
    field = entry.get("field")
    if not field:
        return np.full(len(points), float(entry["magnitude"]))
    from pylcss.cae.solver_backends.calculix_loads import hydrostatic_pressures, map_csv_field_to_points
    from pylcss.cae.solver_backends.expressions import evaluate_spatial_expression

    if field["type"] == "hydrostatic_pressure":
        gravity = np.asarray(field["gravity_dir"], dtype=float) * float(field["gravity_accel"])
        values = hydrostatic_pressures(
            points, fluid_density=float(field["fluid_density"]), gravity=gravity,
            free_surface_point=tuple(field["zero_level"]))
    elif field["type"] == "variable_pressure":
        values = evaluate_spatial_expression(str(field["expression"]), points)
    else:
        values = map_csv_field_to_points(*field["samples"], points, power=float(field["power"]))
    return np.asarray(values, dtype=float) * float(field.get("sign", 1.0))


def _pressure_marks(entry: dict[str, Any], turn: float) -> list[Mark]:
    places = list(_places(entry, 6))
    if not places:
        return []
    points = np.concatenate([place[0] for place in places])
    normals = np.concatenate([place[1] for place in places])
    values = turn * field_pressures(entry, points)
    largest = max(float(entry.get("largest") or 0.0), float(np.abs(values).max()))
    ratio = 0.45 + 0.55 * np.abs(values) / max(largest, 1e-300)
    marks = []
    for kind, chosen, side in (("pressure", values > 1e-6 * largest, -1.0), ("suction", values < -1e-6 * largest, 1.0)):
        if chosen.any():
            marks.append(Mark(kind, points[chosen], side * normals[chosen], None, ratio[chosen]))
    return marks


def _pretension_marks(entry: dict[str, Any]) -> list[Mark]:
    """Two arrows along every selected shank."""
    from pylcss.cae.solver_backends.calculix_pretension import surface_axis

    marks = []
    for patch in entry["patches"][:8]:
        corners = patch.vertices[patch.triangles]
        try:
            axis = surface_axis(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        except ValueError:
            continue  # The check of the study says that this is no shank.
        marks.append(Mark("pull", np.repeat(patch.center[None], 2, axis=0), np.array([axis, -axis]), on_top=True))
    return marks


FLOW_KINDS = frozenset({"stream", "inlet", "outlet", "opening", "wall", "warm_wall", "symmetry"})


def _flow_marks(entry: dict[str, Any]) -> list[Mark]:
    """Arrows with the fluid at an opening, and how a wall moves or gives off heat."""
    kind, vector = entry["kind"], entry.get("vector")
    if kind == "stream":
        return [Mark("arrow", np.asarray(entry["origin"], dtype=float)[None], _unit(vector)[None], ratio=1.3, on_top=True)]
    if entry.get("axis") is not None:
        return [Mark("rotation", np.asarray(entry["origin"], dtype=float)[None], _unit(entry["axis"])[None], on_top=True)]
    marks: list[Mark] = []
    for points, normals in _places(entry, 3):
        if vector is not None:  # a given direction, or the motion of a wall
            marks.extend(_vector_marks(points, normals, vector))
        elif kind in ("inlet", "opening"):
            marks.append(Mark("arrow", points, -normals))
        if kind in ("outlet", "opening"):
            marks.append(Mark("pull", points, normals))
        elif kind == "warm_wall" and vector is None:
            marks.append(Mark("wave", points, normals))
    return marks


def load_marks(entry: dict[str, Any]) -> list[Mark]:
    """The symbols of a load; empty for one that only has a name."""
    return _at_shown_time(entry, _full_load_marks(entry))


def _full_load_marks(entry: dict[str, Any]) -> list[Mark]:
    kind = entry["kind"]
    turn = -1.0 if entry.get("reversed") else 1.0
    if kind in ("pressure", "heat"):
        return _pressure_marks(entry, turn)
    if kind == "exchange":
        return [Mark("wave", points, normals) for points, normals in _places(entry, 4)]
    if kind == "temperature":
        return []
    if kind in FLOW_KINDS:
        return _flow_marks(entry)
    if kind == "pretension":
        return _pretension_marks(entry)
    vector = turn * np.asarray(entry["vector"], dtype=float)
    direction = _unit(vector)
    if not np.any(direction):
        return []
    if kind in ("gravity", "body_force"):
        return [Mark("pull", _center(entry)[None], direction[None], on_top=True)]
    if kind == "rotation":
        return [Mark("rotation", np.asarray(entry["origin"], dtype=float)[None], direction[None], on_top=True)]
    marks: list[Mark] = []
    if kind == "moment":
        # A moment is a free vector: one symbol at the middle of each face.
        for patch in entry["patches"][:4]:
            _, normals = sample_patch(patch, 1)
            normals = _outwards(patch.center[None], normals, entry)
            marks.extend(_vector_marks(patch.center[None], normals, direction, "moment"))
        return marks
    ratio = float(entry.get("ratio", 1.0))
    for points, normals in _places(entry, 5 if kind == "bearing" else 3):
        if kind == "bearing":
            # Only the half of the bore that faces the load carries it.
            pressed = normals @ direction < -0.3
            if pressed.any():
                points, normals = points[pressed], normals[pressed]
        marks.extend(_vector_marks(points, normals, direction, "arrow", ratio))
    return marks


_LOAD_NAMES = {"force": "F", "bearing": "F", "moment": "M", "pretension": tr("PRETENSION")}


def _values_over_time(entry: dict[str, Any], *values: float) -> tuple[float, float]:
    """The smallest and the largest of *values* under the ``factors`` of the entry: those of the shown time
    or the limits of a time curve."""
    start = None if entry.get("time_curve") else entry.get("start")

    def under(value: float, factor: float) -> float:
        if entry["kind"] == "rotation":  # The factor belongs to the load, which goes with the speed squared.
            return value * abs(factor) ** 0.5
        # Without a curve a temperature grows from the one that the part starts with.
        return value * factor if start is None else start + factor * (value - start)

    found = [under(value, factor) for value in values for factor in entry.get("factors") or (1.0,)]
    return min(found), max(found)


def load_label(entry: dict[str, Any]) -> str:
    """The value of a load with its unit, and the phase of a load that vibrates."""
    kind, value = entry["kind"], float(entry.get("magnitude") or 0.0)
    low, high = _values_over_time(entry, *(entry.get("range") or (value,)))
    if low == high and kind not in ("heat", "exchange", "temperature"):
        low = high = abs(low)  # The arrow shows the direction.

    def text_of(write: Callable[[float], str]) -> str:
        return value_range(low, high, write)

    if kind in ("force", "bearing", "pretension"):
        text = f"{_LOAD_NAMES[kind]} {text_of(format_force)}"
    elif kind == "moment":
        text = f"M {text_of(format_moment)}"
    elif kind == "edge":
        text = f"q {text_of(format_number)} N/mm"
    elif kind == "pressure":
        if abs(high - low) > 1e-6 * max(abs(low), abs(high), 1e-300):
            text = tr("P {low} to {high} MPa", low=format_number(low), high=format_number(high))
        else:
            text = f"P {format_number(max(abs(low), abs(high)))} MPa"
    elif kind == "gravity":
        text = f"g {text_of(lambda value: format_number(value / 1000.0))} m/s²"
    elif kind == "body_force":
        text = f"f {text_of(format_number)} N/mm³"
    elif kind == "rotation":
        text = tr("{speed} rpm", speed=text_of(format_number))
    elif kind == "velocity":
        text = f"v {format_number(value)} m/s"
    else:
        text = _heat_label(entry, text_of)
    phase = float(entry.get("phase") or 0.0)
    if phase:
        text = tr("{value}, phase {angle}°", value=text, angle=format_number(phase))
    return text + str(entry.get("case_note") or "")


def _heat_label(entry: dict[str, Any], text_of: Callable[[Callable[[float], str]], str]) -> str:
    quantity = entry.get("quantity")
    if quantity == "heat_flux":
        return f"q {text_of(format_number)} kW/m²"
    if quantity == "concentrated_heat_flux":
        return f"Q {text_of(lambda value: format_number(1e-3 * value))} W"
    if quantity == "convection":
        return tr("CONVECTION {sink_temperature} °C", sink_temperature=text_of(format_number))
    if quantity == "radiation":
        return tr("RADIATION {ambient_temperature} °C", ambient_temperature=text_of(format_number))
    if quantity == "body_temperature":
        return tr("BODY {temperature} °C", temperature=text_of(format_number))
    if quantity == "heat_generation":
        return tr("HEAT {magnitude} kW/m³", magnitude=text_of(lambda value: format_number(1e3 * value)))
    return tr(entry["kind"].upper())


def merge_alternative_forces(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Name forces that never act together, on the same faces, by their range.

    Forces of different load cases on one hole are alternatives. Each direction
    keeps its largest arrow and one name gives the range over the cases.
    """
    groups: dict[Any, list[dict[str, Any]]] = {}
    for entry in entries:
        if entry.get("kind") == "force" and entry.get("load_cases") and not entry.get("time_curve"):
            groups.setdefault(tuple(sorted(id(patch) for patch in entry["patches"])), []).append(entry)
    replaced: dict[int, dict[str, Any] | None] = {}
    for group in groups.values():
        cases = [case for entry in group for case in entry["load_cases"]]
        if len(group) < 2 or len(set(cases)) != len(cases):
            continue
        strongest: dict[Any, dict[str, Any]] = {}
        for entry in sorted(group, key=lambda item: -max(map(abs, item["case_values"]))):
            direction = _unit(entry["vector"]) * (-1.0 if entry.get("reversed") else 1.0)
            strongest.setdefault(tuple(np.round(direction, 3) + 0.0), entry)
        kept = list(strongest.values())
        sizes = [abs(value) for entry in group for value in entry["case_values"]]
        label = tr("F {range} ({count} LC)", count=len(cases),
                   range=merge_magnitude_range(format_force(min(sizes)), format_force(max(sizes))))
        for entry in group:
            position = next((i for i, other in enumerate(kept) if other is entry), None)
            replaced[id(entry)] = (
                None if position is None else {**entry, "label": label if position == 0 else ""})
    return [new for entry in entries if (new := replaced.get(id(entry), entry)) is not None]

