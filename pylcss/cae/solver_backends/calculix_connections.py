# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Ties and contacts between the parts of an assembly."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.contact_search import (
    Faces,
    automatic_tie_nodes,
    faces_near_box,
    filter_opposing_contact_faces,
    include_contact_gaps,
    largest_gap_and_overlap,
    matching_contact_faces,
    outer_faces,
    self_contact_sides,
)
from pylcss.cae.solver_backends.calculix_study_model import DeckPart
from pylcss.cae.solver_backends.mesh import id_lines
from pylcss.cae.solver_backends.validation import material_value, nonnegative_float

# Interface types of one component pair, as Ansys names its contact types,
# limited to what CalculiX represents: a tie, penalty contact with or without
# Coulomb friction, or no interface.
PAIR_CONNECTION_TYPES = ("Bonded", "Frictionless", "Frictional", "None")
DEFAULT_PAIR_TYPE = {
    "Automatic Bonded": "Bonded",
    "Frictionless Contact": "Frictionless",
    "Frictional Contact": "Frictional",
    "None (Disconnected)": "None",
}
# CalculiX *CONTACT PAIR type of each formulation name; one input file uses one type.
CONTACT_PAIR_TYPES = {
    "SURFACE TO SURFACE": "SURFACE TO SURFACE",
    "NODE TO SURFACE": "NODE TO SURFACE",
    "MORTAR": "MORTAR",
    "LINMORTAR": "LINMORTAR",
    "PGLINMORTAR": "PGLINMORTAR",
    "SMALL SLIDING": "SURFACE TO SURFACE",
}
# Analysis and step types CalculiX solves with *STATIC, and those with a temperature field.
STATIC_PROCEDURES = frozenset({"Static Structural", "Static", "Submodel"})
THERMAL_PROCEDURES = frozenset({
    "Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical",
})


def contact_pair_type(formulation: Any) -> str:
    """The *CONTACT PAIR type of a formulation name such as ``Node-to-Surface``."""
    name = str(formulation or "Surface-to-Surface").strip().upper().replace("-", " ")
    if name not in CONTACT_PAIR_TYPES:
        raise SolverBackendError(f"Unsupported contact formulation: {formulation!r}.")
    return CONTACT_PAIR_TYPES[name]


@dataclass(frozen=True)
class ContactOptions:
    """Settings of every contact interface; a named pair may override single values.

    ``c0`` (mm) and ``p0`` (MPa) define the Exponential law, ``table`` holds the
    (pressure, overclosure) points of the Tabular law. ``adjust`` closes initial
    gaps up to that size (mm), zero leaves the geometry as it is.
    ``gap_conductance`` (mW/mm²·K) acts only in a thermal analysis.
    ``procedures`` are the analysis type or the step types of the model.
    """

    formulation: str = "Surface-to-Surface"
    behavior: str = "Linear"
    c0: float = 1e-3
    p0: float = 1.0
    table: tuple[tuple[float, float], ...] = ()
    small_sliding: bool = False
    adjust: float = 0.0
    gap_conductance: float = 0.0
    self_contact: bool = False
    procedures: frozenset[str] = frozenset({"Static Structural"})

    @property
    def thermal(self) -> bool:
        return bool(self.procedures & THERMAL_PROCEDURES)

    def problems(self, *, friction: bool) -> list[str]:
        """Combinations CalculiX rejects, ignores or fails to solve (checked with ccx 2.23)."""
        found: list[str] = []
        ccx_type = contact_pair_type(self.formulation)
        mortar = "MORTAR" in ccx_type
        law = str(self.behavior or "Linear").strip().capitalize()
        if law not in {"Linear", "Hard", "Exponential", "Tabular", "Tied"}:
            found.append(f"unsupported pressure-overclosure law {self.behavior!r}.")
        for value, label in (
            (self.adjust, "the initial gap adjust"),
            (self.gap_conductance, "the thermal gap conductance"),
        ):
            if not math.isfinite(value) or value < 0.0:
                found.append(f"{label} cannot be negative.")
        if "Slip Wear" in self.procedures:
            if mortar:
                found.append(
                    "Sliding wear needs another formulation: the slip CalculiX reports for Mortar "
                    "contact is not the sliding distance."
                )
            if law == "Tied":
                found.append("Sliding wear needs surfaces that slide. Choose another law than Tied.")
            if self.adjust > 0.0:
                found.append("the initial gap adjust would close the worn gap again. Turn it off "
                             "for sliding wear.")
        elif mortar and not self.procedures <= STATIC_PROCEDURES:
            found.append("Mortar contact works in static analyses only. Choose another formulation.")
        if (
            "Uncoupled Thermo-Mechanical" in self.procedures
            and ccx_type == "SURFACE TO SURFACE"
            and friction and law != "Tied"
        ):
            found.append(
                "CalculiX crashes in an uncoupled thermo-mechanical analysis with frictional "
                "Surface-to-Surface contact. Choose Coupled thermo-mechanical or Node-to-Surface."
            )
        if law == "Tied" and ccx_type != "SURFACE TO SURFACE":
            found.append("the Tied law needs the Surface-to-Surface formulation.")
        if law == "Exponential":
            if not all(math.isfinite(v) and v > 0.0 for v in (self.c0, self.p0)):
                found.append("the Exponential law needs a clearance c0 and a pressure p0 above zero.")
            if mortar:
                found.append(
                    "CalculiX does not solve the Exponential law with Mortar contact. "
                    "Choose another law or formulation."
                )
        if law == "Tabular":
            if ccx_type == "SURFACE TO SURFACE":
                found.append(
                    "CalculiX does not solve the Tabular law with the Surface-to-Surface "
                    "formulation. Choose Node-to-Surface or Mortar."
                )
            pressures = [point[0] for point in self.table]
            overclosures = [point[1] for point in self.table]
            if (
                len(self.table) < 2
                or not all(math.isfinite(v) for v in (*pressures, *overclosures))
                or any(b <= a for a, b in zip(overclosures, overclosures[1:]))
                or any(b < a for a, b in zip(pressures, pressures[1:]))
            ):
                found.append(
                    "the Tabular law needs at least two pressure, overclosure points in "
                    "order of rising overclosure and without falling pressure."
                )
            if self.thermal and not self.gap_conductance > 0.0:
                found.append("the Tabular law needs a thermal gap conductance in a thermal analysis.")
        return found


def _pair_key(first: str, second: str) -> frozenset[str]:
    return frozenset((str(first).strip().casefold(), str(second).strip().casefold()))


def _contact_pair_overrides(
    contact_pairs: list[dict[str, Any]] | None,
    part_names: list[str],
) -> dict[frozenset[str], dict[str, Any]]:
    """Validate user-defined pair connections and key them by the part-name pair."""
    known = {name.casefold(): name for name in part_names}
    overrides: dict[frozenset[str], dict[str, Any]] = {}
    for index, entry in enumerate(contact_pairs or [], start=1):
        if not isinstance(entry, dict):
            raise SolverBackendError(f"Contact pair {index} is not a pair definition.")
        names = entry.get("parts")
        if not isinstance(names, (list, tuple)) or len(names) != 2:
            raise SolverBackendError(f"Contact pair {index} must name two parts.")
        first, second = (str(name).strip() for name in names)
        for name in (first, second):
            if name.casefold() not in known:
                raise SolverBackendError(
                    f"Contact pair {index} names an unknown part: {name!r}."
                )
        if first.casefold() == second.casefold():
            raise SolverBackendError(f"Contact pair {index} names {first!r} twice.")
        key = _pair_key(first, second)
        if key in overrides:
            raise SolverBackendError(
                f"The pair {first!r} - {second!r} is defined more than once."
            )
        pair_type = str(entry.get("type") or "")
        if pair_type not in PAIR_CONNECTION_TYPES:
            raise SolverBackendError(
                f"The pair {first!r} - {second!r} has an unsupported type: {pair_type!r}."
            )
        friction = 0.0
        if pair_type == "Frictional":
            friction = nonnegative_float(
                entry.get("friction", 0.0),
                label=f"Friction coefficient of {first!r} - {second!r}",
            )
        overrides[key] = {
            "parts": (known[first.casefold()], known[second.casefold()]),
            "type": pair_type,
            "friction": friction,
            "scoped_faces": dict(entry.get("scoped_faces") or {}),
            "formulation": entry.get("formulation"),
            "behavior": entry.get("behavior"),
            "stiffness": entry.get("stiffness"),
            "sinf": entry.get("sinf"),
            "c0": entry.get("c0"),
            "p0": entry.get("p0"),
            "tabular_points": entry.get("tabular_points"),
            "gap_conductance": entry.get("gap_conductance"),
            "stick_slope": entry.get("stick_slope"),
            "adjust": entry.get("adjust"),
            "small_sliding": entry.get("small_sliding"),
        }
    return overrides


class Connections:
    """The interfaces of an assembly: their cards for the input file and their rows for the result."""

    def __init__(self) -> None:
        self.surface_lines: list[str] = []
        self.interaction_lines: list[str] = []
        self.pair_lines: list[str] = []
        self.reports: list[dict[str, Any]] = []
        self.contacts: list[ContactSides] = []

    @property
    def lines(self) -> list[str]:
        return self.surface_lines + self.interaction_lines + self.pair_lines

    @property
    def has_contact(self) -> bool:
        return bool(self.contacts)


@dataclass(frozen=True)
class ContactSides:
    """A contact interface: its parts, the faces of the slave, the friction coefficient and the type of its pair."""

    slave: DeckPart
    master: DeckPart
    slave_faces: Faces
    friction: float
    formulation: str


def connect_parts(
    parts: list[DeckPart],
    *,
    tolerance: float,
    connection_mode: str,
    warnings: list[str],
    contact_friction: float = 0.0,
    contact_stiffness: float = 0.0,
    contact_pairs: list[dict[str, Any]] | None = None,
    contact_options: ContactOptions | None = None,
    measure_gaps: bool = False,
) -> Connections:
    """Tie or contact every touching pair of parts.

    ``connection_mode`` sets the type of the pairs that the search finds;
    ``contact_pairs`` overrides the type of named pairs, as Ansys contact
    regions do. A pair named there must touch within ``tolerance``.
    ``contact_options`` holds the settings all contact interfaces share.
    ``measure_gaps`` adds the largest gap and overlap of every interface to its report.
    """
    if len(parts) < 2:
        return Connections()
    default_type = DEFAULT_PAIR_TYPE.get(connection_mode)
    if default_type is None:
        raise SolverBackendError(
            f"Unknown connection type of the assembly: {connection_mode!r}."
        )
    overrides = _contact_pair_overrides(contact_pairs, [part.name for part in parts])
    if default_type == "None" and all(o["type"] == "None" for o in overrides.values()):
        return Connections()
    friction = 0.0
    if default_type == "Frictional":
        friction = nonnegative_float(contact_friction, label="Contact friction coefficient")
    options = contact_options or ContactOptions()
    uses_contact = default_type in _CONTACT_TYPES or any(o["type"] in _CONTACT_TYPES for o in overrides.values())
    if uses_contact:
        problems = options.problems(friction=friction > 0.0 or any(o["friction"] > 0.0 for o in overrides.values()))
        if problems:
            reasons = " ".join(problems)
            raise SolverBackendError(f"Contact settings: {reasons}")

    writer = _ConnectionWriter(
        parts, tolerance=tolerance, default_type=default_type, friction=friction,
        stiffness=float(contact_stiffness or 0.0), options=options, overrides=overrides, measure_gaps=measure_gaps)
    writer.connect_pairs(warnings)
    if uses_contact and options.self_contact:
        writer.connect_part_with_itself(warnings)
    if len(writer.pair_types) > 1:
        formulations = ", ".join(sorted(writer.pair_types))
        raise SolverBackendError(
            f"CalculiX allows one contact formulation per model, but the pairs use {formulations}.")
    return writer.result


_CONTACT_TYPES = ("Frictionless", "Frictional")


@dataclass(frozen=True)
class _Interaction:
    """A pressure-overclosure law with friction and gap conductance (*SURFACE INTERACTION)."""

    friction: float
    law: str
    stiffness: float
    sinf: float
    c0: float
    p0: float
    table: tuple[tuple[float, float], ...]
    conductance: float
    stick_slope: float

    def lines(self, name: str, mortar: bool) -> list[str]:
        lines = [f"*SURFACE INTERACTION, NAME={name}"]
        if self.law == "HARD":
            # Penalty contact replaces HARD by a stiff linear law. Mortar contact
            # is truly hard when the interaction has no law at all.
            if not mortar:
                lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD")
        elif self.law == "EXPONENTIAL":
            lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL")
            lines.append(f"{self.c0 or 1e-3:.12g}, {self.p0 or 1.0:.12g}")
        elif self.law == "TABULAR" and self.table:
            lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TABULAR")
            lines.extend(f"{float(pressure):.12g}, {float(overclosure):.12g}" for pressure, overclosure in self.table)
        elif self.law == "TIED":
            lines.extend(["*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TIED", f"{self.stiffness:.12g}"])
        else:
            lines.append("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR")
            lines.append(f"{self.stiffness:.12g}" + (f", {self.sinf:.12g}" if self.sinf > 0.0 else ""))
        if self.friction > 0.0 or self.law == "TIED":
            # A Tied law ignores the coefficient but needs the stick slope.
            stick = self.stick_slope if self.stick_slope > 0.0 else max(0.1 * self.stiffness, 1e2)
            lines.extend(["*FRICTION", f"{self.friction or 1.0:.12g}, {stick:.12g}"])
        if self.conductance > 0.0:
            lines.extend(["*GAP CONDUCTANCE", f"{self.conductance:.12g}, 0.0"])
        return lines


@dataclass(frozen=True)
class _TouchingFaces:
    """The faces at which two parts meet, and how."""

    first: Faces
    second: Faces
    tied_nodes: np.ndarray | None = None  # Of the second part, for a tie found by the search.
    same_mesh: bool = False  # Both parts have the same element faces there.


@dataclass
class _ConnectionWriter:
    parts: list[DeckPart]
    tolerance: float
    default_type: str
    friction: float
    stiffness: float  # Normal contact stiffness of the study, or 0 for the automatic one.
    options: ContactOptions
    overrides: dict[frozenset[str], dict[str, Any]]
    measure_gaps: bool = False
    result: Connections = field(default_factory=Connections)
    pair_types: set[str] = field(default_factory=set)
    _interactions: dict[_Interaction, str] = field(default_factory=dict)
    _count: int = 0

    def __post_init__(self) -> None:
        self._outer = {part.token: outer_faces(part.mesh) for part in self.parts}
        for part in self.parts:
            if not self._outer[part.token]:
                raise SolverBackendError(f"Component {part.name!r} has no solid elements.")
        self._boxes = {
            part.token: (np.min(points, axis=1), np.max(points, axis=1))
            for part in self.parts for points in [np.asarray(part.mesh.p, dtype=float)]
        }
        softest = min(material_value(part.material, "E") for part in self.parts)
        self._normal_stiffness = self.stiffness if self.stiffness > 0.0 else max(50.0 * softest, 1e3)

    def connect_pairs(self, warnings: list[str]) -> None:
        excluded: list[str] = []
        touching: set[frozenset[str]] = set()
        for index, first in enumerate(self.parts):
            for second in self.parts[index + 1:]:
                gap = self._box_gap(first, second)
                if gap > self.tolerance:
                    continue
                key = _pair_key(first.name, second.name)
                override = self.overrides.get(key)
                kind = override["type"] if override else self.default_type
                faces = self._touching_faces(first, second, kind, override["scoped_faces"] if override else {})
                if faces is None:
                    continue
                touching.add(key)
                if kind != "None":
                    self._connect(first, second, kind, faces, override, gap)
                elif override:
                    excluded.append(f"{first.name} - {second.name}")
        for key, override in self.overrides.items():
            if override["type"] != "None" and key not in touching:
                first_name, second_name = override["parts"]
                raise SolverBackendError(
                    f"The pair {first_name!r} - {second_name!r} has no mating faces within "
                    f"{self.tolerance:g} mm. Move the faces together, increase the search "
                    "tolerance, or remove the pair."
                )
        if not touching:
            raise SolverBackendError(
                f"The automatic contact search found no mating faces within "
                f"{self.tolerance:g} mm. Move the faces together or increase the connection tolerance."
            )
        if excluded:
            pairs = "; ".join(excluded)
            warnings.append(f"No interface, as defined: {pairs}.")

    def connect_part_with_itself(self, warnings: list[str]) -> None:
        left_out: list[str] = []
        found = False
        for part in self.parts:
            regions, skipped = self_contact_sides(part.mesh, self._outer[part.token], self.tolerance)
            if skipped:
                left_out.append(f"{part.name} ({skipped} faces)")
            for master_faces, slave_faces in regions:
                found = True
                self._count += 1
                master, slave = (f"S{side}_{self._count}_{part.token}"[:72] for side in "AB")
                self._face_surface(master, part, master_faces)
                self._face_surface(slave, part, slave_faces)
                contact = self._contact_pair(master, slave, self.friction)
                self.result.contacts.append(
                    ContactSides(part, part, slave_faces, self.friction, contact["formulation"]))
                self.result.reports.append({
                    "component_a": part.name,
                    "component_b": part.name,
                    "search_tolerance_mm": self.tolerance,
                    "bounding_box_gap_mm": 0.0,
                    "review_status": "automatic_requires_review",
                    **contact,
                    "label": f"Self-contact, {contact['label']}",
                    **self._gaps(part, master_faces, part, slave_faces),
                })
        if not found:
            warnings.append(
                f"Self-contact found no surfaces of one part facing each other within {self.tolerance:g} mm. "
                "Increase the search tolerance if a wider gap can close."
            )
        if left_out:
            parts = ", ".join(left_out)
            warnings.append(f"Self-contact left out facing surfaces that have no two separate sides: {parts}.")

    def _gaps(self, master: DeckPart, master_faces: Faces, slave: DeckPart, slave_faces: Faces) -> dict[str, float]:
        if not self.measure_gaps:
            return {}
        gap, overlap = largest_gap_and_overlap(master.mesh, master_faces, slave.mesh, slave_faces, 2.0 * self.tolerance)
        return {"largest_gap_mm": gap, "largest_overlap_mm": overlap}

    def _box_gap(self, first: DeckPart, second: DeckPart) -> float:
        (a_min, a_max), (b_min, b_max) = self._boxes[first.token], self._boxes[second.token]
        return float(np.linalg.norm(np.maximum(np.maximum(b_min - a_max, a_min - b_max), 0.0)))

    def _touching_faces(
        self, first: DeckPart, second: DeckPart, kind: str, scoped: dict[str, Any],
    ) -> _TouchingFaces | None:
        """The faces of both parts at their interface; None when they do not touch.

        *scoped* are the faces the user selected, by part name.
        """
        margin = max(self.tolerance * 1.5, 1e-3)
        a = faces_near_box(first.mesh, self._outer[first.token], *self._boxes[second.token], margin)
        b = faces_near_box(second.mesh, self._outer[second.token], *self._boxes[first.token], margin)
        if first.name in scoped:
            allowed = set(map(tuple, scoped[first.name]))
            a = [face for face in a if face in allowed]
        if second.name in scoped:
            allowed = set(map(tuple, scoped[second.name]))
            b = [face for face in b if face in allowed]
        if not a or not b:
            return None
        if kind == "Bonded" and second.name not in scoped:
            nodes = automatic_tie_nodes(first.mesh, a, second.mesh, b, self.tolerance)
            return _TouchingFaces(a, b, tied_nodes=nodes) if nodes.size else None
        if kind == "Frictional" and not scoped:
            matched = matching_contact_faces(first.mesh, a, second.mesh, b)
            if matched:
                a, b = include_contact_gaps(first.mesh, a, second.mesh, b, matched, self.tolerance)
                return _TouchingFaces(a, b, same_mesh=True)
        if kind in _CONTACT_TYPES:
            # Leave out side faces at the edge of the contact area.
            near_a = a if first.name in scoped else filter_opposing_contact_faces(
                first.mesh, a, second.mesh, b, self.tolerance)
            near_b = b if second.name in scoped else filter_opposing_contact_faces(
                second.mesh, b, first.mesh, near_a or a, self.tolerance)
            if not near_a or not near_b:
                return None
            a, b = near_a, near_b
        return _TouchingFaces(a, b)

    def _connect(
        self, first: DeckPart, second: DeckPart, kind: str, faces: _TouchingFaces,
        override: dict[str, Any] | None, gap: float,
    ) -> None:
        master, slave, master_faces, slave_faces = first, second, faces.first, faces.second
        stiffness = [material_value(part.material, "E") for part in (first, second)]
        if kind in _CONTACT_TYPES and not (override and override["scoped_faces"]):
            # The part with the coarser mesh at the contact is the master: fewer faces on the same area.
            fewer = len(slave_faces) < len(master_faces) and stiffness[1] >= 0.5 * stiffness[0]
            stiffer = len(slave_faces) == len(master_faces) and stiffness[1] > stiffness[0] * 1.1
            if fewer or stiffer:
                master, slave, master_faces, slave_faces = second, first, faces.second, faces.first
        self._count += 1
        master_surface = f"SA_{self._count}_{master.token}"[:72]
        slave_surface = f"SB_{self._count}_{slave.token}"[:72]
        self._face_surface(master_surface, master, master_faces)
        if faces.tied_nodes is None:
            self._face_surface(slave_surface, slave, slave_faces)
        else:
            nodes = f"NS_{slave_surface}"
            self.result.surface_lines.extend([
                f"*NSET, NSET={nodes}", *id_lines(faces.tied_nodes + slave.node_start + 1),
                f"*SURFACE, NAME={slave_surface}, TYPE=NODE", nodes])
        report = {
            "component_a": master.name,
            "component_b": slave.name,
            "search_tolerance_mm": self.tolerance,
            "bounding_box_gap_mm": gap,
            "review_status": "user_defined" if override else "automatic_requires_review",
            **self._gaps(master, master_faces, slave, slave_faces),
        }
        if kind == "Bonded":
            adjust = "YES" if override and override.get("adjust") else "NO"
            self.result.pair_lines.extend([
                f"*TIE, NAME=BOND_{master.token}_{slave.token}, POSITION TOLERANCE={self.tolerance:.12g}, "
                f"ADJUST={adjust}",
                f"{slave_surface}, {master_surface}"])
            report.update(type="bonded_tie", label="Bonded (Tie)")
        else:
            friction = 0.0
            if kind == "Frictional":
                friction = override["friction"] if override else self.friction
            report.update(self._contact_pair(
                master_surface, slave_surface, friction, override,
                matched_modulus=min(stiffness) if faces.same_mesh else None))
            self.result.contacts.append(ContactSides(slave, master, slave_faces, friction, report["formulation"]))
        self.result.reports.append(report)

    def _face_surface(self, name: str, part: DeckPart, faces: Faces) -> None:
        self.result.surface_lines.append(f"*SURFACE, NAME={name}, TYPE=ELEMENT")
        self.result.surface_lines.extend(f"{part.element_start + element + 1}, S{face}" for element, face in faces)

    def _contact_pair(
        self, master: str, slave: str, friction: float, override: dict[str, Any] | None = None,
        *, matched_modulus: float | None = None,
    ) -> dict[str, Any]:
        """Write the contact of surface *slave* on surface *master*; return its report entries."""

        def setting(name: str, default: Any) -> Any:
            value = (override or {}).get(name)
            return default if value is None else value

        options = self.options
        formulation = setting("formulation", options.formulation)
        pair_type = contact_pair_type(formulation)
        self.pair_types.add(pair_type)
        law = str(setting("behavior", options.behavior) or "Linear").strip().upper()
        stiffness = float(setting("stiffness", 0.0))
        stick_slope = float(setting("stick_slope", 0.0))
        if (matched_modulus is not None and friction > 0.0 and pair_type == "SURFACE TO SURFACE"
                and law == "LINEAR" and not self.stiffness and not stiffness):
            # Use the low end of the CalculiX penalty range for coincident
            # frictional surfaces. A stiff stick law amplifies stick/slip chatter.
            stiffness = max(5.0 * matched_modulus, 1e3)
            stick_slope = stick_slope or 0.01 * stiffness
        interaction = _Interaction(
            friction=friction,
            law=law,
            stiffness=stiffness if stiffness > 0.0 else self._normal_stiffness,
            sinf=float(setting("sinf", 0.0)),
            c0=float(setting("c0", options.c0)),
            p0=float(setting("p0", options.p0)),
            table=tuple(tuple(point) for point in setting("tabular_points", options.table)),
            conductance=float(setting("gap_conductance", options.gap_conductance if options.thermal else 0.0)),
            stick_slope=stick_slope,
        )
        name = self._interactions.get(interaction)
        if name is None:
            name = self._interactions[interaction] = f"CONTACT_{len(self._interactions) + 1}"
            self.result.interaction_lines.extend(interaction.lines(name, mortar="MORTAR" in pair_type))
        header = f"*CONTACT PAIR, INTERACTION={name}, TYPE={pair_type}"
        # Only node-to-face contact distinguishes small from large sliding.
        if str(formulation or "").strip().upper() == "SMALL SLIDING" or (
                bool(setting("small_sliding", options.small_sliding)) and pair_type == "NODE TO SURFACE"):
            header += ", SMALL SLIDING"
        adjust = setting("adjust", options.adjust if options.adjust > 0.0 else False)
        if adjust is not False:
            header += f", ADJUST={self.tolerance if adjust is True else float(adjust):.12g}"
        self.result.pair_lines.extend([header, f"{slave}, {master}"])
        label = f"Frictional (mu={friction:g})" if friction > 0.0 else "Frictionless"
        return {
            "type": "frictional_contact" if friction > 0.0 else "frictionless_contact",
            "label": "Tied contact" if law == "TIED" else label,
            "friction": friction,
            "formulation": pair_type,
        }
