# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write the loads of a study into the CalculiX model and its steps."""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial
from typing import Any, Callable

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_heat_flows import nodal_surface_heat, surface_flux
from pylcss.cae.solver_backends.calculix_loads import (
    emit_body_force_dload,
    emit_body_temperature_load,
    emit_cflux,
    emit_convection,
    emit_heat_flux,
    emit_heat_generation,
    emit_per_face_dload_pressures,
    emit_radiation,
)
from pylcss.cae.solver_backends.calculix_nodal_loads import (
    AXIS_DIRECTIONS,
    FIELD_PRESSURES,
    SURFACE_FORCES,
    area_centroid,
    centrif_dload_line,
    field_face_pressures,
    load_faces,
    load_nodes,
    rotational_nodal_loads,
    surface_load_vectors,
)
from pylcss.cae.solver_backends.calculix_pretension import cut_shanks, pretension_cards
from pylcss.cae.solver_backends.calculix_shells import shell_moment, shell_pressure
from pylcss.cae.solver_backends.calculix_step_cards import StepFragment, parse_step_targets
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, DeckPart
from pylcss.cae.solver_backends.element_faces import load_shares, nodal_volumes
from pylcss.cae.solver_backends.mesh import load_vector
from pylcss.cae.solver_backends.plane_section import plane_section
from pylcss.cae.solver_backends.section_volumes import section_nodal_volume, section_size
from pylcss.cae.solver_backends.selection import dict_geometries
from pylcss.cae.solver_backends.validation import material_value, positive_float

# Loads on the material itself. Without a part of their own they act on every part.
BODY_LOADS = ("gravity", "rotational_velocity", "body_force", "body_temperature", "heat_generation")
# The values of each heat load on a surface and the function that writes its cards.
_SURFACE_HEAT = {
    "heat_flux": (("magnitude",), emit_heat_flux),
    "convection": (("sink_temperature", "film_coefficient"), emit_convection),
    "radiation": (("ambient_temperature", "emissivity"), emit_radiation),
}


def required(record: dict[str, Any], key: str, label: str) -> Any:
    if record.get(key) is None:
        raise SolverBackendError(f"{label} needs {key!r}.")
    return record[key]


def load_type(load: dict[str, Any]) -> str:
    return str(load.get("type") or "force").strip().lower()


def _solved_share(part: DeckPart) -> float:
    """Share of the forces and heat flows that the solver gets: less than 1 for the slice of a plate."""
    section = plane_section(part.mesh)
    return 1.0 if section is None else section.force_share


class LoadCards:
    """Writes one :class:`StepFragment` for every load, in the order of the study."""

    def __init__(self, model: DeckModel, held_nodes: Iterable[int] = ()) -> None:
        """*held_nodes* are the numbers of the nodes that a support holds in some direction."""
        self._model = model
        self._held = set(held_nodes)
        self.fragments: list[StepFragment] = []
        self.pretensions: list[dict[str, Any]] = []
        self.has_radiation = False

    def write(self, loads: list[dict[str, Any]]) -> None:
        for number, load in enumerate(loads, start=1):
            label = str(load.get("name") or f"Load {number}")
            fragment = StepFragment(
                label, f"LOAD_{number}", parse_step_targets(load.get("step_name")), condition=load)
            self.fragments.append(fragment)
            kind = load_type(load)
            if fragment.phase and kind not in SURFACE_FORCES:
                raise SolverBackendError(f"{label}: only forces and moments can have a phase angle.")
            if kind in BODY_LOADS:
                self._body_load(number, kind, load, fragment)
                continue
            part = self._model.part_of(load, label)
            fragment.part = part.index
            if kind in SURFACE_FORCES:
                self._surface_force(number, kind, load, fragment, part)
            elif kind == "pressure" and part.kind == "shell":
                self._shell_pressure(number, load, fragment, part)
            elif kind == "pressure":
                self._model.add_surface(f"PRESS_{number}", load, label)
                fragment.add_dload([f"PRESS_{number}, P, {float(required(load, 'pressure', label)):.12g}"])
            elif kind in FIELD_PRESSURES:
                faces = load_faces(part.mesh, load, label)
                fragment.dload_blocks.append(emit_per_face_dload_pressures(
                    [(element + part.element_start, face) for element, face in faces],
                    field_face_pressures(part.mesh, load, faces), amplitude=fragment.amplitude))
            elif kind == "bolt_pretension":
                self._pretension(number, load, fragment, part)
            elif kind == "concentrated_heat_flux":
                power, shares = float(required(load, "magnitude", label)), self._shares(load, label, part)
                fragment.thermal_blocks.append(emit_cflux(
                    {node + part.node_start + 1: share for node, share in shares.items()},
                    power * _solved_share(part), amplitude=fragment.amplitude))
                heat = np.zeros(part.node_count)
                heat[list(shares)] = power * np.array(list(shares.values()))
                fragment.nodal_heat[part.index] = lambda _temperature, acting: acting * heat
            elif kind in _SURFACE_HEAT:
                self._surface_heat(kind, load, fragment, part)
            else:
                raise SolverBackendError(f"{label}: this analysis has no {kind!r} load.")

    def _shares(self, load: dict[str, Any], label: str, part: DeckPart) -> dict[int, float]:
        warnings = self._model.warnings
        return load_shares(
            part.mesh, load_nodes(part.mesh, load, label, warnings), dict_geometries(load), label,
            entity=load.get("selection_entity_type"), warnings=warnings)

    # Loads on the material -------------------------------------------------------------------

    def _body_load(self, number: int, kind: str, load: dict[str, Any], fragment: StepFragment) -> None:
        model, label = self._model, fragment.label
        parts = model.parts
        selected = bool(dict_geometries(load) or str(load.get("condition") or "").strip())
        if kind not in ("gravity", "rotational_velocity") and (selected or load.get("mesh") is not None or load.get("part")):
            parts = [model.part_of(load, label)]
            fragment.part = parts[0].index
        if kind == "body_temperature":
            nodes = "NALL"
            if selected or len(parts) < len(model.parts):
                nodes = f"TSET_{number}"
                model.node_sets[nodes] = model.nodes_of(load, label, whole_part=True)[1]
            fragment.thermal_blocks.append(emit_body_temperature_load(
                nodes, float(required(load, "temperature", label)), amplitude=fragment.amplitude))
            return
        for part in parts:
            if kind == "heat_generation":
                density = float(required(load, "magnitude", label))
                fragment.thermal_blocks.append(emit_heat_generation(
                    part.element_set, density, amplitude=fragment.amplitude))
                fragment.nodal_heat[part.index] = partial(_generated_heat, part.mesh, density)
                continue
            if part.kind != "solid":
                fragment.on_sections[part.index] = _section_body_force(part, kind, load)
            if kind == "gravity":
                direction = ", ".join(f"{value:.1f}" for value in gravity_direction(load, label))
                fragment.add_dload(
                    [f"{part.element_set}, GRAV, {float(required(load, 'accel', label)):.12g}, {direction}"])
            elif kind == "rotational_velocity":
                fragment.add_dload([centrif_dload_line(part.element_set, load)])
            elif part.kind == "solid":
                fragment.dload_blocks.append(emit_body_force_dload(
                    part.element_set, tuple(load_vector(load)), amplitude=fragment.amplitude))
            else:
                # CalculiX reads BX, BY and BZ on a shell as a pressure (dloads.f), so the nodes get the force.
                forces = section_nodal_volume(part.mesh, part.beam_section)[:, None] * load_vector(load)
                fragment.add_forces({node + part.node_start + 1: force for node, force in enumerate(forces)})

    # Forces and moments ----------------------------------------------------------------------

    def _surface_force(
        self, number: int, kind: str, load: dict[str, Any], fragment: StepFragment, part: DeckPart,
    ) -> None:
        model, label = self._model, fragment.label
        if part.kind != "solid":
            nodal, written = self._on_section(number, kind, load, label, part)
            fragment.on_sections[part.index] = lambda _positions: nodal
        elif kind == "moment" and load.get("behavior") == "Rigid":
            fragment.add_forces({self._rigid_face(number, load, label, part): load_vector(load)})
            return
        else:
            written = surface_load_vectors(part.mesh, load, number, model.warnings)
        share = _solved_share(part)
        fragment.add_forces({node + part.node_start + 1: share * vector for node, vector in written.items()})

    def _on_section(
        self, number: int, kind: str, load: dict[str, Any], label: str, part: DeckPart,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Forces and moments at the nodes of a shell or beam part, and the ``*CLOAD`` values that give them."""
        if kind != "moment":
            vectors = surface_load_vectors(part.mesh, load, number, self._model.warnings)
            written = vectors
        else:
            shares, moment = self._shares(load, label, part), load_vector(load)
            if part.kind == "shell":
                vectors = shell_moment(part.mesh, part.shell_nodes.normals, shares, moment, label)
            elif part.beam_moments is not None:
                vectors = {node: np.concatenate((np.zeros(3), share * moment)) for node, share in shares.items()}
            else:
                raise SolverBackendError(f"{label}: the joints of a truss carry no moment. Use beam elements.")
            rotations = part.shell_nodes or part.beam_moments
            written = {node: np.concatenate((vector[:3], rotations.written_moment(node, vector[3:])))
                       for node, vector in vectors.items()}
        nodal = np.zeros((part.node_count, 6))
        for node, vector in vectors.items():
            nodal[node, :len(vector)] = vector
        return nodal, written

    def _rigid_face(self, number: int, load: dict[str, Any], label: str, part: DeckPart) -> int:
        """Make the loaded faces rigid. Returns the node that carries the moment in its directions 1 to 3."""
        model = self._model
        local = load_nodes(part.mesh, load, label, model.warnings)
        nodes = np.asarray(local, dtype=int) + part.node_start
        if self._held.intersection(nodes.tolist()):
            raise SolverBackendError(
                f"{label}: the faces of a rigid moment share nodes with a support or another rigid moment. "
                "Pick faces away from them or set the behavior to Deformable.")
        self._held.update(nodes.tolist())
        centre = ", ".join(f"{x:.12g}" for x in area_centroid(part.mesh, local, dict_geometries(load), label))
        reference = model.new_nodes(2)
        model.node_sets[f"RIGID_{number}"] = nodes
        model.lines.extend([
            "*NODE", f"{reference}, {centre}", f"{reference + 1}, {centre}",
            f"*RIGID BODY, NSET=RIGID_{number}, REF NODE={reference}, ROT NODE={reference + 1}"])
        return reference + 1

    def _shell_pressure(self, number: int, load: dict[str, Any], fragment: StepFragment, part: DeckPart) -> None:
        forces, element_sets, lines = shell_pressure(
            part.mesh, part.points, part.blocks, load, fragment.label,
            first_element=part.element_start + 1, name=f"SHPRESS_{number}")
        fragment.on_sections[part.index] = lambda positions: np.hstack((forces(positions), np.zeros_like(positions)))
        self._model.lines.extend(element_sets)
        fragment.add_dload(lines)

    def _pretension(self, number: int, load: dict[str, Any], fragment: StepFragment, part: DeckPart) -> None:
        model, label = self._model, fragment.label
        if fragment.targets:
            raise SolverBackendError(
                f"{label}: a bolt pretension acts from the first step and is locked "
                "from its lock step. Clear its Target step and set the lock step instead.")
        if part.kind != "solid":
            raise SolverBackendError(f"{label}: a bolt pretension needs a bolt of solid elements.")
        cuts = cut_shanks(
            part.mesh, part.blocks, load_nodes(part.mesh, load, label, model.warnings), dict_geometries(load), label)
        for bolt, cut in enumerate(cuts, start=1):
            first, gap = model.new_nodes(len(cut.nodes)), model.new_nodes()
            names = {int(node) + part.node_start + 1: first + position for position, node in enumerate(cut.nodes)}
            if any(names.keys() & taken.keys() for _elements, taken in part.cuts):
                raise SolverBackendError(f"{label}: another pretension acts on the same bolt.")
            part.cuts.append((cut.elements, names))
            model.lines.extend(pretension_cards(
                cut, points=part.points, node_start=part.node_start, first_twin=first, gap_node=gap))
            node_set = f"BOLT_{number}_{bolt}"
            model.node_sets[node_set] = np.array([gap])
            self.pretensions.append({
                "name": f"{label} ({bolt})" if len(cuts) > 1 else label, "set": node_set, "node_id": gap,
                "force": float(required(load, "force", label)), "lock_step": int(load.get("lock_step", 2)),
                "amplitude": fragment.amplitude,
            })

    # Heat ------------------------------------------------------------------------------------

    def _surface_heat(self, kind: str, load: dict[str, Any], fragment: StepFragment, part: DeckPart) -> None:
        keys, emit = _SURFACE_HEAT[kind]
        values = [float(required(load, key, fragment.label)) for key in keys]
        pairs = load_faces(part.mesh, load, fragment.label)
        self.has_radiation = self.has_radiation or kind == "radiation"
        fragment.thermal_blocks.append(emit(
            [(element + part.element_start, face) for element, face in pairs], *values, amplitude=fragment.amplitude))
        fragment.nodal_heat[part.index] = partial(nodal_surface_heat, part.mesh, pairs, surface_flux(kind, *values))


def gravity_direction(load: dict[str, Any], label: str) -> tuple[float, float, float]:
    direction = str(load.get("direction") or "").strip().upper()
    if direction not in AXIS_DIRECTIONS:
        raise SolverBackendError(f"{label}: unsupported gravity direction {direction!r}.")
    return AXIS_DIRECTIONS[direction]


def _generated_heat(mesh: Any, density: float, _temperature: np.ndarray, share: float) -> np.ndarray:
    return share * density * nodal_volumes(mesh)


def _section_body_force(part: DeckPart, kind: str, load: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    """Nodal forces and moments of a weight, a spin or a body force on a shell or beam part, at given positions."""
    volume = section_nodal_volume(part.mesh, part.beam_section)
    no_moment = np.zeros((len(volume), 3))
    if kind == "body_force":
        density = load_vector(load)
    else:
        rho = positive_float(material_value(part.material, "rho"), label="Material density")
        if kind == "rotational_velocity":
            size = section_size(part.mesh, part.beam_section)
            return lambda positions: np.hstack(
                (rotational_nodal_loads(part.mesh, load, rho, positions, size), no_moment))
        density = rho * float(load["accel"]) * np.asarray(gravity_direction(load, "Gravity"))
    nodal = np.hstack((volume[:, None] * density, no_moment))
    return lambda _positions: nodal
