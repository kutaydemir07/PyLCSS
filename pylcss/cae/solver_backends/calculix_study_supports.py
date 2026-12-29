# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write the supports of a study into the CalculiX model and its steps."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_elements import emit_gap_elements
from pylcss.cae.solver_backends.calculix_loads import emit_temperature_bc
from pylcss.cae.solver_backends.calculix_step_cards import StepFragment, parse_step_targets
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, DeckPart
from pylcss.cae.solver_backends.calculix_supports import (
    boundaries_for_transforms,
    compression_only_normals,
    constraint_transform_spec,
    elastic_support_cards,
    hold_in_local_axes,
    is_elastic_support,
    node_local_basis_matrices,
)
from pylcss.cae.solver_backends.selection import dict_geometries

# Directions (0 to 5) that the supports of shells and beams hold.
_SECTION_DIRECTIONS = {
    "fixed": (0, 1, 2, 3, 4, 5), "symmetry x": (0, 4, 5), "symmetry y": (1, 3, 5), "symmetry z": (2, 3, 4),
}


def support_kind(support: dict[str, Any]) -> str:
    return str(support.get("support_type") or support.get("type") or "").strip().lower().replace("_", " ")


def is_compression_only(support: dict[str, Any]) -> bool:
    return support_kind(support) == "compression-only" or support_kind(support) == "compression only"


class SupportCards:
    """Writes one :class:`StepFragment` for every support, in the order of the study."""

    def __init__(self, model: DeckModel) -> None:
        self._model = model
        self.fragments: list[StepFragment] = []
        # Local axes of the nodes that a support holds in them (*TRANSFORM).
        self.node_transforms: dict[int, np.ndarray] = {}
        self._global_sets: dict[str, tuple[str, np.ndarray]] = {}
        # Global axes in which something other than contact holds each part.
        self.held_axes: list[set[int]] = [set() for _ in model.parts]
        # Nodes (from 0) that something holds, and (node, direction) held on the shell and beam parts.
        self.held_nodes: list[np.ndarray] = []
        self.held_sections: set[tuple[int, int]] = set()
        self.bound_nodes: set[int] = set()  # Numbers of the nodes with a *BOUNDARY.
        self.reaction_sets: list[str] = []  # Node sets on shells and beams whose forces go to the .dat file.
        self.submodel_specs: list[dict[str, Any]] = []
        self.heat_nodes: dict[str, np.ndarray] = {}  # Nodes with a fixed temperature, by the card name of the support.

    def write(self, supports: list[dict[str, Any]], settings: Any) -> None:
        for number, support in enumerate(supports, start=1):
            self._write_support(number, support, settings)
        for fragment in self.fragments:
            fragment.boundary_lines = boundaries_for_transforms(
                fragment.boundary_lines, self._global_sets, self.node_transforms)
            fragment.boundary_blocks = [
                [head, *boundaries_for_transforms(lines, self._global_sets, self.node_transforms)]
                for head, *lines in fragment.boundary_blocks
            ]

    def _write_support(self, number: int, support: dict[str, Any], settings: Any) -> None:
        label = str(support.get("name") or f"Support {number}")
        part, nodes = self._model.nodes_of(support, label)
        fragment = StepFragment(
            label, f"SUPPORT_{number}", parse_step_targets(support.get("step_name")), condition=support,
            part=part.index)
        self.fragments.append(fragment)
        kind = support_kind(support)
        if kind == "fixed temperature":
            self._model.node_sets[f"BC_{number}"] = nodes
            self.heat_nodes[fragment.card_name] = np.asarray(nodes)
            fragment.boundary_blocks.append(emit_temperature_bc(
                f"BC_{number}", float(support.get("temperature", 20.0)), amplitude=fragment.amplitude))
            return
        self.held_nodes.append(nodes - 1)
        if kind == "submodel":
            self._submodel(number, support, fragment, nodes, settings)
        elif is_compression_only(support) or is_elastic_support(support):
            if fragment.targets:
                raise SolverBackendError(
                    f"{label}: a {support.get('support_type') or 'spring'} support is made of gap or spring "
                    "elements, which act in every step. Clear its Target step."
                )
            write = self._gaps if is_compression_only(support) else self._springs
            write(number, support, fragment, part, nodes)
        else:
            self._held_directions(number, support, fragment, part, nodes)
            return
        self.held_axes[part.index].update(range(3))

    def _submodel(
        self, number: int, support: dict[str, Any], fragment: StepFragment, nodes: np.ndarray, settings: Any,
    ) -> None:
        name = f"BC_{number}"
        self._model.node_sets[name] = nodes
        self.bound_nodes.update(nodes.tolist())
        source = str(support.get("submodel_global_frd") or settings.get_property("submodel_global_frd") or "").strip()
        step = int(support.get("submodel_step") or settings.get_property("submodel_step") or 1)
        if source:
            self.submodel_specs.append({"type": "NODE", "global_frd": source, "nset": name})
        fragment.submodel_bcs.append({"nset": name, "global_step": step, "dof_start": 1, "dof_end": 3})

    def _gaps(
        self, number: int, support: dict[str, Any], fragment: StepFragment, part: DeckPart, nodes: np.ndarray,
    ) -> None:
        # Each node is held against moving along its own outward surface normal, so a curved
        # face (a bore, a dome) is supported as well as a flat one.
        model = self._model
        local, normals = compression_only_normals(
            part.mesh, nodes - part.node_start, dict_geometries(support), fragment.label, model.warnings)
        lines, boundaries, model.next_element, model.next_node = emit_gap_elements(
            (local + part.node_start).tolist(),
            normals,
            elset=f"GAP_{number}",
            element_start=model.next_element,
            node_start=model.next_node,
            clearance=float(support.get("gap_clearance", 0.0) or 0.0),
            spring_stiffness=float(support.get("gap_spring_stiffness", 1e7) or 1e7),
            coords=part.points[local - 1],
        )
        model.lines.extend(lines)
        fragment.boundary_lines.extend(boundaries)

    def _springs(
        self, number: int, support: dict[str, Any], fragment: StepFragment, part: DeckPart, nodes: np.ndarray,
    ) -> None:
        model = self._model
        lines, model.next_element = elastic_support_cards(
            part.mesh, nodes - part.node_start, dict_geometries(support), support, fragment.label,
            name=f"SPR_{number}", node_start=part.node_start, element_start=model.next_element)
        model.lines.extend(lines)

    def _held_directions(
        self, number: int, support: dict[str, Any], fragment: StepFragment, part: DeckPart, nodes: np.ndarray,
    ) -> None:
        name = f"BC_{number}"
        self._model.node_sets[name] = nodes
        self.bound_nodes.update(nodes.tolist())
        directions, transform = constraint_transform_spec(support, dict_geometries(support), fragment.label)
        self.held_axes[part.index].update(directions if transform is None else range(3))
        if part.kind != "solid":
            directions = self._section_directions(support, fragment.label, part, directions, transform)
            self.held_sections.update((node - 1, axis) for node in nodes.tolist() for axis in directions)
            self.reaction_sets.append(name)
        if transform is None:
            self._global_sets[name] = (fragment.label, nodes)
        else:
            system, data = transform
            self._model.lines.extend([
                f"*TRANSFORM, NSET={name}, TYPE={system}", ", ".join(f"{float(value):.12g}" for value in data)])
            hold_in_local_axes(
                self.node_transforms, nodes, node_local_basis_matrices(transform, self._model.points[nodes - 1]),
                fragment.label)
        moved = support.get("displacement")
        held = {axis: 0.0 if moved is None else float(moved[axis]) for axis in directions}
        lines = _rotation_lines(part, nodes, held)
        if lines:
            held = {axis: value for axis, value in held.items() if axis < 3}
        lines.extend(f"{name}, {axis + 1}, {axis + 1}, {value:.12g}" for axis, value in held.items())
        if fragment.amplitude:
            fragment.boundary_blocks.append([f"*BOUNDARY, AMPLITUDE={fragment.amplitude}", *lines])
        else:
            fragment.boundary_lines.extend(lines)

    @staticmethod
    def _section_directions(
        support: dict[str, Any], label: str, part: DeckPart, directions: list[int], transform: Any,
    ) -> list[int]:
        """Directions that a support holds on a shell or beam part, rotations included."""
        kind = support_kind(support)
        if kind not in ("fixed", "pinned", "displacement") and not kind.startswith("symmetry"):
            raise SolverBackendError(
                f"{label}: shells and beams take Fixed, Pinned, Displacement and Symmetry supports.")
        if transform is not None:
            raise SolverBackendError(f"{label}: shells and beams are held in global directions only.")
        directions = list(_SECTION_DIRECTIONS.get(kind, directions))
        # Truss joints have no rotations.
        return [axis for axis in directions if axis < 3] if part.is_truss else directions


def _rotation_lines(part: DeckPart, nodes: np.ndarray, held: dict[int, float]) -> list[str]:
    """Held rotations written node by node, where one value for the whole support does not hold every
    node as asked (see :class:`ShellNodes` and :class:`BeamMoments`); otherwise none.
    """
    rotations = {axis: value for axis, value in held.items() if axis > 2}
    if part.shell_nodes is not None and len(rotations) == 2:
        def written(node: int) -> dict[int, float]:
            return part.shell_nodes.held(node, rotations)
    elif part.beam_moments is not None and len(rotations) == 3 and any(rotations.values()):
        wanted = np.array([rotations[axis] for axis in (3, 4, 5)])

        def written(node: int) -> dict[int, float]:
            return dict(enumerate(part.beam_moments.written_rotation(node, wanted), 3))
    else:
        return []
    return [
        f"{number}, {axis + 1}, {axis + 1}, {value:.12g}"
        for number in nodes.tolist() for axis, value in written(number - 1 - part.node_start).items()
    ]
