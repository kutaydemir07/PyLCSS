# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The parts of a study in one CalculiX model: nodes, elements, materials, sets and surfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_beams import (
    BeamMoments,
    beam_cells,
    beam_material,
    beam_section_cards,
    is_elastic_beam,
)
from pylcss.cae.solver_backends.calculix_elements import solid_elements
from pylcss.cae.solver_backends.calculix_nodal_loads import load_faces, load_nodes
from pylcss.cae.solver_backends.calculix_shells import ShellNodes, shell_element_blocks, shell_sections
from pylcss.cae.solver_backends.element_faces import nodal_volumes
from pylcss.cae.solver_backends.mesh import CombinedMesh, ResultMesh
from pylcss.cae.solver_backends.section_volumes import section_nodal_volume
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
)


@dataclass
class DeckPart:
    """One part of the model. Its nodes follow ``node_start`` and its elements ``element_start`` (0-based)."""

    index: int
    name: str
    kind: str  # "solid", "shell" or "beam"
    mesh: Any
    points: np.ndarray
    blocks: list[tuple[str, np.ndarray]]  # CalculiX element type and zero-based cells.
    material: dict[str, Any]
    node_start: int
    element_start: int
    beam_section: dict[str, Any] | None = None
    section_lines: tuple[str, ...] = ()  # Shells and beams bring their sections, with the material directions.
    shell_axes: tuple[list[str], list[np.ndarray]] | None = None  # Element types and directions, see shell_sections.
    shell_nodes: ShellNodes | None = None
    beam_moments: BeamMoments | None = None
    # Elements (0-based) on one side of a cut through a bolt, and the numbers that replace those of their nodes.
    cuts: list[tuple[np.ndarray, dict[int, int]]] = field(default_factory=list)

    @property
    def node_count(self) -> int:
        return len(self.points)

    @property
    def element_count(self) -> int:
        return sum(len(cells) for _type, cells in self.blocks)

    @property
    def token(self) -> str:
        return f"P{self.index + 1}"

    @property
    def element_set(self) -> str:
        return f"EL_P{self.index + 1}"

    @property
    def material_name(self) -> str:
        return f"MAT_{self.index + 1}"

    @property
    def is_truss(self) -> bool:
        return self.beam_section is not None and bool(self.beam_section["truss"])

    @property
    def is_tetrahedral(self) -> bool:
        return self.kind == "solid" and not getattr(self.mesh, "cell_blocks", None)

    @property
    def deck_material(self) -> dict[str, Any]:
        """The material as it is written: a beam is solved as its equivalent rectangle."""
        return beam_material(self.material, self.beam_section) if self.kind == "beam" else self.material

    def nodal_volume(self) -> np.ndarray:
        """Material volume (mm³) that belongs to each node."""
        return nodal_volumes(self.mesh) if self.kind == "solid" else section_nodal_volume(self.mesh, self.beam_section)


def _deck_part(
    index: int, component: dict[str, Any], node_start: int, element_start: int, *,
    knots: bool, warnings: list[str],
) -> DeckPart:
    """*knots* makes a rigid knot of every shell or beam node with a held rotation or a moment."""
    mesh, material, beam_section = component["mesh"], dict(component["material"]), component.get("beam_section")
    points = np.asarray(mesh.p, dtype=float).T
    if beam_section is not None:
        kind, blocks = "beam", [beam_cells(mesh, points, beam_section)]
    elif hasattr(mesh, "shell_thickness"):
        kind, blocks = "shell", shell_element_blocks(mesh)
    else:
        kind = "solid"
        points, blocks = solid_elements(
            mesh, material, plastic=bool(material.get("plastic")), warnings=warnings)
    part = DeckPart(
        index, str(component["name"]), kind, mesh, points, blocks, material, node_start, element_start, beam_section)
    if kind == "shell":
        cards, axes = shell_sections(
            points, blocks, material,
            elset=part.element_set, material_name=part.material_name,
            thickness=float(getattr(mesh, "shell_thickness", 1.0)),
            offset=float(getattr(mesh, "shell_offset", 0.0) or 0.0),
            plies=shell_plies(mesh),
            membrane=bool(getattr(mesh, "shell_membrane", getattr(mesh, "membrane", False))),
            first_element=element_start + 1,
        )
        part.section_lines = tuple(cards)
        part.shell_axes = ([etype for etype, _cells in blocks], axes)
        part.shell_nodes = ShellNodes(points, blocks, knots=knots)
    elif kind == "beam":
        cells = blocks[0][1]
        part.section_lines = tuple(beam_section_cards(
            points, cells, material, beam_section,
            elset=part.element_set, material_name=part.material_name, first_element=element_start + 1))
        if not part.is_truss:
            part.beam_moments = BeamMoments(
                points, cells, beam_section, elastic=is_elastic_beam(material), knots=knots)
    return part


def shell_plies(mesh: Any) -> list[dict[str, Any]] | None:
    return getattr(mesh, "shell_composite_plies", getattr(mesh, "composite_plies", None))


class DeckModel:
    """The model part of the input file: everything before the first step."""

    def __init__(
        self, components: list[dict[str, Any]], warnings: list[str], *, knots: bool = False,
    ) -> None:
        self.warnings = warnings
        self.parts: list[DeckPart] = []
        nodes = elements = 0
        for index, component in enumerate(components):
            part = _deck_part(
                index, component, nodes, elements, knots=knots, warnings=warnings)
            self.parts.append(part)
            nodes += part.node_count
            elements += part.element_count
        self.points = np.vstack([part.points for part in self.parts])
        self.next_node, self.next_element = nodes + 1, elements + 1  # Numbers of the next additional ones.
        self.lines: list[str] = []  # Ties, contacts, couplings, springs, coordinate systems, ...
        self.node_sets: dict[str, np.ndarray] = {}
        self.surfaces: dict[str, list[tuple[int, int]]] = {}

    @property
    def has_sections(self) -> bool:
        """Whether CalculiX expands shells or beams of this model into solids."""
        return any(part.kind != "solid" for part in self.parts)

    @property
    def viewer_mesh(self) -> Any:
        """The mesh that shows the result."""
        if len(self.parts) == 1:
            return self.parts[0].mesh
        blocks = [(etype, cells + part.node_start) for part in self.parts for etype, cells in part.blocks]
        if len({cells.shape[1] for _etype, cells in blocks}) == 1 and all(part.is_tetrahedral for part in self.parts):
            return CombinedMesh(self.points.T, np.vstack([cells for _etype, cells in blocks]).T)
        return ResultMesh(self.points, [(_CELL_NAMES.get(etype, etype), cells) for etype, cells in blocks])

    def new_nodes(self, count: int = 1) -> int:
        """Number of the first of *count* additional nodes."""
        first = self.next_node
        self.next_node += count
        return first

    def part_of(self, condition: dict[str, Any], label: str) -> DeckPart:
        """The part a condition acts on, by its mesh, its part name or its selection."""
        mesh = condition.get("mesh")
        if mesh is not None:
            for part in self.parts:
                if _same_mesh(part.mesh, mesh):
                    return part
            raise SolverBackendError(f"{label} is on a part that is not in this analysis.")
        name = str(condition.get("part") or "")
        if name:
            for part in self.parts:
                if part.name == name:
                    return part
            raise SolverBackendError(f"{label}: the analysis has no part named {name!r}.")
        if len(self.parts) == 1:
            return self.parts[0]
        geometries = dict_geometries(condition)
        expression = str(condition.get("condition") or "").strip()
        owners = [
            part for part in self.parts
            if (geometries and nodes_matching_geometries(part.mesh, geometries).size)
            or (not geometries and expression
                and nodes_matching_condition(part.mesh, expression, label=label).size)
        ]
        if len(owners) != 1:
            raise SolverBackendError(
                f"{label} touches several parts ({', '.join(part.name for part in owners)}). Choose its part."
                if owners else f"{label} matches no part. Choose its part or select its geometry again.")
        return owners[0]

    def nodes_of(
        self, condition: dict[str, Any], label: str, *, whole_part: bool = False,
    ) -> tuple[DeckPart, np.ndarray]:
        """The part of a condition and the numbers of its nodes in the model.

        With *whole_part* a condition without a selection means every node of its part.
        """
        part = self.part_of(condition, label)
        if whole_part and not dict_geometries(condition) and not str(condition.get("condition") or "").strip():
            nodes = np.arange(1, part.node_count + 1)
        else:
            nodes = np.asarray(load_nodes(part.mesh, condition, label, self.warnings), dtype=int)
        return part, nodes + part.node_start

    def add_surface(self, name: str, condition: dict[str, Any], label: str) -> DeckPart:
        """Make a surface of the selected element faces; a selection without faces is an error."""
        part = self.part_of(condition, label)
        self.surfaces[name] = [
            (int(element) + part.element_start, int(face))
            for element, face in load_faces(part.mesh, condition, label)]
        return part


_CELL_NAMES = {
    "C3D4": "tetra", "C3D10": "tetra10", "C3D8I": "hexahedron", "C3D20": "hexahedron20", "C3D20R": "hexahedron20",
    "C3D6": "wedge", "C3D15": "wedge15",
}


def _same_mesh(first: Any, second: Any) -> bool:
    """Whether two meshes are one: a shell part carries a copy that shares its nodes."""
    return first is second or getattr(first, "p", first) is getattr(second, "p", second)
