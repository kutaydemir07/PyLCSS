# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Bring the fields of CalculiX to the nodes that the result is shown on."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_beams import BeamResults, is_elastic_beam
from pylcss.cae.solver_backends.calculix_study_model import DeckPart
from pylcss.cae.solver_backends.mesh import ResultMesh
from pylcss.cae.solver_backends.stress_measures import cycle_peak_von_mises, equivalent_strain, von_mises_stress


@dataclass
class ResultNodes:
    """Where the nodes of the result come from.

    First the solver nodes *rows*, then the points of each beam part, by its
    index in *beams*. *owned* are the result nodes of each part.
    """

    rows: np.ndarray
    owned: list[np.ndarray] = field(default_factory=list)
    beams: dict[int, BeamResults] = field(default_factory=dict)

    def place(self, snap: dict[str, Any], solver_nodes: int, parts: list[DeckPart]) -> None:
        """Bring every nodal field of an increment to the result nodes."""
        solver = {name: snap[name] for name in ("stress", "stress_imag", "strain") if name in snap}
        contiguous = self.rows.size and self.rows[-1] == self.rows.size - 1
        for fields in (snap, snap.get("contact_fields") or {}):
            for key, value in fields.items():
                if isinstance(value, np.ndarray) and value.shape[:1] == (solver_nodes,):
                    kept = value[: self.rows.size] if contiguous else value[self.rows]
                    if self.beams:
                        kept = np.concatenate((kept, *(beam.spread(value) for beam in self.beams.values())))
                    fields[key] = kept
        if self.beams and "stress" in solver:
            self._recover_beams(snap, solver, parts)

    def _recover_beams(self, snap: dict[str, Any], solver: dict[str, np.ndarray], parts: list[DeckPart]) -> None:
        """Section forces of the beams, and the stresses and strains that follow from them.

        *solver* are the stress and strain at the solver nodes. A beam of
        another material than an elastic one keeps the fields of CalculiX.
        """
        section_forces = np.full((len(snap["stress"]), 6), np.nan)
        harmonic = "stress_imag" in solver
        for index, beam in self.beams.items():
            rows, material = self.owned[index], parts[index].material
            if not (parts[index].is_truss or is_elastic_beam(material)):
                continue
            forces = beam.section_forces(solver["stress"])
            size = forces
            snap["stress"][rows] = beam.stress(forces)
            if harmonic:
                other = beam.section_forces(solver["stress_imag"])
                size = np.hypot(forces, other)
                snap["stress_imag"][rows] = beam.stress(other)
            elif "strain" in solver and is_elastic_beam(material) and not material.get("elastic_table"):
                snap["strain"][rows] = beam.strain(
                    forces, solver["strain"], float(material["E"]), float(material["nu"]))
            if parts[index].is_truss:
                size[..., 1:] = np.nan  # It carries the axial force only.
            section_forces[rows] = beam.per_point(size)
        snap["beam_forces"] = section_forces
        snap["von_mises"] = (
            cycle_peak_von_mises(snap["stress"], snap["stress_imag"]) if harmonic else von_mises_stress(snap["stress"]))
        if "strain" in snap:
            snap["equiv_strain"] = equivalent_strain(snap["strain"])


def _solid_rows(ids: np.ndarray, part: DeckPart) -> np.ndarray:
    """Positions of a solid part's nodes in the solver node numbers *ids*."""
    wanted = np.arange(part.node_start + 1, part.node_start + part.node_count + 1)
    position = np.minimum(np.searchsorted(ids, wanted), max(ids.size - 1, 0))
    if not ids.size or not np.array_equal(ids[position], wanted):
        raise SolverBackendError(
            f"{part.name}: CalculiX wrote no results for some mesh nodes, so the fields cannot be "
            "placed on the mesh. Mesh the part again."
        )
    return position


def result_nodes(res: dict[str, Any], parts: list[DeckPart], expanded: bool) -> ResultNodes:
    """Choose the result nodes of a study.

    CalculiX expands shells and beams into solids with nodes of their own
    (*expanded*). The result then gets a mesh of these, with the beams in
    their true sections.
    """
    node_ids = np.asarray(res["node_ids"], dtype=np.int64)
    if not expanded:
        rows = np.arange(min(sum(part.node_count for part in parts), node_ids.size))
        return ResultNodes(rows, [_solid_rows(node_ids[rows], part) for part in parts])

    # The elements carry the number of their material; every part has its own.
    cells = [(name, conn, np.asarray(numbers) - 1) for (name, conn), numbers in
             zip(res.get("cell_blocks") or [], res.get("cell_materials") or [])]
    if not cells:
        raise SolverBackendError("CalculiX did not write the expanded shell or beam elements.")
    of_part = [[conn[owner == index] for _name, conn, owner in cells if (owner == index).any()]
               for index in range(len(parts))]
    is_beam = np.array([part.kind == "beam" for part in parts])
    kept = [(name, conn[~is_beam[owner]], owner[~is_beam[owner]]) for name, conn, owner in cells]
    kept = [block for block in kept if len(block[1])]
    rows = np.unique(np.concatenate([conn.ravel() for _name, conn, _owner in kept]) if kept else np.zeros(0, dtype=int))

    nodes = ResultNodes(rows)
    points = [res["nodes"][rows]]
    blocks = [(name, np.searchsorted(rows, conn), owner + 1) for name, conn, owner in kept]
    count = rows.size
    for index, part in enumerate(parts):
        if part.kind == "beam":
            beam = nodes.beams[index] = BeamResults(res["nodes"], of_part[index][0], part.beam_section)
            nodes.owned.append(np.arange(count, count + len(beam.points)))
            points.append(beam.points)
            name, conn = beam.cells
            blocks.append((name, conn + count, np.full(len(conn), index + 1)))
            count += len(beam.points)
        elif part.kind == "shell":
            mine = np.concatenate([conn.ravel() for conn in of_part[index]])
            nodes.owned.append(np.searchsorted(rows, np.unique(mine)))
        else:
            nodes.owned.append(_solid_rows(node_ids[rows], part))
    res["mesh"] = ResultMesh(np.concatenate(points), [(name, conn) for name, conn, _owner in blocks])
    res["cell_materials"] = [owner for _name, _conn, owner in blocks]
    return nodes
