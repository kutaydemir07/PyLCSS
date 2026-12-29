# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write the beam or shell model of an infill as a mesh for CalculiX or Abaqus.

The file has nodes, elements, node sets and sections. The analysis that includes it defines the
material, the loads and the supports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .beam_model import BeamModel, infill_beam_model
from .delivered_infill import DeliveredInfill, infill_model_kind
from .shell_model import ShellModel, infill_shell_model

MATERIAL_NAME = "LATTICE"
#: Sections of different radius in one file
MOST_RADII = 32


def _table(ids: np.ndarray, *columns: np.ndarray) -> list[str]:
    """One line per row: a number and the values of the columns."""
    values = np.column_stack(columns)
    form = "%d" + (", %d" if values.dtype.kind == "i" else ", %.10g") * values.shape[1]
    return [form % (number, *row) for number, row in zip(ids.tolist(), values.tolist())]


def _node_set(name: str, nodes: np.ndarray) -> list[str]:
    """A set of nodes, which are numbered from 0 here and from 1 in the file."""
    if not len(nodes):
        return []
    numbers = [str(node + 1) for node in np.asarray(nodes).tolist()]
    return [f"*NSET, NSET={name}", *(", ".join(numbers[i:i + 12]) for i in range(0, len(numbers), 12))]


def _side_sets(nodes: np.ndarray) -> list[str]:
    """Nodes on the six sides of the bounding box, within 2 % of its size."""
    lower, upper = nodes.min(axis=0), nodes.max(axis=0)
    margin = np.maximum(0.02 * (upper - lower), 1e-4)
    lines = []
    for axis, name in enumerate("XYZ"):
        lines += _node_set(f"N_{name}MIN", np.flatnonzero(nodes[:, axis] <= lower[axis] + margin[axis]))
        lines += _node_set(f"N_{name}MAX", np.flatnonzero(nodes[:, axis] >= upper[axis] - margin[axis]))
    return lines


def _write(path: Path, heading: str, nodes: np.ndarray, body: Iterable[str]) -> None:
    head = ["*HEADING", heading,
            f"** Define *MATERIAL, NAME={MATERIAL_NAME} and the steps in the analysis that includes this file.",
            "*NODE, NSET=NALL", *_table(np.arange(1, len(nodes) + 1), nodes)]
    path.write_text("\n".join([*head, *body]) + "\n", encoding="utf-8")


def write_beams(path: Path, model: BeamModel, heading: str) -> None:
    """Write B32R beams with round sections."""
    low, high = float(model.radii.min()), float(model.radii.max())
    count = 1 if high - low <= 1e-6 * high else MOST_RADII
    group = np.minimum(((model.radii - low) / max(high - low, 1e-30) * count).astype(int), count - 1)
    way = model.nodes[model.members[:, 1]] - model.nodes[model.members[:, 0]]
    # The normal of a section must not be parallel to its beam.
    upright = np.abs(way[:, 2]) >= 0.9 * np.linalg.norm(way, axis=1)
    middle = len(model.nodes) + np.arange(len(model.members))
    elements = np.column_stack((model.members[:, 0], middle, model.members[:, 1])) + 1

    body, sections, names = [], [], []
    for number in range(count):
        for vertical, normal in ((False, "0., 0., 1."), (True, "1., 0., 0.")):
            chosen = np.flatnonzero((group == number) & (upright == vertical))
            if not len(chosen):
                continue
            names.append(f"EL_B{number + 1}_{'V' if vertical else 'H'}")
            radius = math.sqrt(float(np.mean(model.radii[chosen] ** 2)))
            body += [f"*ELEMENT, TYPE=B32R, ELSET={names[-1]}", *_table(chosen + 1, elements[chosen])]
            sections += [f"*BEAM SECTION, ELSET={names[-1]}, MATERIAL={MATERIAL_NAME}, SECTION=CIRC",
                         f"{radius:.10g}, {radius:.10g}", normal]
    body += ["*ELSET, ELSET=EALL", *(", ".join(names[i:i + 8]) for i in range(0, len(names), 8))]
    body += _side_sets(model.nodes) + _node_set("N_SURFACE", model.surface_nodes)
    _write(path, heading, np.vstack((model.nodes, model.middles)), body + sections)


def write_shells(path: Path, model: ShellModel, heading: str) -> None:
    """Write S3 shells with one thickness per node."""
    body = ["*ELEMENT, TYPE=S3, ELSET=EALL", *_table(np.arange(1, len(model.faces) + 1), model.faces + 1)]
    body += _side_sets(model.vertices) + _node_set("N_SURFACE", model.surface_nodes)
    body += [f"*SHELL SECTION, ELSET=EALL, MATERIAL={MATERIAL_NAME}, NODAL THICKNESS",
             f"{float(model.thickness.mean()):.10g}", "*NODAL THICKNESS",
             *_table(np.arange(1, len(model.vertices) + 1), model.thickness)]
    _write(path, heading, model.vertices, body)


def write_infill_model(result: dict, path: str | Path) -> dict[str, Any]:
    """Write the beams or shells of an infill result, and return what the user has to know."""
    infill, path = DeliveredInfill(result), Path(path)
    name, kind = infill.design.family.label, infill_model_kind(result)
    if kind == "beam":
        model = infill_beam_model(infill)
        volume = float(np.sum(math.pi * model.radii**2 * model.lengths))
        write_beams(path, model, f"{name}: {len(model.members)} beams, radius {model.radii.min():.4g} to "
                                 f"{model.radii.max():.4g} mm\n** The beams overlap at the joints. Their volume is "
                                 f"{volume / infill.volume:.3g} times the volume of the lattice.")
        elements = len(model.members)
    else:
        model = infill_shell_model(infill)
        write_shells(path, model, f"{name}: {len(model.faces)} shells, thickness {model.thickness.min():.4g} to "
                                  f"{model.thickness.max():.4g} mm")
        elements = len(model.faces)
    return {"format": "inp", "path": str(path), "kind": kind, "elements": elements,
            "loose_pieces": model.loose_pieces, "loose_share": model.loose_share}


__all__ = ["MATERIAL_NAME", "write_beams", "write_infill_model", "write_shells"]
