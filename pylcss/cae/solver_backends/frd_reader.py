# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The mesh and the fields of every increment in a CalculiX ``.frd`` file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.frd_blocks import FrdFile, NodeTable, ResultBlock
from pylcss.cae.solver_backends.stress_measures import cycle_peak_von_mises, equivalent_strain, von_mises_stress

# Block -> field of the increment and number of components. A step writes one of the strains. The other
# blocks, such as the magnitude and phase of a harmonic step, repeat what these hold.
_FIELDS: dict[str, tuple[str, int]] = {
    "DISP": ("displacement", 3),
    "DISPI": ("displacement_imag", 3),
    "STRESS": ("stress", 6),
    "STRESSI": ("stress_imag", 6),
    "TOSTRAIN": ("strain", 6),
    "FORC": ("nodal_force", 3),
    "ENER": ("ener", 1),
    "PE": ("peeq", 1),
    "NDTEMP": ("temperature", 1),
    "FLUX": ("heat_flux", 3),
    "RFL": ("reaction_heat_flux", 1),
}

_CONTACT_FIELDS = {
    "CPRESS": "contact_pressure_mpa",
    "COPEN": "contact_opening_mm",
    "CSHEAR1": "contact_shear1_mpa",
    "CSHEAR2": "contact_shear2_mpa",
    "CSLIP1": "contact_slip1_mm",
    "CSLIP2": "contact_slip2_mm",
}
_CONTACT_MAGNITUDES = {
    "contact_shear_mpa": ("contact_shear1_mpa", "contact_shear2_mpa"),
    "contact_slip_mm": ("contact_slip1_mm", "contact_slip2_mm"),
}

# CalculiX writes the edge nodes between the two end faces before those of the second face; VTK expects
# them last.
_NODE_ORDER: dict[str, list[int]] = {
    "hexahedron20": [*range(12), 16, 17, 18, 19, 12, 13, 14, 15],
    "wedge15": [*range(9), 12, 13, 14, 9, 10, 11],
}


def read_frd(path: str | Path, *, read_section_elements: bool = False) -> dict[str, Any]:
    """The nodes in the order of their numbers, and the fields of every increment at these nodes.

    With *read_section_elements* also the elements, which for shells and beams are solids made by CalculiX.
    """
    wanted = frozenset((*_FIELDS, "CONTACT"))
    file = FrdFile(Path(path).read_bytes(), wanted, with_elements=read_section_elements)
    if not file.nodes.ids.size:
        raise ValueError(f"FRD file {path} contained no nodal coordinates.")
    node_ids = np.unique(file.nodes.ids)
    return {
        "nodes": file.nodes.at(node_ids, 3)[0],
        "node_ids": node_ids,
        "increments": [_increment(blocks, node_ids) for blocks in _by_increment(file.results)],
        "cell_blocks": [(name, _cells(name, nodes, node_ids)) for name, (nodes, _material) in file.elements.items()],
        "cell_materials": [material for _nodes, material in file.elements.values()],
    }


def _by_increment(results: list[ResultBlock]) -> list[list[ResultBlock]]:
    """Blocks that follow each other with one time and step, until a field comes again."""
    groups: list[list[ResultBlock]] = []
    for block in results:
        last = groups[-1] if groups else []
        if last and block.increment == last[0].increment and all(block.name != other.name for other in last):
            last.append(block)
        else:
            groups.append([block])
    return groups


def _increment(blocks: list[ResultBlock], node_ids: np.ndarray) -> dict[str, Any]:
    fields: dict[str, Any] = blocks[0].increment._asdict()
    for block in blocks:
        if block.name == "CONTACT":
            fields["contact_fields"] = _contact_fields(block.components, block.table, node_ids)
        else:
            name, width = _FIELDS[block.name]
            values = block.table.at(node_ids, width)[0]
            fields[name] = values if width > 1 else values[:, 0]
    if "stress_imag" in fields:
        fields["von_mises"] = cycle_peak_von_mises(fields["stress"], fields["stress_imag"])
    elif "stress" in fields:
        fields["von_mises"] = von_mises_stress(fields["stress"])
    if "strain" in fields:
        fields["equiv_strain"] = equivalent_strain(fields["strain"])
    if "heat_flux" in fields:
        fields["heat_flux_mag"] = np.linalg.norm(fields["heat_flux"], axis=1)
    return fields


def _contact_fields(components: list[str], table: NodeTable, node_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Fields of the contact surfaces, NaN at the other nodes."""
    values, found = table.at(node_ids, len(components))
    values[~found] = np.nan
    fields = {_CONTACT_FIELDS[name]: values[:, column] for column, name in enumerate(components)
              if name in _CONTACT_FIELDS}
    for name, parts in _CONTACT_MAGNITUDES.items():
        if all(part in fields for part in parts):
            fields[name] = np.hypot(*(fields[part] for part in parts))
    return fields


def _cells(name: str, nodes: np.ndarray, node_ids: np.ndarray) -> np.ndarray:
    """Positions of the nodes in *node_ids*, in the order of VTK."""
    positions = np.minimum(np.searchsorted(node_ids, nodes), node_ids.size - 1)
    if not np.array_equal(node_ids[positions], nodes):
        raise ValueError("An FRD element references a missing node.")
    return positions[:, _NODE_ORDER[name]] if name in _NODE_ORDER else positions
