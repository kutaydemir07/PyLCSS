# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Spot welds of a crash model: one beam between the sheets for each weld."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.opencourant_cards import part_set_cards
from pylcss.cae.solver_backends.opencourant_material import crash_material

_WELD_PARTS, _WELDED_PARTS = 9001, 9002
_FROM_KN = 1.0e-3


def _connection_cards(part_id: int, group: Any, parts: list[Any]) -> list[str]:
    """Part, section and material of the beams of one connection."""
    first, second = (crash_material(parts[index].material) for index in (group.first, group.second))
    # A nugget is at least as strong as the sheets; over sheets without a yield strength it stays elastic.
    yield_stress = max(first.yield_strength, second.yield_strength) or first.youngs_modulus
    normal, shear = group.normal_failure_kn * _FROM_KN, group.shear_failure_kn * _FROM_KN
    return [
        "*PART",
        f"Spot welds {group.first_name} - {group.second_name}",
        "$#     pid     secid       mid",
        f"{part_id}, {part_id}, {part_id}",
        "*SECTION_BEAM",
        "$#   secid    elform      shrf   qr/irid       cst",
        f"{part_id}, 9, 1.0, 2, 1.0",
        "$#     ts1       ts2",
        f"{group.diameter_mm:.6g}, {group.diameter_mm:.6g}",
        "*MAT_SPOTWELD",
        "$#     mid        ro         e        pr      sigy        et        dt     tfail",
        f"{part_id}, {first.density:.12g}, {first.youngs_modulus:.12g}, {first.poissons_ratio:.12g}, "
        f"{yield_stress:.12g}, {0.01 * first.youngs_modulus:.12g}, 0.0, 0.0",
        "$#   efail       nrr       nrs       nrt       mrr       mss       mtt        nf",
        f"0.0, {normal:.12g}, {shear:.12g}, {shear:.12g}, 0.0, 0.0, 0.0, 0.0",
    ]


def spot_weld_cards(mesh: Any) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    """Cards of all welds, the end points of their beams, and the welds for the results.

    The beams are *MAT_SPOTWELD with element form 9, tied to the sheets by *CONTACT_SPOTWELD. Their
    nodes and elements are numbered behind those of the mesh.
    """
    groups = getattr(mesh, "crash_spot_welds", None) or []
    if not groups:
        return [], np.empty((0, 3)), []
    parts = mesh.crash_parts
    ends = np.vstack([group.ends for group in groups]).astype(float)  # welds, two ends, coordinates
    first_node = np.asarray(mesh.p).shape[1] + 1
    first_element = np.asarray(mesh.t).shape[1] + 1
    # The view draws a weld at the node of the first sheet that is nearest to it.
    nearest = cKDTree(np.asarray(mesh.p, dtype=float).T).query(ends[:, 0])[1]

    lines: list[str] = []
    beams: list[str] = []
    records: list[dict[str, Any]] = []
    for part_id, group in enumerate(groups, start=len(parts) + 1):
        lines += _connection_cards(part_id, group, parts)
        welds = range(len(beams), len(beams) + len(group.ends))
        records.append({
            "parts": [group.first_name, group.second_name],
            "element_ids": [first_element + weld for weld in welds],
            "positions": ends[welds].mean(axis=1).tolist(),
            "nodes": nearest[welds].tolist(),
        })
        beams += [f"{first_element + weld}, {part_id}, {first_node + 2 * weld}, {first_node + 2 * weld + 1}" for weld in welds]
    points = ends.reshape(-1, 3)
    lines += ["*NODE", *(f"{node}, {x:.12g}, {y:.12g}, {z:.12g}" for node, (x, y, z) in enumerate(points, start=first_node))]
    lines += ["*ELEMENT_BEAM", "$#   eid     pid      n1      n2", *beams]
    welded = sorted({index + 1 for group in groups for index in (group.first, group.second)})
    lines += [
        *part_set_cards(_WELD_PARTS, range(len(parts) + 1, len(parts) + len(groups) + 1)),
        *part_set_cards(_WELDED_PARTS, welded),
        "*CONTACT_SPOTWELD",
        "$#    ssid      msid     sstyp     mstyp",
        f"{_WELD_PARTS}, {_WELDED_PARTS}, 2, 2",
        "",
        "",
    ]
    return lines, points, records
