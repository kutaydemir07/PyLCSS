# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write the keyword file (model) and the Engine file (run controls) of a crash study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.mesh import crash_part_of_nodes, is_shell_mesh, mesh_to_tet4, shell_deck_elements
from pylcss.cae.solver_backends.opencourant_impact import event_cards
from pylcss.cae.solver_backends.opencourant_material import material_cards
from pylcss.cae.solver_backends.opencourant_spot_welds import spot_weld_cards
from pylcss.cae.solver_backends.validation import integer, positive_float


@dataclass(frozen=True)
class RunControls:
    """Times of a run in ms."""

    end_time: float
    animation_step: float
    history_step: float
    time_step_scale: float = 0.9
    # Smallest time step, held by adding mass to nodes. 0 adds none, None lets the model decide.
    mass_scaling_step: float | None = 0.0


@dataclass(frozen=True)
class KeywordDeck:
    text: str
    wall: dict[str, Any]  # how the 3D view draws the wall
    measurement: dict[str, Any]  # what the crash measures need to know about the setup


@dataclass(frozen=True)
class _Part:
    name: str
    material: dict[str, Any]
    thickness: float
    integration_points: int


def _parts(mesh: Any, material: dict[str, Any]) -> list[_Part]:
    assembly = getattr(mesh, "crash_parts", None)
    if assembly:
        return [_Part(part.name, part.material, part.thickness, part.nip) for part in assembly]
    return [_Part("Part", material, getattr(mesh, "shell_thickness", 0.0), getattr(mesh, "shell_nip", 0))]


def _shell_part_cards(part_id: int, part: _Part) -> list[str]:
    """The Starter reads element form 2 as its QEPH shell with physical hourglass stabilization, and a
    triangle as its C0 shell. Factor 5/6 is the transverse shear of a flat plate."""
    thickness = f"{positive_float(part.thickness, label=f'{part.name}: shell thickness'):.12g}"
    points = integer(part.integration_points, label=f"{part.name}: shell integration points", minimum=1)
    return [
        "*PART", part.name, "$#     pid     secid       mid", f"{part_id}, {part_id}, {part_id}",
        "*SECTION_SHELL", "$#   secid    elform      shrf       nip", f"{part_id}, 2, 0.833333, {points}",
        "$#      t1        t2        t3        t4", ", ".join([thickness] * 4),
    ]


def _solid_part_cards(part_id: int, part: _Part) -> list[str]:
    """Element form 13 averages the pressure at the nodes. The plain tetrahedron, form 10, locks as soon
    as the material yields, which makes the part much too stiff."""
    return ["*PART", part.name, "$#     pid     secid       mid", f"{part_id}, {part_id}, {part_id}",
            "*SECTION_SOLID", "$#   secid    elform", f"{part_id}, 13"]


def _model_cards(mesh: Any, material: dict[str, Any], warnings: list[str]) -> tuple[list[str], np.ndarray]:
    """Nodes, elements, sections and materials, and the coordinates of the nodes."""
    shell = is_shell_mesh(mesh)
    if shell:
        # A triangle repeats its third node.
        points, elements, element_ids, _ = shell_deck_elements(mesh, warnings)
    else:
        points, elements = mesh_to_tet4(mesh, warnings)
        element_ids = np.arange(1, len(elements) + 1)
    lines = ["*NODE", *(f"{node}, {x:.12g}, {y:.12g}, {z:.12g}" for node, (x, y, z) in enumerate(points, start=1))]
    owner = crash_part_of_nodes(mesh, elements[:, 0])
    for index, part in enumerate(_parts(mesh, material)):
        part_id = index + 1
        lines += ["*ELEMENT_SHELL" if shell else "*ELEMENT_SOLID", "$#   eid     pid      n1      n2      n3      n4"]
        lines += [f"{element}, {part_id}, {a}, {b}, {c}, {d}" for element, (a, b, c, d) in zip(
            element_ids[owner == index].tolist(), (elements[owner == index] + 1).tolist())]
        lines += (_shell_part_cards if shell else _solid_part_cards)(part_id, part)
        lines += material_cards(part.material, part_id, solid=not shell)
    return lines, points


def build_keyword_deck(mesh: Any, material: dict[str, Any], supports: list[dict[str, Any]], impact: dict[str, Any],
                       controls: RunControls, warnings: list[str]) -> KeywordDeck:
    """The model as an LS-DYNA keyword file in mm, ms and tonne, which the Starter reads."""
    model, points = _model_cards(mesh, material, warnings)
    welds, weld_ends, spot_welds = spot_weld_cards(mesh)
    event, wall, measurement = event_cards(
        mesh, points, len(points) + len(weld_ends), supports, impact, controls.end_time, warnings)
    lines = [
        "*KEYWORD",
        "*CONTROL_UNITS", "$#  length      time      mass", "mm ms mtrc_ton",
        "*TITLE", "PyLCSS crash study",
        "*CONTROL_TERMINATION", f"{controls.end_time:.12g}",
        "*DATABASE_BINARY_D3PLOT", f"{controls.animation_step:.12g}",
        # Writes the reaction of the rigid wall into the time history
        "*DATABASE_RWFORC", f"{controls.history_step:.12g}",
        *(["*DATABASE_SWFORC", f"{controls.history_step:.12g}"] if spot_welds else []),
        *model, *welds, *event,
        "*END", "",
    ]
    return KeywordDeck("\n".join(lines), wall, {**measurement, "spot_welds": spot_welds})


def build_engine_deck(job_name: str, controls: RunControls) -> str:
    """The Engine file ``<job>_0001.rad``."""
    scale, smallest = f"{controls.time_step_scale:.6g}", controls.mass_scaling_step or 0.0
    return "\n".join([
        "#OPENCOURANT ENGINE INPUT",
        f"/RUN/{job_name}/1",
        f"{controls.end_time:.6g}",
        *(["/DT/NODA/CST/0", f"{scale}  {smallest:.6g}"] if smallest > 0.0 else ["/DT/NODA/STOP/0", f"{scale}  0.0"]),
        "/ANIM/DT",
        f"0.  {controls.animation_step:.6g}",
        "/ANIM/VECT/DISP",
        "/ANIM/VECT/VEL",
        "/ANIM/ELEM/VONM",
        "/ANIM/ELEM/EPSP",
        # The values above are those of the middle layer of a shell. A fold bends the sheet, so the largest
        # strain and stress are at its two surfaces.
        "/ANIM/SHELL/EPSP/UPPER",
        "/ANIM/SHELL/EPSP/LOWER",
        "/ANIM/SHELL/TENS/STRESS/UPPER",
        "/ANIM/SHELL/TENS/STRESS/LOWER",
        "/ANIM/ELEM/THIC",
        *(["/ANIM/NODA/DMAS"] if smallest > 0.0 else []),
        "/TFILE",
        f"{controls.history_step:.6g}",
        "",
    ])
