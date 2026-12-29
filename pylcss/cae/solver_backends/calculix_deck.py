# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Put the CalculiX input file of a study together."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_elements import format_element_card_lines
from pylcss.cae.solver_backends.calculix_keywords import insert_keywords
from pylcss.cae.solver_backends.calculix_loads import amplitude_card
from pylcss.cae.solver_backends.calculix_materials import emit_material_cards
from pylcss.cae.solver_backends.calculix_step_cards import StepFragment
from pylcss.cae.solver_backends.calculix_steps import Step, all_step_cards
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, DeckPart
from pylcss.cae.solver_backends.mesh import id_lines
from pylcss.cae.solver_backends.plane_section import plane_section

ABSOLUTE_ZERO_C = -273.15
STEFAN_BOLTZMANN = 5.670374419e-11  # mW/(mm² K⁴)


def study_deck(
    model: DeckModel,
    steps: list[Step],
    *,
    heading: str,
    points: np.ndarray | None = None,
    fragments: Sequence[StepFragment] = (),
    initial_temperature: float | None = None,
    radiation: bool = False,
    submodels: Sequence[dict[str, str]] = (),
    keyword_edits: Sequence[dict[str, Any]] = (),
) -> str:
    """The text of the input file. *points* replace the node positions of the model, for a worn part."""
    lines = ["*HEADING", heading, "*NODE, NSET=NALL"]
    for number, (x, y, z) in enumerate((model.points if points is None else points).tolist(), start=1):
        lines.append(f"{number}, {x:.12g}, {y:.12g}, {z:.12g}")
    for part in model.parts:
        lines.extend(_elements(part))
    for name, nodes in model.node_sets.items():
        lines.extend([f"*NSET, NSET={name}", *id_lines(np.asarray(nodes, dtype=int))])
    for name, faces in model.surfaces.items():
        lines.append(f"*SURFACE, NAME={name}, TYPE=ELEMENT")
        lines.extend(f"{element}, S{face}" for element, face in faces)
    for part in model.parts:
        lines.extend(_material(part))
    lines.extend(_damping(steps))
    if radiation:
        lines.append(f"*PHYSICAL CONSTANTS, ABSOLUTE ZERO={ABSOLUTE_ZERO_C}, STEFAN BOLTZMANN={STEFAN_BOLTZMANN}")
    for fragment in fragments:
        if fragment.amplitude:
            lines.extend(amplitude_card(fragment.amplitude, fragment.condition["time_curve"]))
    if initial_temperature is not None:
        lines.extend(["*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"NALL, {initial_temperature:.12g}"])
    for submodel in submodels:
        lines.extend([f"*SUBMODEL, TYPE=NODE, INPUT={submodel['global_frd']}", submodel["nset"]])
    lines.extend(model.lines)
    lines.extend(all_step_cards(steps))
    text = "\n".join(lines) + "\n"
    return insert_keywords(text, keyword_edits) if keyword_edits else text


def _damping(steps: list[Step]) -> list[str]:
    """The damping of the direct time integration. CalculiX has one for the whole model (dampings.f)."""
    factors = next(((step.rayleigh_alpha, step.rayleigh_beta) for step in steps if step.step_type == "Dynamic"), ())
    return ["*DAMPING, ALPHA={:.12g}, BETA={:.12g}".format(*factors)] if any(factors) else []


def _elements(part: DeckPart) -> list[str]:
    lines: list[str] = []
    number = part.element_start + 1
    twins = {int(element) + number: names for elements, names in part.cuts for element in elements}
    for etype, cells in part.blocks:
        lines.append(f"*ELEMENT, TYPE={etype}, ELSET={part.element_set}")
        for nodes in (np.asarray(cells, dtype=int) + part.node_start + 1).tolist():
            if number in twins:
                nodes = [twins[number].get(node, node) for node in nodes]
            lines.extend(format_element_card_lines(number, nodes))
            number += 1
    return lines


def _material(part: DeckPart) -> list[str]:
    """The material and the section of a part."""
    section = plane_section(part.mesh)
    return [*emit_material_cards(
        part.deck_material,
        material_name=part.material_name,
        element_set=part.element_set,
        include_plasticity=bool(part.material.get("plastic")),
        include_solid_section=part.kind == "solid",
        section_thickness=None if section is None or section.is_axisymmetric else section.solved_thickness,
    ), *part.section_lines]
