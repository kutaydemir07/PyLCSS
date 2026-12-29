# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Heat that the fixed temperatures of a thermal analysis give to the model.

The nodal heat of CalculiX (RFL) is the sum of everything that enters at a
node. A support shares the nodes on its edge with the loads beside it, so their
part is integrated here and taken away.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_deck import ABSOLUTE_ZERO_C, STEFAN_BOLTZMANN
from pylcss.cae.solver_backends.calculix_step_cards import StepFragment
from pylcss.cae.solver_backends.calculix_study_model import DeckPart
from pylcss.cae.solver_backends.element_faces import faces_from_pairs

# Heat flux into a surface from its temperature and the share of the load that acts.
Flux = Callable[[np.ndarray, float], np.ndarray]


def surface_flux(kind: str, *values: float) -> Flux:
    """Flux of a ``heat_flux`` (flux), ``convection`` (sink, film) or ``radiation`` (ambient, emissivity) load.

    The amplitude of a film or of a radiation scales the temperature around the part.
    """
    first, second = (*values, 0.0)[:2]
    if kind == "heat_flux":
        return lambda temperature, share: np.full_like(temperature, share * first)
    if kind == "convection":
        return lambda temperature, share: second * (share * first - temperature)
    return lambda temperature, share: second * STEFAN_BOLTZMANN * (
        (share * first - ABSOLUTE_ZERO_C) ** 4 - (temperature - ABSOLUTE_ZERO_C) ** 4)


def nodal_surface_heat(
    mesh: Any, pairs: Sequence[tuple[int, int]], flux: Flux, temperature: np.ndarray, share: float,
) -> np.ndarray:
    """Heat that enters at each node through one-based ``(element, face)`` pairs."""
    points = np.asarray(mesh.p, dtype=float).T
    heat = np.zeros(len(points))
    for group, _rows in faces_from_pairs(mesh, pairs):
        shapes, vectors = group.quadrature(points)
        entering = flux(temperature[group.nodes] @ shapes.T, share) * np.linalg.norm(vectors, axis=2)
        np.add.at(heat, group.nodes, entering @ shapes)
    return heat


def attach_heat_flows(
    result: dict[str, Any], steps: list[Any], basis_steps: int, parts: list[DeckPart],
    supports: list[StepFragment], loads: list[StepFragment], held: dict[str, np.ndarray],
) -> None:
    """Give the increments the heat flow of each fixed temperature in mW, positive into the part.

    *held* has the solver node numbers of the supports by their card name. In
    a steady step the loads grow, so only its end is a state of equilibrium.
    """
    supports = [support for support in supports if support.card_name in held]
    if not supports or any(part.kind != "solid" for part in parts):
        return
    node_ids = np.asarray(result["node_ids"])
    for snap in result["increments"]:
        number = int(snap.get("deck_step") or 1) - basis_steps
        entering, temperature = snap.get("reaction_heat_flux"), snap.get("temperature")
        if entering is None or temperature is None or not 1 <= number <= len(steps):
            continue
        step, covered = steps[number - 1], snap["step_share"]
        if step.steady_state and covered < 1.0:
            continue
        heat = np.array(entering, dtype=float)
        for load in loads:
            if load.active_in(step.name):
                share = load.share_at(covered * float(step.time_period), 1.0)
                for index, nodal_heat in load.nodal_heat.items():
                    rows = np.searchsorted(node_ids, np.arange(parts[index].node_count) + parts[index].node_start + 1)
                    heat[rows] -= nodal_heat(np.asarray(temperature)[rows], share)
        snap["heat_flows"] = result["heat_flows"] = [
            {"name": support.label, "power_mw": float(heat[np.searchsorted(node_ids, held[support.card_name])].sum())}
            for support in supports if support.active_in(step.name)]
