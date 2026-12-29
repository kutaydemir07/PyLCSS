# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The cards that the supports and loads of a study write into its CalculiX steps."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from pylcss.cae.solver_backends.calculix_supports import rotate_cloads_for_transforms


def parse_step_targets(raw: Any) -> tuple[str, ...]:
    """Step names a support or load is limited to; empty means every step.

    ``"Step-2"`` or ``"Step-1, Step-3"`` (comma or semicolon separated).
    """
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        parts = [str(item) for item in raw]
    else:
        parts = str(raw).replace(";", ",").split(",")
    names: list[str] = []
    for part in parts:
        name = part.strip()
        if name and name.casefold() not in {n.casefold() for n in names}:
            names.append(name)
    return tuple(names)


@dataclass
class StepFragment:
    """The step-level cards of one support or load.

    A fragment is written in every step it is active in. From the second step
    on each step resets the previous boundary conditions and loads with
    ``OP=NEW`` and writes the active fragments again, so a fragment limited to
    some steps is removed from the others, as in PrePoMax.
    """

    label: str
    card_name: str  # Name of its cards in the deck.
    targets: tuple[str, ...] = ()
    condition: dict[str, Any] = field(default_factory=dict)  # The support or load itself.
    part: int | None = None  # Its part; None for a load on every part.
    # Loads: for each shell or beam part the nodal forces and moments ``(nodes, 6)`` at given node positions.
    on_sections: dict[int, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)
    # Heat loads: for each part the heat that enters at its nodes, from their temperatures and the share that acts.
    nodal_heat: dict[int, Callable[[np.ndarray, float], np.ndarray]] = field(default_factory=dict)
    boundary_lines: list[str] = field(default_factory=list)
    boundary_blocks: list[list[str]] = field(default_factory=list)
    cload_totals: dict[tuple[int, int], float] = field(default_factory=dict)
    cload_blocks: list[list[str]] = field(default_factory=list)
    dload_lines: list[str] = field(default_factory=list)
    dload_blocks: list[list[str]] = field(default_factory=list)
    thermal_blocks: list[list[str]] = field(default_factory=list)
    submodel_bcs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def amplitude(self) -> str | None:
        """Name of the ``*AMPLITUDE`` card of a load or support that follows a time curve."""
        return self.card_name if self.condition.get("time_curve") else None

    def share_at(self, time: float, ramp: float) -> float:
        """Share of the load that acts at a time of the step; without a curve it is *ramp*."""
        points = self.condition.get("time_curve")
        return float(np.interp(time, *zip(*points))) if points else ramp

    @property
    def phase(self) -> float:
        """Phase angle in degrees of a harmonic load."""
        return float(self.condition.get("phase_deg") or 0.0)

    def active_in(self, step_name: str) -> bool:
        return not self.targets or step_name.casefold() in {t.casefold() for t in self.targets}

    def add_dload(self, lines: list[str]) -> None:
        if self.amplitude:
            self.dload_blocks.append([f"*DLOAD, AMPLITUDE={self.amplitude}", *lines])
        else:
            self.dload_lines.extend(lines)

    def add_forces(self, vectors: dict[int, np.ndarray]) -> None:
        """Forces, and moments after them, at node numbers of the model."""
        values = {(node, axis): float(value) for node, vector in vectors.items()
                  for axis, value in enumerate(vector, start=1) if abs(value) > 1e-15}
        if not self.amplitude and not self.phase:
            for key, value in values.items():
                self.cload_totals[key] = self.cload_totals.get(key, 0.0) + value
            return
        # The real part of a load with a phase angle, and its imaginary part as load case 2.
        header, angle = "*CLOAD" + (f", AMPLITUDE={self.amplitude}" if self.amplitude else ""), math.radians(self.phase)
        for card, scale in ((header, math.cos(angle)), (header + ", LOAD CASE=2", math.sin(angle))):
            lines = [f"{node}, {axis}, {value * scale:.12g}" for (node, axis), value in values.items()
                     if abs(value * scale) > 1e-15]
            if lines:
                self.cload_blocks.append([card, *lines])


def assemble_step_fragments(
    fragments: list[StepFragment],
    node_transforms: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Merge fragments into the card lists of one ``AnalysisStepSpec``.

    Concentrated loads of several fragments on one node and DOF are summed
    into one ``*CLOAD`` line, as CalculiX replaces rather than adds them.
    """
    cload_totals: dict[tuple[int, int], float] = {}
    merged: dict[str, Any] = {
        "boundary_lines": [],
        "boundary_blocks": [],
        "cload_blocks": [],
        "dload_lines": [],
        "dload_blocks": [],
        "thermal_blocks": [],
        "submodel_bcs": [],
    }
    for frag in fragments:
        merged["boundary_lines"].extend(frag.boundary_lines)
        merged["boundary_blocks"].extend(frag.boundary_blocks)
        merged["cload_blocks"].extend(frag.cload_blocks)
        merged["dload_lines"].extend(frag.dload_lines)
        merged["dload_blocks"].extend(frag.dload_blocks)
        merged["thermal_blocks"].extend(frag.thermal_blocks)
        merged["submodel_bcs"].extend(frag.submodel_bcs)
        for key, value in frag.cload_totals.items():
            cload_totals[key] = cload_totals.get(key, 0.0) + float(value)
    rotate_cloads_for_transforms(cload_totals, node_transforms)
    merged["cload_lines"] = [
        f"{nid}, {dof}, {val:.12g}"
        for (nid, dof), val in sorted(cload_totals.items())
        if abs(val) > 1e-15
    ]
    return merged


def thermal_reset_keywords(fragments: list[StepFragment]) -> list[str]:
    """Thermal load keywords used by any fragment, for the ``OP=NEW`` resets."""
    keywords: list[str] = []
    for frag in fragments:
        for block in frag.thermal_blocks:
            if not block:
                continue
            keyword = str(block[0]).split(",")[0].strip().upper()
            if keyword.startswith("*") and keyword not in keywords:
                keywords.append(keyword)
    return keywords
