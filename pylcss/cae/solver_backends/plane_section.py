# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""2D models: a section in the XY plane that stands for a thin plate, a long body or a body of revolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PLANE_STRESS, PLANE_STRAIN, AXISYMMETRIC = "Plane Stress", "Plane Strain", "Axisymmetric"
PLANE_MODELS = (PLANE_STRESS, PLANE_STRAIN, AXISYMMETRIC)


@dataclass(frozen=True)
class PlaneSection:
    """How deep a 2D model is. An axisymmetric one turns about the Y axis, and all its loads count for 360°.

    CalculiX solves 2D elements as solids. In plane stress their thickness changes from node to node, and
    in a plate that is thick next to its elements the shear of that change holds a stress through the
    thickness. At a hole of 5 mm radius in a 20 mm plate it is 15% of the largest stress. So a thin slice
    is solved, with its share of the loads.
    """

    model: str
    thickness: float = 1.0
    solved_thickness: float = 1.0

    @property
    def is_axisymmetric(self) -> bool:
        return self.model == AXISYMMETRIC

    @property
    def force_share(self) -> float:
        """Share of the forces in the solver files. Those of a body of revolution count for the whole turn."""
        return 1.0 if self.is_axisymmetric else self.solved_thickness / self.thickness

    @property
    def mass_share(self) -> float:
        """Share of the mass and of the heat flow in the solver files, which are those of a wedge of 2°."""
        return 1.0 / 180.0 if self.is_axisymmetric else self.force_share

    def complete(self, result: dict[str, Any]) -> None:
        """Turn the forces, heat flows and modal masses of the solved slice into those of the whole model."""
        for snap in result["increments"]:
            for key, share in (("nodal_force", self.force_share), ("reaction_heat_flux", self.mass_share)):
                if snap.get(key) is not None:
                    snap[key] = np.asarray(snap[key], dtype=float) / share
        # X, Y and the turn about Z in a plane, the axis in a body of revolution. The rest cancels out or is held.
        moves = np.array((0, 1, 0, 0, 0, 0) if self.is_axisymmetric else (1, 1, 0, 0, 0, 1), dtype=float)
        for mode in result.get("eigenvalues") or ():
            for key, share in (("effective_mass", self.mass_share), ("participation", self.mass_share**0.5),
                               ("effective_mass_pct", 1.0)):
                if key in mode:
                    mode[key] = (moves * mode[key] / share).tolist()
        for key, share in (("modal_mass_totals", self.mass_share), ("modal_mass_fractions", 1.0)):
            if key in result:
                result[key] = (moves * result[key] / share).tolist()

    def depth(self, x: np.ndarray) -> np.ndarray:
        """Depth (mm) of the model at the coordinates *x*."""
        return 2.0 * np.pi * np.abs(x) if self.is_axisymmetric else np.full_like(x, self.thickness)

    def edge_quadrature(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shape values ``(Q, k)`` and weighted area vectors ``(F, Q, 3)`` of the faces behind ``(F, k, 3)`` edges."""
        sites, weights = np.polynomial.legendre.leggauss(3)
        if xyz.shape[1] == 3:
            values = np.column_stack((sites * (sites - 1) / 2, sites * (sites + 1) / 2, 1 - sites**2))
            slopes = np.column_stack((sites - 0.5, sites + 0.5, -2 * sites))
        else:
            values = np.column_stack((1 - sites, 1 + sites)) / 2
            slopes = np.full((3, 2), 0.5) * (-1, 1)
        tangents = np.einsum("qk,fkc->fqc", slopes, xyz) * weights[None, :, None]
        normals = np.stack((tangents[:, :, 1], -tangents[:, :, 0], np.zeros(tangents.shape[:2])), axis=2)
        return values, normals * self.depth(xyz[:, :, 0] @ values.T)[:, :, None]


def plane_section(mesh: Any) -> PlaneSection | None:
    """The section of a 2D model; nothing for solids, shells and beams."""
    model = str(getattr(mesh, "model_space", "") or "")
    if model not in PLANE_MODELS:
        return None
    thickness = float(getattr(mesh, "plane_thickness", 1.0))
    return PlaneSection(model, thickness, float(getattr(mesh, "solved_thickness", thickness)))


__all__ = ["AXISYMMETRIC", "PLANE_MODELS", "PLANE_STRAIN", "PLANE_STRESS", "PlaneSection", "plane_section"]
