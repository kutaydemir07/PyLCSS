# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Cross-sections of beams and trusses: constants, stresses under section forces, and shape.

The axes of a section are ``y`` along its width and ``z`` along its height,
with the origin at the centroid. Section forces are ``N, Vy, Vz, T, My, Mz``:
the axial stress is ``N/A + My z/Iy - Mz y/Iz``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math
from typing import Any

import numpy as np

# Points around a round section: the bending stress between two of them is at most 0.2 % larger.
_ROUND_POINTS = 48


def _round_ring(radius: float) -> np.ndarray:
    angle = np.arange(_ROUND_POINTS) * 2.0 * np.pi / _ROUND_POINTS
    return radius * np.stack((np.cos(angle), np.sin(angle)), axis=1)


def _rectangle_ring(width: float, height: float) -> np.ndarray:
    """Corners and middles of the sides, counter-clockwise."""
    unit = np.array([(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)], dtype=float)
    return 0.5 * unit * (width, height)


@dataclass(frozen=True)
class BeamSection:
    """One cross-section. Its *profile* and sizes are those of ``BeamSectionSettings.section_payload``."""

    profile: str
    width: float = 0.0
    height: float = 0.0
    radius: float = 0.0
    wall: float = 0.0

    @classmethod
    def from_payload(cls, section: dict[str, Any]) -> BeamSection:
        profile = section["profile"]
        if profile == "General":  # A truss, which only uses the area.
            side = math.sqrt(section["area"])
            return cls("Rect", width=side, height=side)
        if profile == "Circ":
            return cls("Circ", radius=section["radius"], wall=section["radius"])
        return cls(profile, section.get("width", 0.0), section.get("height", 0.0),
                   section.get("radius", 0.0), section.get("wall_thickness", 0.0))

    @property
    def is_round(self) -> bool:
        return self.profile in ("Circ", "Pipe")

    @cached_property
    def _inner(self) -> tuple[float, float]:
        """Width and height of the hole of a box."""
        return (self.width - 2.0 * self.wall, self.height - 2.0 * self.wall) if self.profile == "Box" else (0.0, 0.0)

    @cached_property
    def area(self) -> float:
        if self.is_round:
            return math.pi * (self.radius**2 - (self.radius - self.wall) ** 2)
        return self.width * self.height - self._inner[0] * self._inner[1]

    @cached_property
    def second_moments(self) -> tuple[float, float]:
        """``Iy`` and ``Iz``, the integrals of z² and y² over the section."""
        if self.is_round:
            inertia = math.pi / 4.0 * (self.radius**4 - (self.radius - self.wall) ** 4)
            return inertia, inertia
        (width, height), (inner_width, inner_height) = (self.width, self.height), self._inner
        return ((width * height**3 - inner_width * inner_height**3) / 12.0,
                (height * width**3 - inner_height * inner_width**3) / 12.0)

    @cached_property
    def torsion_constant(self) -> float:
        """Saint-Venant torsion constant (Timoshenko and Goodier, chapter 10; Bredt for a box)."""
        if self.is_round:
            return sum(self.second_moments)
        if self.profile == "Box":
            width, height = self.width - self.wall, self.height - self.wall
            return 2.0 * self.wall * (width * height) ** 2 / (width + height)
        long, short = max(self.width, self.height), min(self.width, self.height)
        odd = np.arange(1, 40, 2)
        series = np.sum(np.tanh(odd * np.pi * long / (2.0 * short)) / odd**5)
        return long * short**3 / 3.0 * (1.0 - 192.0 * short / (np.pi**5 * long) * series)

    @cached_property
    def equivalent_rectangle(self) -> tuple[float, float, float]:
        """Width, height and density of the rectangle that stands for the section in CalculiX.

        CalculiX (2.23) computes a rectangular beam with one 20-node brick,
        whose section forces are exact. Its own pipes and boxes give wrong
        stresses near a loaded node, and its boxes lose up to 10 % of their
        second moments. So every section becomes a rectangle with the same
        ratios of second moments to area; the last value is the area of the
        section over that of the rectangle, which scales the moduli and the
        mass density.
        """
        around_y, around_z = self.second_moments
        width, height = math.sqrt(12.0 * around_z / self.area), math.sqrt(12.0 * around_y / self.area)
        return width, height, self.area / (width * height)

    @cached_property
    def shear_reduction(self) -> float:
        """Factor on the two shear moduli along the beam that gives CalculiX the torsion constant.

        Of the warping of a section the brick only holds the part y z, so its
        torsion stiffness is Ip - (Iz - Iy)²/Ip: 19 % too high for a square and
        33 % for a square box. The transverse shear also gets the factor, which
        is near the shear coefficient 5/6 that the constant shear of the brick
        lacks.
        """
        around_y, around_z = self.second_moments
        polar = around_y + around_z
        return self.torsion_constant / (polar - (around_z - around_y) ** 2 / polar)

    @cached_property
    def solver_sizes(self) -> tuple[str, list[float]]:
        """CalculiX section name and sizes of the section itself, for a material that yields.

        A circle is written as a pipe without a hole, whose integration points
        hold its second moment; the points of ``CIRC`` lose a tenth of it.
        """
        if self.is_round:
            return "PIPE", [self.radius, self.wall]
        if self.profile == "Rect":
            return "RECT", [self.width, self.height]
        return "BOX", [self.width, self.height, *[self.wall] * 4]

    @cached_property
    def points(self) -> np.ndarray:
        """``(points, 2)`` of the section shown with its stresses; see :attr:`facets`."""
        if self.is_round:
            inner = np.zeros((1, 2)) if self.profile == "Circ" else _round_ring(self.radius - self.wall)
            return np.concatenate((_round_ring(self.radius), inner))
        inner = np.zeros((1, 2)) if self.profile == "Rect" else _rectangle_ring(*self._inner)
        return np.concatenate((_rectangle_ring(self.width, self.height), inner))

    @cached_property
    def facets(self) -> np.ndarray:
        """Triangles or quadrilaterals of :attr:`points` that fill the section."""
        if self.profile == "Rect":
            return np.array([(0, 1, 8, 7), (1, 2, 3, 8), (8, 3, 4, 5), (7, 8, 5, 6)])
        count = _ROUND_POINTS if self.is_round else 8
        here = np.arange(count)
        beyond = np.roll(here, -1)
        if self.profile == "Circ":
            return np.stack((here, beyond, np.full(count, count)), axis=1)
        return np.stack((here, beyond, beyond + count, here + count), axis=1)

    @cached_property
    def unit_stress(self) -> np.ndarray:
        """``(points, 3, 6)``: the stresses xx, xy, xz at :attr:`points` per unit of each section force."""
        y, z = self.points.T
        around_y, around_z = self.second_moments
        stress = np.zeros((len(self.points), 3, 6))
        stress[:, 0, 0] = 1.0 / self.area
        stress[:, 0, 4] = z / around_y
        stress[:, 0, 5] = -y / around_z
        shear = self._round_shear if self.is_round else self._box_shear if self.profile == "Box" else self._rectangle_shear
        stress[:, 1:, 1:4] = shear(y, z)
        return stress

    def _round_shear(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Shear flow along the wall, V Q / (I b); 4/3 V/A at the middle of a solid circle."""
        outer, inner = self.radius, self.radius - self.wall
        stress = np.zeros((len(y), 2, 3))
        distance = np.maximum(np.hypot(y, z), 1e-30)
        around, up = -z / distance, y / distance  # Direction along the wall.
        largest = 4.0 / 3.0 * (outer**2 + outer * inner + inner**2) / (outer**2 + inner**2) / self.area
        stress[:, 0, 0], stress[:, 1, 0] = largest * around * around, largest * around * up
        stress[:, 0, 1], stress[:, 1, 1] = largest * up * around, largest * up * up
        if self.profile == "Circ":
            stress[-1] = 0.0
            stress[-1, 0, 0] = stress[-1, 1, 1] = largest
        stress[:, 0, 2], stress[:, 1, 2] = -z / self.torsion_constant, y / self.torsion_constant
        return stress

    def _box_shear(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Shear flow of a thin-walled box along the middle lines of its walls."""
        width, height, wall = self.width - self.wall, self.height - self.wall, self.wall
        around_y, around_z = self.second_moments
        stress = np.zeros((len(y), 2, 3))
        # Every ring has its corners at the even and the middles of its sides at the odd points.
        upright = np.tile([0, 0, 0, 1, 0, 0, 0, 1], len(y) // 8).astype(bool)  # y = +-b/2, z = 0
        level = np.tile([0, 1, 0, 0, 0, 1, 0, 0], len(y) // 8).astype(bool)  # z = +-h/2, y = 0
        corner = ~(upright | level)
        flow = width * height / 4.0  # First moment of half a flange, over the wall thickness.
        stress[upright, 1, 1] = (flow + height**2 / 8.0) / around_y
        stress[level, 0, 0] = (flow + width**2 / 8.0) / around_z
        # Both walls carry the flow at a corner; half of each keeps its size along the wall.
        stress[corner, 1, 1] = flow / around_y
        stress[corner, 0, 0] = flow / around_z
        torsion = 1.0 / (2.0 * width * height * wall)
        stress[upright, 1, 2] = np.sign(y[upright]) * torsion
        stress[level, 0, 2] = -np.sign(z[level]) * torsion
        stress[corner, 1, 2] = np.sign(y[corner]) * torsion
        return stress

    def _rectangle_shear(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        stress = np.zeros((len(y), 2, 3))
        stress[:, 0, 0] = 1.5 / self.area * (1.0 - (2.0 * y / self.width) ** 2)
        stress[:, 1, 1] = 1.5 / self.area * (1.0 - (2.0 * z / self.height) ** 2)
        if self.width <= self.height:
            stress[:, 1, 2], across = _rectangle_torsion(self.width, self.height, y, z)
            stress[:, 0, 2] = -across
        else:
            along, stress[:, 1, 2] = _rectangle_torsion(self.height, self.width, z, y)
            stress[:, 0, 2] = -along
        stress[:, :, 2] /= self.torsion_constant
        return stress


def _rectangle_torsion(short: float, long: float, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shear along the long side and the short side of a twisted rectangle, for G times twist = 1.

    *s* and *t* are the coordinates along the short and the long side
    (Timoshenko and Goodier, Theory of Elasticity, article 109).
    """
    odd = np.arange(1, 200, 2)[:, None]
    sign = np.where(odd % 4 == 1, 1.0, -1.0) / odd**2
    rate = odd * np.pi / short
    # cosh(rate t) / cosh(rate long/2) and the same with sinh, without overflow.
    decay = np.exp(rate * (np.abs(t) - long / 2.0)) / (1.0 + np.exp(-rate * long))
    mirror = np.exp(-2.0 * rate * np.abs(t))
    scale = 8.0 * short / np.pi**2
    along_long = 2.0 * s - scale * np.sum(sign * np.sin(rate * s) * decay * (1.0 + mirror), axis=0)
    along_short = scale * np.sum(sign * np.cos(rate * s) * decay * (1.0 - mirror), axis=0) * np.sign(t)
    ends = np.isclose(np.abs(t), long / 2.0)
    return np.where(ends, 0.0, along_long), np.where(np.isclose(np.abs(s), short / 2.0), 0.0, along_short)


__all__ = ["BeamSection"]
