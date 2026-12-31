# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The lightest design that keeps a stress and a displacement limit.

The optimizer makes the stiffest shape of a given volume. Once this shape is sharp, its stress and displacement are
compared with their limits after every iteration, and the volume shrinks or grows a little. The run ends at the
smallest volume whose stiffest shape keeps the limits. Lin and Sheu change the volume limit in a similar way, "Adaptive
volume constraint algorithm for stress limit-based topology optimization", Computer-Aided Design 41, 2009.

The other way is a stress limit inside the optimizer, as in a minimum-mass topology study. It needs the derivative of
the stress and GCMMA. For a cantilever of 40 x 12 x 20 voxels it took 2.5 times as long and ended 20 % heavier.

The volume has to wait for the sharp shape. The stress of a grey design says little: with changes from the start, the
volume of the same cantilever swung below the right one, the shape lost members that did not come back, and the result
had 80 % more material. With changes at the end, starts with 12, 20 and 40 % material all end between 8.8 and 9.5 %.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, label

# Material at the start, as a share of the part. The search removes or adds the rest.
FIRST_VOLUME = 0.3
# Iterations with the sharpest projection before the first change
SHARP_ITERATIONS = 3
# Largest change of the volume per iteration, at first and at the end of the search
LARGEST_STEP, SMALLEST_STEP = 0.03, 0.004
# Change of the volume for a small excess of a limit. The stress is about proportional to 1 / volume.
GAIN = 0.5
# Between these shares of the limits the volume stays as it is.
LOWEST_USE, HIGHEST_USE = 0.95, 1.0
# A voxel mesh has single high stresses at its steps. The mean of this share of the material does not follow them.
HIGHEST_STRESSED_SHARE = 0.001
FEWEST_STRESSED_VOXELS = 8
# The stress has no limit at the edge of a support, so these layers of voxels around it do not count.
LAYERS_AT_SUPPORTS = 2
# With the smallest steps, the search ends after this many iterations. A thin design can keep switching between
# two shapes, and the lightest one that kept the limits is taken.
MOST_SMALL_STEPS = 40


@dataclass(frozen=True)
class DesignLimits:
    """The largest von Mises stress in MPa and the largest displacement in mm. Zero is no limit."""

    stress: float = 0.0
    displacement: float = 0.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and value >= 0.0 for value in (self.stress, self.displacement)):
            raise ValueError("The stress and displacement limits must be finite and not negative.")
        if not (self.stress or self.displacement):
            raise ValueError("The lightest design needs a stress or a displacement limit.")

    def use(self, stress: float, displacement: float) -> float:
        """The larger share of the two limits that a design takes up."""
        return max(stress / self.stress if self.stress else 0.0,
                   displacement / self.displacement if self.displacement else 0.0)

    def scaled(self, stress: float, displacement: float) -> DesignLimits:
        return replace(self, stress=self.stress * stress, displacement=self.displacement * displacement)


def least_volume(net: Any) -> float:
    """Below this share of the part there is hardly more than the material that has to stay."""
    return min(1.0, 1.02 * net.least_fraction + 0.01)


def _at_centres(nodal: np.ndarray, skip: int | None = None) -> np.ndarray:
    """Mean of the corner values over the axes of the voxels except *skip*."""
    for axis in range(3):
        if axis != skip:
            first, last = (np.take(nodal, range(start, nodal.shape[axis] + start - 1), axis) for start in (0, 1))
            nodal = 0.5 * (first + last)
    return nodal


def von_mises_at_centres(displacement: np.ndarray, edges: tuple[float, float, float], stiffness: float,
                         poisson: float) -> np.ndarray:
    """The stress of solid material [ix, iy, iz] for nodal displacements [ix, iy, iz, component]."""
    # gradient[i][j] is the derivative of the displacement i along the axis j.
    gradient = [[_at_centres(np.diff(displacement[..., i], axis=j), skip=j) / edges[j] for j in range(3)] for i in range(3)]
    shear = stiffness / (2.0 * (1.0 + poisson))
    e = [gradient[i][i] for i in range(3)]
    mean = (e[0] + e[1] + e[2]) / 3.0
    normal = sum((2.0 * shear * (value - mean)) ** 2 for value in e)
    sheared = sum((shear * (gradient[i][j] + gradient[j][i])) ** 2 for i, j in ((0, 1), (1, 2), (0, 2)))
    return np.sqrt(1.5 * normal + 3.0 * sheared)


def voxels_with_conditions(domain: Any, cases: list[Any], fixed: np.ndarray) -> list[np.ndarray]:
    """The voxels that touch a supported node, followed by those that touch a loaded node of each case."""
    held = np.zeros(3 * domain.nnodes, dtype=bool)
    held[fixed] = True
    return [_at_centres(dofs.reshape(-1, 3).any(axis=1)[domain.nodes].astype(float)) > 0.0
            for dofs in (held, *(np.asarray(case.force).ravel() != 0.0 for case in cases))]


class SizeControl:
    """Moves the volume limit of a run until its design just keeps the limits, or to the *target* if there is one."""

    def __init__(self, limits: DesignLimits, problem: Any, domain: Any, region: Any, net: Any,
                 cases: list[Any], fixed: np.ndarray) -> None:
        self.limits, self.problem, self.domain, self.net = limits, problem, domain, net
        self.part = region.part[domain.elements]
        # The optimization cannot change the preserved material, so its stress does not set the volume.
        self.designed = self.part if problem.passive_solid_mask is None else self.part & ~problem.passive_solid_mask
        self.held, *self.loaded = voxels_with_conditions(domain, cases, fixed)
        self.near_support = binary_dilation(self.held, iterations=LAYERS_AT_SUPPORTS - 1) if LAYERS_AT_SUPPORTS > 1 else self.held
        self.smallest = least_volume(net)
        self.step = LARGEST_STEP
        self._direction = self._sharp = self._small_steps = 0
        self._uses: deque[float] = deque(maxlen=3)
        self.stress = self.displacement = self.use = math.nan
        self.connected = True
        self.target: float | None = None

    @property
    def volume(self) -> float:
        return self.net.volume_module.limit

    @property
    def at_smallest(self) -> bool:
        return self.volume <= self.smallest * (1.0 + 1e-9)

    def measure(self) -> None:
        """Compare the present design with its limits."""
        solid = self.part & (np.asarray(self.net.projected.state)[self.domain.elements] >= 0.5)
        bodies, _count = label(solid)
        carrying = np.unique(bodies[self.held & solid])
        self.connected = bool(np.any(solid)) and all(
            np.isin(bodies[loaded & solid], carrying).all() for loaded in self.loaded)
        judged = solid & self.designed & ~self.near_support
        if not judged.any():
            judged = solid
        count = max(FEWEST_STRESSED_VOXELS, int(HIGHEST_STRESSED_SHARE * np.count_nonzero(judged)))
        self.stress = self.displacement = 0.0
        for signal in self.net.displacements:
            moved = np.asarray(signal.state, dtype=float).reshape(-1, 3)[self.domain.nodes]
            stress = von_mises_at_centres(moved, self.problem.edges, self.problem.E0, self.problem.nu)[judged]
            if stress.size:
                self.stress = max(self.stress, float(np.mean(np.partition(stress, -min(count, stress.size))[-count:])))
            size = np.sqrt(sum(_at_centres(moved[..., axis]) ** 2 for axis in range(3)))[solid]
            self.displacement = max(self.displacement, float(size.max(initial=0.0)))
        self.use = self.limits.use(self.stress, self.displacement)

    def settled(self) -> bool:
        """Whether the design keeps the limits and could not be much lighter, or has its target volume."""
        if self.target is not None:
            return self.volume == self.target
        return self.connected and self.use <= 1.02 and (self.use >= 0.92 or self.at_smallest or self.step <= SMALLEST_STEP)

    def exhausted(self) -> bool:
        """Whether more iterations would only go back and forth."""
        return self._small_steps > MOST_SMALL_STEPS

    def impossible(self) -> bool:
        """Whether even the full design space exceeds the limits."""
        return self.volume >= 1.0 - 1e-9 and self.use > 1.02

    def adjust(self) -> bool:
        """Change the volume limit for the next iteration of a sharp design; return whether it changed."""
        if self.target is not None:
            before = self.volume
            self.net.volume_module.limit = float(np.clip(
                self.target, before * math.exp(-LARGEST_STEP), before * math.exp(LARGEST_STEP)))
            return self.volume != before
        self._uses.append(self.use)
        self._sharp += 1
        self._small_steps += self.step <= SMALLEST_STEP
        if self._sharp <= SHARP_ITERATIONS:
            return False
        use = float(np.exp(np.mean(np.log(np.maximum(self._uses, 1e-6)))))
        if not self.connected:
            use = max(use, 1.2)  # a design without a load path has no stress, but it has too little material
        if LOWEST_USE <= use <= HIGHEST_USE:
            return False
        direction = 1 if use > 1.0 else -1
        if direction == -self._direction:
            # The volume has passed the right one, so it comes back in smaller steps.
            self.step = max(0.7 * self.step, SMALLEST_STEP)
        self._direction = direction
        middle = math.sqrt(LOWEST_USE * HIGHEST_USE)
        change = float(np.clip(GAIN * math.log(use / middle), -self.step, self.step))
        before = self.volume
        self.net.volume_module.limit = float(np.clip(before * math.exp(change), self.smallest, 1.0))
        return self.volume != before
