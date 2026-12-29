# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The error that the element size leaves in a result, from the values on three or more meshes.

Richardson extrapolation with the observed order of convergence (P. J. Roache, J. Fluids Eng. 116,
1994, 405). The order follows from meshes of any size ratio (I. B. Celik et al., J. Fluids Eng.
130, 2008, 078001). The error has the safety factor of Oberkampf and Roy, which covered the true
error in 96% of the cases of T. S. Phillips and C. J. Roy (J. Fluids Eng. 136, 2014, 121401).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from scipy.optimize import brentq

# The stress of quadratic elements converges with the second order. A higher observed order is
# often a coincidence of unstructured meshes and would make the error look too small.
_LARGEST_ORDER = 2.0
# Below it the extrapolation goes far away from the values.
_SMALLEST_ORDER = 0.5
_SAFETY, _SAFETY_OTHER_ORDER = 1.25, 3.0  # with an observed order within 10% of the second, and otherwise
# Smaller changes are noise of an unstructured mesh and say nothing about a trend.
_NOISE = 0.01


@dataclass(frozen=True)
class MeshError:
    """What the values on several meshes, from the coarsest to the finest, say about their error."""

    # "open": fewer than three meshes. "settled": the changes are noise. "oscillating": up and down.
    # "slow": the changes shrink too slowly for an extrapolation. "growing": they do not shrink.
    state: str
    errors: tuple[float, ...] | None = None  # of each mesh, as a share of the value
    limit: float | None = None  # extrapolated to an element size of zero
    order: float | None = None  # as observed
    safety: float | None = None  # factor on the distance to the limit


def mesh_error(sizes: Sequence[float], values: Sequence[float], scale: float | None = None) -> MeshError:
    """The error of each value. *sizes* fall; *scale* replaces the value as the reference of the shares.

    Where the changes shrink, the error is the distance to the extrapolated value and the uncertainty
    of that value. Where they are noise or change their sign, it is the spread of the last three values.
    """
    if len(values) < 3:
        return MeshError("open")
    last_three = values[-3:]
    before, last = last_three[1] - last_three[0], last_three[2] - last_three[1]
    reference = scale or max(abs(value) for value in last_three)
    if not reference or before == last == 0.0:
        return MeshError("settled", (0.0,) * len(values))
    ratio_before, ratio = sizes[-3] / sizes[-2], sizes[-2] / sizes[-1]
    order = _observed_order(before / last, ratio_before, ratio) if last and min(ratio_before, ratio) > 1.0 else None
    if order is not None and order >= _SMALLEST_ORDER:
        counted = min(order, _LARGEST_ORDER)
        limit = values[-1] + last / (ratio**counted - 1.0)
        share = scale or abs(limit) or reference
        safety = _SAFETY if abs(order / _LARGEST_ORDER - 1.0) <= 0.1 else _SAFETY_OTHER_ORDER
        uncertain = (safety - 1.0) * abs(values[-1] - limit)
        errors = tuple((abs(value - limit) + uncertain) / share for value in values)
        return MeshError("converging", errors, limit, order, safety)
    spread = tuple(max(abs(value - other) for other in last_three) / reference for value in values)
    if max(abs(before), abs(last)) <= _NOISE * reference:
        return MeshError("settled", spread)
    if before * last <= 0.0:
        return MeshError("oscillating", spread)
    return MeshError("slow" if order is not None and order > 0.0 else "growing", order=order)


def _observed_order(change_ratio: float, ratio_before: float, ratio: float) -> float | None:
    """The order *p* of an error C·h^p; not above zero when the changes do not shrink, None for a change of sign."""
    if change_ratio <= 0.0:
        return None

    def excess(order: float) -> float:
        return order * math.log(ratio) + math.log(
            math.expm1(order * math.log(ratio_before)) / math.expm1(order * math.log(ratio))) - math.log(change_ratio)

    low, high = 1e-6, 20.0
    if excess(low) >= 0.0:
        return 0.0
    return high if excess(high) <= 0.0 else float(brentq(excess, low, high))


__all__ = ["MeshError", "mesh_error"]
