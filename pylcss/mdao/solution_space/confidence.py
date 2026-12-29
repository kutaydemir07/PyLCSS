# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What a test with random designs says about the true share of good designs."""

from __future__ import annotations

import math

from scipy.stats import beta, binom


def good_fraction_lower_bound(good: int, count: int, confidence: float) -> float:
    """Return the share that is exceeded with the given confidence.

    This is a quantile of the Beta posterior with a uniform prior, equation (15) of
    Zimmermann and von Hoessle, https://doi.org/10.1002/nme.4450.
    """
    if not 0 <= good <= count:
        raise ValueError(f"{good} good designs of {count} are impossible.")
    if count == 0:
        return 0.0
    return float(beta.ppf(1.0 - confidence, good + 1, count - good + 1))


def smallest_test(target: float, confidence: float) -> int:
    """Return how many designs a test needs that is passed if all of them are good."""
    return max(1, math.ceil(math.log1p(-confidence) / math.log(target)) - 1)


def attempt_level(confidence: float, attempt: int) -> float:
    """Return the confidence of one of several attempts, counted from 1.

    Attempt ``k`` may err with probability ``(1 - confidence) / 2**k``, so that all
    attempts together stay below ``1 - confidence`` (Bonferroni).
    """
    return 1.0 - (1.0 - confidence) / 2**attempt


def allowed_bad_share(
    count: int, target: float, confidence: float, chance: float
) -> float:
    """Return the share of bad designs with which a test is passed at that chance."""
    failures = 0
    while (
        good_fraction_lower_bound(count - failures - 1, count, confidence) >= target
    ):
        failures += 1
    lower, upper = 0.0, 1.0 - target
    for _ in range(30):
        middle = 0.5 * (lower + upper)
        if binom.cdf(failures, count, middle) >= chance:
            lower = middle
        else:
            upper = middle
    return lower


__all__ = [
    "allowed_bad_share",
    "attempt_level",
    "good_fraction_lower_bound",
    "smallest_test",
]
