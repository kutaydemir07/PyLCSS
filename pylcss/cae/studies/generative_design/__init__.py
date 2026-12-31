# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Generative design: many optimized designs of one part, for several materials and manufacturing methods.

``settings`` holds what the user enters, ``bodies`` puts the design space together, ``methods`` and ``plan`` make the
list of designs, ``job`` calculates one of them, ``exploration`` runs the list, and ``comparison`` compares the results.
"""

from .settings import GenerativeSettings

__all__ = ["GenerativeSettings"]
