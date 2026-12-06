# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Engineering-analysis components shared by the CAE studies.

Package structure:
    ``topology_optimization``   topology studies and shape recovery
    ``freecad_bridge``          FreeCAD document synchronization

Studies themselves (FEA, crash, topology optimization, lattice infill) are
defined and run by :mod:`pylcss.cae.studies`.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pylcss")
except PackageNotFoundError:  # Source tree without installed package metadata.
    __version__ = "0+unknown"

__author__ = "Kutay Demir"

__all__: list[str] = []
