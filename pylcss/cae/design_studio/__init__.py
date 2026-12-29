# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Topology optimization and the connection to FreeCAD, used by the CAE studies.

Package structure:
    ``topology_optimization``   topology studies and shape recovery
    ``freecad_bridge``          FreeCAD document synchronization

The studies themselves are in :mod:`pylcss.cae.studies`.
"""

from __future__ import annotations

from pylcss import __version__

__author__ = "Kutay Demir"

__all__: list[str] = []
