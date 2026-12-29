# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Reduce and remesh triangle surfaces without changing their topology."""

from .decimation import decimate_surface
from .remeshing import remesh_surface

__all__ = ["decimate_surface", "remesh_surface"]
