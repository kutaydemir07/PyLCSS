# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Viewer quad layout of a reconstructed CAD surface, bound to its source mesh."""
from __future__ import annotations

import hashlib

import numpy as np

from .cad_mesh_repair import _extract_amrto_design_mesh, _extract_recovered_mesh


def geometry_fingerprint(vertices, faces):
    digest = hashlib.sha256()
    digest.update(np.asarray(vertices, dtype='<f8').tobytes())
    digest.update(np.asarray(faces, dtype='<i8').tobytes())
    return digest.hexdigest()


def cached_surface_layout(payload, *, requested_settings=None):
    if not isinstance(payload, dict):
        return None
    recovered = _extract_recovered_mesh(payload)
    cache = payload.get('surface_layout')
    if cache is None and isinstance(payload.get('recovered_shape'), dict):
        cache = payload['recovered_shape'].get('surface_layout')
    if recovered is None or not isinstance(cache, dict):
        return None
    if cache.get('source_geometry_sha256') != geometry_fingerprint(*recovered):
        return None
    try:
        design = _extract_amrto_design_mesh(payload, validate_geometry=False)
    except (ValueError, TypeError):
        return None
    if design is None or cache.get('design_geometry_sha256') != geometry_fingerprint(*design):
        return None
    if requested_settings is not None and cache.get('requested_settings') != requested_settings:
        return None
    try:
        vertices = np.asarray(cache.get('vertices'), dtype=float)
        quads = np.asarray(cache.get('quads'))
        groups = np.asarray(cache.get('group_ids'))
        source_groups = np.asarray(cache.get('source_group_ids'))
        count = int(cache.get('group_count', 0))
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                or quads.ndim != 2 or quads.shape[1] != 4 or not len(quads)
                or not np.issubdtype(quads.dtype, np.integer)
                or quads.min() < 0 or quads.max() >= len(vertices)
                or groups.shape != (len(quads),) or source_groups.shape != (len(recovered[1]),)
                or count < 1):
            return None
        for owners in (groups, source_groups):
            if not np.issubdtype(owners.dtype, np.integer) or owners.min() < 0 or owners.max() >= count:
                return None
    except (TypeError, ValueError, OverflowError):
        return None
    return cache
