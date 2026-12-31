# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Separate bodies in a density field."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components


# A larger piece without supports and loads is a sign of a design that has not converged, and stays visible.
LARGEST_LOOSE_PIECE = 0.05


def loose_pieces(density: np.ndarray, needed: np.ndarray) -> np.ndarray | None:
    """The voxels around small pieces that touch none of the *needed* voxels, or None if there are none.

    A thin member that the optimization gave up can leave them behind. They carry no load.
    """
    solid = np.asarray(density) >= 0.5
    labels, count = ndimage.label(solid)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    small = sizes <= LARGEST_LOOSE_PIECE * np.count_nonzero(solid)
    small[0] = False
    small[np.unique(labels[needed & solid])] = False
    loose = small[labels]
    if not loose.any():
        return None
    # The grey voxels between a loose piece and the design go to the closer one.
    return ndimage.distance_transform_edt(~loose) < ndimage.distance_transform_edt(~(solid & ~loose))


def material_body_sizes(density: np.ndarray, cutoff: float, part: np.ndarray | None = None,
                        non_design: np.ndarray | None = None) -> list[int]:
    """Number of voxels of every separate body, largest first, without specks.

    *non_design* marks voxels of non-design CAD layers. The recovered part contains those layers
    themselves, so a thin ring whose voxels meet only at edges is still one body.
    """
    solid = np.asarray(density, dtype=float) >= float(cutoff)
    if part is not None:
        solid &= part
    count = int(np.count_nonzero(solid))
    if count == 0:
        return []
    # Voxels that touch only at a corner or an edge do not carry load between them.
    labels, bodies = ndimage.label(solid, structure=ndimage.generate_binary_structure(3, 1))
    if non_design is not None and bodies > 1:
        kept = solid & non_design
        layers, layer_count = ndimage.label(kept, structure=ndimage.generate_binary_structure(3, 3))
        links = sparse.coo_matrix(
            (np.ones(int(np.count_nonzero(kept))), (labels[kept] - 1, bodies + layers[kept] - 1)),
            shape=(bodies + layer_count,) * 2)
        _, merged = connected_components(links, directed=False)
        labels = np.where(solid, merged[labels - 1] + 1, 0)
    sizes = np.bincount(labels.ravel())[1:]
    smallest = max(3, int(np.ceil(0.002 * count)))
    return sorted((int(size) for size in sizes if size >= smallest), reverse=True)
