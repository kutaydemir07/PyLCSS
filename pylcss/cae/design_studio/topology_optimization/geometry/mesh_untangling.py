# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Remove the few places where a coarsened surface crosses itself.

Coarsening can fold the thin edges of a lattice, where a wall is cut at a small angle. Collapsing the
short edges there, or a new patch of triangles, removes the fold.
"""
from __future__ import annotations

import numpy as np

from .self_intersection import crossing_faces

#: Reach of a repair around a crossing triangle, in lengths of the longest edge there.
_REACH = 3.0
_MOST_REPAIRS = 500
_LONGEST_LOOP = 40


def _collapsed(faces, keep: int, drop: int):
    """The triangles after ``drop`` has moved into ``keep``, or None if the surface would lose its form."""
    touching = np.any((faces == keep) | (faces == drop), axis=1)
    at_edge = np.any(faces == keep, axis=1) & np.any(faces == drop, axis=1)
    if np.count_nonzero(at_edge) != 2:
        return None
    around = [set(faces[np.any(faces == corner, axis=1)].ravel()) - {keep, drop} for corner in (keep, drop)]
    if len(around[0] & around[1]) != 2:
        return None
    changed = faces.copy()
    changed[changed == drop] = keep
    changed = changed[~at_edge]
    ring = np.sort(changed[touching[~at_edge]], axis=1)
    return changed if len(np.unique(ring, axis=0)) == len(ring) else None


def _boundary_loop(faces) -> list[int] | None:
    """Vertices around a patch of triangles in the direction of its edges, or None if there is no single loop."""
    directed = {(int(face[i]), int(face[(i + 1) % 3])) for face in faces for i in range(3)}
    following = {first: second for first, second in directed if (second, first) not in directed}
    if not following:
        return None
    loop = [next(iter(following))]
    while (corner := following.get(loop[-1])) not in (None, loop[0]) and len(loop) < len(following):
        loop.append(corner)
    return loop if corner == loop[0] and len(loop) == len(following) else None


def _refilled(points, faces, crossing):
    """Replace the triangles around the crossing by a fan, which also closes a tiny hole through the part."""
    removed = np.isin(faces, faces[crossing]).any(axis=1)
    loop = _boundary_loop(faces[removed])
    if loop is None or len(loop) > _LONGEST_LOOP:
        return None
    center = len(points)
    points = np.concatenate((points, points[loop].mean(axis=0, keepdims=True)))
    fans = [np.array([(center, loop[i - 1], loop[i]) for i in range(len(loop))])]
    for start in range(len(loop)):
        turned = loop[start:] + loop[:start]
        fans.append(np.array([(turned[0], *turned[i:i + 2]) for i in range(1, len(turned) - 1)]))
    for fan in fans:
        changed = np.concatenate((faces[~removed], fan))
        if not len(crossing_faces(points, changed)):
            return points, changed
    return None


def _repaired(points, faces, inner):
    """One local change after which fewer triangles cross, or else one that adds no crossing.

    Only vertices marked in ``inner`` may move, because the triangles around the others are not all here.
    Returns None if there is no such change.
    """
    crossing = crossing_faces(points, faces)
    at_crossing = np.isin(np.arange(len(points)), faces[crossing])
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    edges = edges[inner[edges].all(axis=1)]
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    fallback = None
    for first, second in edges[np.argsort(lengths)]:
        changed = _collapsed(faces, first, second)
        if changed is None:
            continue
        for place in (points[first], points[second], 0.5 * (points[first] + points[second])):
            moved = points.copy()
            moved[first] = place
            left = len(crossing_faces(moved, changed))
            if left < len(crossing):
                return moved, changed
            if fallback is None and left == len(crossing) and (at_crossing[first] or at_crossing[second]):
                fallback = moved, changed
    return (_refilled(points, faces, crossing) if inner[at_crossing].all() else None) or fallback


def _neighborhood(points, faces, crossing):
    """Vertices around the first crossing. The smaller of two crossing triangles can lie amid the larger one."""
    corners = points[faces[crossing]]
    low, high = corners.min(axis=1), corners.max(axis=1)
    meeting = corners[np.all((low <= high[0]) & (high >= low[0]), axis=1)]
    reach = _REACH * np.linalg.norm(meeting - np.roll(meeting, 1, axis=1), axis=2).max()
    return np.all(np.abs(points - corners[0].mean(axis=0)) < reach, axis=1)


def untangled(points, faces):
    """Return the closed surface without crossings; raises ValueError if they cannot be removed."""
    points, faces = np.array(points, dtype=float), np.array(faces, dtype=np.int64)
    crossing = crossing_faces(points, faces)
    for _ in range(_MOST_REPAIRS):
        if not len(crossing):
            return points, faces
        near = _neighborhood(points, faces, crossing)
        local = np.any(near[faces], axis=1)
        used, small = np.unique(faces[local], return_inverse=True)
        repair = _repaired(points[used], small.reshape(-1, 3), near[used])
        if repair is None:
            break
        moved, changed = repair
        used, points = (np.concatenate((used, len(points) + np.arange(len(moved) - len(used)))),
                        np.concatenate((points, moved[len(used):])))
        points[used] = moved
        elsewhere = np.setdiff1d(crossing, np.flatnonzero(local))
        shift = np.cumsum(local)
        rest = faces[~local]
        faces = np.concatenate((rest, used[changed]))
        crossing = np.concatenate((elsewhere - shift[elsewhere], len(rest) + crossing_faces(moved, changed)))
    raise ValueError("The surface crosses itself.")


__all__ = ["untangled"]
