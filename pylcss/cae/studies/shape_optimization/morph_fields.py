# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Displacement fields of the morphing variables.

Every variable moves the nodes in proportion to its value, so its field is calculated once per
mesh. The faces that a variable names move by the value itself. Faces next to them follow
inside their own surface, all other faces stay, and the volume follows with a harmonic field.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.element_faces import nodal_volumes
from pylcss.cae.solver_backends.selection import nodes_matching_condition

from ..settings import StudyError
from .mesh_motion import MorphBody, exposed_triangles, harmonic_motion, offset_directions
from .surface_distance import SurfacePoints

# Faces that lean less than this (cosine, 11 degrees) against a push direction count as its sides.
_SIDE_COSINE = 0.2


@dataclass
class StressField:
    """Stress of the baseline on every body, for the stress-guided offset."""

    values: Sequence[np.ndarray]
    limit_mpa: float = 0.0


@dataclass
class _Region:
    """Where a variable acts on one body: full weight inside, fading out over the transition."""

    weight: np.ndarray  # (N,) 0 to 1
    picked: np.ndarray | None  # (F,) triangles of picked faces, None without a pick


def unit_field(
    variable: Mapping[str, Any],
    bodies: Sequence[MorphBody],
    part: Sequence[int],
    *,
    picked: Mapping[int, np.ndarray] | None = None,
    stress: StressField | None = None,
    symmetry_plane: str = "None",
) -> list[np.ndarray]:
    """Displacement of the nodes of all bodies when *variable* is 1 above its neutral value.

    *part* lists the bodies of the part that the variable changes. *picked* gives the triangles
    of its picked faces for each of them.
    """
    own = [bodies[index] for index in part]
    radius = transition_radius(own, float(variable.get("blend_radius_mm") or 0.0))
    kind = str(variable["kind"])
    if kind in {"region_scale", "face_offset"}:
        regions = _regions(variable, own, part, picked, radius)
    if kind == "region_scale":
        motions = _scale(own, regions, _axes(variable["axes"]), radius)
    elif kind == "face_offset" and variable["direction"] == "Outward Normal":
        motions = _normal_offset(own, regions, radius)
    elif kind == "face_offset":
        motions = _push(own, regions, str(variable["direction"]), radius)
    elif kind == "ffd_axis":
        motions = _taper(own, str(variable["ffd_region"]), _axes(variable["axes"]), radius, symmetry_plane)
    else:
        stresses = None if stress is None else [stress.values[index] for index in part]
        motions = _shape_mode(
            own, int(variable.get("mode_index") or 0), stresses, stress.limit_mpa if stress else 0.0,
            radius, symmetry_plane,
        )
    fields = [np.zeros_like(body.points) for body in bodies]
    for index, motion in zip(part, motions):
        fields[index] = motion
    if variable.get("coupled") and len(bodies) > len(part):
        _follow(bodies, part, fields, radius)
    return fields


def transition_radius(bodies: Sequence[MorphBody], radius_mm: float) -> float:
    """The given transition, or 18 % of the diagonal of the part."""
    if radius_mm > 0.0:
        return radius_mm
    low, high = _box(bodies)
    return max(0.18 * float(np.linalg.norm(high - low)), 2.0 * max(body.surface.edge for body in bodies))


def fade(distance: np.ndarray, radius: float) -> np.ndarray:
    """Weight that falls smoothly from 1 to 0 over *radius* (Wendland's C2 function)."""
    r = np.clip(np.asarray(distance, dtype=float) / radius, 0.0, 1.0)
    return (1.0 - r) ** 4 * (4.0 * r + 1.0)


def region_mask(points: np.ndarray, expression: str) -> np.ndarray:
    """Nodes that fulfil a coordinate expression such as ``z > -60``."""
    if not expression:
        return np.ones(len(points), dtype=bool)
    mask = np.zeros(len(points), dtype=bool)
    mask[nodes_matching_condition(SimpleNamespace(p=points.T), expression, label="Region")] = True
    return mask


def _box(bodies: Sequence[MorphBody]) -> tuple[np.ndarray, np.ndarray]:
    return (np.min([body.surface.bbox_min for body in bodies], axis=0),
            np.max([body.surface.bbox_max for body in bodies], axis=0))


def _axes(names: str) -> list[int]:
    return [index for index, letter in enumerate("XYZ") if letter in str(names).upper()]


def _regions(variable, bodies, part, picked, radius) -> list[_Region]:
    expression = str(variable.get("region_filter") or "").strip()
    masks = [region_mask(body.points, expression) for body in bodies]
    if picked:
        chosen = []
        for index, body, mask in zip(part, bodies, masks):
            triangles = picked.get(index, np.zeros(len(body.surface.triangles), dtype=bool))
            chosen.append(triangles & mask[body.surface.triangles].all(axis=1))
        seeds = [np.isin(np.arange(len(body.points)), body.surface.triangles[faces])
                 for body, faces in zip(bodies, chosen)]
    else:
        chosen, seeds = [None] * len(bodies), masks
    if not any(np.any(seed) for seed in seeds):
        raise StudyError(f"{variable['name']}: the region holds no mesh nodes.")
    tree = cKDTree(np.vstack([body.points[seed] for body, seed in zip(bodies, seeds)]))
    return [
        _Region(np.ones(len(seed)) if seed.all() else fade(tree.query(body.points)[0], radius), faces)
        for body, seed, faces in zip(bodies, seeds, chosen)
    ]


def _on(body: MorphBody, triangles: np.ndarray) -> np.ndarray:
    """Mask of the nodes of some surface triangles."""
    mask = np.zeros(len(body.points), dtype=bool)
    mask[body.surface.triangles[triangles]] = True
    return mask


# -- frozen faces ----------------------------------------------------------------------------


def pushed_nodes(body: MorphBody, motion: np.ndarray, exempt: np.ndarray | None = None) -> np.ndarray:
    """Frozen nodes that *motion* pushes or carries along, so that they have to be held.

    A face that only grows inside its own surface may do so. *exempt* nodes belong to a region
    that is resized as a whole.
    """
    held = body.pinned & np.any(motion != 0.0, axis=1)
    frozen = body.frozen if exempt is None else body.frozen & ~exempt
    largest = float(np.abs(motion).max(initial=0.0))
    if largest == 0.0 or not frozen.any():
        return held
    surface = body.surface
    faces = frozen[surface.triangles].all(axis=1)
    for patch in np.unique(surface.patches[faces]):
        rows = faces & (surface.patches == patch)
        nodes = np.unique(surface.triangles[rows])
        normals = surface.normals[rows]
        across = np.einsum("ij,ij->i", motion[surface.triangles[rows]].mean(axis=1), normals)
        # The flat triangles on a curved face are tilted a little against it.
        tolerance = 0.02 if np.ptp(normals, axis=0).max() < 1e-3 else 0.1
        if np.abs(across).max() > tolerance * largest or _slides(motion[nodes], largest):
            held[nodes] = True
    loose = np.flatnonzero(frozen & ~_on(body, faces))
    if loose.size:
        # Edges, vertices and nodes chosen by coordinates
        tree = cKDTree(body.points[loose])
        near = tree.sparse_distance_matrix(tree, 1.5 * surface.edge, output_type="coo_matrix")
        labels = connected_components(near, directed=False)[1]
        for label in np.unique(labels):
            nodes = loose[labels == label]
            if _slides(motion[nodes], largest):
                held[nodes] = True
    return held


def _slides(motion: np.ndarray, largest: float) -> bool:
    """Whether all nodes of a face move the same way."""
    mean = motion.mean(axis=0)
    length = float(np.linalg.norm(mean))
    return length > 0.1 * largest and float((motion @ mean).min()) > 0.1 * largest * length


def _distance_weight(body: MorphBody, held: np.ndarray, radius: float) -> np.ndarray:
    """0 on the held nodes, rising smoothly to 1 on the faces that they belong to."""
    weight = np.ones(len(body.points))
    surface = body.surface
    reach = max(0.35 * radius, 2.0 * surface.edge)
    for patch in np.unique(surface.patches[held[surface.triangles].any(axis=1)]):
        nodes = np.unique(surface.triangles[surface.patches == patch])
        distance = cKDTree(body.points[nodes[held[nodes]]]).query(body.points[nodes])[0]
        weight[nodes] = np.minimum(weight[nodes], 1.0 - fade(distance, reach))
    weight[held] = 0.0
    return weight


def _settle(
    body: MorphBody, motion: np.ndarray, moving: np.ndarray, sides: np.ndarray, radius: float,
    exempt: np.ndarray | None = None,
) -> np.ndarray:
    """Complete the motion of the nodes on *moving* triangles to the whole body.

    The triangles in *sides* follow between the moved nodes and the faces that stay.
    """
    surface = body.surface
    given = np.where(_on(body, moving)[:, None], motion, 0.0)
    held = np.zeros(len(body.points), dtype=bool)
    for _attempt in range(3):
        moved = np.any(given != 0.0, axis=1)
        free = _touching(surface, sides & ~moving, moved)
        known = ~_on(body, free) | _on(body, moving) | _on(body, ~free) | held
        on_surface = harmonic_motion(body.points, surface.triangles[free], known, given) if free.any() else given
        pushed = pushed_nodes(body, on_surface, exempt) & ~held
        if not pushed.any():
            break
        held |= pushed
        given *= _distance_weight(body, held, radius)[:, None]
    return body.spread(on_surface)


def _touching(surface, candidates: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """The triangles of *candidates* on smooth patches that share nodes with *moved*."""
    active = candidates & moved[surface.triangles].any(axis=1)
    return candidates & np.isin(surface.patches, np.unique(surface.patches[active]))


# -- the kinds of variables ------------------------------------------------------------------


def _scale(bodies, regions, axes, radius) -> list[np.ndarray]:
    """Scale the region about its centre; the surface of a picked region, else its volume."""
    if regions[0].picked is None:
        shares = [nodal_volumes(body.mesh) * region.weight for body, region in zip(bodies, regions)]
        centre = (sum(share @ body.points for share, body in zip(shares, bodies))
                  / sum(float(share.sum()) for share in shares))
    else:
        areas = [body.surface.areas * region.picked for body, region in zip(bodies, regions)]
        centre = (sum(area @ body.points[body.surface.triangles].mean(axis=1) for area, body in zip(areas, bodies))
                  / sum(float(area.sum()) for area in areas))
    out = []
    for body, region in zip(bodies, regions):
        weight = region.weight
        if region.picked is not None:
            weight = weight * _same_side(body, region)
        motion = np.zeros_like(body.points)
        motion[:, axes] = weight[:, None] * (body.points - centre)[:, axes]
        inside = weight > 0.999
        if region.picked is not None:
            patches = body.surface.patches
            moving = np.isin(patches, patches[region.picked])
            out.append(_settle(body, motion, moving, ~moving, radius, inside))
            continue
        held = pushed_nodes(body, motion, inside)
        if held.any():
            motion = body.spread(motion * _distance_weight(body, held, radius)[:, None])
        out.append(motion)
    return out


def _same_side(body: MorphBody, region: _Region) -> np.ndarray:
    """1 where the surface faces the same way as the nearest picked face, 0 where it is turned away.

    Without it, the back of a thin plate would move together with its front.
    """
    surface = body.surface
    if not region.picked.any():
        return np.zeros(len(body.points))
    centres = body.points[surface.triangles].mean(axis=1)
    nearest = cKDTree(centres[region.picked]).query(centres)[1]
    facing = np.einsum("ij,ij->i", surface.normals, surface.normals[region.picked][nearest])
    facing[region.picked] = 1.0
    out = np.zeros(len(body.points))
    for column in range(3):
        np.maximum.at(out, surface.triangles[:, column], np.clip(facing, 0.0, 1.0))
    return out


def _push(bodies, regions, direction, radius) -> list[np.ndarray]:
    """Move the faces that look along a coordinate direction; "±" moves both sides apart."""
    axis = "XYZ".index(direction[1])
    signs = (1.0, -1.0) if direction[0] == "±" else (1.0,) if direction[0] == "+" else (-1.0,)
    motions = [np.zeros_like(body.points) for body in bodies]
    moving = [np.zeros(len(body.surface.triangles), dtype=bool) for body in bodies]
    weights = [region.weight for region in regions]
    if len(signs) == 2 and regions[0].picked is not None:
        # The faces on both sides of the picked ones move alike.
        flat = np.array([0.0 if k == axis else 1.0 for k in range(3)])
        shadow = SurfacePoints(np.vstack([body.points[body.surface.triangles[region.picked]]
                                          for body, region in zip(bodies, regions)]) * flat)
        weights = [fade(shadow.nearest(body.points * flat)[0], radius) for body in bodies]
    for sign in signs:
        seen = exposed_triangles(list(bodies), axis, sign)
        for body, region, faces, motion, weight, visible in zip(bodies, regions, moving, motions, weights, seen):
            surface = body.surface
            along = sign * surface.normals[:, axis] > _SIDE_COSINE
            if region.picked is not None and len(signs) == 1 and np.any(region.picked & along):
                chosen = along & np.isin(surface.patches, surface.patches[region.picked & along])
            else:
                chosen = _mostly(surface, along, visible)
            nodes = _on(body, chosen)
            motion[nodes, axis] += sign * weight[nodes]
            faces |= chosen
    if not any(np.any(motion) for motion in motions):
        raise StudyError(f"No outer face of the region looks along {direction}.")
    return [
        _settle(body, motion, faces, np.abs(body.surface.normals[:, axis]) <= _SIDE_COSINE, radius)
        for body, motion, faces in zip(bodies, motions, moving)
    ]


def _mostly(surface, candidates: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """The connected faces among *candidates* of which at least half the area is *wanted*."""
    rows = np.flatnonzero(candidates)
    if not rows.size:
        return candidates
    size = int(surface.triangles.max()) + 1
    links = coo_matrix(
        (np.ones(3 * len(rows)), (np.repeat(np.arange(len(rows)), 3), surface.triangles[rows].ravel() + len(rows))),
        shape=(len(rows) + size,) * 2)
    labels = connected_components(links, directed=False)[1][: len(rows)]
    total = np.bincount(labels, surface.areas[rows])
    part = np.bincount(labels, surface.areas[rows] * wanted[rows])
    out = np.zeros_like(candidates)
    out[rows[part[labels] >= 0.5 * total[labels]]] = True
    return out


def _normal_offset(bodies, regions, radius) -> list[np.ndarray]:
    """Move faces along their normals."""
    amplitudes, movings = [], []
    for body, region, touching in zip(bodies, regions, _inner_contacts(bodies)):
        surface = body.surface
        own = ~touching & ~body.frozen[surface.triangles].all(axis=1)
        amplitude = region.weight
        if region.picked is not None:
            own &= np.isin(surface.patches, surface.patches[region.picked])
            amplitude = amplitude * _same_side(body, region)
        amplitudes.append(amplitude)
        movings.append(own)
    return _along_normals(bodies, amplitudes, movings, radius, regions)


def _along_normals(bodies, amplitudes, movings, radius, regions=None) -> list[np.ndarray]:
    out = []
    for index, (body, amplitude, moving) in enumerate(zip(bodies, amplitudes, movings)):
        if not moving.any() or not np.any(amplitude[_on(body, moving)]):
            out.append(np.zeros_like(body.points))
            continue
        motion = offset_directions(body, moving)
        if regions is not None and regions[index].picked is not None:
            # The transition next to the picked faces moves like the nearest picked node.
            own = np.flatnonzero(_on(body, regions[index].picked))
            motion = motion[own[cKDTree(body.points[own]).query(body.points)[1]]]
        motion = motion * amplitude[:, None]
        out.append(_settle(body, motion, moving, ~moving, radius))
    if not any(np.any(motion) for motion in out):
        raise StudyError("The variable moves no face, because supports and loads hold all of them.")
    return out


def _inner_contacts(bodies) -> list[np.ndarray]:
    """Triangles where the solids of one part touch each other."""
    out = [np.zeros(len(body.surface.triangles), dtype=bool) for body in bodies]
    for i, body in enumerate(bodies):
        centres = body.points[body.surface.triangles].mean(axis=1)
        for j, other in enumerate(bodies):
            if i == j:
                continue
            facing = other.points[other.surface.triangles].mean(axis=1)
            distance, nearest = cKDTree(facing).query(centres)
            normals = other.surface.normals[nearest]
            gap = np.abs(np.einsum("ij,ij->i", centres - facing[nearest], normals))
            opposite = np.einsum("ij,ij->i", body.surface.normals, normals) < -0.7
            edge = max(body.surface.edge, other.surface.edge)
            out[i] |= opposite & (distance <= edge) & (gap <= 0.15 * edge)
    return out


def _taper(bodies, region, axes, radius, symmetry_plane) -> list[np.ndarray]:
    """Widen the part along *axes*, growing linearly toward one end or toward the middle."""
    low, high = _box(bodies)
    span = np.maximum(high - low, 1e-9)

    def weight(u: np.ndarray) -> np.ndarray:
        if region == "Center":
            # Largest in the middle of the directions that the bulge does not move
            across = [axis for axis in range(3) if axis not in axes]
            return np.prod([4.0 * u[:, axis] * (1.0 - u[:, axis]) for axis in across], axis=0) * np.ones(len(u))
        if region == "All":
            return np.ones(len(u))
        axis, sign = "XYZ".index(region[-2]), region[-3]
        return u[:, axis] if sign == "+" else 1.0 - u[:, axis]

    out = []
    for body in bodies:
        u = (body.points - low) / span
        amount = weight(u)
        if symmetry_plane in ("X", "Y", "Z"):
            amount = 0.5 * (amount + weight(_mirrored(u, symmetry_plane, 1.0)))
        motion = np.zeros_like(body.points)
        motion[:, axes] = amount[:, None] * (2.0 * u[:, axes] - 1.0)
        held = pushed_nodes(body, motion)
        if held.any():
            motion = body.spread(motion * _distance_weight(body, held, radius)[:, None])
        out.append(motion)
    return out


def _mirrored(values: np.ndarray, plane: str, total: float) -> np.ndarray:
    out = values.copy()
    axis = "XYZ".index(plane)
    out[:, axis] = total - out[:, axis]
    return out


def _shape_mode(bodies, mode, stresses, stress_limit, radius, symmetry_plane) -> list[np.ndarray]:
    """Offset along the normals with a smooth pattern, at most 1 mm.

    Mode 0 follows the stress of the baseline: material grows where the stress is above
    85 % of the limit and shrinks where it is below. Modes 1 to 8 are cosine patterns over the
    box around the part, mode 1 being the same offset everywhere.
    """
    low, high = _box(bodies)
    span = np.maximum(high - low, 1e-9)
    if mode == 0:
        amplitudes = _stress_pattern(bodies, stresses, stress_limit, radius)
    else:
        amplitudes = []
        for body in bodies:
            x, y, z = np.pi * ((body.points - low) / span).T
            amplitudes.append((
                np.ones(len(x)), np.cos(z), np.cos(y), np.cos(x), np.cos(2.0 * z),
                np.cos(y) * np.cos(z), np.cos(2.0 * y), np.cos(2.0 * x),
            )[mode - 1])
    if symmetry_plane in ("X", "Y", "Z"):
        amplitudes = _symmetric(bodies, amplitudes, low + high, symmetry_plane)
    movings = [~touching & ~body.frozen[body.surface.triangles].all(axis=1)
               for body, touching in zip(bodies, _inner_contacts(bodies))]
    largest = max((float(np.abs(amplitude[_on(body, moving)]).max(initial=0.0))
                   for body, amplitude, moving in zip(bodies, amplitudes, movings)), default=0.0)
    if largest <= 1e-9:
        raise StudyError("This shape mode does not change the part with the chosen symmetry plane.")
    return _along_normals(bodies, [amplitude / largest for amplitude in amplitudes], movings, radius)


def _symmetric(bodies, amplitudes, total, plane) -> list[np.ndarray]:
    """Mean of a pattern and its mirror image about the middle plane of the part."""
    nodes = [body.surface.nodes for body in bodies]
    tree = cKDTree(np.vstack([body.points[own] for body, own in zip(bodies, nodes)]))
    values = np.concatenate([amplitude[own] for amplitude, own in zip(amplitudes, nodes)])
    axis = "XYZ".index(plane)
    out = []
    for body, amplitude, own in zip(bodies, amplitudes, nodes):
        image = _mirrored(body.points[own], plane, total[axis])
        mean = np.zeros_like(amplitude)
        mean[own] = 0.5 * (amplitude[own] + values[tree.query(image)[1]])
        # A pattern that changes its sign at the plane cancels, up to the shift between the nodes.
        out.append(np.where(np.abs(mean) < 0.05, 0.0, mean) if np.abs(mean).max(initial=0.0) < 0.05 else mean)
    return out


def _stress_pattern(bodies, stresses, limit, radius) -> list[np.ndarray]:
    if stresses is None or any(not np.all(np.isfinite(values[body.surface.nodes]))
                               for body, values in zip(bodies, stresses)):
        raise StudyError("The stress-guided offset needs the stress of the baseline at every node.")
    points = np.vstack([body.points[body.surface.nodes] for body in bodies])
    values = np.concatenate([stress[body.surface.nodes] for body, stress in zip(bodies, stresses)])
    areas = np.concatenate([_nodal_areas(body)[body.surface.nodes] for body in bodies])
    reference = limit if limit > 0.0 else max(float(np.percentile(values, 75)), 1e-6)
    pattern = np.clip((values - 0.85 * reference) / reference, -0.6, 2.0)
    # The mean over the neighbourhood keeps the new surface round.
    reach = max(0.5 * radius, 2.0 * max(body.surface.edge for body in bodies))
    tree = cKDTree(points)
    near = tree.sparse_distance_matrix(tree, reach, output_type="coo_matrix").tocsr()
    near.data = fade(near.data, reach)
    near = near @ coo_matrix((areas, (np.arange(len(areas)),) * 2)).tocsr()
    own = areas - near.diagonal()
    smooth = (near @ pattern + own * pattern) / (np.asarray(near.sum(axis=1)).ravel() + own)
    out, start = [], 0
    for body in bodies:
        amplitude = np.zeros(len(body.points))
        amplitude[body.surface.nodes] = smooth[start:start + len(body.surface.nodes)]
        start += len(body.surface.nodes)
        out.append(amplitude)
    return out


def _nodal_areas(body: MorphBody) -> np.ndarray:
    surface = body.surface
    return np.bincount(surface.triangles.ravel(), np.repeat(surface.areas / 3.0, 3), minlength=len(body.points))


def _follow(bodies, part, fields, radius) -> None:
    """Carry the neighbours of the part along, so that touching faces stay together.

    A neighbour moves as a whole by the mean motion of the contact, and what the contact does
    beyond that fades out over the transition.
    """
    skin = SurfacePoints(np.vstack([bodies[i].points[bodies[i].surface.triangles] for i in part]))
    corner_motion = np.vstack([fields[i][bodies[i].surface.triangles] for i in part])
    for index, body in enumerate(bodies):
        if index in part:
            continue
        distance, triangle, shares = skin.nearest(body.points)
        contact = np.einsum("nk,nkj->nj", shares, corner_motion[triangle])
        touching = distance <= max(0.25, 0.6 * body.surface.edge)
        if not np.any(contact[touching]):
            continue
        shift = contact[touching].mean(axis=0)
        reach = max(radius, 2.0 * body.surface.edge)
        motion = shift + fade(distance, reach)[:, None] * (contact - shift)
        held = pushed_nodes(body, motion)
        if held.any():
            motion = body.spread(motion * _distance_weight(body, held, reach)[:, None])
        fields[index] = motion
