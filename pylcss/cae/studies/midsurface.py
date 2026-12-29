# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Midsurface of a thin solid with a constant wall thickness.

Sheet-metal parts often arrive from CAD as thin solids. A shell model needs
their midsurface: one layer of shells halfway through the wall, with the wall
thickness as section thickness. The extraction works on the meshed skin of the
solid:

1. Every skin element is oriented outward.
2. A ray is cast inward from each element. On a sheet it crosses the wall and
   leaves through the opposite face after one wall thickness, where the face
   normal is antiparallel.
3. CAD faces reached that way are the two sides of the sheet. The others (end
   caps, hole walls, sheet edges) are rims one thickness wide.
4. The two sides of a sheet share no node. The larger side is kept and its
   nodes move inward by half the thickness. Where faces meet at a fold the node
   goes to the intersection of the offset planes, so the midsurface keeps the
   fold instead of rounding it.

A solid that is not one wall of constant thickness (a thick block, a solid bar,
a rib or T-joint, a tapered wall) is refused with the reason.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .settings import StudyError

# Relative scatter of the measured wall thickness that still counts as one
# constant thickness. Coarse facets on curved walls alone account for a few %.
THICKNESS_TOLERANCE = 0.15
# Share of the skin area the two sheet sides must cover. A square plate passes
# from a span of about 11 thicknesses, where shell theory starts to hold.
MIN_SHEET_AREA_FRACTION = 0.85
# Normals of the two sides of a sheet point in opposite directions.
ANTIPARALLEL_COS = -0.9
# Share of a side's area whose rays must reach its partner side.
MIN_PARTNER_SHARE = 0.75
_THICKNESS_SAMPLE = 400
_PAIR_CHUNK = 2_000_000
_NOT_ONE_WALL = (
    "The solid is not a single wall of constant thickness (it has ribs, T-joints, "
    "solid bars or tapered walls). Mesh it with tetrahedra, or model the midsurface "
    "in CAD."
)


class MidsurfaceError(StudyError):
    """The solid cannot be reduced to a midsurface."""


@dataclass(frozen=True)
class Midsurface:
    """Midsurface shells of a thin solid and the wall thickness they carry."""

    points: np.ndarray
    triangles: np.ndarray
    quads: np.ndarray
    # The same elements with a node on every side; empty for a first-order skin mesh.
    triangles6: np.ndarray
    quads8: np.ndarray
    thickness: float
    sheet_count: int
    area: float


def midsurface_from_meshio(data: Any) -> Midsurface:
    """Midsurface of a Gmsh skin mesh read by meshio, using its CAD face tags."""
    tags = getattr(data, "cell_data_dict", {}).get("gmsh:geometrical", {})
    cells, faces = [], []
    for corners, kinds in ((3, ("triangle", "triangle6")), (4, ("quad", "quad8"))):
        kind = next((kind for kind in kinds if len(data.cells_dict.get(kind, ()))), kinds[0])
        rows = np.asarray(data.cells_dict.get(kind, np.empty((0, corners))), dtype=int)
        cells.append(rows)
        faces.append(np.asarray(tags.get(kind, np.zeros(len(rows))), dtype=int))
    return extract_midsurface(data.points, *cells, *faces)


def extract_midsurface(
    points: Any,
    triangles: Any,
    quads: Any,
    triangle_faces: Any,
    quad_faces: Any,
) -> Midsurface:
    """Midsurface of the closed skin mesh of a thin solid, of first or second order.

    ``triangle_faces`` and ``quad_faces`` give the CAD face of each element, so
    that a face is kept or dropped as a whole. Equal tags fall back to a
    decision per element.
    """
    xyz = np.asarray(points, dtype=float)[:, :3]
    triangles, quads = np.asarray(triangles, dtype=int), np.asarray(quads, dtype=int)
    tri = triangles[:, :3] if triangles.size else np.empty((0, 3), dtype=int)
    quad = quads[:, :4] if quads.size else np.empty((0, 4), dtype=int)
    n_tri = len(tri)
    poly = np.full((n_tri + len(quad), 4), -1, dtype=int)
    poly[:n_tri, :3] = tri
    poly[n_tri:] = quad
    if not len(poly):
        raise MidsurfaceError("The skin mesh has no elements.")
    faces = np.concatenate([np.asarray(triangle_faces, dtype=int).reshape(-1),
                            np.asarray(quad_faces, dtype=int).reshape(-1)])
    if faces.size != len(poly):
        raise ValueError("Every element needs one CAD face tag.")
    is_quad = poly[:, 3] >= 0

    poly, skin = _orient_outward(xyz, poly, is_quad)
    centroid, normal, area = _element_geometry(xyz, poly, is_quad)
    soup, soup_element = _triangle_soup(poly, is_quad)
    caster = _RayCaster(xyz, soup, soup_element)
    diagonal = float(np.linalg.norm(np.ptp(xyz, axis=0)))
    thickness = _estimate_thickness(caster, xyz, poly, is_quad, centroid, normal, area, diagonal)

    reach = (1.0 + THICKNESS_TOLERANCE) * thickness
    elements = np.arange(len(poly))
    distance, hit = caster.first_hits(centroid, -normal, reach, elements)
    found = hit >= 0
    opposite = np.zeros(len(poly), dtype=bool)
    opposite[found] = np.einsum("ij,ij->i", normal[found], normal[hit[found]]) < ANTIPARALLEL_COS
    wall_hit = opposite & (np.abs(distance - thickness) <= THICKNESS_TOLERANCE * thickness)

    _, face_index = np.unique(faces, return_inverse=True)
    if face_index.max() > 0:
        face_area = np.bincount(face_index, weights=area)
        face_wall = np.bincount(face_index, weights=area * wall_hit)
        on_sheet = (face_wall >= 0.5 * face_area)[face_index]
    else:
        on_sheet = wall_hit
    sheet_fraction = float(area[on_sheet].sum() / area.sum())
    if sheet_fraction < MIN_SHEET_AREA_FRACTION:
        across = distance[opposite]
        low, high = np.percentile(across, [10.0, 90.0]) if across.size else (thickness, thickness)
        if across.size and high - low > 2.0 * THICKNESS_TOLERANCE * thickness:
            raise MidsurfaceError(
                f"The wall thickness varies from about {low:.3g} to {high:.3g} mm; a midsurface "
                "carries one constant thickness. Mesh the part with tetrahedra, or split it in "
                "CAD into walls of constant thickness."
            )
        raise MidsurfaceError(
            f"Only {sheet_fraction:.0%} of the surface is sheet wall {thickness:.3g} mm thick; "
            "the solid is too thick or compact for a midsurface. Mesh it with tetrahedra."
        )

    side = _sheet_sides(poly, on_sheet, len(xyz))
    if face_index.max() > 0:
        loose = side < 0
        far, far_hit = caster.first_hits(centroid[loose], -normal[loose], 2.0 * thickness,
                                         elements[loose])
        distance, hit = distance.copy(), hit.copy()
        distance[loose], hit[loose] = far, far_hit
        side = _bridge_folds(poly, face_index, side, hit, wall_hit, normal, distance,
                             thickness, area, len(xyz))
    pairs = _side_pairs(side, hit, wall_hit, area)
    side_skin = np.zeros(int(side.max()) + 1, dtype=int)
    side_skin[side[side >= 0]] = skin[side >= 0]
    if np.any(np.bincount([side_skin[first] for first, _ in pairs]) > 1):
        raise MidsurfaceError(
            "The midsurface would fall apart into unconnected sheets where the wall thickness "
            "changes, for example at a bend whose outer radius is not the inner radius plus "
            "the thickness. Fix the bend radii in CAD, or mesh the part with tetrahedra."
        )

    moved = xyz.copy()
    kept_parts = []
    rim = side < 0
    for larger, smaller in pairs:
        for candidate in (larger, smaller):
            members = np.flatnonzero(side == candidate)
            used, shift = _offset_shift(xyz, poly[members], -normal[members], area[members],
                                        0.5 * thickness, poly[rim], normal[rim])
            trial = xyz.copy()
            trial[used] += shift
            _, trial_normal, _ = _element_geometry(trial, poly[members], is_quad[members])
            if np.all(np.einsum("ij,ij->i", trial_normal, normal[members]) > 0.0):
                moved[used] = trial[used]
                kept_parts.append(members)
                break
        else:
            raise MidsurfaceError(
                "The midsurface folds over at a tight bend or a small feature. Use a smaller "
                "element size, or mesh the part with tetrahedra."
            )
    kept = np.sort(np.concatenate(kept_parts))

    kept_poly = poly[kept]
    kept_quad = is_quad[kept]
    _, _, new_area = _element_geometry(moved, kept_poly, kept_quad)
    corners = [kept_poly[~kept_quad, :3], kept_poly[kept_quad]]
    # A middle node keeps its place on the curved face and moves like the two ends of its side.
    side_keys, side_middles = _middle_nodes(triangles, quads, len(xyz))
    curved = [np.empty((0, 6), dtype=int), np.empty((0, 8), dtype=int)]
    if side_keys.size:
        shift = moved - xyz
        for row, cells in enumerate(corners):
            ends = np.roll(cells, -1, axis=1)
            middle = side_middles[np.searchsorted(side_keys, _side_keys(cells, ends, len(xyz)))]
            moved[middle] = xyz[middle] + 0.5 * (shift[cells] + shift[ends])
            curved[row] = np.hstack((cells, middle))
    used = np.unique(np.concatenate([cells.ravel() for cells in (curved if side_keys.size else corners)]))
    renumber = np.full(len(xyz), -1, dtype=int)
    renumber[used] = np.arange(len(used))
    return Midsurface(
        points=moved[used],
        triangles=renumber[corners[0]],
        quads=renumber[corners[1]],
        triangles6=renumber[curved[0]],
        quads8=renumber[curved[1]],
        thickness=float(thickness),
        sheet_count=len(pairs),
        area=float(new_area.sum()),
    )


def _side_keys(first: np.ndarray, second: np.ndarray, count: int) -> np.ndarray:
    """One number for each element side, the same in both directions."""
    return np.minimum(first, second).astype(np.int64) * count + np.maximum(first, second)


def _middle_nodes(triangles: np.ndarray, quads: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Sorted side keys and the middle node of each side; empty for first-order elements."""
    keys, middles = [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=int)]
    for rows, corners in ((triangles, 3), (quads, 4)):
        if rows.ndim == 2 and rows.shape[1] == 2 * corners:
            cells = rows[:, :corners]
            keys.append(_side_keys(cells, np.roll(cells, -1, axis=1), count).ravel())
            middles.append(rows[:, corners:].ravel())
    keys, first = np.unique(np.concatenate(keys), return_index=True)
    return keys, np.concatenate(middles)[first]


# -- skin orientation and geometry --------------------------------------------

def _edges(poly: np.ndarray, is_quad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directed edges ``(from, to, element)`` in the winding of each element."""
    nxt = np.where(is_quad[:, None], poly[:, [1, 2, 3, 0]], poly[:, [1, 2, 0, 0]])
    valid = np.column_stack([np.ones((len(poly), 3), dtype=bool), is_quad])
    element = np.repeat(np.arange(len(poly)), 4).reshape(-1, 4)
    return poly[valid], nxt[valid], element[valid]


def _orient_outward(xyz: np.ndarray, poly: np.ndarray,
                    is_quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give every element the outward winding of its closed skin; also the skin of each."""
    start, end, element = _edges(poly, is_quad)
    count = len(xyz)
    key = np.minimum(start, end).astype(np.int64) * count + np.maximum(start, end)
    order = np.argsort(key, kind="stable")
    key, start, element = key[order], start[order], element[order]
    _, first, uses = np.unique(key, return_index=True, return_counts=True)
    if np.any(uses != 2):
        raise MidsurfaceError(
            "The skin of the solid is not closed, so it cannot be offset to a midsurface. "
            "Repair the CAD solid or mesh it with tetrahedra."
        )
    a, b = element[first], element[first + 1]
    same_way = start[first] == start[first + 1]
    n = len(poly)
    # Two copies of every element: kept (i) and flipped (i + n). Neighbors that
    # run a shared edge the same way need opposite windings.
    rows = np.concatenate([a, a + n])
    cols = np.concatenate([np.where(same_way, b + n, b), np.where(same_way, b, b + n)])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * n, 2 * n))
    _, label = connected_components(graph, directed=False)
    if np.any(label[:n] == label[n:]):
        raise MidsurfaceError("The skin of the solid cannot be oriented consistently.")
    flip = label[:n] > label[n:]
    poly = _flipped(poly, is_quad, flip)

    # The enclosed volume of each closed skin is positive for outward normals.
    component = np.minimum(label[:n], label[n:])
    soup, soup_element = _triangle_soup(poly, is_quad)
    p0, p1, p2 = xyz[soup[:, 0]], xyz[soup[:, 1]], xyz[soup[:, 2]]
    signed = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    labels, inverse = np.unique(component, return_inverse=True)
    volume = np.bincount(inverse[soup_element], weights=signed, minlength=len(labels))
    flip = volume < 0.0
    if len(labels) > 1:
        # A skin inside another one (an odd number of skins around it) bounds a
        # cavity, whose outward normals point into the hollow.
        a, b, c = xyz[soup[:, 0]], xyz[soup[:, 1]], xyz[soup[:, 2]]
        direction = np.array([0.5773, 0.5774, 0.5776])
        direction /= np.linalg.norm(direction)
        for skin in range(len(labels)):
            start = soup[inverse[soup_element] == skin][0]
            origin = xyz[start].mean(axis=0)
            others = inverse[soup_element] != skin
            flip[skin] ^= bool(_crossings(origin, direction, a[others], b[others], c[others]) % 2)
    return _flipped(poly, is_quad, flip[inverse]), inverse


def _crossings(origin: np.ndarray, direction: np.ndarray, a: np.ndarray, b: np.ndarray,
               c: np.ndarray) -> int:
    """Number of triangles a ray crosses."""
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = e1 @ p if e1.ndim == 1 else np.einsum("ij,ij->i", e1, p)
    valid = np.abs(det) > 1e-30
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
    rel = origin - a
    u = np.einsum("ij,ij->i", rel, p) * inv
    q = np.cross(rel, e1)
    v = (q @ direction) * inv
    along = np.einsum("ij,ij->i", e2, q) * inv
    return int(np.count_nonzero(valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (along > 0.0)))


def _flipped(poly: np.ndarray, is_quad: np.ndarray, flip: np.ndarray) -> np.ndarray:
    poly = poly.copy()
    tri_flip = flip & ~is_quad
    quad_flip = flip & is_quad
    poly[tri_flip, 1], poly[tri_flip, 2] = poly[tri_flip, 2], poly[tri_flip, 1].copy()
    poly[quad_flip, 1], poly[quad_flip, 3] = poly[quad_flip, 3], poly[quad_flip, 1].copy()
    return poly


def _element_geometry(xyz: np.ndarray, poly: np.ndarray, is_quad: np.ndarray):
    """Centroid, unit normal and area of each triangle or (planar) quad."""
    a, b, c = xyz[poly[:, 0]], xyz[poly[:, 1]], xyz[poly[:, 2]]
    d = xyz[np.where(is_quad, poly[:, 3], poly[:, 2])]
    cross = np.where(is_quad[:, None], np.cross(c - a, d - b), np.cross(b - a, c - a))
    double_area = np.linalg.norm(cross, axis=1)
    if np.any(double_area <= 0.0):
        raise MidsurfaceError("The skin mesh has degenerate elements.")
    centroid = np.where(is_quad[:, None], (a + b + c + d) / 4.0, (a + b + c) / 3.0)
    return centroid, cross / double_area[:, None], 0.5 * double_area


def _triangle_soup(poly: np.ndarray, is_quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of all elements (quads split in two) and their element index."""
    elements = np.arange(len(poly))
    quads = elements[is_quad]
    soup = np.vstack([poly[~is_quad, :3], poly[quads][:, [0, 1, 2]], poly[quads][:, [0, 2, 3]]])
    owner = np.concatenate([elements[~is_quad], quads, quads])
    return soup, owner


# -- wall thickness -------------------------------------------------------------

class _RayCaster:
    """First ray hits on a triangle soup, searching only near the ray origin."""

    def __init__(self, xyz: np.ndarray, soup: np.ndarray, owner: np.ndarray) -> None:
        self.v0 = xyz[soup[:, 0]]
        self.e1 = xyz[soup[:, 1]] - self.v0
        self.e2 = xyz[soup[:, 2]] - self.v0
        centre = self.v0 + (self.e1 + self.e2) / 3.0
        corners = np.stack([self.v0, self.v0 + self.e1, self.v0 + self.e2], axis=1)
        self.centre = centre
        self.reach = np.max(np.linalg.norm(corners - centre[:, None], axis=2), axis=1)
        self.radius = float(self.reach.max())
        self.tree = cKDTree(centre)
        self.owner = owner
        self.eps = 1e-9 * max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 1.0)

    def first_hits(self, origins: np.ndarray, directions: np.ndarray, reach: float,
                   own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance to and element of the first hit within *reach*; ``-1`` when none."""
        distance = np.full(len(origins), np.inf)
        element = np.full(len(origins), -1, dtype=int)
        if not len(origins):
            return distance, element
        # A triangle the segment hits has its center within its own size of the
        # segment, so search a ball around the segment midpoint.
        found = self.tree.query_ball_point(origins + 0.5 * reach * directions,
                                           0.5 * reach + self.radius)
        sizes = np.fromiter(map(len, found), dtype=int, count=len(found))
        ray = np.repeat(np.arange(len(origins)), sizes)
        tri = np.fromiter(itertools.chain.from_iterable(found), dtype=int, count=int(sizes.sum()))
        foreign = self.owner[tri] != own[ray]
        ray, tri = ray[foreign], tri[foreign]
        for lo in range(0, len(ray), _PAIR_CHUNK):
            r, t = ray[lo:lo + _PAIR_CHUNK], tri[lo:lo + _PAIR_CHUNK]
            # Keep triangles whose bounding sphere the ray segment can touch.
            offset = self.centre[t] - origins[r]
            along = np.einsum("ij,ij->i", offset, directions[r])
            size = self.reach[t]
            near = ((along >= -size) & (along <= reach + size)
                    & (np.einsum("ij,ij->i", offset, offset) - along * along <= size * size))
            r, t = r[near], t[near]
            along = self._intersect(origins[r], directions[r], t)
            hit = np.isfinite(along) & (along <= reach)
            r, t, along = r[hit], t[hit], along[hit]
            closer = along < distance[r]
            r, t, along = r[closer], t[closer], along[closer]
            order = np.lexsort((along, r))
            r, t, along = r[order], t[order], along[order]
            first = np.unique(r, return_index=True)[1]
            r, t, along = r[first], t[first], along[first]
            update = along < distance[r]
            distance[r[update]] = along[update]
            element[r[update]] = self.owner[t[update]]
        return distance, element

    def _intersect(self, origin: np.ndarray, direction: np.ndarray, tri: np.ndarray) -> np.ndarray:
        """Moller-Trumbore ray-triangle distance, ``inf`` for a miss."""
        e1, e2 = self.e1[tri], self.e2[tri]
        p = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, p)
        valid = np.abs(det) > 1e-30
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
        s = origin - self.v0[tri]
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, e1)
        v = np.einsum("ij,ij->i", direction, q) * inv
        along = np.einsum("ij,ij->i", e2, q) * inv
        tol = 1e-9
        valid &= (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol) & (along > self.eps)
        return np.where(valid, along, np.inf)


def _estimate_thickness(caster, xyz, poly, is_quad, centroid, normal, area, diagonal) -> float:
    """Wall thickness from inward rays of an area-weighted sample of elements."""
    # Area-weighted draws: shares and the median then refer to surface area.
    draws = np.random.default_rng(0).choice(len(poly), _THICKNESS_SAMPLE, p=area / area.sum())
    sample, drawn = np.unique(draws, return_inverse=True)
    count = len(sample)
    start, end, _ = _edges(poly, is_quad)
    reach = 2.0 * float(np.median(np.linalg.norm(xyz[end] - xyz[start], axis=1)))
    cap = 0.25 * diagonal
    distance = np.full(count, np.inf)
    hit = np.full(count, -1, dtype=int)
    todo = np.arange(count)
    while todo.size:
        reach = min(reach, cap)
        d, h = caster.first_hits(centroid[sample[todo]], -normal[sample[todo]], reach, sample[todo])
        distance[todo], hit[todo] = d, h
        todo = todo[h < 0]
        if reach >= cap:
            break
        reach *= 2.0
    found = hit >= 0
    opposite = np.zeros(count, dtype=bool)
    opposite[found] = np.einsum("ij,ij->i", normal[sample[found]], normal[hit[found]]) < ANTIPARALLEL_COS
    distance, opposite = distance[drawn], opposite[drawn]
    if opposite.sum() < 0.6 * len(draws):
        raise MidsurfaceError(
            "The solid has no thin wall with opposite faces, so it has no midsurface. "
            "Mesh it with tetrahedra."
        )
    return float(np.median(distance[opposite]))


# -- sheet sides ----------------------------------------------------------------

def _sheet_sides(poly: np.ndarray, on_sheet: np.ndarray, node_count: int) -> np.ndarray:
    """Connected side of every sheet element (sides joined by shared nodes); -1 off the sheet."""
    sheet = np.flatnonzero(on_sheet)
    corners = poly[sheet]
    valid = corners >= 0
    rows = np.repeat(np.arange(len(sheet)), 4).reshape(-1, 4)[valid]
    incidence = coo_matrix((np.ones(len(rows)), (rows, corners[valid])),
                           shape=(len(sheet), node_count)).tocsr()
    _, label = connected_components(incidence @ incidence.T, directed=False)
    side = np.full(len(poly), -1, dtype=int)
    side[sheet] = label
    return side


def _provisional_partners(side: np.ndarray, hit: np.ndarray, wall_hit: np.ndarray,
                          area: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Side reached by most of each side's wall rays, that share, and each side's area."""
    sides = int(side.max()) + 1
    source = np.flatnonzero((side >= 0) & wall_hit)
    target = side[hit[source]]
    source, target = source[target >= 0], target[target >= 0]
    reach = np.zeros((sides, sides))
    np.add.at(reach, (side[source], target), area[source])
    side_area = np.bincount(side[side >= 0], weights=area[side >= 0], minlength=sides)
    partner = np.argmax(reach, axis=1)
    share = reach[np.arange(sides), partner] / side_area
    partner[reach[np.arange(sides), partner] <= 0.0] = -1
    return partner, share, side_area


def _bridge_folds(poly, face_index, side, hit, wall_hit, normal, distance, thickness, area,
                  node_count) -> np.ndarray:
    """Join sheet sides through bend faces that the thickness test left out.

    A bend meshed more coarsely than its radius measures a wrong thickness, so
    its faces start out as rims and split the sheet at the bend. A rim touches
    both sides of one sheet. A bend face instead touches one side of two
    sheets and crosses the wall roughly; it joins those sides.
    """
    sheet = side >= 0
    valid = poly[sheet] >= 0
    node_side = np.full(node_count, -1, dtype=int)
    node_side[poly[sheet][valid]] = np.repeat(side[sheet], 4).reshape(-1, 4)[valid]
    partner, _, _ = _provisional_partners(side, hit, wall_hit & sheet, area)
    root = np.arange(int(side.max()) + 1)

    def find(value: int) -> int:
        while root[value] != value:
            root[value] = root[root[value]]
            value = int(root[value])
        return value

    joins = []
    for face in np.unique(face_index[~sheet]):
        members = np.flatnonzero(face_index == face)
        corners = poly[members]
        touched = np.unique(node_side[corners[corners >= 0]])
        touched = touched[touched >= 0]
        if not len(touched) or np.any(np.isin(partner[touched], touched)):
            continue
        found = hit[members] >= 0
        across = np.zeros(len(members), dtype=bool)
        across[found] = ((np.einsum("ij,ij->i", normal[members[found]],
                                    normal[hit[members[found]]]) < -0.5)
                         & (distance[members[found]] <= 2.0 * thickness))
        if area[members][across].sum() < 0.5 * area[members].sum():
            continue
        joins.append((members, touched))
    if not joins:
        return side
    side = side.copy()
    for _, touched in joins:
        for other in touched[1:]:
            root[find(int(other))] = find(int(touched[0]))
    for members, touched in joins:
        side[members] = find(int(touched[0]))
    roots = np.array([find(value) for value in range(len(root))])
    merged = np.where(side >= 0, roots[np.maximum(side, 0)], -1)
    labels, compact = np.unique(merged, return_inverse=True)
    return compact - 1 if labels[0] == -1 else compact


def _side_pairs(side: np.ndarray, hit: np.ndarray, wall_hit: np.ndarray,
                area: np.ndarray) -> list[tuple[int, int]]:
    """Pair every sheet side with the side its rays reach, larger side first."""
    partner, share, side_area = _provisional_partners(side, hit, wall_hit, area)
    every = np.arange(len(partner))
    if (np.any(partner < 0) or np.any(partner == every) or np.any(partner[partner] != every)
            or np.any(share < MIN_PARTNER_SHARE)):
        raise MidsurfaceError(_NOT_ONE_WALL)
    pairs = []
    for s in every:
        other = int(partner[s])
        if s < other:
            first, second = (s, other) if side_area[s] >= side_area[other] else (other, s)
            pairs.append((int(first), int(second)))
    return pairs


# -- offset -------------------------------------------------------------------

def _offset_shift(xyz: np.ndarray, poly: np.ndarray, inward: np.ndarray, area: np.ndarray,
                  offset: float, rim_poly: np.ndarray,
                  rim_normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nodes of *poly* and their move inward by *offset*, with mitered folds.

    Each node solves ``n_e . d = offset`` for the inward normals of the
    elements around it in the least-squares sense. On a flat region that is the
    normal offset; at a fold of two or three planes it is their intersection.
    A node on the sheet edge also keeps ``n_r . d = 0`` for the rim faces
    across the wall, so it stays in the end cap or hole wall. Directions the
    normals barely span (gentle curvature) are left out, which keeps nearly
    flat nodes from drifting sideways.
    """
    valid = poly >= 0
    node = poly[valid]
    element = np.repeat(np.arange(len(poly)), 4).reshape(-1, 4)[valid]
    n = inward[element]
    w = area[element]
    system = np.zeros((len(xyz), 3, 3))
    rhs = np.zeros((len(xyz), 3))
    np.add.at(system, node, w[:, None, None] * n[:, :, None] * n[:, None, :])
    np.add.at(rhs, node, (w * offset)[:, None] * n)
    used = np.unique(node)

    sheet_weight = np.bincount(node, weights=w, minlength=len(xyz))
    mean = np.zeros((len(xyz), 3))
    np.add.at(mean, node, w[:, None] * n)
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-300)[:, None]
    rim_valid = rim_poly >= 0
    rim_node = rim_poly[rim_valid]
    rim_n = rim_normal[np.repeat(np.arange(len(rim_poly)), 4).reshape(-1, 4)[rim_valid]]
    edge = sheet_weight[rim_node] > 0.0
    rim_node, rim_n = rim_node[edge], rim_n[edge]
    # Only rims across the wall: a rounded sheet edge starts tangent to the sheet.
    across = np.abs(np.einsum("ij,ij->i", rim_n, mean[rim_node])) < 0.5
    rim_node, rim_n = rim_node[across], rim_n[across]
    if rim_node.size:
        uses = np.bincount(rim_node, minlength=len(xyz))
        rim_w = sheet_weight[rim_node] / uses[rim_node]
        np.add.at(system, rim_node, rim_w[:, None, None] * rim_n[:, :, None] * rim_n[:, None, :])
    values, vectors = np.linalg.eigh(system[used])
    spanned = values > 1e-3 * values[:, -1:]
    along = np.einsum("nij,ni->nj", vectors, rhs[used])
    coefficient = np.divide(along, values, out=np.zeros_like(along), where=spanned)
    shift = np.einsum("nij,nj->ni", vectors, coefficient)
    # A fold sharper than about 150 degrees would send the miter far out.
    length = np.linalg.norm(shift, axis=1)
    limit = 4.0 * offset
    shift *= np.minimum(1.0, limit / np.maximum(length, 1e-300))[:, None]
    return used, shift
