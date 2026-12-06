# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Triangle intersection screening with explicit shared-boundary handling."""

from __future__ import annotations

import numpy as np
from ._compat import warn_retired_options

# Faces per candidate search, and candidate pairs per vectorized SAT batch.
_QUERY_BATCH = 65536
_PAIR_BATCH = 4096
# Grid cell edge in typical face boxes, and the cells above which a face box
# is searched in a separate tree instead of the grid.
_GRID_CELL_BOXES = 2.0
_GRID_LARGE_CELLS = 512
# Relative bound on the rounding error of the shared-corner signs below; the
# a-priori bound of their evaluation is below 3e-15.
_SIGN_ERROR = 1e-13


def _noncoplanar_interiors_cross(first: np.ndarray, second: np.ndarray, tolerance: float) -> bool:
    """Confirm a positive interior intersection without unstable skinny normals.

    SAT's tolerance deliberately admits nearby candidates. A nearly collinear
    triangle has an ill-conditioned plane normal, so plane-side tests alone can
    mistake a near-boundary miss for a crossing. Exact arithmetic on the input
    floating-point coordinates resolves only these positive candidates; no
    triangle is discarded because it is thin.

    Every double is a binary fraction, so scaling all coordinates by their
    largest power-of-two denominator gives integers, and each rational test is
    decided by cross-multiplied integer signs. Intersection points are kept as
    reduced homogeneous integers, which identify equal points exactly.
    """
    from itertools import combinations
    from math import gcd

    ratios = [float(value).as_integer_ratio() for value in (*np.ravel(first), *np.ravel(second))]
    scale = max(denominator for _numerator, denominator in ratios)
    coordinates = [numerator * (scale // denominator) for numerator, denominator in ratios]
    triangles = [tuple(tuple(coordinates[9 * shape + 3 * corner:9 * shape + 3 * corner + 3])
                       for corner in range(3)) for shape in range(2)]

    def subtract(a, b):
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    # Edge/triangle intersections (Moller-Trumbore with closed bounds) as
    # (x, y, z, w) for the point (x, y, z) / w, w > 0, in lowest terms.
    points = set()
    for source, target in (triangles, triangles[::-1]):
        first_edge, second_edge = subtract(target[1], target[0]), subtract(target[2], target[0])
        for index in range(3):
            origin = source[index]
            direction = subtract(source[(index + 1) % 3], origin)
            pvec = cross(direction, second_edge)
            determinant = dot(first_edge, pvec)
            if determinant == 0:
                continue
            relative = subtract(origin, target[0])
            qvec = cross(relative, first_edge)
            u, v, t = dot(relative, pvec), dot(direction, qvec), dot(second_edge, qvec)
            if determinant < 0:
                determinant, u, v, t = -determinant, -u, -v, -t
            if 0 <= t <= determinant and u >= 0 and v >= 0 and u + v <= determinant:
                point = (*(o * determinant + t * d for o, d in zip(origin, direction)), determinant)
                divisor = gcd(*point)
                points.add(tuple(value // divisor for value in point))

    frames = []
    for triangle in triangles:
        a, b = subtract(triangle[1], triangle[0]), subtract(triangle[2], triangle[0])
        aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
        # A Gram determinant: never negative, zero only for a degenerate triangle.
        frames.append((triangle[0], a, b, aa, ab, bb, aa * bb - ab * ab))

    def strictly_inside(point, weight, frame):
        origin, a, b, aa, ab, bb, denominator = frame
        if denominator == 0:
            return False
        relative = tuple(p - o * weight for p, o in zip(point, origin))
        ar, br = dot(a, relative), dot(b, relative)
        u, v = bb * ar - ab * br, aa * br - ab * ar
        return u > 0 and v > 0 and u + v < weight * denominator

    numerator, denominator = float(tolerance).as_integer_ratio()
    limit = (numerator * scale) ** 2
    for (*a, wa), (*b, wb) in combinations(points, 2):
        delta = tuple(x * wb - y * wa for x, y in zip(a, b))
        if dot(delta, delta) * denominator ** 2 <= limit * (wa * wb) ** 2:
            continue
        midpoint = tuple(x * wb + y * wa for x, y in zip(a, b))
        if all(strictly_inside(midpoint, 2 * wa * wb, frame) for frame in frames):
            return True
    return False


def _cross_bound(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Cross product evaluated on magnitudes with sums only: bounds every term."""
    return np.stack((first[:, 1] * second[:, 2] + first[:, 2] * second[:, 1],
                     first[:, 2] * second[:, 0] + first[:, 0] * second[:, 2],
                     first[:, 0] * second[:, 1] + first[:, 1] * second[:, 0]), axis=1)


def _meet_only_at_shared_corner(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pairs proven to meet only at their single shared corner.

    When each triangle strictly straddles the other's plane, both meet the
    planes' common line in a segment from the shared corner, so they meet
    only at that corner exactly when the segments leave it in opposite
    directions. Every sign is accepted only beyond a rounding-error bound
    (the polynomial evaluated on magnitudes); the other pairs are left to the
    exact test, so the outcome is the exact test's outcome.
    """
    proven = np.zeros(len(first), dtype=bool)
    same = np.all(first[:, :, None, :] == second[:, None, :, :], axis=3)
    rows = np.flatnonzero(same.sum(axis=(1, 2)) == 1)
    if not len(rows):
        return proven
    corner = same[rows].reshape(len(rows), 9).argmax(axis=1)
    others = np.array([[1, 2], [2, 0], [0, 1]])
    local = np.arange(len(rows))[:, None]
    shared = first[rows, corner // 3]
    edges_a = first[rows][local, others[corner // 3]] - shared[:, None]
    edges_b = second[rows][local, others[corner % 3]] - shared[:, None]
    # Scale by a power of two (exact) and keep pairs whose nonzero components
    # stay far from underflow, where the relative error bound holds.
    largest = np.maximum(np.abs(edges_a).max(axis=(1, 2)), np.abs(edges_b).max(axis=(1, 2)))
    exponent = np.frexp(largest)[1]
    edges_a = np.ldexp(edges_a, -exponent[:, None, None])
    edges_b = np.ldexp(edges_b, -exponent[:, None, None])
    magnitude_a, magnitude_b = np.abs(edges_a), np.abs(edges_b)
    small = 2.0 ** -60
    usable = (largest > 0) & np.all((magnitude_a == 0) | (magnitude_a >= small), axis=(1, 2))         & np.all((magnitude_b == 0) | (magnitude_b >= small), axis=(1, 2))
    normal_a, normal_b = np.cross(edges_a[:, 0], edges_a[:, 1]), np.cross(edges_b[:, 0], edges_b[:, 1])
    bound_na, bound_nb = _cross_bound(magnitude_a[:, 0], magnitude_a[:, 1]), _cross_bound(magnitude_b[:, 0], magnitude_b[:, 1])
    # Signed distances of the other corners from the other plane.
    side_a, bound_side_a = np.einsum('mkc,mc->mk', edges_a, normal_b), np.einsum('mkc,mc->mk', magnitude_a, bound_nb)
    side_b, bound_side_b = np.einsum('mkc,mc->mk', edges_b, normal_a), np.einsum('mkc,mc->mk', magnitude_b, bound_na)
    line, bound_line = np.cross(normal_a, normal_b), _cross_bound(bound_na, bound_nb)
    along_a, bound_along_a = np.einsum('mkc,mc->mk', edges_a, line), np.einsum('mkc,mc->mk', magnitude_a, bound_line)
    along_b, bound_along_b = np.einsum('mkc,mc->mk', edges_b, line), np.einsum('mkc,mc->mk', magnitude_b, bound_line)
    # Direction of each segment along the line, times a sign known below.
    leave_a = side_a[:, 0] * along_a[:, 1] - side_a[:, 1] * along_a[:, 0]
    leave_b = side_b[:, 0] * along_b[:, 1] - side_b[:, 1] * along_b[:, 0]
    bound_leave_a = bound_side_a[:, 0] * bound_along_a[:, 1] + bound_side_a[:, 1] * bound_along_a[:, 0]
    bound_leave_b = bound_side_b[:, 0] * bound_along_b[:, 1] + bound_side_b[:, 1] * bound_along_b[:, 0]

    def certain(value, bound):
        return np.abs(value) > _SIGN_ERROR * bound

    straddle = (np.all(certain(side_a, bound_side_a), axis=1) & np.all(certain(side_b, bound_side_b), axis=1)
                & (np.sign(side_a[:, 0]) == -np.sign(side_a[:, 1]))
                & (np.sign(side_b[:, 0]) == -np.sign(side_b[:, 1])))
    opposite = (np.sign(leave_a) * np.sign(side_a[:, 0])) == -(np.sign(leave_b) * np.sign(side_b[:, 0]))
    proven[rows] = (usable & straddle & certain(leave_a, bound_leave_a) & certain(leave_b, bound_leave_b)
                    & opposite)
    return proven


def _plane_sides(first: np.ndarray, second: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Coplanar pairs, and pairs whose triangles each straddle the other's plane.

    Without a shared boundary (``include_boundary_contacts=False``), only such
    pairs can intersect.
    """
    edges_a = np.roll(first, -1, axis=1) - first
    edges_b = np.roll(second, -1, axis=1) - second
    normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    unit_a = np.divide(normal_a, np.linalg.norm(normal_a, axis=1)[:, None],
                       out=np.zeros_like(normal_a), where=np.linalg.norm(normal_a, axis=1)[:, None] > 0)
    unit_b = np.divide(normal_b, np.linalg.norm(normal_b, axis=1)[:, None],
                       out=np.zeros_like(normal_b), where=np.linalg.norm(normal_b, axis=1)[:, None] > 0)
    distance_b = np.einsum('nvc,nc->nv', second - first[:, :1], unit_a)
    distance_a = np.einsum('nvc,nc->nv', first - second[:, :1], unit_b)
    coplanar = ((np.abs(distance_a).max(axis=1) <= tolerance)
                & (np.abs(distance_b).max(axis=1) <= tolerance))
    crosses_planes = ((distance_a.min(axis=1) < -tolerance)
                      & (distance_a.max(axis=1) > tolerance)
                      & (distance_b.min(axis=1) < -tolerance)
                      & (distance_b.max(axis=1) > tolerance))
    return coplanar, crosses_planes


def _intersecting_triangles(first: np.ndarray, second: np.ndarray, tolerance: float,
                            *, include_boundary_contacts: bool = True, plane_sides=None) -> np.ndarray:
    """Separating-axis test, including axes needed for coplanar triangles.

    *plane_sides* passes ``_plane_sides`` of these pairs when already known.
    """
    edges_a = np.roll(first, -1, axis=1) - first
    edges_b = np.roll(second, -1, axis=1) - second
    normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    axes = np.concatenate((
        normal_a[:, None], normal_b[:, None],
        np.cross(edges_a[:, :, None], edges_b[:, None, :]).reshape(-1, 9, 3),
        np.cross(normal_a[:, None], edges_a),
        np.cross(normal_b[:, None], edges_b),
    ), axis=1)
    lengths = np.linalg.norm(axes, axis=2)
    valid = lengths > np.finfo(float).eps * np.max(lengths, axis=1, keepdims=True)
    axes = np.divide(axes, lengths[:, :, None], out=np.zeros_like(axes), where=lengths[:, :, None] > 0)
    # Subtract a common origin to avoid cancellation for translated geometry.
    origin = first[:, :1]
    projection_a = np.einsum("nvc,nac->nav", first - origin, axes)
    projection_b = np.einsum("nvc,nac->nav", second - origin, axes)
    separated = ((projection_a.max(axis=2) < projection_b.min(axis=2) - tolerance)
                 | (projection_b.max(axis=2) < projection_a.min(axis=2) - tolerance)) & valid
    hits = ~np.any(separated, axis=1)
    if include_boundary_contacts:
        return hits
    # Independently tessellated trimmed faces can meet at a T-junction without
    # sharing a mesh vertex. Merely touching there is not a surface crossing.
    coplanar, crosses_planes = (_plane_sides(first, second, tolerance)
                                if plane_sides is None else plane_sides)
    # Coplanar overlaps must have positive extent along every in-plane SAT
    # axis. Plane normals are intentionally excluded from this area test.
    in_plane_overlap = (np.minimum(projection_a[:, -6:].max(axis=2), projection_b[:, -6:].max(axis=2))
                        - np.maximum(projection_a[:, -6:].min(axis=2), projection_b[:, -6:].min(axis=2)))
    positive_coplanar_area = np.all((in_plane_overlap > tolerance) | ~valid[:, -6:], axis=1)
    result = hits & ((coplanar & positive_coplanar_area) | (~coplanar & crosses_planes))
    pending = np.flatnonzero(result & ~coplanar)
    if len(pending):
        # Most candidates around a mesh vertex only touch at that vertex.
        apart = _meet_only_at_shared_corner(first[pending], second[pending])
        result[pending[apart]] = False
        for index in pending[~apart]:
            result[index] = _noncoplanar_interiors_cross(first[index], second[index], tolerance)
    return result


class _BoxGrid:
    """All overlapping pairs of closed boxes, from a uniform grid.

    Each box is listed in every grid cell it covers; overlapping boxes share
    a cell because the cell index is monotone in the coordinate, and a pair is
    reported only in the lowest cell both cover. Boxes covering many cells go
    to a separate tree. The pairs are the same as from a tree of all boxes.
    """

    def __init__(self, lower, upper):
        self.lower, self.upper = lower, upper
        self.origin = lower.min(axis=0)
        span = float(np.max(upper.max(axis=0) - self.origin))
        typical = float(np.median((upper - lower).max(axis=1)))
        # At most 2**20 cells per axis keeps the cell keys within int64.
        self.size = max(_GRID_CELL_BOXES * typical, span / 2 ** 20, np.finfo(float).tiny)
        self.first, self.last = self._cells(lower), self._cells(upper)
        self.dims = self.last.max(axis=0) + 1
        self.large = np.prod(self.last - self.first + 1, axis=1) > _GRID_LARGE_CELLS
        small = np.flatnonzero(~self.large)
        keys, ids = [], []
        for begin in range(0, len(small), 1 << 20):
            chunk_keys, chunk_ids = self._enumerate(small[begin:begin + (1 << 20)])
            keys.append(chunk_keys)
            ids.append(chunk_ids)
        keys = np.concatenate(keys) if keys else np.zeros(0, dtype=np.int64)
        ids = np.concatenate(ids) if ids else np.zeros(0, dtype=np.int64)
        order = np.argsort(keys, kind="stable")
        self.ids = ids[order]
        self.cell_keys, self.cell_starts = np.unique(keys[order], return_index=True)
        self.cell_stops = np.append(self.cell_starts[1:], len(keys))
        self.large_tree = None
        large = np.flatnonzero(self.large)
        if len(large):
            from rtree.index import Index, Property
            self.large_tree = Index((large.astype(np.int64), lower[large], upper[large]),
                                    properties=Property(dimension=3))

    def _cells(self, points):
        return np.floor((points - self.origin) / self.size).astype(np.int64)

    def _key(self, cells):
        return (cells[:, 0] * self.dims[1] + cells[:, 1]) * self.dims[2] + cells[:, 2]

    def _enumerate(self, boxes):
        """Keys of the cells each box covers, with the box of every key."""
        first = self.first[boxes]
        span = self.last[boxes] - first + 1
        count = np.prod(span, axis=1)
        local = np.arange(int(count.sum()), dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
        sy, sz = np.repeat(span[:, 1], count), np.repeat(span[:, 2], count)
        cells = np.column_stack((np.repeat(first[:, 0], count) + local // (sy * sz),
                                 np.repeat(first[:, 1], count) + (local // sz) % sy,
                                 np.repeat(first[:, 2], count) + local % sz))
        return self._key(cells), np.repeat(boxes, count)

    def pairs(self, start, stop):
        """Overlapping pairs (first < second) found from boxes [start, stop).

        Over all ranges, each pair is reported exactly once.
        """
        lower, upper = self.lower, self.upper
        boxes = np.arange(start, stop, dtype=np.int64)
        small = boxes[~self.large[start:stop]]
        keys, owners = self._enumerate(small)
        position = np.searchsorted(self.cell_keys, keys)
        starts = self.cell_starts[position]
        lengths = self.cell_stops[position] - starts
        entries = np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths - starts, lengths)
        others = self.ids[entries]
        owners, keys = np.repeat(owners, lengths), np.repeat(keys, lengths)
        later = others > owners
        others, owners, keys = others[later], owners[later], keys[later]
        once = keys == self._key(np.maximum(self.first[owners], self.first[others]))
        owners, others = owners[once], others[once]
        overlap = np.all((lower[owners] <= upper[others]) & (lower[others] <= upper[owners]), axis=1)
        first, second = [owners[overlap]], [others[overlap]]
        if self.large_tree is not None:
            # Grid boxes meet every large box here; large boxes meet the later large ones.
            found, counts = self.large_tree.intersection_v(lower[small], upper[small])
            found = np.asarray(found, dtype=np.int64)
            mine = np.repeat(small, np.asarray(counts, dtype=np.int64))
            first.append(np.minimum(mine, found))
            second.append(np.maximum(mine, found))
            large = boxes[self.large[start:stop]]
            if len(large):
                found, counts = self.large_tree.intersection_v(lower[large], upper[large])
                found = np.asarray(found, dtype=np.int64)
                mine = np.repeat(large, np.asarray(counts, dtype=np.int64))
                later = found > mine
                first.append(mine[later])
                second.append(found[later])
        return np.concatenate(first), np.concatenate(second)


class _IndexFailure(Exception):
    """The candidate search could not be set up; carries the report fields."""

    def __init__(self, scope, reason):
        super().__init__(scope, reason)
        self.scope, self.reason = scope, reason


class _FaceScreen:
    """Candidate search and pair tests of one mesh, by ranges of faces.

    Built from plain arrays, so worker processes rebuild the same screen and
    test disjoint face ranges with exactly the serial code.
    """

    def __init__(self, vertices, faces, include_boundary_contacts):
        self.faces = faces
        self.triangles = vertices[faces]
        self.include_boundary_contacts = include_boundary_contacts
        self.tolerance = max(float(np.max(np.ptp(vertices, axis=0))) * 1e-10, 1e-12)
        self.lower = self.triangles.min(axis=1) - self.tolerance
        self.upper = self.triangles.max(axis=1) + self.tolerance
        self.grid = None

    def index(self):
        """Build the spatial search of the face bounding boxes."""
        try:
            self.grid = _BoxGrid(self.lower, self.upper)
        except ImportError as exc:
            raise _IndexFailure("backend_unavailable",
                                f"the spatial-index dependency could not be imported ({exc})") from exc
        except Exception as exc:
            raise _IndexFailure("backend_error", f"the spatial index could not be built ({exc})") from exc
        return self

    def screen(self, start, stop):
        """Faces of all intersecting pairs found from faces [start, stop), and the non-adjacent pair count."""
        if self.grid is None:
            self.index()
        faces, triangles = self.faces, self.triangles
        left, right = self.grid.pairs(start, stop)
        adjacent = np.any(faces[right, :, None] == faces[left, None, :], axis=(1, 2))
        flagged = []
        # A shared vertex is not permission for folded/coplanar interiors to
        # overlap. Those contacts can make a PLC impossible to tetrahedralize.
        for selection, boundary_contacts in ((adjacent, False), (~adjacent, self.include_boundary_contacts)):
            first, second = left[selection], right[selection]
            for begin in range(0, len(first), _PAIR_BATCH):
                a, b = first[begin:begin + _PAIR_BATCH], second[begin:begin + _PAIR_BATCH]
                if boundary_contacts:
                    hits = _intersecting_triangles(triangles[a], triangles[b], self.tolerance)
                else:
                    # Only coplanar or mutually straddling pairs can intersect;
                    # the separating-axis test runs on those alone.
                    coplanar, crosses = _plane_sides(triangles[a], triangles[b], self.tolerance)
                    keep = coplanar | crosses
                    a, b = a[keep], b[keep]
                    hits = _intersecting_triangles(triangles[a], triangles[b], self.tolerance,
                                                   include_boundary_contacts=False,
                                                   plane_sides=(coplanar[keep], crosses[keep]))
                flagged.extend((a[hits], b[hits]))
        indices = np.unique(np.concatenate(flagged)) if flagged else np.zeros(0, dtype=np.int64)
        return indices, int(np.count_nonzero(~adjacent))


_WORKER_SCREEN = None


def _start_screen_worker(vertices, faces, include_boundary_contacts):
    # The search is built by the first task, so a failure reaches the caller.
    global _WORKER_SCREEN
    _WORKER_SCREEN = _FaceScreen(vertices, faces, include_boundary_contacts)


def _screen_in_worker(start, stop):
    return _WORKER_SCREEN.screen(start, stop)


def _valid_triangles(vertices, faces):
    """True when ``vertices[faces]`` gives one triangle per face without error."""
    return (vertices.ndim == 2 and vertices.shape[1] == 3 and faces.ndim == 2 and faces.shape[1] == 3
            and -len(vertices) <= int(faces.min()) and int(faces.max()) < len(vertices))


def screen_mesh_intersections(vertices: np.ndarray, faces: np.ndarray,
                              *, include_boundary_contacts: bool = True,
                              **legacy_limits) -> dict:
    """Check all spatially overlapping, topologically non-adjacent faces.

    Shared-vertex neighbours may touch at their common boundary, but their
    interiors must not overlap. Closure and winding are checked separately.
    Candidate pairs are queried and tested in batches of faces, in worker
    processes when there are several; retired budget arguments warn and
    never skip a large mesh.
    """
    warn_retired_options(legacy_limits, operation='Mesh intersection screening')
    report = {"self_intersecting_faces": None, "screening_scope": "not_run",
              "screening_method": "Triangle separating-axis test with shared-boundary handling",
              "boundary_contacts_included": bool(include_boundary_contacts),
              "adjacent_face_interiors_checked": True,
              "screened_candidate_pairs": 0}
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
    if not len(faces):
        report.update(self_intersecting_faces=0, screening_scope="full")
        return report
    from pylcss.process_utils import worker_process_count, worker_process_pool

    ranges = [(start, min(start + _QUERY_BATCH, len(faces))) for start in range(0, len(faces), _QUERY_BATCH)]
    workers = worker_process_count(len(ranges))
    # Invalid face indices raise here, as from the serial screen.
    screen = None if workers > 1 and _valid_triangles(vertices, faces) else _FaceScreen(
        vertices, faces, bool(include_boundary_contacts))
    flagged = np.zeros(len(faces), dtype=bool)
    try:
        if screen is None:
            with worker_process_pool(workers, _start_screen_worker,
                                     (vertices, faces, bool(include_boundary_contacts))) as pool:
                results = list(pool.map(_screen_in_worker, *zip(*ranges)))
        else:
            screen.index()
            results = [screen.screen(start, stop) for start, stop in ranges]
        for indices, pairs in results:
            flagged[indices] = True
            report['screened_candidate_pairs'] += pairs
    except _IndexFailure as failure:
        report.update(screening_scope=failure.scope, screening_reason=failure.reason)
        return report
    except Exception as exc:
        report.update(screening_scope="screening_error", screening_reason=f"the geometric check failed ({exc})")
        report["self_intersecting_faces"] = int(np.count_nonzero(flagged)) or None
        return report
    report.update(self_intersecting_faces=int(np.count_nonzero(flagged)), screening_scope="full")
    return report
