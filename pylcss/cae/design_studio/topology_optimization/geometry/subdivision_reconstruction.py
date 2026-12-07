# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Catmull-Clark surface reconstruction of a topology optimisation boundary.

The control net of a Catmull-Clark subdivision surface is fitted to the
smoothed boundary mesh, following the surface-fitting idea of Wang & Ma,
CAGD 127 (2026) 102557. Each control quad becomes one bicubic patch. In
regular regions this patch is the exact limit surface (a uniform bicubic
B-spline). At extraordinary vertices it is the bicubic approximation of
Loop & Schaefer, ACM TOG 27(1) (2008). Neighbouring patches are built from
the same boundary control points, so the network is watertight by
construction and needs no seam repair or retry.

The fit is a thin-plate smoothing spline with a physical length scale set by
the voxel size of the topology result. The boundary mesh is a density
isosurface: it carries contour ripples about one voxel long, which the
density field cannot resolve. The fit removes them; shapes at the minimum
member size (three voxels) and above are kept.

The control quads are as large as the minimum member size of the study;
detail below the member size is not kept. A net that cannot keep the
boundary topology is refined as a whole. If no density keeps it, a closed net
may close tunnels narrower than a voxel (see build_control_mesh); the CAD
report states how many.

B-Rep faces: separatrices traced from the extraordinary vertices of the net
split the surface into rectangles of patches. Every border line is one
B-spline curve shared by both neighbours, and every region is one B-spline
face, C2 inside, fitted to its own border curves and the surface with
tangent-plane continuity across borders.

Pipeline: closed quad control mesh (Instant Meshes) -> linear patch operator
-> sparse penalised least-squares fit of the control points -> separatrix
layout and shared border curves -> one fitted B-spline face per region ->
one sewing pass -> solid.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import logging
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..configuration.length_scale import MIN_FEATURE_ELEMENTS

logger = logging.getLogger(__name__)


class SubdivisionReconstructionError(RuntimeError):
    """The boundary could not be converted into a closed subdivision surface."""


@dataclass(frozen=True)
class SubdivisionConfig:
    # Lengths below are in voxel edge lengths of the topology result: the
    # density field cannot describe shape detail finer than its voxels.
    # Control-net quad edge: the minimum member size. The CAD driver sets it
    # from the study (at least MIN_FEATURE_ELEMENTS voxels).
    control_quad_size_voxels: float = MIN_FEATURE_ELEMENTS
    # Coarse nets can leave holes at thin members; the quad density then grows.
    density_growth: float = 1.6
    max_density_increases: int = 4
    instant_meshes_timeout_s: float = 60.
    samples_per_side: int = 4          # fitting samples per patch side
    fit_iterations: int = 6
    reverse_weight: float = 0.5        # target -> surface term, relative to surface -> target
    # Thin-plate smoothing spline: wavelength (voxels) at which the fit keeps
    # half the amplitude of the boundary mesh; a wave of length L keeps
    # 1 / (1 + (wavelength / L)^4). The minimum member size (three voxels) is
    # the shortest shape the density filter lets the optimiser create.
    smoothing_wavelength_voxels: float = MIN_FEATURE_ELEMENTS
    extraordinary_tangent_planes: bool = True
    sew_relative_tolerance: float = 1e-6


# ---------------------------------------------------------------------------
# Control mesh
# ---------------------------------------------------------------------------

def quad_half_edge_twins(quads: np.ndarray, n_vertices: int) -> np.ndarray:
    """Return the opposite half-edge of every quad edge (index 4*face + k).

    Half-edge k of a face runs from corner k to corner k+1. A closed,
    consistently oriented 2-manifold has exactly one reversed partner for
    every half-edge; anything else is rejected.
    """
    quads = np.asarray(quads, dtype=np.int64)
    tails = np.roll(quads, -1, axis=1)
    keys = (quads * n_vertices + tails).ravel()
    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    if np.any(sorted_keys[1:] == sorted_keys[:-1]):
        raise SubdivisionReconstructionError('Control mesh has non-manifold or inconsistently oriented edges')
    reverse = (tails * n_vertices + quads).ravel()
    position = np.searchsorted(sorted_keys, reverse)
    position = np.minimum(position, len(sorted_keys) - 1)
    found = sorted_keys[position] == reverse
    if not np.all(found):
        raise SubdivisionReconstructionError(
            f'Control mesh is open: {int(np.count_nonzero(~found))} boundary half-edges')
    return order[position]


def vertex_fan_count(quads: np.ndarray, twins: np.ndarray) -> np.ndarray:
    """Number of face fans around every vertex (1 for a manifold vertex)."""
    quads = np.asarray(quads, dtype=np.int64)
    half = np.arange(4 * len(quads))
    origin = quads.ravel()
    rotate = twins[(half // 4) * 4 + (half % 4 + 3) % 4]   # next outgoing half-edge around the origin
    seen = np.zeros(len(half), bool)
    fans = np.zeros(int(origin.max()) + 1, np.int64)
    for start in half:
        if seen[start]:
            continue
        fans[origin[start]] += 1
        h = start
        while not seen[h]:
            seen[h] = True
            h = rotate[h]
    return fans


def dissolve_valence_two(vertices, quads):
    """Merge the two quads around every valence-2 vertex into one quad.

    A valence-2 vertex makes the two quads share two edges; their corner
    tangents are parallel and the patch normals there are undefined.
    """
    vertices = np.asarray(vertices, float)
    quads = [list(map(int, q)) for q in np.asarray(quads, dtype=np.int64)]
    removed = 0
    while True:
        valence = np.bincount(np.asarray(quads).ravel(), minlength=len(vertices))
        candidates = np.flatnonzero(valence == 2)
        if not len(candidates):
            break
        incident = {}
        for f, q in enumerate(quads):
            for v in q:
                if valence[v] == 2:
                    incident.setdefault(v, []).append(f)
        dropped, added, touched = set(), [], set()
        for v in candidates:
            f1, f2 = incident[v]
            if {f1, f2} & touched:
                continue
            a = quads[f1][quads[f1].index(v):] + quads[f1][:quads[f1].index(v)]   # v, a, b, c
            b = quads[f2][quads[f2].index(v):] + quads[f2][:quads[f2].index(v)]   # v, c, d, a
            if b[1] != a[3] or b[3] != a[1] or b[2] == a[2]:
                continue
            dropped.update((f1, f2))
            touched.update((f1, f2))
            added.append([a[1], a[2], a[3], b[2]])
        if not added:
            break
        quads = [q for f, q in enumerate(quads) if f not in dropped] + added
        removed += len(added)
    quads = np.asarray(quads, dtype=np.int64)
    used = np.unique(quads)
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[quads], removed


def refine_to_edge_length(vertices, triangles, max_edge, *, max_faces=None):
    """Split every edge longer than `max_edge` at its midpoint; the mesh stays conforming.

    Faces with one, two or three split edges become two, three or four
    triangles in their own plane, so the surface is unchanged. Decimated
    recovery meshes have large flat triangles; Instant Meshes needs input
    sampled more finely than its quads, and closest points need nearby
    reference points.
    """
    vertices = np.asarray(vertices, float)
    faces = np.asarray(triangles, np.int64)
    while True:
        if max_faces is not None and len(faces) > max_faces:
            raise ValueError(f"Surface refinement exceeds the limit of {max_faces:,} triangles.")
        edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, first, inverse = np.unique(edges[:, 0] * len(vertices) + edges[:, 1], return_index=True,
                                      return_inverse=True)
        unique = edges[first]
        split = np.linalg.norm(vertices[unique[:, 0]] - vertices[unique[:, 1]], axis=1) > max_edge
        if not split.any():
            return vertices, faces
        pattern = split[inverse.ravel()].reshape(-1, 3)
        count = pattern.sum(1)
        if max_faces is not None and len(faces) + count.sum() > max_faces:
            raise ValueError(f"Surface refinement exceeds the limit of {max_faces:,} triangles.")
        midpoint = np.full(len(unique), -1, np.int64)
        midpoint[split] = len(vertices) + np.arange(np.count_nonzero(split))
        vertices = np.vstack([vertices, .5 * (vertices[unique[split, 0]] + vertices[unique[split, 1]])])
        mid = midpoint[inverse.ravel()].reshape(-1, 3)          # on edges (0,1), (1,2), (2,0)
        # Rotate each face so a single split edge is edge 0 and an unsplit edge of two is edge 2.
        lead = np.where(count == 1, np.argmax(pattern, 1), np.where(count == 2, (np.argmin(pattern, 1) + 1) % 3, 0))
        order = (lead[:, None] + np.arange(3)) % 3
        a, b, c = np.take_along_axis(faces, order, 1).T
        m0, m1, m2 = np.take_along_axis(mid, order, 1).T
        pieces = [np.stack([a, b, c], 1)[count == 0]]
        one, two, three = count == 1, count == 2, count == 3
        pieces += [np.stack([a, m0, c], 1)[one], np.stack([m0, b, c], 1)[one]]
        pieces += [np.stack([m0, b, m1], 1)[two], np.stack([a, m0, m1], 1)[two], np.stack([a, m1, c], 1)[two]]
        pieces += [np.stack([a, m0, m2], 1)[three], np.stack([m0, b, m1], 1)[three],
                   np.stack([m2, m1, c], 1)[three], np.stack([m0, m1, m2], 1)[three]]
        faces = np.vstack(pieces)


def _instant_meshes(vertices, triangles, quad_size, timeout_s):
    """One Instant Meshes 4-RoSy/4-PoSy pure-quad run with orientation kept.

    The pure-quad output splits every quad of the requested scale once, so
    its edges are half the scale passed to the executable.
    """
    import subprocess
    import tempfile
    from pathlib import Path
    import trimesh
    from pylcss.process_utils import headless_subprocess_kwargs
    from .quad_remeshing import export_tri_mesh_to_obj, get_instant_meshes_executable, load_quad_mesh_from_obj
    from .mesh_topology import triangulate_quad_faces

    executable = get_instant_meshes_executable()
    if executable is None or not Path(executable).is_file():
        raise SubdivisionReconstructionError('The Instant Meshes executable is unavailable')
    with tempfile.TemporaryDirectory(prefix='pylcss_subdivision_') as folder:
        source = export_tri_mesh_to_obj(vertices, triangles, Path(folder) / 'source.obj')
        target = Path(folder) / 'quad.obj'
        subprocess.run([str(executable), '-o', str(target), '-r', '4', '-p', '4', '-s', f'{2. * quad_size:.9g}',
                        '-d', str(source)], check=True, capture_output=True, timeout=timeout_s,
                       **headless_subprocess_kwargs())
        quad_vertices, quads = load_quad_mesh_from_obj(target)
    source_volume = trimesh.Trimesh(vertices, triangles, process=False).volume
    quad_volume = trimesh.Trimesh(quad_vertices, triangulate_quad_faces(quad_vertices, quads), process=False).volume
    if source_volume * quad_volume < 0:
        quads = quads[:, ::-1].copy()
    return quad_vertices, quads


def _defect_sites(vertices, quads, radius, limit=5):
    """Centres of open, non-manifold or pinched spots of a quad mesh, largest clusters first."""
    from scipy.sparse.csgraph import connected_components

    vertices, quads = np.asarray(vertices, float), np.asarray(quads, np.int64)
    edges = np.sort(np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    points = vertices[unique[counts != 2]].mean(axis=1)
    if not len(points):
        try:
            points = vertices[vertex_fan_count(quads, quad_half_edge_twins(quads, len(vertices))) > 1]
        except (SubdivisionReconstructionError, ValueError, IndexError):
            return []
    if not len(points):
        return []
    pairs = cKDTree(points).query_pairs(radius, output_type='ndarray')
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(-np.bincount(labels))[:limit]
    return [[round(float(c), 4) for c in points[labels == label].mean(axis=0)] for label in order]


def build_control_mesh(vertices, triangles, cfg: SubdivisionConfig, progress=None, *, voxel_size):
    """Closed pure-quad control mesh with the topology of the input boundary.

    A net with the boundary's exact topology is preferred at every density. If
    none has it, the closed net that lost the fewest handles is used, but only
    when every quad lies within one voxel of the boundary: a tunnel it closes
    is then narrower than the voxels, which the density field cannot resolve.
    """
    import subprocess
    import trimesh
    from .mesh_topology import mesh_topology_report

    source = mesh_topology_report(vertices, triangles)
    if not source['is_closed'] or source['nonmanifold_edge_count']:
        raise SubdivisionReconstructionError('The boundary mesh must be closed and manifold')
    quad_size = float(cfg.control_quad_size_voxels) * float(voxel_size)
    step = np.sqrt(cfg.density_growth)
    # A net that tears is refined down to one quad per voxel, then up to
    # max_density_increases steps further.
    coarse_steps = max(0, int(np.ceil(np.log(cfg.control_quad_size_voxels) / np.log(step) - 1e-9)))
    attempts = []
    fewer_handles = []      # (closed handles, attempt index, net) of closed nets that lost handles
    for _ in range(cfg.max_density_increases + 1 + coarse_steps):
        if progress:
            progress(f'Quad control mesh ({quad_size:.3g} quad edge)')
        attempt = {'quad_size': quad_size, 'source_euler_characteristic': int(source['euler_characteristic'])}
        attempts.append(attempt)
        result = None
        for run in range(2):            # Instant Meshes occasionally stalls; rerun once
            try:
                result = _instant_meshes(*refine_to_edge_length(vertices, triangles, .5 * quad_size), quad_size,
                                         cfg.instant_meshes_timeout_s)
                break
            except subprocess.TimeoutExpired:
                attempt[f'timeout_{run + 1}'] = True
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                attempt['error'] = str(error)
                break
        if result is not None:
            qv, quads, dissolved = dissolve_valence_two(*result)
            attempt['dissolved_valence_two'] = int(dissolved)
            topo = mesh_topology_report(qv, quads)
            attempt.update(quads=int(len(quads)), boundary_edges=int(topo['boundary_edge_count']),
                           nonmanifold_edges=int(topo['nonmanifold_edge_count']),
                           euler_characteristic=int(topo['euler_characteristic']))
            attempt['defect_sites'] = _defect_sites(qv, quads, 3. * quad_size)
            closed_manifold = (topo['is_closed'] and not topo['nonmanifold_edge_count']
                               and not topo['winding_conflict_count'] and not topo['degenerate_face_count']
                               and topo['connected_components'] == source['connected_components'])
            # Each closed handle raises the Euler characteristic by two.
            lost = topo['euler_characteristic'] - source['euler_characteristic']
            if closed_manifold and lost >= 0 and lost % 2 == 0:
                try:
                    twins = quad_half_edge_twins(quads, len(qv))
                    pinched = int(np.count_nonzero(vertex_fan_count(quads, twins) > 1))
                    if pinched:
                        raise SubdivisionReconstructionError(f'{pinched} non-manifold (pinched) vertices')
                except SubdivisionReconstructionError as error:
                    attempt['rejected'] = str(error)
                else:
                    if not lost:
                        return qv, quads, twins, {'attempts': attempts, 'quads': int(len(quads)),
                                                  'control_points': int(len(qv)), 'quad_size': quad_size}
                    fewer_handles.append((lost // 2, len(attempts) - 1, (qv, quads, twins, quad_size)))
        quad_size /= step
    boundary = trimesh.Trimesh(vertices, triangles, process=False)
    for closed, index, (qv, quads, twins, size) in sorted(fewer_handles, key=lambda item: item[:2]):
        corners = qv[quads]
        probes = np.concatenate([corners.mean(axis=1),
                                 (.5 * (corners + np.roll(corners, -1, axis=1))).reshape(-1, 3)])
        _, distance, _ = trimesh.proximity.closest_point(boundary, probes)
        attempts[index].update(closed_handles=int(closed), net_to_boundary_max=float(distance.max()))
        if float(distance.max()) <= float(voxel_size):
            return qv, quads, twins, {'attempts': attempts, 'quads': int(len(quads)),
                                      'control_points': int(len(qv)), 'quad_size': size,
                                      'closed_handles': int(closed),
                                      'net_to_boundary_max': float(distance.max()),
                                      'net_to_boundary_limit': float(voxel_size)}
        attempts[index]['rejected'] = (f'closes {closed} handle(s); net lies {distance.max():.3g} from the '
                                       f'boundary, above one voxel ({float(voxel_size):.3g})')
    raise SubdivisionReconstructionError(
        'Instant Meshes did not return a closed quad mesh with the input topology: '
        + '; '.join(f"quad edge {a['quad_size']:.3g}: {a.get('boundary_edges', 'no mesh')} open edges, "
                    f"Euler {a.get('euler_characteristic')} (source {a['source_euler_characteristic']})"
                    for a in attempts))


def catmull_clark_refine(quads, n_vertices):
    """One Catmull-Clark step on a closed quad mesh: (sparse map old -> new points, new quads).

    New points are ordered vertices, edge points, face points. The limit
    surface is unchanged; the patches around each extraordinary vertex shrink
    to a quarter of their area, and the rest of the net becomes regular.
    """
    quads = np.asarray(quads, dtype=np.int64)
    n_faces = len(quads)
    half = np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    key = np.sort(half, axis=1)
    edges, edge_of = np.unique(key[:, 0] * n_vertices + key[:, 1], return_inverse=True)
    n_edges = len(edges)
    ends = np.stack((edges // n_vertices, edges % n_vertices), axis=1)
    order = np.argsort(edge_of, kind='stable')
    if np.any(np.bincount(edge_of, minlength=n_edges) != 2):
        raise SubdivisionReconstructionError('Catmull-Clark refinement needs a closed manifold quad mesh')
    edge_faces = np.empty((n_edges, 2), np.int64)
    face_of_half = np.repeat(np.arange(n_faces), 4)
    edge_faces[edge_of[order[0::2]], 0] = face_of_half[order[0::2]]
    edge_faces[edge_of[order[1::2]], 1] = face_of_half[order[1::2]]
    pair = np.repeat(np.arange(n_edges), 2)
    face_points = sparse.csr_matrix((np.full(4 * n_faces, .25), (face_of_half, quads.ravel())),
                                    shape=(n_faces, n_vertices))
    edge_points = (sparse.csr_matrix((np.full(2 * n_edges, .25), (pair, ends.ravel())), shape=(n_edges, n_vertices))
                   + sparse.csr_matrix((np.full(2 * n_edges, .25), (pair, edge_faces.ravel())),
                                       shape=(n_edges, n_faces)) @ face_points)
    valence = np.bincount(quads.ravel(), minlength=n_vertices).astype(float)
    per_vertex = sparse.diags(1. / valence)
    around_faces = sparse.csr_matrix((np.ones(4 * n_faces), (quads.ravel(), face_of_half)),
                                     shape=(n_vertices, n_faces)) @ face_points
    midpoints = sparse.csr_matrix((np.full(2 * n_edges, .5), (pair, ends.ravel())), shape=(n_edges, n_vertices))
    around_edges = sparse.csr_matrix((np.ones(2 * n_edges), (ends.ravel(), pair)),
                                     shape=(n_vertices, n_edges)) @ midpoints
    # (n - 3) / n S + Q / n + 2 R / n with Q, R the mean face points and edge midpoints
    vertex_points = (sparse.diags((valence - 3.) / valence) + per_vertex @ (per_vertex @ around_faces)
                     + 2. * per_vertex @ (per_vertex @ around_edges))
    matrix = sparse.vstack([vertex_points, edge_points, face_points]).tocsr()
    edge_id = n_vertices + edge_of.reshape(n_faces, 4)       # edge k runs from corner k to corner k + 1
    face_id = np.broadcast_to((n_vertices + n_edges + np.arange(n_faces))[:, None], (n_faces, 4))
    refined = np.stack((quads, edge_id, face_id, np.roll(edge_id, 1, axis=1)), axis=2).reshape(-1, 4)
    return matrix, refined


def patch_refinement_levels(quad_size, smoothing_wavelength):
    """Catmull-Clark steps before patch extraction: patch edges at most half the smoothing wavelength.

    Bicubic patches at extraordinary vertices are only approximately G1; the
    defect grows with patch size. Below half the smoothing wavelength the fit
    carries no shape, so smaller irregular patches cost no shape. A net of
    member-size quads (three voxels) needs one step.
    """
    ratio = float(quad_size) / (.5 * float(smoothing_wavelength))
    return max(0, int(np.ceil(np.log2(ratio) - 1e-9))) if ratio > 0 else 0


# ---------------------------------------------------------------------------
# Linear patch operator
# ---------------------------------------------------------------------------

# Bezier index i + 4*j; i runs from corner 0 to corner 1, j from corner 0 to corner 3.
_CORNER = np.array([0 + 4 * 0, 3 + 4 * 0, 3 + 4 * 3, 0 + 4 * 3])
_INTERIOR = np.array([1 + 4 * 1, 2 + 4 * 1, 2 + 4 * 2, 1 + 4 * 2])
# Edge k runs from corner k to corner k+1: point near its start, point near its end.
_EDGE_NEAR_START = np.array([1 + 4 * 0, 3 + 4 * 1, 2 + 4 * 3, 0 + 4 * 2])
_EDGE_NEAR_END = np.array([2 + 4 * 0, 3 + 4 * 2, 1 + 4 * 3, 0 + 4 * 1])


def bezier_patch_operator(quads: np.ndarray, twins: np.ndarray, n_vertices: int) -> sparse.csr_matrix:
    """Sparse map from control points to the 16 Bezier points of every quad.

    Loop & Schaefer (2008): interior points (n v + 2 e+ + 2 e- + d)/(n + 5),
    edge points average the two interior points across an edge, corner points
    average the interior points around a vertex (the Catmull-Clark limit
    position). For valence-4 neighbourhoods this is the exact bicubic B-spline.
    Rows are ordered 16*face + Bezier index.
    """
    quads = np.asarray(quads, dtype=np.int64)
    n_faces = len(quads)
    valence = np.bincount(quads.ravel(), minlength=n_vertices).astype(float)
    n = valence[quads]
    cols = np.stack([quads, np.roll(quads, -1, 1), np.roll(quads, 1, 1), np.roll(quads, -2, 1)], -1)
    weights = np.stack([n, np.full_like(n, 2.), np.full_like(n, 2.), np.ones_like(n)], -1) / (n + 5.)[..., None]
    interior = sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(4 * n_faces), 4), cols.ravel())),
                                 shape=(4 * n_faces, n_vertices))
    corners = quads.ravel()
    incidence = sparse.csr_matrix((1. / valence[corners], (corners, np.arange(4 * n_faces))),
                                  shape=(n_vertices, 4 * n_faces))
    stacked = sparse.vstack([interior, incidence @ interior]).tocsr()   # rows: 4F interior, then N limit points

    face = np.arange(n_faces)[:, None]
    k = np.arange(4)[None, :]
    twin_face, twin_k = twins.reshape(n_faces, 4) // 4, twins.reshape(n_faces, 4) % 4
    rows, cols, vals = [], [], []

    def add(bezier, source_rows, weight):
        rows.append((16 * face + bezier[None, :]).ravel().repeat(1))
        cols.append(np.broadcast_to(source_rows, (n_faces, 4)).ravel())
        vals.append(np.full(4 * n_faces, weight))

    add(_INTERIOR, 4 * face + k, 1.)
    add(_CORNER, 4 * n_faces + quads, 1.)
    add(_EDGE_NEAR_START, 4 * face + k, .5)
    add(_EDGE_NEAR_START, 4 * twin_face + (twin_k + 1) % 4, .5)
    add(_EDGE_NEAR_END, 4 * face + (k + 1) % 4, .5)
    add(_EDGE_NEAR_END, 4 * twin_face + twin_k, .5)
    select = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(16 * n_faces, 4 * n_faces + n_vertices))
    return (select @ stacked).tocsr()


def tangent_plane_at_extraordinary_vertices(poles, quads, n_vertices):
    """Move the edge points around each extraordinary vertex into one plane.

    The plane normal is the sum of the patch corner normals at the vertex.
    Afterwards all patches share the normal at the vertex itself. Every edge
    point is owned by one vertex and is moved identically in both patches
    that use it, so the network stays watertight. Away from the vertex the
    seams of these patches remain only approximately G1.
    """
    poles = np.array(poles, float, copy=True)
    quads = np.asarray(quads, dtype=np.int64)
    valence = np.bincount(quads.ravel(), minlength=n_vertices)
    near_start, near_end = _EDGE_NEAR_START, np.roll(_EDGE_NEAR_END, 1)   # edge k / edge k-1 at corner k
    corner = poles[:, _CORNER]
    normals = np.cross(poles[:, near_start] - corner, poles[:, near_end] - corner)
    summed = np.zeros((n_vertices, 3))
    np.add.at(summed, quads.ravel(), normals.reshape(-1, 3))
    length = np.linalg.norm(summed, axis=1)
    usable = (valence != 4) & (length > 0)
    unit = np.divide(summed, length[:, None], out=np.zeros_like(summed), where=length[:, None] > 0)
    move = usable[quads]
    n = unit[quads]
    for index in (near_start, near_end):
        offset = np.einsum('fkd,fkd->fk', poles[:, index] - corner, n) * move
        poles[:, index] -= offset[..., None] * n
    return poles


def _bernstein(t):
    t = np.asarray(t, float)
    s = 1. - t
    return np.stack([s ** 3, 3 * t * s ** 2, 3 * t ** 2 * s, t ** 3], -1)


def patch_sample_operator(bezier: sparse.csr_matrix, samples_per_side: int) -> sparse.csr_matrix:
    """Points on an interior (u, v) grid of every patch as a linear map of the control points."""
    t = (np.arange(samples_per_side) + .5) / samples_per_side
    bu = _bernstein(t)
    grid = np.einsum('ai,bj->baji', bu, bu).reshape(samples_per_side ** 2, 16)   # Bezier index i + 4 j
    n_faces = bezier.shape[0] // 16
    return (sparse.kron(sparse.identity(n_faces, format='csr'), sparse.csr_matrix(grid)) @ bezier).tocsr()


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _bernstein_d1(t):
    t = np.asarray(t, float)
    s = 1. - t
    return np.stack([-3 * s ** 2, 3 * s ** 2 - 6 * t * s, 6 * t * s - 3 * t ** 2, 3 * t ** 2], -1)


def _bernstein_d2(t):
    t = np.asarray(t, float)
    return np.stack([6 - 6 * t, 18 * t - 12, 6 - 18 * t, 6 * t], -1)


def thin_plate_operator(bezier: sparse.csr_matrix, poles: np.ndarray) -> sparse.csr_matrix:
    """Quadratic form of the thin-plate energy of every patch in the control points.

    E = sum over patches of the integral of |x_ss|^2 + 2 |x_st|^2 + |x_tt|^2 dA
    in physical arc lengths s = a u, t = b v, where a and b are the patch side
    lengths of `poles` (the scaling is frozen so the fit stays linear).
    """
    x, w = np.polynomial.legendre.leggauss(4)           # exact for the degree-6 products
    t, w = (x + 1.) / 2., w / 2.
    gram = [(basis(t).T * w) @ basis(t) for basis in (_bernstein, _bernstein_d1, _bernstein_d2)]
    mass, first, second = gram
    # Bezier index i + 4 j with i along u: kron(A_v, B_u).
    k_uu, k_uv, k_vv = np.kron(mass, second), np.kron(first, first), np.kron(second, mass)
    corner = poles[:, _CORNER]
    a = .5 * (np.linalg.norm(corner[:, 1] - corner[:, 0], axis=1) + np.linalg.norm(corner[:, 2] - corner[:, 3], axis=1))
    b = .5 * (np.linalg.norm(corner[:, 3] - corner[:, 0], axis=1) + np.linalg.norm(corner[:, 2] - corner[:, 1], axis=1))
    a, b = np.maximum(a, 1e-12 * a.max()), np.maximum(b, 1e-12 * b.max())
    blocks = ((b / a ** 3)[:, None, None] * k_uu + (2. / (a * b))[:, None, None] * k_uv
              + (a / b ** 3)[:, None, None] * k_vv)
    n_faces = len(poles)
    index = 16 * np.arange(n_faces)[:, None, None] + np.arange(16)
    rows = np.broadcast_to(index.transpose(0, 2, 1), blocks.shape)
    cols = np.broadcast_to(index, blocks.shape)
    energy = sparse.csr_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(16 * n_faces, 16 * n_faces))
    return (bezier.T @ energy @ bezier).tocsr()


def _sample_areas(poles, samples_per_side):
    """Surface area represented by every fitting sample (same order as patch_sample_operator)."""
    t = (np.arange(samples_per_side) + .5) / samples_per_side
    bu, du = _bernstein(t), _bernstein_d1(t)
    grid = poles.reshape(-1, 4, 4, 3)                    # [face, j, i, xyz]
    xu = np.einsum('ai,bj,fjid->fbad', du, bu, grid)
    xv = np.einsum('ai,bj,fjid->fbad', bu, du, grid)
    return (np.linalg.norm(np.cross(xu, xv), axis=-1) / samples_per_side ** 2).reshape(-1)


def fit_control_points(initial, quads, bezier, target_vertices, target_faces, cfg: SubdivisionConfig,
                       progress=None, *, voxel_size, penalty=None):
    """Thin-plate smoothing spline: alternate closest-point matching and one sparse solve.

    Minimises the area-weighted squared distance to the boundary mesh plus
    beta times the thin-plate energy of the patch network. With
    beta = w / k^4 (w: data weight per area, k = 2 pi / wavelength) a surface
    wave of wave number q keeps 1 / (1 + (q / k)^4) of its amplitude, so the
    smoothing scale is a physical length tied to the voxel size and does not
    depend on how finely the control net or the boundary mesh is sampled.
    `penalty(points)` adds a homogeneous quadratic term, linearised at the
    current points (the tangent-plane term across region-face borders).
    """
    import trimesh

    target = trimesh.Trimesh(target_vertices, target_faces, process=False)
    reference = np.vstack([target.vertices, target.triangles_center])
    normals = np.vstack([target.vertex_normals, target.face_normals])
    reference_tree = cKDTree(reference)
    sample = patch_sample_operator(bezier, cfg.samples_per_side)
    reverse = np.asarray(target.vertices)
    initial_poles = (bezier @ np.asarray(initial, float)).reshape(-1, 16, 3)
    sample_area = _sample_areas(initial_poles, cfg.samples_per_side)
    data = (sample.T @ sparse.diags(sample_area) @ sample).tocsr()
    vertex_area = np.zeros(len(reverse))
    np.add.at(vertex_area, np.asarray(target.faces).ravel(), np.repeat(target.area_faces / 3., 3))
    reverse_area = cfg.reverse_weight * vertex_area * sample_area.sum() / max(vertex_area.sum(), 1e-300)
    wavelength = float(cfg.smoothing_wavelength_voxels) * float(voxel_size)
    beta = (1. + cfg.reverse_weight) * (wavelength / (2. * np.pi)) ** 4
    smoothing = beta * thin_plate_operator(bezier, initial_poles)
    points = np.asarray(initial, float).copy()
    history = []
    for iteration in range(cfg.fit_iterations):
        if progress:
            progress(f'Fitting control points ({iteration + 1}/{cfg.fit_iterations})')
        surface = sample @ points
        distance, nearest = reference_tree.query(surface, workers=-1)
        offset = np.einsum('ij,ij->i', surface - reference[nearest], normals[nearest])
        footpoints = surface - offset[:, None] * normals[nearest]
        _, owner = cKDTree(surface).query(reverse, workers=-1)
        owned = sample[owner]
        matrix = data + owned.T @ sparse.diags(reverse_area) @ owned + smoothing
        if penalty is not None:
            matrix = matrix + penalty(points)
        rhs =sample.T @ (sample_area[:, None] * footpoints) + owned.T @ (reverse_area[:, None] * reverse)
        points = splu(matrix.tocsc()).solve(rhs)
        history.append({'iteration': iteration + 1,
                        'mean_abs_plane_distance': float(np.mean(np.abs(offset))),
                        'max_abs_plane_distance': float(np.max(np.abs(offset)))})
    return points, history, {'method': 'Thin-plate smoothing spline on the patch network',
                             'voxel_size': float(voxel_size), 'half_amplitude_wavelength': wavelength,
                             'thin_plate_weight': float(beta)}


def measure_deviation(poles, target_vertices, target_faces, *, samples_per_side=6, maximum_points=40000,
                      seed=0):
    """Two-sided sampled distance between the patch network and the target mesh."""
    import trimesh

    target = trimesh.Trimesh(target_vertices, target_faces, process=False)
    t = (np.arange(samples_per_side) + .5) / samples_per_side
    bu = _bernstein(t)
    grid = np.einsum('ai,bj->baji', bu, bu).reshape(-1, 16)
    surface = np.einsum('sk,fkd->fsd', grid, poles).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(surface), min(maximum_points, len(surface)), replace=False)
    _, forward, _ = trimesh.proximity.closest_point(target, surface[pick])
    # Target -> surface: nearest dense surface sample (an upper bound on the true distance).
    reverse, _ = cKDTree(surface).query(np.asarray(target.vertices), workers=-1)
    scale = float(np.linalg.norm(np.ptp(target.vertices, axis=0)))
    return {'surface_to_target_mean': float(np.mean(forward)),
            'surface_to_target_p99': float(np.percentile(forward, 99)),
            'surface_to_target_max': float(np.max(forward)),
            'target_to_surface_mean_upper': float(np.mean(reverse)),
            'target_to_surface_max_upper': float(np.max(reverse)),
            'bounding_box_diagonal': scale,
            'sampled_points': int(len(pick))}


def _patch_normals(poles, u, v):
    bu, bv = _bernstein(u), _bernstein(v)
    du, dv = _bernstein_d1(u), _bernstein_d1(v)
    grid = poles.reshape(*poles.shape[:-2], 4, 4, 3)          # [..., j, i, xyz]
    xu = np.einsum('...i,...j,...jid->...d', du, bv, grid)
    xv = np.einsum('...i,...j,...jid->...d', bu, dv, grid)
    n = np.cross(xu, xv)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-300)


_EDGE_UV = (lambda t: (t, 0 * t), lambda t: (1 + 0 * t, t), lambda t: (1 - t, 1 + 0 * t), lambda t: (0 * t, 1 - t))


def seam_normal_angles(poles, quads, twins, n_vertices, samples=7, groups=None):
    """Sampled normal angle (degrees) across every patch seam.

    Returns statistics for seams that touch an extraordinary vertex and for
    the others; the latter are C1 by construction and serve as a check. With
    `groups` (B-Rep face of every patch) also for seams on face borders and
    inside faces.
    """
    quads = np.asarray(quads, dtype=np.int64)
    valence = np.bincount(quads.ravel(), minlength=n_vertices)
    half = np.arange(4 * len(quads))
    first = half < twins                       # each seam once
    h, g = half[first], twins[first]
    t = np.linspace(0., 1., samples)
    angles = np.empty((len(h), samples))
    for k in range(4):
        sel = np.flatnonzero(h % 4 == k)
        normals_f = _patch_normals(poles[h[sel] // 4][:, None], *(c[None] for c in _EDGE_UV[k](t)))
        for kg in range(4):
            pick = g[sel] % 4 == kg
            if not pick.any():
                continue
            normals_g = _patch_normals(poles[g[sel[pick]] // 4][:, None], *(c[None] for c in _EDGE_UV[kg](1 - t)))
            dots = np.einsum('fsd,fsd->fs', normals_f[pick], normals_g)
            angles[sel[pick]] = np.degrees(np.arccos(np.clip(dots, -1., 1.)))
    ends = np.stack([quads.ravel()[h], quads.ravel()[(h // 4) * 4 + (h % 4 + 1) % 4]], 1)
    irregular = np.any(valence[ends] != 4, axis=1)
    worst = angles.max(axis=1)

    def stats(mask):
        if not mask.any():
            return {'seams': 0}
        return {'seams': int(mask.sum()), 'max_deg': float(worst[mask].max()),
                'p99_deg': float(np.percentile(worst[mask], 99)), 'mean_deg': float(worst[mask].mean()),
                'over_1_deg': int(np.count_nonzero(worst[mask] > 1.)),
                'over_5_deg': int(np.count_nonzero(worst[mask] > 5.))}

    result = {'seams_at_extraordinary_vertices': stats(irregular), 'other_seams': stats(~irregular),
              'samples_per_seam': int(samples)}
    if groups is not None:
        border = groups[h // 4] != groups[g // 4]
        result.update(face_border_seams=stats(border), seams_inside_faces=stats(~border))
    return result


# ---------------------------------------------------------------------------
# Rectangles of patches
# ---------------------------------------------------------------------------

def _rectangle_cover(twins, groups, *, blocked=None):
    """Cover the quads with rectangles of quads that carry the same group label.

    Each block is a list of rows; each row lists (face, exit edge) pairs,
    where the exit edge is the face's edge crossed when moving to the next
    column (block +U). Block +V crosses edge (exit + 1) % 4 because all faces
    share one orientation. Half-edges marked in `blocked` are never crossed,
    so a region that touches itself along a separatrix slit stays cut open.
    """
    groups = np.asarray(groups)
    n_faces = len(groups)
    assigned = np.zeros(n_faces, bool)
    current = [None]

    def can_cross(face, edge):
        return blocked is None or not blocked[4 * face + edge]

    def across(face, edge):
        """Neighbour across `edge` and its edge that continues in the same direction."""
        twin = int(twins[4 * face + edge])
        return twin // 4, (twin % 4 + 2) % 4

    def free(face):
        return groups[face] == current[0] and not assigned[face]

    def walk(face, edge):
        line, seen = [(face, edge)], {face}
        while True:
            if not can_cross(*line[-1]):
                break
            g, ge = across(*line[-1])
            if not free(g) or g in seen:
                break
            line.append((g, ge))
            seen.add(g)
        if len(line) > 1 and across(*line[-1])[0] == line[0][0]:
            line.pop()      # a closed loop would give a face glued to itself
        return line

    def grow(face, u_edge):
        # Move to the -U, -V corner of the free region, then grow +U and +V.
        face, back = walk(face, (u_edge + 2) % 4)[-1]
        u_edge = (back + 2) % 4
        face, back = walk(face, (u_edge + 3) % 4)[-1]
        u_edge = (back + 1) % 4
        rows = [walk(face, u_edge)]
        used = {f for f, _ in rows[0]}
        while True:
            row = []
            for f, e in rows[-1]:
                if not can_cross(f, (e + 1) % 4):
                    break
                g, v_exit = across(f, (e + 1) % 4)
                if not free(g) or g in used:
                    break
                row.append((g, (v_exit + 3) % 4))
            if (len(row) < len(rows[-1]) or len({f for f, _ in row}) != len(row)
                    or any(not can_cross(*row[i]) or across(*row[i]) != row[i + 1]
                           for i in range(len(row) - 1))):
                break
            rows.append(row)
            used.update(f for f, _ in row)
        if len(rows) > 1 and any(across(f, (e + 1) % 4)[0] in used for f, e in rows[-1]):
            used.difference_update(f for f, _ in rows.pop())
        while len(rows[0]) > 1 and any(across(*row[-1])[0] in used for row in rows):
            for row in rows:
                used.remove(row.pop()[0])
        return rows

    blocks = []
    for seed in range(n_faces):
        current[0] = groups[seed]
        # The corner walk may start the rectangle elsewhere; repeat until the seed is covered.
        while not assigned[seed]:
            best = max((grow(seed, edge) for edge in (0, 1)), key=lambda rows: len(rows) * len(rows[0]))
            for row in best:
                for f, _ in row:
                    assigned[f] = True
            blocks.append(best)
    return blocks


# Bezier index in the block frame for each exit edge: own (i, j) -> (iU, jV).
def _reindex(edge):
    i, j = np.meshgrid(np.arange(4), np.arange(4), indexing='ij')
    iu, jv = {1: (i, j), 2: (j, 3 - i), 3: (3 - i, 3 - j), 0: (3 - j, i)}[edge]
    order = np.empty(16, np.int64)
    order[(iu + 4 * jv).ravel()] = (i + 4 * j).ravel()
    return order


_REINDEX = {edge: _reindex(edge) for edge in range(4)}


# ---------------------------------------------------------------------------
# Region faces on the separatrix curve network
# ---------------------------------------------------------------------------

def _separatrix_edges(quads, twins, n_vertices):
    """Boolean mask of half-edges lying on the motorcycle-graph separatrices."""
    quads = np.asarray(quads, dtype=np.int64)
    n_half = 4 * len(quads)
    half = np.arange(n_half)
    face, corner = half // 4, half % 4
    origin = quads.ravel()
    target = quads[face, (corner + 1) % 4]
    rotate = twins[4 * face + (corner + 3) % 4]          # next outgoing half-edge around the origin
    valence = np.bincount(origin, minlength=n_vertices)
    visited = valence != 4
    layout = np.zeros(n_half, bool)
    fronts = np.flatnonzero(valence[origin] != 4).tolist()
    while fronts:
        advancing = []
        for h in fronts:
            if layout[h]:
                continue
            layout[h] = layout[twins[h]] = True
            v = target[h]
            if not visited[v]:
                visited[v] = True
                advancing.append(int(rotate[rotate[twins[h]]]))
        fronts = advancing
    return layout


def separatrix_layout(quads, twins, n_vertices):
    """Region label of every quad from the separatrices of the net (motorcycle graph).

    A trace leaves every extraordinary vertex along each of its edges and runs
    straight on (the opposite edge at each valence-4 vertex) until it reaches a
    vertex or an edge that a trace has already visited. All traces advance one
    edge per step, so the first to arrive passes and later ones end on it
    (Eppstein et al., Motorcycle graphs, SGP 2008). Extraordinary vertices are
    then region corners, every vertex inside a region has valence 4, and every
    region is a rectangle of quads (or a band around a tube without corners).
    """
    from scipy.sparse.csgraph import connected_components

    layout = _separatrix_edges(quads, twins, n_vertices)
    half = np.arange(4 * len(quads))
    keep = np.flatnonzero(~layout & (half < twins))
    graph = sparse.coo_matrix((np.ones(len(keep)), (half[keep] // 4, twins[keep] // 4)), shape=(len(quads),) * 2)
    return connected_components(graph, directed=False)[1]


def _block_sides(block):
    """Half-edges of the four block sides in counter-clockwise order: -V, +U, +V, -U.

    Along -V the half-edges run +U, along +U they run +V, along +V they run -U
    and along -U they run -V.
    """
    bottom = [4 * f + (e + 3) % 4 for f, e in block[0]]
    right = [4 * row[-1][0] + row[-1][1] for row in block]
    top = [4 * f + (e + 1) % 4 for f, e in reversed(block[-1])]
    left = [4 * row[0][0] + (row[0][1] + 2) % 4 for row in reversed(block)]
    return bottom, right, top, left


def _clamped_knots(spans):
    return np.concatenate([np.zeros(4), np.arange(1., spans), np.full(4, float(spans))])


def _insert_knot(knots, poles, x):
    """Boehm knot insertion into a cubic B-spline; `poles` holds one pole per row."""
    s = int(np.searchsorted(knots, x, side='right')) - 1
    new = np.empty((len(poles) + 1,) + poles.shape[1:])
    new[:s - 2] = poles[:s - 2]
    new[s + 1:] = poles[s:]
    for i in range(s - 2, s + 1):
        a = (x - knots[i]) / (knots[i + 3] - knots[i])
        new[i] = (1. - a) * poles[i - 1] + a * poles[i]
    return np.insert(knots, s + 1, x), new


def _split_matrix(spans, start, stop, _cache={}):
    """Poles of the piece [start, stop] of a clamped uniform cubic B-spline with `spans` unit spans.

    The piece is itself a clamped uniform cubic B-spline over stop - start
    spans; the result maps the spans + 3 poles to its stop - start + 3 poles.
    """
    key = (spans, start, stop)
    if key not in _cache:
        knots, poles = _clamped_knots(spans), np.identity(spans + 3)
        for x in (start, stop):
            if 0 < x < spans:
                for _ in range(2):
                    knots, poles = _insert_knot(knots, poles, float(x))
        first = int(np.flatnonzero(knots == start)[-1]) - 3
        last = int(np.flatnonzero(knots == stop)[0]) - 1
        _cache[key] = poles[first:last + 1]
    return _cache[key]


def _periodic_arc_matrix(count):
    """Clamped poles (count + 3) of a `count`-span arc of a uniform periodic cubic B-spline."""
    # Three uniform spans of padding on each side give the exact uniform periodic basis on [3, count + 3].
    return _split_matrix(count + 6, 3, count + 3)[:, 3:count + 6]


def _bezier_matrix(spans, _cache={}):
    """Bezier points (3 spans + 1) of a clamped uniform cubic B-spline from its poles (spans + 3)."""
    if spans not in _cache:
        knots, poles = _clamped_knots(spans), np.identity(spans + 3)
        for x in range(1, spans):
            for _ in range(2):
                knots, poles = _insert_knot(knots, poles, float(x))
        _cache[spans] = poles
    return _cache[spans]


def region_face_network(quads, twins, blocks, positions=None):
    """Curve network and region faces as linear maps of their free poles.

    Every open layout line (a maximal chain of region-boundary edges that some
    region side runs straight through) is one clamped cubic B-spline with a
    knot at every patch vertex; a closed loop without corners is one uniform
    periodic cubic B-spline. A region side is the exact piece of its line
    between the side's corners (knot insertion), so both neighbours of an
    edge use the same curve and the faces meet without gaps. A line that ends
    on another line ends at that line's point; lines that end at the same
    vertex otherwise share one node point. Each region is a clamped cubic
    B-spline face with simple knots at its patch borders (C2 inside); its
    boundary poles come from the lines, its inner poles are free.

    Returns (bezier, faces, report): `bezier` maps the free poles to the 16
    Bezier points of every patch in the patch's own frame (rows 16 * patch +
    index); `faces` lists (block, map from the free poles to the face's
    (m + 3) x (n + 3) poles, U-major) for m x n patches.
    """
    quads = np.asarray(quads, dtype=np.int64)
    n_half = 4 * len(quads)
    half = np.arange(n_half)
    origin = quads.ravel()
    target = quads[half // 4, (half % 4 + 1) % 4]
    edge_id = np.minimum(half, twins)
    block_of = np.empty(len(quads), np.int64)
    for index, block in enumerate(blocks):
        for row in block:
            for f, _ in row:
                block_of[f] = index
    sides = [_block_sides(block) for block in blocks]

    def where(v):
        if positions is None:
            return f'control vertex {int(v)}'
        return f'({", ".join(f"{c:.1f}" for c in np.asarray(positions)[int(v)])})'

    # Lines: region-boundary edges joined where a region side runs straight through a vertex.
    follow = {}
    for block_sides in sides:
        for side in block_sides:
            for h0, h1 in zip(side[:-1], side[1:]):
                v = int(target[h0])
                for a, b in ((int(edge_id[h0]), int(edge_id[h1])), (int(edge_id[h1]), int(edge_id[h0]))):
                    if follow.setdefault((a, v), b) != b:
                        raise SubdivisionReconstructionError(f'Region sides branch at {where(v)}')
    boundary = np.unique(edge_id[block_of[half // 4] != block_of[twins // 4]])
    edge_place, lines, line_closed = {}, [], []     # edge -> (line, index); line: (vertices, edges)
    for e in boundary.tolist():
        if e in edge_place:
            continue
        verts, edges = [int(origin[e]), int(target[e])], [e]
        closed = False
        for forward in (True, False):
            if closed:
                break
            while True:
                tip_edge, tip = (edges[-1], verts[-1]) if forward else (edges[0], verts[0])
                nxt = follow.get((tip_edge, tip))
                if nxt is None:
                    break
                if nxt in edges:
                    if nxt != edges[0] or tip != verts[0]:
                        raise SubdivisionReconstructionError(f'Region boundary line closes on itself at {where(tip)}')
                    closed = True
                    break
                other = int(origin[nxt]) if int(target[nxt]) == tip else int(target[nxt])
                if forward:
                    edges.append(nxt)
                    verts.append(other)
                else:
                    edges.insert(0, nxt)
                    verts.insert(0, other)
        for k, x in enumerate(edges):
            edge_place[x] = (len(lines), k)
        lines.append((verts, edges))
        line_closed.append(closed)
    interior = {}
    for index, ((verts, _), closed) in enumerate(zip(lines, line_closed)):
        span = enumerate(verts[:-1]) if closed else enumerate(verts[1:-1], 1)
        for position, v in span:
            if v in interior:
                raise SubdivisionReconstructionError(f'Region boundary lines cross at {where(v)}')
            interior[v] = (index, position)

    # Free variables: node points, inner/periodic poles of the lines, inner poles of the faces.
    n_var, nodes = 0, {}
    for (verts, _), closed in zip(lines, line_closed):
        if closed:
            continue
        for v in (verts[0], verts[-1]):
            if v not in interior and v not in nodes:
                nodes[v], n_var = n_var, n_var + 1
    line_start = []
    for (_, edges), closed in zip(lines, line_closed):
        line_start.append(n_var)
        n_var += len(edges) if closed else len(edges) + 1
    face_start = []
    for block in blocks:
        face_start.append(n_var)
        n_var += (len(block[0]) + 1) * (len(block) + 1)

    def unit_rows(rows, columns, n_rows):
        return sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(n_rows, n_var))

    def free_poles(index):
        k = len(lines[index][1])
        if line_closed[index]:
            return unit_rows(np.arange(k), line_start[index] + np.arange(k), k)
        return unit_rows(np.arange(1, k + 2), line_start[index] + np.arange(k + 1), k + 3)

    line_poles = []
    for index, ((verts, edges), closed) in enumerate(zip(lines, line_closed)):
        if closed:
            line_poles.append(free_poles(index))
            continue
        k = len(edges)
        ends = []
        for v in (verts[0], verts[-1]):
            if v in nodes:
                ends.append(unit_rows([0], [nodes[v]], 1))
            else:
                other, position = interior[v]
                spans = len(lines[other][1])
                if line_closed[other]:
                    cols = np.array([(position - 1) % spans, position % spans, (position + 1) % spans])
                    weights = sparse.csr_matrix(([1. / 6., 4. / 6., 1. / 6.], ([0, 0, 0], cols)), shape=(1, spans))
                    ends.append((weights @ free_poles(other)).tocsr())
                else:
                    weights = _split_matrix(spans, position, spans)[0]
                    # The end poles of a clamped spline do not reach its inner knots.
                    assert abs(weights[0]) < 1e-12 and abs(weights[-1]) < 1e-12
                    ends.append(sparse.csr_matrix(weights[None]) @ free_poles(other))
        line_poles.append((free_poles(index)
                           + sparse.vstack([ends[0], sparse.csr_matrix((k + 1, n_var)), ends[1]])).tocsr())

    faces, bezier_parts, bezier_rows = [], [], []
    for index, (block, block_sides) in enumerate(zip(blocks, sides)):
        m, n = len(block[0]), len(block)
        cells, pieces = [], []
        for side_index, side in enumerate(block_sides):
            places = [edge_place[int(edge_id[h])] for h in side]
            line = {p[0] for p in places}
            if len(line) != 1:
                raise SubdivisionReconstructionError(
                    f'A region side follows {len(line)} boundary lines near {where(origin[side[0]])}')
            line, first = places[0]
            verts, edges = lines[line]
            spans = len(edges)
            forward = verts[first] == int(origin[side[0]])
            if line_closed[line]:
                step = 1 if forward else -1
                if [p[1] for p in places] != [(first + step * r) % spans for r in range(len(side))]:
                    raise SubdivisionReconstructionError(f'A region side is not one piece of its line near '
                                                         f'{where(origin[side[0]])}')
                arc_start = first if forward else (first - len(side) + 1) % spans
                cols = (arc_start - 1 + np.arange(len(side) + 3)) % spans
                wrap = sparse.csr_matrix((np.ones(len(side) + 3), (np.arange(len(side) + 3), cols)),
                                         shape=(len(side) + 3, spans))
                piece = (sparse.csr_matrix(_periodic_arc_matrix(len(side))) @ wrap @ line_poles[line]).tocsr()
                if not forward:
                    piece = piece[np.arange(piece.shape[0])[::-1]]
            else:
                start, stop = (first, first + len(side)) if forward else (first + 1, first + 1 - len(side))
                if [p[1] for p in places] != list(range(min(start, stop), max(start, stop)))[::(1 if stop > start else -1)]:
                    raise SubdivisionReconstructionError(f'A region side is not one piece of its line near '
                                                         f'{where(origin[side[0]])}')
                piece = sparse.csr_matrix(_split_matrix(spans, min(start, stop), max(start, stop)))
                piece = (piece @ line_poles[line]).tocsr()
                if stop < start:
                    piece = piece[np.arange(piece.shape[0])[::-1]]
            count = piece.shape[0]
            cell = ([(i, 0) for i in range(count)], [(m + 2, j) for j in range(count)],
                    [(m + 2 - i, n + 2) for i in range(count)], [(0, n + 2 - j) for j in range(count)])[side_index]
            cells.append(cell)
            pieces.append(piece)
        seen, rows, stack = {}, [], []
        for cell, piece in zip(cells, pieces):
            for k, (i, j) in enumerate(cell):
                if (i, j) in seen:
                    # Corners come from two lines; both must give the same point expression.
                    difference = abs(seen[(i, j)] - piece[k])
                    if difference.nnz and difference.max() > 1e-9:
                        raise SubdivisionReconstructionError(
                            f'Region corner is not shared by its two boundary lines in region {index}')
                    continue
                seen[(i, j)] = piece[k]
                rows.append(i * (n + 3) + j)
                stack.append(piece[k])
        inner = (np.arange(1, m + 2)[:, None] * (n + 3) + np.arange(1, n + 2)[None, :]).ravel()
        stack.append(unit_rows(np.arange(len(inner)), face_start[index] + np.arange(len(inner)), len(inner)))
        rows = np.concatenate([np.asarray(rows, np.int64), inner])
        grid = sparse.vstack(stack).tocsr()[np.argsort(rows)]
        # Bezier points of every patch, in the patch's own frame.
        expand = sparse.kron(sparse.csr_matrix(_bezier_matrix(m)), sparse.csr_matrix(_bezier_matrix(n)),
                             format='csr')
        select_rows, select_cols = [], []
        for r, row in enumerate(block):
            for c, (f, e) in enumerate(row):
                for jv in range(4):
                    for iu in range(4):
                        select_rows.append(16 * f + _REINDEX[e][iu + 4 * jv])
                        select_cols.append((3 * c + iu) * (3 * n + 1) + 3 * r + jv)
        select = sparse.csr_matrix((np.ones(len(select_cols)), (np.arange(len(select_cols)), select_cols)),
                                   shape=(len(select_cols), expand.shape[0]))
        bezier_parts.append((select @ expand @ grid).tocsr())
        bezier_rows.append(np.asarray(select_rows, np.int64))
        faces.append((block, grid))
    bezier = sparse.vstack(bezier_parts).tocsr()[np.argsort(np.concatenate(bezier_rows))]
    sizes = np.array([len(b) * len(b[0]) for b in blocks])
    report = {'regions': len(blocks), 'lines': len(lines), 'closed_lines': int(sum(line_closed)),
              'nodes': len(nodes), 'patches_per_face_median': float(np.median(sizes)),
              'patches_per_face_max': int(sizes.max()), 'free_poles': int(n_var)}
    return bezier, faces, report


# Sign and derivative of the tangent along half-edge k and of the derivative into the patch.
_EDGE_FRAMES = {0: ((1., 'u'), (1., 'v')), 1: ((1., 'v'), (-1., 'u')),
                2: ((-1., 'u'), (-1., 'v')), 3: ((-1., 'v'), (1., 'u'))}


def _edge_derivative_rows(half_edges, t):
    """Tangent and inward derivative weights on the 16 Bezier points at parameters t along half-edges."""
    tangent = np.empty((len(half_edges), len(t), 16))
    inward = np.empty_like(tangent)
    for k in range(4):
        pick = half_edges % 4 == k
        u, v = _EDGE_UV[k](t)
        d_u = np.einsum('si,sj->sji', _bernstein_d1(u), _bernstein(v)).reshape(-1, 16)
        d_v = np.einsum('si,sj->sji', _bernstein(u), _bernstein_d1(v)).reshape(-1, 16)
        (st, at), (si, ai) = _EDGE_FRAMES[k]
        tangent[pick] = st * (d_u if at == 'u' else d_v)
        inward[pick] = si * (d_u if ai == 'u' else d_v)
    return tangent, inward


def region_tangent_plane_term(bezier, groups, twins, wavelength, samples=5):
    """Tangent-plane (G1) term across the borders of the region faces.

    Both faces of a border share its curve. G1 asks the derivative of one
    face into itself to lie in the plane of the curve tangent and of the
    derivative of the other face: d_A = alpha t + beta d_B. alpha and beta are
    taken from the current surface, which makes the term linear in the poles
    (the usual linearisation of the G1 condition). A normal jump theta costs
    as much as a deviation of wavelength * theta over a strip one wavelength
    wide: the length scale at which the smoothing spline keeps shape.
    Returns penalty(points) -> quadratic form in the free poles.
    """
    n_patches = bezier.shape[0] // 16
    half = np.arange(4 * n_patches)
    border = (half < twins) & (groups[half // 4] != groups[twins // 4])
    h, g = half[border], twins[border]
    t = np.linspace(0., 1., samples)
    step = np.full(samples, 1. / (samples - 1))
    step[[0, -1]] *= .5
    tangent, inward_a = _edge_derivative_rows(h, t)
    _, inward_b = _edge_derivative_rows(g, 1. - t)
    n_rows = len(h) * samples
    rows = np.repeat(np.arange(n_rows), 16)

    def operator(face_of_row, weights):
        cols = (16 * np.repeat(face_of_row, samples)[:, None] + np.arange(16)).ravel()
        return (sparse.csr_matrix((weights.reshape(-1), (rows, cols)), shape=(n_rows, 16 * n_patches)) @ bezier).tocsr()

    along, into_a, into_b = operator(h // 4, tangent), operator(h // 4, inward_a), operator(g // 4, inward_b)
    step = np.tile(step, len(h))

    def penalty(points):
        dt, da, db = along @ points, into_a @ points, into_b @ points
        g11, g12, g22 = (dt * dt).sum(1), (dt * db).sum(1), (db * db).sum(1)
        r1, r2 = (dt * da).sum(1), (db * da).sum(1)
        det = g11 * g22 - g12 ** 2
        usable = det > 1e-9 * g11 * g22
        det = np.where(usable, det, 1.)
        alpha, beta = (r1 * g22 - r2 * g12) / det, (g11 * r2 - g12 * r1) / det
        residual = into_a - sparse.diags(alpha) @ along - sparse.diags(beta) @ into_b
        length = np.sqrt(g11) * step
        weight = np.where(usable, length * wavelength ** 3 / np.maximum((da * da).sum(1), 1e-300), 0.)
        return (residual.T @ sparse.diags(weight) @ residual).tocsr()

    return penalty


def region_faces(patch_quads, patch_twins, n_patch, reference_poles, target_vertices, target_triangles,
                 cfg: SubdivisionConfig, progress=None, *, voxel_size):
    """Fit one B-spline face per separatrix region, bounded by the shared curve network.

    The free poles start from the least-squares projection of the patch
    network (`reference_poles`) and are then fitted to the target with the
    same thin-plate smoothing spline plus the tangent-plane term across
    region borders. Returns (patch poles, face pole grids, group per patch,
    report).
    """
    from scipy.sparse.csgraph import connected_components

    layout = _separatrix_edges(patch_quads, patch_twins, n_patch)
    half = np.arange(4 * len(patch_quads))
    keep = np.flatnonzero(~layout & (half < patch_twins))
    graph = sparse.coo_matrix((np.ones(len(keep)), (half[keep] // 4, patch_twins[keep] // 4)),
                              shape=(len(patch_quads),) * 2)
    labels = connected_components(graph, directed=False)[1]
    blocks = _rectangle_cover(patch_twins, labels, blocked=layout)
    positions = _limit_points(reference_poles, patch_quads, n_patch)
    bezier, faces, network = region_face_network(patch_quads, patch_twins, blocks, positions=positions)
    groups = np.empty(len(patch_quads), np.int64)
    for index, (block, _) in enumerate(faces):
        for row in block:
            for f, _ in row:
                groups[f] = index
    normal = (bezier.T @ bezier).tocsc()
    normal = normal + sparse.identity(normal.shape[0]) * (1e-12 * normal.diagonal().mean())
    start = splu(normal).solve(bezier.T @ reference_poles.reshape(-1, 3))
    wavelength = float(cfg.smoothing_wavelength_voxels) * float(voxel_size)
    penalty = region_tangent_plane_term(bezier, groups, patch_twins, wavelength)
    points, history, _ = fit_control_points(start, patch_quads, bezier, target_vertices, target_triangles, cfg,
                                            progress, voxel_size=voxel_size, penalty=penalty)
    poles = (bezier @ points).reshape(-1, 16, 3)
    grids = [(grid @ points).reshape(len(block[0]) + 3, len(block) + 3, 3) for block, grid in faces]
    network.update(method='Separatrix layout of the control net (motorcycle graph); one clamped cubic B-spline '
                          'per layout line, region sides are exact pieces of the lines; one cubic B-spline face '
                          'per region (C2 inside), fitted with the smoothing spline and a tangent-plane term '
                          'across region borders',
                   regions_before_rectangles=int(labels.max()) + 1, fit_history=history)
    return poles, grids, groups, network


# ---------------------------------------------------------------------------
# B-Rep
# ---------------------------------------------------------------------------

def _face_from_grid(grid, tolerance):
    """One clamped uniform cubic B-spline face from its (m + 3) x (n + 3) poles (U-major)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.gp import gp_Pnt

    rows, cols = grid.shape[:2]
    poles = TColgp_Array2OfPnt(1, rows, 1, cols)
    for i in range(rows):
        for j in range(cols):
            x, y, z = grid[i, j]
            poles.SetValue(i + 1, j + 1, gp_Pnt(float(x), float(y), float(z)))

    def knots(spans):
        values, mults = TColStd_Array1OfReal(1, spans + 1), TColStd_Array1OfInteger(1, spans + 1)
        for k in range(spans + 1):
            values.SetValue(k + 1, float(k))
            mults.SetValue(k + 1, 4 if k in (0, spans) else 1)
        return values, mults

    (u_knots, u_mults), (v_knots, v_mults) = knots(rows - 3), knots(cols - 3)
    surface = Geom_BSplineSurface(poles, u_knots, v_knots, u_mults, v_mults, 3, 3)
    return BRepBuilderAPI_MakeFace(surface, tolerance).Face()


def sew_solid(faces, tolerance):
    """Sew watertight patches once and close them into outward solids.

    Every closed shell bounds material or a cavity, by how many other shells
    enclose it: an even count is a body, an odd count an enclosed cavity of
    the innermost shell around it. Several bodies return as one compound.
    """
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepLib import BRepLib
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_IN, TopAbs_SHELL, TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    sewing = BRepBuilderAPI_Sewing(tolerance)
    for face in faces:
        sewing.Add(face)
    sewing.Perform()
    sewn = sewing.SewedShape()
    report = {'free_edges': int(sewing.NbFreeEdges()), 'multiple_edges': int(sewing.NbMultipleEdges()),
              'degenerated_shapes': int(sewing.NbDegeneratedShapes())}
    explorer = TopExp_Explorer(sewn, TopAbs_SHELL)
    shells = []
    while explorer.More():
        shells.append(TopoDS.Shell_s(explorer.Current()))
        explorer.Next()
    report['shells'] = len(shells)
    if report['free_edges'] or not shells or not all(BRep_Tool.IsClosed_s(shell) for shell in shells):
        raise SubdivisionReconstructionError(f'Sewing did not produce closed shells: {report}')
    if len(shells) == 1:
        solid = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
        BRepLib.OrientClosedSolid_s(solid)
        report.update(solid_count=1, cavity_shell_count=0)
        return solid, report

    enclosed = []
    for shell in shells:
        region = BRepBuilderAPI_MakeSolid(shell).Solid()
        BRepLib.OrientClosedSolid_s(region)
        enclosed.append(region)
    volumes = [solid_volume(region) for region in enclosed]
    probes = []
    for shell in shells:
        vertex = TopExp_Explorer(shell, TopAbs_VERTEX)
        probes.append(BRep_Tool.Pnt_s(TopoDS.Vertex_s(vertex.Current())))
    containers = [[j for j, region in enumerate(enclosed) if j != i
                   and BRepClass3d_SolidClassifier(region, probes[i], tolerance).State() == TopAbs_IN]
                  for i in range(len(shells))]
    bodies = [i for i in range(len(shells)) if len(containers[i]) % 2 == 0]
    cavities = {i: [] for i in bodies}
    for i in range(len(shells)):
        if len(containers[i]) % 2:
            cavities[min(containers[i], key=lambda j: volumes[j])].append(i)
    def outward(region):
        # The shell as oriented in its own solid: material on its inner side.
        return TopoDS.Shell_s(TopExp_Explorer(region, TopAbs_SHELL).Current())

    solids = []
    for body in bodies:
        builder = BRepBuilderAPI_MakeSolid(outward(enclosed[body]))
        for cavity in cavities[body]:
            builder.Add(TopoDS.Shell_s(outward(enclosed[cavity]).Reversed()))
        solid = builder.Solid()
        expected = volumes[body] - sum(volumes[cavity] for cavity in cavities[body])
        if abs(solid_volume(solid) - expected) > 1e-4 * volumes[body]:
            raise SubdivisionReconstructionError('A sewn body with cavities did not enclose the expected volume')
        solids.append(solid)
    report.update(solid_count=len(solids), cavity_shell_count=len(shells) - len(bodies))
    if len(solids) == 1:
        return solids[0], report
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for solid in solids:
        builder.Add(compound, solid)
    return compound, report


def solid_volume(shape, relative_tolerance=1e-7):
    """Volume with adaptive integration; the default Gauss rule is inaccurate on large B-spline faces."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties, relative_tolerance)
    return float(properties.Mass())


def build_brep(grids, cfg: SubdivisionConfig, scale):
    """Sew the region faces (pole grids) into closed solids, with their cavities."""
    tolerance = max(scale * cfg.sew_relative_tolerance, 1e-9)
    solid, report = sew_solid([_face_from_grid(grid, tolerance) for grid in grids], tolerance)
    report.update(face_count=len(grids), sew_tolerance=tolerance)
    return solid, report


# ---------------------------------------------------------------------------
# Driver on a bare boundary mesh
# ---------------------------------------------------------------------------

def reconstruct_subdivision_surface(vertices, triangles, cfg: SubdivisionConfig | None = None, progress=None, *,
                                    voxel_size, fit_target=None):
    """Closed boundary mesh -> (OCC solid, report).

    `voxel_size` is the voxel edge length of the topology result in the units
    of `vertices`; control-net density and smoothing scale follow from it.
    `fit_target` is an optional (vertices, triangles) mesh with the same
    topology that the surface is fitted to instead; the control net is always
    built on the boundary mesh itself.
    """
    cfg = cfg or SubdivisionConfig()
    voxel_size = float(voxel_size)
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('voxel_size must be a positive length')
    # Decimated recovery meshes have large flat triangles: sample them at half a voxel.
    max_edge = .5 * voxel_size
    vertices, triangles = refine_to_edge_length(vertices, triangles, max_edge)
    target_vertices, target_triangles = ((vertices, triangles) if fit_target is None else
                                         refine_to_edge_length(*fit_target, max_edge))
    timings = {}
    clock = time.perf_counter()

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        timings[name] = now - clock
        clock = now

    control_vertices, quads, twins, mesh_report = build_control_mesh(vertices, triangles, cfg, progress,
                                                                     voxel_size=voxel_size)
    lap('control_mesh')
    # The control points stay those of the net; patches come from the refined net.
    levels = patch_refinement_levels(mesh_report['quad_size'], cfg.smoothing_wavelength_voxels * voxel_size)
    refine = sparse.identity(len(control_vertices), format='csr')
    patch_quads, patch_twins, n_patch = quads, twins, len(control_vertices)
    for _ in range(levels):
        step, patch_quads = catmull_clark_refine(patch_quads, n_patch)
        refine, n_patch = (step @ refine).tocsr(), step.shape[0]
        patch_twins = quad_half_edge_twins(patch_quads, n_patch)
    bezier = (bezier_patch_operator(patch_quads, patch_twins, n_patch) @ refine).tocsr()
    points, history, smoothing = fit_control_points(control_vertices, patch_quads, bezier, target_vertices,
                                                    target_triangles, cfg, progress, voxel_size=voxel_size)
    poles = (bezier @ points).reshape(-1, 16, 3)
    if cfg.extraordinary_tangent_planes:
        poles = tangent_plane_at_extraordinary_vertices(poles, patch_quads, n_patch)
    lap('fit')
    if progress:
        progress('Fitting one face per region of the separatrix curve network')
    poles, grids, group_ids, network = region_faces(patch_quads, patch_twins, n_patch, poles, target_vertices,
                                                    target_triangles, cfg, progress, voxel_size=voxel_size)
    lap('region_faces')
    seams = seam_normal_angles(poles, patch_quads, patch_twins, n_patch, groups=group_ids)
    deviation = measure_deviation(poles, target_vertices, target_triangles)
    lap('deviation')
    if progress:
        progress('Building B-Rep faces and sewing')
    scale = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    solid, brep = build_brep(grids, cfg, scale)
    lap('brep')
    valence = np.bincount(quads.ravel(), minlength=len(control_vertices))
    mesh_report.update(patch_refinement_levels=levels, patches=int(len(patch_quads)))
    report = {'method': 'Catmull-Clark control-net fit (Loop-Schaefer bicubic patches at extraordinary '
                        'vertices), refitted as one B-spline face per region of the separatrix curve network',
              'configuration': asdict(cfg), 'control_mesh': mesh_report,
              'extraordinary_vertices': int(np.count_nonzero(valence != 4)),
              'smoothing': smoothing, 'fit_history': history, 'deviation': deviation,
              'seam_normal_angles': seams, 'curve_network': network,
              'brep': brep, 'cad_volume': solid_volume(solid), 'timings_s': timings,
              # Arrays for display; removed before the report is serialised.
              '_arrays': {'control_points': points, 'control_quads': quads, 'quads': patch_quads,
                          'twins': patch_twins, 'poles': poles, 'group_ids': group_ids,
                          'limit_points': _limit_points(poles, patch_quads, n_patch)}}
    return solid, report


def _limit_points(poles, quads, n_vertices):
    """Catmull-Clark limit position of every control point (patch corners)."""
    out = np.empty((n_vertices, 3))
    out[np.asarray(quads).ravel()] = poles[:, _CORNER].reshape(-1, 3)
    return out


def _display_layout(arrays, source_vertices, source_faces, reports):
    """Quad layout on the fitted surface, one group per B-Rep face, for the viewer."""
    quads, twins, groups = arrays['quads'], arrays['twins'], arrays['group_ids']
    vertices = arrays['limit_points']
    half = np.arange(4 * len(quads))
    seam = (half < twins) & (groups[half // 4] != groups[twins // 4])
    h = half[seam]
    edges = np.stack([quads.ravel()[h], quads.ravel()[(h // 4) * 4 + (h % 4 + 1) % 4]], 1)
    centers = vertices[quads].mean(axis=1)
    source_centers = np.asarray(source_vertices)[np.asarray(source_faces)].mean(axis=1)
    _, nearest = cKDTree(centers).query(source_centers, workers=-1)
    return {'vertices': vertices, 'quads': quads, 'group_ids': groups,
            'boundary_edges': np.sort(edges, axis=1), 'group_count': int(groups.max()) + 1,
            'source_group_ids': groups[nearest], 'reports': dict(reports or {})}


# ---------------------------------------------------------------------------
# Exact non-design regions
# ---------------------------------------------------------------------------

def _outward_tool_mesh(shape, voxel_size):
    import trimesh
    points, triangles = shape.tessellate(.02 * voxel_size, .1)
    mesh = trimesh.Trimesh([p.toTuple() for p in points], triangles, process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def heat_smooth(vertices, triangles, values, sigma):
    """Gaussian smoothing of per-vertex values over geodesic width `sigma`.

    One implicit heat step (M + t K) u = M v with t = sigma^2 / 2, lumped vertex
    areas M and the cotangent stiffness K (negative weights clamped to zero so
    the result stays within the range of the input). Thin walls do not leak
    into each other and the width does not depend on the mesh resolution.
    """
    vertices, triangles = np.asarray(vertices, float), np.asarray(triangles, np.int64)
    corners = vertices[triangles]
    rows, cols, weights = [], [], []
    area = np.zeros(len(vertices))
    for k in range(3):
        i, j = triangles[:, (k + 1) % 3], triangles[:, (k + 2) % 3]
        a, b = corners[:, (k + 1) % 3] - corners[:, k], corners[:, (k + 2) % 3] - corners[:, k]
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        cot = np.einsum('ij,ij->i', a, b) / np.maximum(cross, 1e-300)
        rows += [i, j]
        cols += [j, i]
        weights += [.5 * np.clip(cot, 0., 1e3)] * 2
        np.add.at(area, triangles[:, k], cross / 6.)
    off = sparse.coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(len(vertices), len(vertices))).tocsr()
    stiffness = sparse.diags(np.asarray(off.sum(axis=1)).ravel()) - off
    mass = sparse.diags(np.maximum(area, 1e-300))
    return splu((mass + .5 * float(sigma) ** 2 * stiffness).tocsc()).solve(mass @ np.asarray(values, float))


def extend_across_restored_surfaces(vertices, triangles, payload, voxel_size, *, void_axial_margin=.02,
                                    void_radial_margin=0.):
    """Move design-surface regions that lie on exactly restored surfaces one voxel across them.

    Where material touches the design-space boundary, a void or a non-design
    solid, the design isosurface lies on that surface (within half a voxel).
    A smooth fit would graze it there, and the restoring Booleans fail or stall
    on grazing intersections. Across these surfaces the exact geometry replaces
    the fit anyway: regions on the source boundary move outward (the common
    clips them back), regions on a void move into the void (cut back) and
    regions on a non-design solid move into it (fused back). The fitted surface
    then crosses every exact surface transversally. The regions are only
    known to a voxel: the contact indicator is smoothed over one voxel and
    scales each vertex's move along the normal of its nearest exact surface,
    so a clipped outline is a smooth curve and not the staircase of the mesh
    the region was detected on, while edges between two contact faces keep
    their full move and stay sharp.
    """
    import trimesh
    from .cad_features import _coerce_to_solid, _collect_passive_tools

    vertices, triangles = refine_to_edge_length(vertices, triangles, .5 * voxel_size)
    solids, cuts, _ = _collect_passive_tools(payload, void_axial_margin=void_axial_margin,
                                             void_radial_margin=void_radial_margin)
    source = _coerce_to_solid(payload.get('source_cad_shape')) if isinstance(payload, dict) else None
    # (tool, design normal along +/- tool normal, move along +/- tool normal)
    tools = (([('source boundary', source, 1., 1.)] if source is not None else [])
             + [('void', tool, -1., -1.) for tool in cuts]
             + [('non-design solid', solid, 1., -1.) for tool in solids for solid in tool.Solids()])
    normals = trimesh.Trimesh(vertices, triangles, process=False).vertex_normals
    push = np.zeros_like(vertices)
    moved = np.zeros(len(vertices), bool)
    nearest_offset = np.full(len(vertices), np.inf)
    counts = {}
    reach, margin, band = .5 * voxel_size, float(voxel_size), 3. * voxel_size
    for name, shape, facing, direction in tools:
        mesh = _outward_tool_mesh(shape, voxel_size)
        # Triangle centres of the tool surface refined to half-voxel edges; the
        # offset to the plane of the nearest one is the distance to the surface.
        tool_vertices, tool_faces = refine_to_edge_length(mesh.vertices, mesh.faces, .5 * voxel_size)
        corners = tool_vertices[tool_faces]
        centres = corners.mean(axis=1)
        tool_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        tool_normals /= np.maximum(np.linalg.norm(tool_normals, axis=1, keepdims=True), 1e-300)
        distance, nearest = cKDTree(centres).query(vertices, distance_upper_bound=band, workers=-1)
        near = np.flatnonzero(np.isfinite(distance) & ~moved)
        normal = tool_normals[nearest[near]]
        offset = np.einsum('ij,ij->i', vertices[near] - centres[nearest[near]], normal)
        on_surface = (np.abs(offset) < reach) & (facing * np.einsum('ij,ij->i', normals[near], normal) > .5)
        index = near[on_surface]
        push[index] = (direction * margin - offset[on_surface])[:, None] * normal[on_surface]
        moved[index] = True
        counts[name] = counts.get(name, 0) + int(len(index))
        # Near a contact region but not on the surface: one voxel along the
        # normal of the nearest exact surface, scaled by the smoothed indicator.
        closer = ~on_surface & (np.abs(offset) < nearest_offset[near])
        push[near[closer]] = direction * margin * normal[closer]
        nearest_offset[near[closer]] = np.abs(offset[closer])
    moved_to = np.array(vertices, float, copy=True)
    if moved.any():
        weight = np.clip(heat_smooth(vertices, triangles, moved.astype(float), voxel_size), 0., 1.)
        moved_to += weight[:, None] * push
    return moved_to, triangles, {'method': 'Design-surface regions on exact surfaces moved one voxel across them, '
                                           'contact indicator smoothed over one voxel',
                                 'moved_vertices': int(moved.sum()), 'vertices': int(len(vertices)),
                                 'by_surface': counts, 'distance': margin, 'smoothing_width': float(voxel_size)}


def _sampled_volume(region, inside=(), outside=(), cells=8):
    """Volume of `region` that lies inside every `inside` shape and outside every `outside` shape.

    A Boolean between coincident or grazing faces can fail silently and
    return an operand unchanged, so a volume it reports is confirmed by
    point classification, which intersects no surfaces. Each solid of the
    region is sampled at the cell centres of a regular grid over its own
    bounding box; the share of its interior points that satisfies the
    relation scales its volume. A solid no grid point falls into keeps its
    full volume.
    """
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.Precision import Precision
    from OCP.TopAbs import TopAbs_IN, TopAbs_OUT

    tolerance = Precision.Confusion_s()

    def classifiers(shape):
        return [BRepClass3d_SolidClassifier(solid.wrapped) for solid in shape.Solids()]

    def state(group, point):
        for classifier in group:
            classifier.Perform(point, tolerance)
            if classifier.State() != TopAbs_OUT:
                return classifier.State()
        return TopAbs_OUT

    inside, outside = [classifiers(shape) for shape in inside], [classifiers(shape) for shape in outside]
    total = 0.
    for solid in region.Solids():
        box = solid.BoundingBox()
        axes = [low + (np.arange(cells) + .5) * (high - low) / cells
                for low, high in ((box.xmin, box.xmax), (box.ymin, box.ymax), (box.zmin, box.zmax))]
        own = classifiers(solid)
        count = matching = 0
        for x in axes[0]:
            for y in axes[1]:
                for z in axes[2]:
                    point = gp_Pnt(float(x), float(y), float(z))
                    if state(own, point) != TopAbs_IN:
                        continue
                    count += 1
                    matching += (all(state(group, point) == TopAbs_IN for group in inside)
                                 and all(state(group, point) == TopAbs_OUT for group in outside))
        volume = solid_volume(solid.wrapped)
        total += volume * matching / count if count else volume
    return total


def restore_non_design_regions(shape, payload, *, void_axial_margin=.02, void_radial_margin=0.):
    """Clip to the source domain, cut voids, add solid regions, cut voids again.

    Same tools and order as the shared passive-region step, with plain OCC
    Booleans. Checks afterwards: valid shape, every non-design solid (minus
    voids) lies inside the result, and no material remains inside a void; a
    Boolean check that reports a violation is confirmed by point sampling.
    If this order fails, the non-design solids are added before the clip:
    as they lie inside the source, (F u N) n S = (F n S) u N, and they then
    meet the fitted surface instead of clipped trims, where a grazing source
    face can leave a fused face unorientable.
    """
    import cadquery as cq
    from .cad_features import _collect_passive_tools, _coerce_to_solid, _drop_boolean_sliver_solids, _native_boolean
    from .occ_shapes import _compound_or_single, _single_solid_if_possible

    solids, cuts, hardware = _collect_passive_tools(
        payload, void_axial_margin=void_axial_margin, void_radial_margin=void_radial_margin)
    source = _coerce_to_solid(payload.get('source_cad_shape')) if isinstance(payload, dict) else None
    report = {'method': 'Source-domain clip, analytic voids and non-design solids (plain OCC Booleans)',
              'source_cad_applied': source is not None, 'preserved_solid_count': len(solids),
              'preserved_void_count': len(cuts), 'hardware_count': len(hardware)}
    if source is None and not (solids or cuts or hardware):
        return shape, {**report, 'applied': False}

    def cut_voids(result):
        for tool in cuts:
            result = _native_boolean(result, tool, 'cut')
        return result

    def add_solids(result):
        for tool in solids:
            for solid in tool.Solids():
                result = _native_boolean(result, solid, 'fuse')
        return result

    def clip(result):
        return _native_boolean(result, source, 'common') if source is not None else result

    def checked(result):
        result = _drop_boolean_sliver_solids(result)
        if not result.isValid() or not result.Solids():
            raise SubdivisionReconstructionError('Non-design Booleans did not return a valid solid')
        limit = 1e-6 * max(solid_volume(result.wrapped), 1e-300)
        sampled = 0
        missing = 0.
        for tool in solids:
            expected = cut_voids(tool)
            if expected.Solids():
                region = _native_boolean(expected, result, 'cut')
                volume = solid_volume(region.wrapped)
                if volume > limit:
                    volume, sampled = _sampled_volume(region, inside=[expected], outside=[result]), sampled + 1
                missing += volume
        intrusion = 0.
        for cut in cuts:
            region = _native_boolean(result, cut, 'common')
            volume = solid_volume(region.wrapped)
            if volume > limit:
                volume, sampled = _sampled_volume(region, inside=[result, cut]), sampled + 1
            intrusion += volume
        if missing > limit or intrusion > limit:
            raise SubdivisionReconstructionError(
                f'Non-design check failed: missing volume {missing:.3g}, void intrusion {intrusion:.3g}')
        return result, {'missing_non_design_volume': missing, 'void_intrusion_volume': intrusion,
                        'sampled_checks': sampled}

    orders = [('clip, voids, non-design solids, voids', lambda: cut_voids(add_solids(cut_voids(clip(shape)))))]
    if source is not None and solids:
        orders.append(('voids, non-design solids, clip, voids', lambda: cut_voids(clip(add_solids(cut_voids(shape))))))
    errors = []
    for order, build in orders:
        try:
            result, checks = checked(build())
        except (RuntimeError, ValueError) as exc:
            errors.append(f'{order}: {exc}')
            continue
        report.update(checks, boolean_order=order)
        break
    else:
        raise SubdivisionReconstructionError('Non-design Booleans failed (' + '; '.join(errors) + ')')
    if hardware:
        result = _compound_or_single(list(result.Solids()) + list(hardware))
    result = _single_solid_if_possible(result)
    if not isinstance(result, cq.Shape):
        result = cq.Shape.cast(result)
    return result, {**report, 'applied': True, 'solid_count': len(result.Solids()),
                    'face_count': len(result.Faces())}


# ---------------------------------------------------------------------------
# PyLCSS topology result -> CAD
# ---------------------------------------------------------------------------

def minimum_member_length(payload, voxel_size) -> float:
    """Minimum member size of the study in model units, at least MIN_FEATURE_ELEMENTS voxels."""
    scale = payload.get('physical_length_scale') if isinstance(payload, dict) else None
    try:
        size = float((scale or {}).get('minimum_solid_size') or 0.)
    except (TypeError, ValueError, AttributeError):
        size = 0.
    floor = MIN_FEATURE_ELEMENTS * float(voxel_size)
    return max(size, floor) if np.isfinite(size) else floor


def topology_voxel_size(payload) -> float:
    """Coarsest edge of the analysis voxels, as used for the minimum member size.

    A result without bounds uses the unit-pitch grid of the density isosurface.
    """
    from .cad_features import _payload_bounds
    from ..configuration.length_scale import coarsest_active_edge, voxel_edge_lengths

    field = payload.get('density')
    if field is None:
        field = payload.get('recovery_density')
    if field is None or np.ndim(field) != 3:
        raise SubdivisionReconstructionError('The topology result has no 3D density field to set the voxel size')
    bounds = _payload_bounds(payload)
    if bounds is None:
        return 1.
    return coarsest_active_edge(voxel_edge_lengths(bounds, np.shape(field)))


def reconstruct_topopt_cad_subdivision(payload, *, config: SubdivisionConfig | None = None, repair_mesh=True,
                                       void_axial_margin=.02, void_radial_margin=0.,
                                       requested_strategy='subdivision', progress_callback=None):
    """Topology result -> (cq.Workplane, report) via the Catmull-Clark surface.

    Reads the recovered design boundary, fits the subdivision surface and
    restores the exact non-design CAD regions with the shared Boolean step.
    """
    import cadquery as cq
    from .mesh_surface import generate_topopt_triangular_mesh, preprocess_and_repair_mesh
    from .surface_layout import geometry_fingerprint
    from .cad_features import _payload_bounds
    from .cad_mesh_repair import _extract_amrto_design_mesh, _extract_recovered_mesh

    cfg = config or SubdivisionConfig()
    started = time.perf_counter()

    def progress(stage):
        if callable(progress_callback):
            progress_callback({'type': 'topopt_progress', 'status_only': True,
                               'stage': f'CAD reconstruction — {stage}'}, None, 0, 0)

    progress('Preparing boundary mesh')
    design = _extract_amrto_design_mesh(payload)
    if design is not None:
        vertices, triangles = design
        if repair_mesh:
            vertices, triangles = preprocess_and_repair_mesh(vertices, triangles, laplacian_iters=0)
        source = 'Smoothed design surface of the recovered topology result'
    else:
        if payload.get('surface_recovery_requested'):
            raise SubdivisionReconstructionError(
                'The topology result has no valid recovered surface. Resolve the surface recovery '
                'error before CAD reconstruction.')
        field, cutoff = payload.get('recovery_density'), payload.get('recovery_cutoff')
        if field is None:
            field, cutoff = payload.get('density'), payload.get('density_cutoff')
        if field is None:
            raise ValueError('Subdivision reconstruction requires a recovered mesh or a density field')
        vertices, triangles, _ = generate_topopt_triangular_mesh(
            np.asarray(field, dtype=float), cutoff=float(.5 if cutoff is None else cutoff),
            bounds=_payload_bounds(payload))
        source = 'Isosurface of the density field'
    vertices, triangles = np.asarray(vertices, float), np.asarray(triangles, np.int64)
    voxel_size = topology_voxel_size(payload)
    member_size = minimum_member_length(payload, voxel_size)
    cfg = replace(cfg, control_quad_size_voxels=member_size / voxel_size)
    progress('Moving contact regions across exact surfaces')
    fit_vertices, fit_triangles, contact = extend_across_restored_surfaces(
        vertices, triangles, payload, voxel_size, void_axial_margin=void_axial_margin,
        void_radial_margin=void_radial_margin)
    # The quad net follows the design surface (the moved regions end in steps that
    # Instant Meshes cannot follow); the smoothing spline is fitted to the moved surface.
    warnings = []
    solid, surface = reconstruct_subdivision_surface(
        vertices, triangles, cfg, progress, voxel_size=voxel_size,
        fit_target=(fit_vertices, fit_triangles),
    )
    surface['restored_surface_contact'] = contact
    mesh_report = surface['control_mesh']
    if mesh_report.get('closed_handles'):
        warnings.append(
            f"The smooth surface closes {mesh_report['closed_handles']} tunnel(s) of the recovered "
            f"surface that are narrower than one voxel ({voxel_size:.3g}); the density field cannot "
            'resolve them.')
    surface['control_net'] = {
        'minimum_member_size': member_size, 'voxel_size': voxel_size,
        'start_quad_size': cfg.control_quad_size_voxels * voxel_size, 'quad_size': mesh_report['quad_size'],
        'refined_net': bool(len(mesh_report['attempts']) > 1),
        'rejected_quad_sizes': [a['quad_size'] for a in mesh_report['attempts'][:-1]]}
    arrays = surface.pop('_arrays')
    display = _display_layout(arrays, vertices, triangles, {'subdivision': mesh_report})
    shape = cq.Shape.cast(solid)
    progress('Restoring exact non-design geometry')
    restore_started = time.perf_counter()
    try:
        shape, non_design = restore_non_design_regions(
            shape, payload, void_axial_margin=void_axial_margin, void_radial_margin=void_radial_margin)
        restored = True
    except MemoryError:
        raise
    except Exception as error:      # keep the closed fitted body visible
        logger.warning('Subdivision CAD: non-design restoration failed: %s', error)
        non_design = {'applied': False, 'error': str(error)}
        warnings.append(f'Exact non-design restoration failed: {error}')
        restored = False
    non_design['elapsed_s'] = time.perf_counter() - restore_started
    valid = bool(shape.isValid())
    is_solid = bool(shape.Solids())
    export_ready = valid and is_solid and restored
    if not valid:
        warnings.append('The final CAD body is not a valid OCC shape')
    volume = solid_volume(shape.wrapped) if is_solid else None
    recovered = _extract_recovered_mesh(payload)
    display.update(source_geometry_sha256=geometry_fingerprint(*(recovered or (vertices, triangles))),
                   design_geometry_sha256=geometry_fingerprint(vertices, triangles),
                   requested_settings={'subdivision': asdict(cfg)})
    if recovered is not None:
        _, nearest = cKDTree(display['vertices'][display['quads']].mean(axis=1)).query(
            np.asarray(recovered[0])[np.asarray(recovered[1])].mean(axis=1), workers=-1)
        display['source_group_ids'] = display['group_ids'][nearest]
    report = {
        'method': 'Catmull-Clark subdivision surface',
        'paper_pipeline': False, 'backend': 'in-process',
        'requested_strategy': requested_strategy, 'source': source, 'editable': True,
        'parametric_surfaces': True, 'valid': valid, 'is_solid': is_solid,
        'export_ready': export_ready, 'display_ready': True, 'cad_volume': volume,
        'cad_face_count': len(shape.Faces()),
        'validation_status': 'passed' if export_ready else 'incomplete',
        'validation_scope': ('Closed native solid and exact non-design restoration; seams at extraordinary '
                             'vertices are only approximately G1 (see surface.seam_normal_angles)'),
        'warnings': warnings, 'surface': surface, 'non_design': non_design,
        'elapsed_seconds': time.perf_counter() - started,
        'references': 'Surface fit: Wang & Ma, CAGD 127 (2026) 102557; patches: Loop & Schaefer, ACM TOG 27(1) (2008)',
    }
    if not export_ready:
        report['reason'] = '; '.join(warnings) or 'Solid CAD construction is incomplete'
    report['_surface_layout'] = display
    return cq.Workplane().newObject([shape]), report


__all__ = ['SubdivisionConfig', 'SubdivisionReconstructionError', 'reconstruct_subdivision_surface',
           'build_control_mesh', 'catmull_clark_refine', 'patch_refinement_levels', 'bezier_patch_operator', 'thin_plate_operator', 'fit_control_points',
           'measure_deviation', 'topology_voxel_size', 'minimum_member_length', 'refine_to_edge_length', 'heat_smooth',
           'extend_across_restored_surfaces',
           'seam_normal_angles', 'tangent_plane_at_extraordinary_vertices',
           'separatrix_layout', 'region_face_network', 'region_tangent_plane_term', 'region_faces',
           'build_brep', 'solid_volume', 'reconstruct_topopt_cad_subdivision']
