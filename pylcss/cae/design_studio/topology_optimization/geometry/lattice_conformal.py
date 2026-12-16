# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Spinodoids, 3-D Voronoi foams, and conformal hexahedral/cylindrical beam lattices.

Provides:
- Anisotropic Gaussian random-field spinodoids (``spinodoid_implicit_field``,
  ``spinodoid_level_field``) following Kumar et al., npj Comput. Mater. 6, 73 (2020)
- 3-D Voronoi strut foams (``generate_voronoi_lattice``, ``voronoi_level_field``)
  with centroidal (Lloyd) relaxation and a strut radius calibrated on the
  generated network itself
- Trilinear hexahedral cage mapping of strut cells (``conformal_hex_beam_lattice``)
- Cylindrical / conical tube strut lattices (``conformal_tube_beam_lattice``)

Conformal mapping here is for strut (beam) lattices. TPMS cells follow curved
parts through the cylindrical or spherical coordinate systems of the infill.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..manufacturing import lattice_families as families
from .lattice_cad import BeamLattice


# ── Anisotropic Spinodoid Metamaterials (Gaussian Random Wave Field) ──────────


def _spinodoid_waves(
    theta_deg: tuple[float, float, float],
    wave_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit wave directions sampled uniformly on the sphere within the cone union, and phases."""
    rng = np.random.default_rng(int(seed))
    n_waves = max(24, int(wave_count))
    theta = np.clip(np.asarray(theta_deg, dtype=float), 0.0, 90.0)
    cos_lims = np.cos(np.radians(theta))
    active_axes = theta > 1e-6
    if not np.any(active_axes):
        raise ValueError("A spinodoid needs at least one cone angle above 0 degrees.")
    accepted: list[np.ndarray] = []
    total = 0
    while total < n_waves:
        batch = max(n_waves * 4, 512)
        v = rng.normal(size=(batch, 3))
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        keep = np.zeros(batch, dtype=bool)
        for ax in range(3):
            if active_axes[ax]:
                keep |= np.abs(v[:, ax]) >= cos_lims[ax]
        if np.any(keep):
            sel = v[keep]
            accepted.append(sel)
            total += len(sel)
    wave_dirs = np.vstack(accepted)[:n_waves]
    phases = rng.uniform(0.0, 2.0 * math.pi, size=n_waves)
    return wave_dirs, phases


def spinodoid_implicit_field(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    pitch: float,
    *,
    theta_deg: tuple[float, float, float] = (90.0, 90.0, 90.0),
    wave_count: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Evaluate a zero-mean, unit-variance anisotropic spinodoid Gaussian random field.

    ``phi(x) = sqrt(2 / N) * sum_i cos(beta * n_i . x + gamma_i)`` with
    ``beta = 2 pi / pitch`` and unit wave vectors ``n_i`` sampled uniformly on
    the sphere restricted to the union of cones ``|n . e_k| >= cos(theta_k)``;
    ``theta_k = 0`` removes a cone.

    - ``(90, 90, 90)``: isotropic spinodal foam
    - ``(15, 0, 0)``: lamellae normal to X
    - ``(0, 15, 15)``: columns along X
    - ``(20, 20, 20)``: cubic spinodoid

    Each wave factorizes as ``Re(e^{i kx x} e^{i ky y} e^{i (kz z + gamma)})``,
    so the sum over waves is a complex matrix product per X slab rather than
    ``N`` cosines at every sample.
    """
    wave_dirs, phases = _spinodoid_waves(theta_deg, wave_count, seed)
    n_waves = len(wave_dirs)
    beta = 2.0 * math.pi / max(float(pitch), 1e-9)
    k_vecs = beta * wave_dirs

    dims = tuple(len(a) for a in axes)
    coords = [np.asarray(axes[d], dtype=float) - float(lower[d]) for d in range(3)]
    ex = np.exp(1j * coords[0][:, None] * k_vecs[None, :, 0]).astype(np.complex64)   # (nx, N)
    ey = np.exp(1j * coords[1][:, None] * k_vecs[None, :, 1]).astype(np.complex64)   # (ny, N)
    ez = np.exp(1j * (coords[2][:, None] * k_vecs[None, :, 2] + phases[None, :])).astype(np.complex64)  # (nz, N)
    ez_t = np.ascontiguousarray(ez.T)  # (N, nz)
    scale = np.float32(math.sqrt(2.0 / n_waves))

    field = np.empty(dims, dtype=np.float32)
    # Bound the complex temporary (chunk * ny * N) to roughly 64 MB.
    chunk = max(1, int(8_000_000 // max(dims[1] * n_waves, 1)))
    for x0 in range(0, dims[0], chunk):
        x1 = min(dims[0], x0 + chunk)
        left = (ex[x0:x1, None, :] * ey[None, :, :]).reshape(-1, n_waves)
        field[x0:x1] = ((left @ ez_t).real * scale).reshape(x1 - x0, dims[1], dims[2])
    return field


def spinodoid_mean_chord(relative: float, pitch: float = 1.0) -> float:
    """Mean solid chord of a spinodoid of relative density ``relative``.

    The stereological member size of a random two-phase structure is its mean
    chord ``4 rho / S_V``. For a level set ``phi <= u`` of the unit-variance
    field, Rice's formula gives ``S_V = (2 / pi) sqrt(lambda) exp(-u^2 / 2)``
    with ``lambda = beta^2 / 3`` (direction-averaged; exact when isotropic).
    """
    from scipy.special import ndtri

    rho = min(max(float(relative), 1e-6), 1.0 - 1e-6)
    beta = 2.0 * math.pi / max(float(pitch), 1e-12)
    u = float(ndtri(rho))
    surface = (2.0 / math.pi) * (beta / math.sqrt(3.0)) * math.exp(-0.5 * u * u)
    return 4.0 * rho / max(surface, 1e-300)


def spinodoid_floor_density(pitch: float, thickness: float) -> float:
    """Relative density whose mean solid chord equals ``thickness``."""
    pitch = max(float(pitch), 1e-12)
    target = max(float(thickness), 0.0)

    def chord(rho: float) -> float:
        return spinodoid_mean_chord(rho, pitch)

    lo, hi = 1e-4, 0.5
    if chord(lo) >= target:
        return lo
    if chord(hi) <= target:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if chord(mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def spinodoid_level_field(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    pitch: float,
    relative: np.ndarray | float | None,
    *,
    thickness: float = 0.0,
    theta_deg: tuple[float, float, float] = (90.0, 90.0, 90.0),
    wave_count: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Positive-inside spinodoid level set ``phi <= u`` with ``P(phi <= u) = rho``.

    ``relative`` of ``None`` is the member floor: the density whose mean solid
    chord equals ``thickness`` (see :func:`spinodoid_floor_density`). With a
    density the threshold is never below that floor.
    """
    from scipy.special import ndtri

    raw = spinodoid_implicit_field(
        axes, lower, pitch, theta_deg=theta_deg, wave_count=wave_count, seed=seed
    )
    floor = spinodoid_floor_density(pitch, thickness)
    if relative is None:
        rho = np.float64(floor)
    else:
        rho = np.maximum(np.clip(np.asarray(relative, dtype=float), 0.002, 0.98), floor)
    threshold = ndtri(rho).astype(np.float32)
    # |grad phi| has RMS beta, so dividing by beta gives model length units near the surface.
    return ((threshold - raw) * np.float32(pitch / (2.0 * math.pi))).astype(np.float32)


# ── 3-D Stochastic / Graded Voronoi Strut Foam ───────────────────────────────

#: Seed count beyond which the distance evaluation of one foam would take
#: minutes; a coarser cell or a smaller part is needed, not a silent cap.
MAXIMUM_VORONOI_SEEDS = 20_000


def _cell_centroid(vertices: np.ndarray) -> np.ndarray | None:
    """Volume centroid of a convex Voronoi cell given its vertices."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = ConvexHull(vertices)
    except (QhullError, ValueError):
        return None
    apex = vertices.mean(axis=0)
    tri = vertices[hull.simplices]
    vols = np.abs(np.einsum("ij,ij->i", tri[:, 0] - apex, np.cross(tri[:, 1] - apex, tri[:, 2] - apex))) / 6.0
    total = float(vols.sum())
    if total <= 0.0:
        return None
    centroids = (tri.sum(axis=1) + apex) / 4.0
    return (vols[:, None] * centroids).sum(axis=0) / total


def _weld(nodes: np.ndarray, beams: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    pairs = cKDTree(nodes).query_pairs(tolerance, output_type="ndarray")
    if not len(pairs):
        return nodes, beams
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(nodes)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels)
    merged = np.column_stack([np.bincount(labels, weights=nodes[:, ax]) / counts for ax in range(3)])
    beams = labels[beams]
    beams = beams[beams[:, 0] != beams[:, 1]]
    beams = np.unique(np.sort(beams, axis=1), axis=0)
    return merged, beams


def generate_voronoi_lattice(
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    seed_count: int = 40,
    radius: float | Any = 0.6,
    sdf_fn: Any = None,
    density_fn: Any = None,
    lloyd_iterations: int = 2,
    random_seed: int = 42,
    min_edge_length: float = 0.25,
    boundary_struts: bool = True,
    unit: str = "millimeter",
) -> BeamLattice:
    """Generate a 3-D stochastic (or seed-density-graded) Voronoi beam lattice.

    Seeds mirrored across the six faces of ``bounds`` make every cell finite
    and cut it exactly at the box. ``lloyd_iterations`` moves each seed to the
    volume centroid of its cell (centroidal relaxation). ``density_fn`` grades
    seed density by rejection sampling. ``boundary_struts`` keeps the edges
    that lie in the box faces; an infill clipped by its own part boundary
    leaves them out so its boundary cells are open like every other family.
    ``sdf_fn`` (positive inside) trims struts onto its zero level.
    """
    from scipy.spatial import Voronoi

    lo = np.asarray(bounds[0], dtype=float)[:3]
    hi = np.asarray(bounds[1], dtype=float)[:3]
    span = hi - lo
    if np.any(span <= 0.0):
        raise ValueError("Voronoi lattice requires positive 3-D bounds.")
    n_seeds = max(8, int(seed_count))
    if n_seeds > MAXIMUM_VORONOI_SEEDS:
        raise ValueError(
            f"A Voronoi foam of {n_seeds:,} cells exceeds the {MAXIMUM_VORONOI_SEEDS:,}-cell limit. "
            "Use a larger cell size or fill a smaller part."
        )
    rng = np.random.default_rng(int(random_seed))

    pts_list: list[np.ndarray] = []
    got = 0
    attempts = 0
    while got < n_seeds and attempts < 40:
        attempts += 1
        cand = lo[None, :] + rng.random((n_seeds * 4, 3)) * span[None, :]
        keep = np.ones(len(cand), dtype=bool)
        if callable(sdf_fn):
            keep &= np.asarray(sdf_fn(cand), dtype=float).reshape(-1) > 0.0
        if callable(density_fn) and np.any(keep):
            w = np.clip(np.asarray(density_fn(cand[keep]), dtype=float).reshape(-1), 0.05, 1.0)
            w /= max(float(w.max()), 1e-9)
            sub_keep = rng.random(len(w)) <= w
            idx = np.flatnonzero(keep)
            keep[idx[~sub_keep]] = False
        if np.any(keep):
            pts_list.append(cand[keep])
            got += int(np.count_nonzero(keep))
    if got < n_seeds:
        raise ValueError("Could not place the requested Voronoi seeds inside the solid; check the boundary.")
    seeds = np.vstack(pts_list)[:n_seeds]

    def _mirror_seeds(core: np.ndarray) -> np.ndarray:
        layers = [core]
        for ax in range(3):
            m_lo = core.copy()
            m_lo[:, ax] = 2.0 * lo[ax] - core[:, ax]
            m_hi = core.copy()
            m_hi[:, ax] = 2.0 * hi[ax] - core[:, ax]
            layers.extend((m_lo, m_hi))
        return np.vstack(layers)

    for _ in range(max(0, int(lloyd_iterations))):
        vor = Voronoi(_mirror_seeds(seeds))
        new_seeds = seeds.copy()
        for i in range(len(seeds)):
            reg = vor.regions[vor.point_region[i]]
            if not reg or -1 in reg:
                continue
            c = _cell_centroid(vor.vertices[reg])
            if c is None or not (np.all(c >= lo) and np.all(c <= hi)):
                continue
            if callable(sdf_fn) and float(np.asarray(sdf_fn(c[None, :])).reshape(-1)[0]) <= 0.0:
                continue
            new_seeds[i] = c
        seeds = new_seeds

    vor = Voronoi(_mirror_seeds(seeds))
    verts = vor.vertices
    edge_set: set[tuple[int, int]] = set()
    n_core = len(seeds)
    for (p1, p2), rv in zip(vor.ridge_points, vor.ridge_vertices):
        core_1, core_2 = p1 < n_core, p2 < n_core
        if not (core_1 or core_2):
            continue
        if not rv or -1 in rv:
            continue
        m = len(rv)
        for k in range(m):
            a, b = int(rv[k]), int(rv[(k + 1) % m])
            if a != b:
                edge_set.add((min(a, b), max(a, b)))

    if not edge_set:
        raise ValueError("Voronoi tessellation produced no finite edges.")

    raw_beams = np.asarray(sorted(edge_set), dtype=np.int64)
    pad = 1e-6 * float(np.max(span))
    in_box = np.all((verts >= lo - pad) & (verts <= hi + pad), axis=1)
    keep_e = in_box[raw_beams[:, 0]] & in_box[raw_beams[:, 1]]
    if not boundary_struts:
        # The mirror makes every cell end exactly at the box, so a strut whose
        # two ends sit on one face plane lies in that face. Struts that only
        # end on a face stay: they are the open ends of the boundary cells.
        on_lo = np.abs(verts - lo[None, :]) <= pad
        on_hi = np.abs(verts - hi[None, :]) <= pad
        a, b = raw_beams[:, 0], raw_beams[:, 1]
        in_face = np.any((on_lo[a] & on_lo[b]) | (on_hi[a] & on_hi[b]), axis=1)
        keep_e &= ~in_face
    raw_beams = raw_beams[keep_e]
    if not len(raw_beams):
        raise ValueError("Voronoi tessellation produced no edges inside the bounds.")

    used = np.unique(raw_beams)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    nodes = verts[used]
    beams = remap[raw_beams]
    # Merge vertices of very short Voronoi edges into single junctions.
    nodes, beams = _weld(nodes, beams, max(float(min_edge_length) * 0.4, 1e-6))

    if callable(sdf_fn):
        s_nodes = np.asarray(sdf_fn(nodes), dtype=float).reshape(-1)
        out_nodes = list(nodes)
        clipped: list[tuple[int, int]] = []
        for ia, ib in beams:
            va, vb = float(s_nodes[ia]), float(s_nodes[ib])
            if va >= 0.0 and vb >= 0.0:
                clipped.append((int(ia), int(ib)))
            elif va >= 0.0 or vb >= 0.0:
                pa, pb = nodes[ia], nodes[ib]
                p_in, p_out = (pa, pb) if va >= 0.0 else (pb, pa)
                keep_idx = int(ia) if va >= 0.0 else int(ib)
                lo_p, hi_p = p_in.copy(), p_out.copy()
                for _ in range(12):
                    mp = 0.5 * (lo_p + hi_p)
                    if float(np.asarray(sdf_fn(mp[None, :])).reshape(-1)[0]) >= 0.0:
                        lo_p = mp
                    else:
                        hi_p = mp
                p_clip = 0.5 * (lo_p + hi_p)
                if float(np.linalg.norm(p_clip - p_in)) >= min_edge_length * 0.25:
                    nidx = len(out_nodes)
                    out_nodes.append(p_clip)
                    clipped.append((keep_idx, nidx))
        if not clipped:
            raise ValueError("No Voronoi foam edge remained inside the solid boundary.")
        nodes = np.asarray(out_nodes, dtype=float)
        beams = np.asarray(clipped, dtype=np.int64)

    lens = np.linalg.norm(nodes[beams[:, 1]] - nodes[beams[:, 0]], axis=1)
    beams = beams[lens >= max(float(min_edge_length) * 0.2, 1e-6)]
    if not len(beams):
        raise ValueError("Voronoi foam has no valid non-degenerate struts.")
    used = np.unique(beams)
    remap = np.full(len(nodes), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    nodes = nodes[used]
    beams = remap[beams]

    if callable(radius):
        r_nodes = np.maximum(np.asarray(radius(nodes), dtype=float).reshape(-1), 1e-6)
        radii = r_nodes[beams]
    else:
        radii = np.full((len(beams), 2), max(float(radius), 1e-6), dtype=float)

    return BeamLattice(
        nodes=nodes,
        beams=beams,
        radii=radii,
        unit=unit,
        family="voronoi",
        source="3-D Voronoi stochastic foam",
    )


def _segment_distance_field(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    nodes: np.ndarray,
    beams: np.ndarray,
    band: float,
) -> np.ndarray:
    """Distance to the nearest segment wherever it is below ``band``; ``inf`` elsewhere."""
    x1 = np.asarray(axes[0], dtype=np.float32)
    y1 = np.asarray(axes[1], dtype=np.float32)
    z1 = np.asarray(axes[2], dtype=np.float32)
    dims = (len(x1), len(y1), len(z1))
    dist = np.full(dims, np.inf, dtype=np.float32)
    band = np.float32(band)
    for ia, ib in beams:
        pa = nodes[ia].astype(np.float32)
        pb = nodes[ib].astype(np.float32)
        bmin = np.minimum(pa, pb) - band
        bmax = np.maximum(pa, pb) + band
        ix0, ix1 = int(np.searchsorted(x1, bmin[0], "left")), int(np.searchsorted(x1, bmax[0], "right"))
        iy0, iy1 = int(np.searchsorted(y1, bmin[1], "left")), int(np.searchsorted(y1, bmax[1], "right"))
        iz0, iz1 = int(np.searchsorted(z1, bmin[2], "left")), int(np.searchsorted(z1, bmax[2], "right"))
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue
        vec = pb - pa
        lsq = float(np.dot(vec, vec))
        if lsq <= 1e-12:
            continue
        dx = (x1[ix0:ix1] - pa[0])[:, None, None]
        dy = (y1[iy0:iy1] - pa[1])[None, :, None]
        dz = (z1[iz0:iz1] - pa[2])[None, None, :]
        t = np.clip((dx * vec[0] + dy * vec[1] + dz * vec[2]) / np.float32(lsq), np.float32(0.0), np.float32(1.0))
        d = np.sqrt((dx - t * vec[0]) ** 2 + (dy - t * vec[1]) ** 2 + (dz - t * vec[2]) ** 2)
        d[d > band] = np.inf
        sub = dist[ix0:ix1, iy0:iy1, iz0:iz1]
        np.minimum(sub, d, out=sub)
    return dist


def _calibrated_network_level(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lattice: BeamLattice,
    cached: dict[str, Any],
    vol: float,
    spacing: float,
    thickness: float,
    relative: np.ndarray | float | None,
    *,
    fillet_radius: float = 0.0,
    envelope_sdf: np.ndarray | None = None,
    name: str = "strut network",
) -> tuple[np.ndarray, np.ndarray]:
    """Distance field and calibrated strut radius of an irregular strut network.

    The radius for a relative density is read from the sorted distances of the
    network's own samples (inside ``envelope_sdf`` when given), so node
    overlaps and boundary trimming are counted exactly as built; a graded
    ``relative`` uses the same curve locally. ``relative`` of ``None`` is the
    member floor, struts of diameter ``thickness``. ``cached`` keeps the
    distance field and its band between calls on the same network.
    """
    strut_length = float(np.sum(lattice.lengths))
    floor_radius = 0.5 * float(thickness)
    if relative is None:
        rho_need = 0.0
    else:
        rho_need = float(np.max(np.clip(np.asarray(relative, dtype=float), 0.0, 0.95)))
    # Thin-strut volume pi r^2 L overcounts the overlap at junctions, so the
    # true radius is larger than this estimate; the band leaves room for that.
    r_thin = math.sqrt(max(rho_need, 1e-6) * vol / (math.pi * max(strut_length, 1e-12)))
    band = max(2.5 * r_thin, floor_radius) + float(fillet_radius) + 2.0 * spacing

    for _attempt in range(4):
        if cached.get("dist") is None or cached.get("band", 0.0) < band:
            cached["dist"] = _segment_distance_field(axes, lattice.nodes, lattice.beams, band)
            cached["band"] = band
        dist = cached["dist"]
        if relative is None:
            return dist, np.float32(floor_radius)
        domain = envelope_sdf > 0.0 if envelope_sdf is not None else np.ones(dist.shape, dtype=bool)
        samples = np.sort(dist[domain], kind="stable")
        if not samples.size:
            raise ValueError(f"The {name} has no samples inside the part.")
        index = min(int(math.ceil(rho_need * samples.size)), samples.size - 1)
        if np.isfinite(samples[index]):
            fractions = np.linspace(0.0, 1.0, 513)[1:-1]
            finite = samples[np.isfinite(samples)]
            radii_curve = np.quantile(finite, np.clip(fractions * samples.size / finite.size, 0.0, 1.0))
            rho = np.clip(np.asarray(relative, dtype=float), fractions[0], fractions[-1])
            radius_field = np.maximum(np.interp(rho, fractions, radii_curve), floor_radius).astype(np.float32)
            return dist, radius_field
        band *= 2.0
    raise ValueError(f"The {name} strut radius for this density could not be resolved.")


def network_export_record(lattice: BeamLattice, axes, radius_field) -> dict[str, np.ndarray]:
    """Centrelines and built radius of a strut network, for a 1-D analysis export.

    The radius is the calibrated field at each strut's midpoint, before the
    density fit's level offset (the caller adds that).
    """
    nodes = np.asarray(lattice.nodes, dtype=float)
    beams = np.asarray(lattice.beams, dtype=np.int64)
    mids = 0.5 * (nodes[beams[:, 0]] + nodes[beams[:, 1]])
    field = np.asarray(radius_field, dtype=float)
    if field.ndim == 0:
        radius = np.full(len(beams), float(field))
    else:
        from scipy.interpolate import RegularGridInterpolator

        radius = RegularGridInterpolator(tuple(np.asarray(a, dtype=float) for a in axes), field,
                                         bounds_error=False, fill_value=None)(mids)
    return {"nodes": nodes.copy(), "beams": beams.copy(), "radius_mm": np.asarray(radius, dtype=float)}


_VORONOI_CACHE: dict[str, Any] = {}


def voronoi_level_field(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    pitch: float,
    thickness: float,
    relative: np.ndarray | float | None,
    *,
    seed_count: int = 0,
    random_seed: int = 42,
    fillet_radius: float = 0.0,
    envelope_sdf: np.ndarray | None = None,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Positive-inside distance field of a 3-D Voronoi strut foam.

    The mean cell volume is ``pitch^3`` unless ``seed_count`` is given. The
    strut radius for a relative density is read from the sorted distances of
    this foam's own samples (inside ``envelope_sdf`` when given), so node
    overlaps and boundary trimming are counted exactly as built; a graded
    ``relative`` uses the same curve locally. ``relative`` of ``None`` is the
    member floor: struts of diameter ``thickness``.
    """
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    span = hi - lo
    vol = float(np.prod(np.maximum(span, 1e-9)))
    requested = int(seed_count or 0)
    n_seeds = requested if requested >= 8 else max(8, int(round(vol / max(float(pitch) ** 3, 1e-12))))
    spacing = max(
        float(np.max([np.mean(np.diff(np.asarray(a, dtype=float))) if len(a) > 1 else 0.0 for a in axes])),
        1e-9,
    )
    key = (
        tuple((len(a), float(a[0]) if len(a) else 0.0, float(a[-1]) if len(a) else 0.0) for a in axes),
        tuple(lo.round(9)), tuple(hi.round(9)), n_seeds, int(random_seed),
    )
    cached = _VORONOI_CACHE.get("entry")
    if cached is not None and cached["key"] == key:
        lattice = cached["lattice"]
    else:
        lattice = generate_voronoi_lattice(
            (lo, hi),
            seed_count=n_seeds,
            radius=max(0.5 * float(thickness), 1e-6),
            lloyd_iterations=2,
            random_seed=random_seed,
            min_edge_length=max(0.05 * float(pitch), 1e-3),
            boundary_struts=False,
        )
        cached = {"key": key, "lattice": lattice, "dist": None, "band": 0.0}
        _VORONOI_CACHE["entry"] = cached

    strut_length = float(np.sum(lattice.lengths))
    dist, radius_field = _calibrated_network_level(
        axes, lattice, cached, vol, spacing, thickness, relative,
        fillet_radius=fillet_radius, envelope_sdf=envelope_sdf, name="Voronoi foam",
    )

    if report is not None:
        report.update({
            "voronoi_cells": int(n_seeds),
            "voronoi_struts": int(len(lattice.beams)),
            "voronoi_mean_cell_size_mm": float((vol / n_seeds) ** (1.0 / 3.0)),
            "voronoi_strut_length_per_volume_inv_mm2": strut_length / vol,
            "voronoi_random_seed": int(random_seed),
            "voronoi_strut_diameter_mm": float(2.0 * np.mean(radius_field)),
            "voronoi_radius_calibration": "Sorted distances of this foam's own samples",
            "_network": network_export_record(lattice, axes, radius_field),
        })
    return (np.asarray(radius_field, dtype=np.float32) - dist).astype(np.float32)


# ── Conformal Hexahedral Cage & Cylindrical Tube Mapping ─────────────────────


def _hex8_trilinear_map(corners: np.ndarray, uvw: np.ndarray) -> np.ndarray:
    """Map parametric coordinates ``uvw in [0, 1]^3`` through an 8-node hexahedral cage.

    Corner ordering matches standard CalculiX/VTK ``C3D8`` convention:
    0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
    4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1).
    """
    c = np.asarray(corners, dtype=float).reshape((8, 3))
    p = np.asarray(uvw, dtype=float).reshape((-1, 3))
    u, v, w = p[:, 0:1], p[:, 1:2], p[:, 2:3]
    u1, v1, w1 = 1.0 - u, 1.0 - v, 1.0 - w
    weights = np.hstack([
        u1 * v1 * w1,
        u * v1 * w1,
        u * v * w1,
        u1 * v * w1,
        u1 * v1 * w,
        u * v1 * w,
        u * v * w,
        u1 * v * w,
    ])
    return weights @ c


def conformal_hex_beam_lattice(
    hex_cells: np.ndarray,
    hex_nodes: np.ndarray,
    family_key: str,
    *,
    subdivisions: tuple[int, int, int] = (1, 1, 1),
    radius: float | Any = 0.5,
    weld_tolerance: float = 1e-4,
    unit: str = "millimeter",
) -> BeamLattice:
    """Conformally populate one or more 8-node hexahedra with a periodic strut cell.

    Maps each unit cell isoparametrically through every hex element in
    ``hex_cells`` (shape ``(M, 8)``) and welds coincident nodes across shared
    hex faces, so a multi-block curved cage gives one continuous truss whose
    boundary nodes lie on the cage faces. Members that leave the unit block
    (octet, kagome neighbour bonds) are dropped rather than extrapolated.
    """
    from scipy.spatial import cKDTree

    fam = families.family_for(family_key)
    if fam is None or not fam.is_strut:
        raise ValueError(f"Conformal hex beam lattice requires a strut family, got {family_key!r}.")

    nodes_xyz = np.asarray(hex_nodes, dtype=float).reshape((-1, 3))
    cells = np.asarray(hex_cells, dtype=int).reshape((-1, 8))
    if not len(cells):
        raise ValueError("Provide at least one 8-node hexahedral cell.")

    sub = tuple(max(1, int(s)) for s in subdivisions)
    u_nodes, u_members = families.strut_network(fam.key, sub)
    # Keep only unit-cell segments lying strictly inside [0, 1]^3 so families
    # whose neighbour bonds extend across cell boundaries (e.g. octet, kagome)
    # never extrapolate outside the conformal hexahedral cage.
    in_box = np.all((u_nodes >= -1e-6) & (u_nodes <= 1.0 + 1e-6), axis=1)
    keep_u = in_box[u_members[:, 0]] & in_box[u_members[:, 1]]
    u_members = u_members[keep_u]
    used_u = np.unique(u_members)
    remap_u = np.full(len(u_nodes), -1, dtype=np.int64)
    remap_u[used_u] = np.arange(len(used_u), dtype=np.int64)
    u_nodes = np.clip(u_nodes[used_u], 0.0, 1.0)
    u_members = remap_u[u_members]

    all_nodes: list[np.ndarray] = []
    all_beams: list[np.ndarray] = []
    offset = 0
    for cell in cells:
        mapped = _hex8_trilinear_map(nodes_xyz[cell], u_nodes)
        all_nodes.append(mapped)
        all_beams.append(u_members + offset)
        offset += len(mapped)

    pts = np.vstack(all_nodes)
    beams = np.vstack(all_beams).astype(np.int64)

    # Weld shared vertices across adjacent conformal hex faces
    tree = cKDTree(pts)
    pairs = tree.query_pairs(max(float(weld_tolerance), 1e-7))
    if pairs:
        parent = np.arange(len(pts))

        def _find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for u, v in pairs:
            ru, rv = _find(u), _find(v)
            if ru != rv:
                parent[ru] = rv
        roots = np.array([_find(u) for u in range(len(pts))], dtype=np.int64)
        uniq, inv = np.unique(roots, return_inverse=True)
        merged = np.zeros((len(uniq), 3), dtype=float)
        cnts = np.bincount(inv)
        for ax in range(3):
            merged[:, ax] = np.bincount(inv, weights=pts[:, ax]) / cnts
        beams = inv[beams]
        beams = beams[beams[:, 0] != beams[:, 1]]
        beams = np.unique(np.sort(beams, axis=1), axis=0)
        pts = merged

    if callable(radius):
        r_nodes = np.maximum(np.asarray(radius(pts), dtype=float).reshape(-1), 1e-6)
        radii = r_nodes[beams]
    else:
        radii = np.full((len(beams), 2), max(float(radius), 1e-6), dtype=float)

    return BeamLattice(
        nodes=pts,
        beams=beams,
        radii=radii,
        unit=unit,
        family=fam.key,
        source="conformal hexahedral-mapped strut lattice",
    )


def conformal_tube_beam_lattice(
    family_key: str,
    *,
    inner_radius: float,
    outer_radius: float,
    height: float,
    radial_cells: int = 2,
    circumferential_cells: int = 12,
    axial_cells: int = 4,
    radius: float | Any = 0.5,
    taper_outer_radius: float | None = None,
    unit: str = "millimeter",
) -> BeamLattice:
    """Generate a seamless conformal cylindrical or conical tube beam lattice.

    Wraps the unit cell in ``(r, theta, z)`` with the nodes at ``theta = 0``
    and ``2 pi`` welded. Struts stay straight chords between mapped nodes.
    """
    from scipy.spatial import cKDTree

    fam = families.family_for(family_key)
    if fam is None or not fam.is_strut:
        raise ValueError(f"Conformal tube lattice requires a strut family, got {family_key!r}.")

    r_in = float(inner_radius)
    r_out0 = float(outer_radius)
    r_out1 = r_out0 if taper_outer_radius is None else float(taper_outer_radius)
    h = float(height)
    if r_in < 0.0 or r_out0 <= r_in or h <= 0.0:
        raise ValueError("Conformal tube requires 0 <= inner_radius < outer_radius and height > 0.")

    nr = max(1, int(radial_cells))
    nt = max(3, int(circumferential_cells))
    nz = max(1, int(axial_cells))
    frac, beams = families.strut_network(fam.key, (nr, nt, nz))
    in_box = np.all((frac >= -1e-6) & (frac <= 1.0 + 1e-6), axis=1)
    keep_b = in_box[beams[:, 0]] & in_box[beams[:, 1]]
    beams = beams[keep_b]
    used_f = np.unique(beams)
    remap_f = np.full(len(frac), -1, dtype=np.int64)
    remap_f[used_f] = np.arange(len(used_f), dtype=np.int64)
    frac = np.clip(frac[used_f], 0.0, 1.0)
    beams = remap_f[beams]

    u, v, w = frac[:, 0], frac[:, 1], frac[:, 2]
    r_outer_z = r_out0 + (r_out1 - r_out0) * w
    r_val = r_in + (r_outer_z - r_in) * u
    theta = 2.0 * math.pi * v
    z_val = h * w
    pts = np.column_stack([r_val * np.cos(theta), r_val * np.sin(theta), z_val])

    # Weld seam at theta = 0 == 2*pi
    tol = max(1e-5 * r_out0, 1e-6)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(tol)
    if pairs:
        parent = np.arange(len(pts))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in pairs:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[ra] = rb
        roots = np.array([_find(i) for i in range(len(pts))], dtype=np.int64)
        uniq, inv = np.unique(roots, return_inverse=True)
        merged = np.zeros((len(uniq), 3), dtype=float)
        cnts = np.bincount(inv)
        for ax in range(3):
            merged[:, ax] = np.bincount(inv, weights=pts[:, ax]) / cnts
        beams = inv[beams]
        beams = beams[beams[:, 0] != beams[:, 1]]
        beams = np.unique(np.sort(beams, axis=1), axis=0)
        pts = merged

    if callable(radius):
        r_nodes = np.maximum(np.asarray(radius(pts), dtype=float).reshape(-1), 1e-6)
        radii = r_nodes[beams]
    else:
        radii = np.full((len(beams), 2), max(float(radius), 1e-6), dtype=float)

    return BeamLattice(
        nodes=pts,
        beams=beams,
        radii=radii,
        unit=unit,
        family=fam.key,
        source="conformal cylindrical tube strut lattice",
    )


__all__ = [
    "network_export_record",
    "MAXIMUM_VORONOI_SEEDS",
    "conformal_hex_beam_lattice",
    "conformal_tube_beam_lattice",
    "generate_voronoi_lattice",
    "spinodoid_floor_density",
    "spinodoid_mean_chord",
    "spinodoid_implicit_field",
    "spinodoid_level_field",
    "voronoi_level_field",
]
