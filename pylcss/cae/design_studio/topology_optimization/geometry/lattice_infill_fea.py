# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""1-D beam and 2-D shell CalculiX meshes of a delivered lattice infill.

A strut infill becomes quadratic ``B32R`` beams along its centrelines, with
the radius it was built with; a sheet TPMS becomes ``S3`` shells on its
midsurface, with the wall thickness at every node. The infill is modeling,
not analysis, so the file is mesh only: nodes, elements, node sets and
section sizes under a placeholder material name. The analysis deck defines
that material and its own steps, loads and supports, then includes the file.

The cells are reproduced from the infill's own settings: periodic strut
cells are tiled in cell coordinates and mapped back through the inverse of
the infill's coordinate map (graded, rotated, cylindrical, spherical, field
driven), so a curved member keeps its middle node on the curve. Members are
trimmed where they leave the part. Disconnected fragments, which would leave
a static analysis singular, are dropped and counted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

MATERIAL_NAME = "LATTICE"
#: Largest export sampling grid; past it the grid is coarsened, not refused.
MAXIMUM_EXPORT_GRID_NODES = 2_500_000
#: A fragment with less than this share of the largest body's size is dropped.
FRAGMENT_SHARE = 0.01


@dataclass
class _Infill:
    options: Any
    family: Any
    lower: np.ndarray
    upper: np.ndarray
    cell: np.ndarray
    pitch: float
    thickness: float
    shift: float
    extent_lower: np.ndarray
    extent_upper: np.ndarray
    envelope: Any
    network: dict | None
    result: dict


def _options_from(value: Any):
    from ..manufacturing.structures import ManufacturingStructureOptions

    if isinstance(value, ManufacturingStructureOptions):
        return value
    if isinstance(value, dict):
        names = {item.name for item in fields(ManufacturingStructureOptions)}
        return ManufacturingStructureOptions(**{key: val for key, val in value.items() if key in names})
    return None


def infill_fea_kind(result: Any) -> str:
    """``"beam"``, ``"shell"`` or ``""`` for a lattice infill result."""
    if not isinstance(result, dict) or result.get("study_kind") != "lattice_infill":
        return ""
    recovered = result.get("recovered_shape") or {}
    options = _options_from(recovered.get("resolved_structure_options") or result.get("structure_options"))
    family = getattr(options, "family", None)
    if family is None:
        return ""
    if family.is_strut or family.is_voronoi or family.is_mesh_lattice:
        return "beam"
    if family.is_tpms and family.wall_mode == "sheet":
        return "shell"
    return ""


def infill_fea_unavailable_reason(result: Any) -> str:
    """Why the infill has no 1-D/2-D model, or ``""`` when it has one."""
    if not isinstance(result, dict) or result.get("study_kind") != "lattice_infill":
        return "Only a lattice infill result has a beam or shell model."
    recovered = result.get("recovered_shape") or {}
    options = _options_from(recovered.get("resolved_structure_options") or result.get("structure_options"))
    family = getattr(options, "family", None)
    if family is None:
        return "The infill's cell family is unknown."
    if not infill_fea_kind(result):
        return (f"{family.display_name} has no beam or shell idealization here: only strut, Voronoi, "
                "mesh-lattice and sheet TPMS cells do. Mesh the STL with solid elements.")
    if float(getattr(options, "skin_thickness_voxels", 0.0) or 0.0) > 0.0:
        return "The outer shell is solid material a beam or shell model cannot carry. Set the shell to None, or mesh the STL."
    sizing = recovered.get("lattice_sizing") or {}
    if float(sizing.get("fixed_material_fraction") or 0.0) > 0.0:
        return "Preserved solid regions are not beams or shells. Mesh the STL with solid elements."
    if sizing.get("boundary_adaptation"):
        return "Boundary-refined cells mix two pitches in one band; the beam model does not reproduce that blend."
    if recovered.get("source_lattice_geometry") is None or result.get("density") is None:
        return "Run the infill again: this result does not keep the part boundary the model is trimmed to."
    if (family.is_voronoi or family.is_mesh_lattice) and recovered.get("lattice_network") is None:
        return "Run the infill again: this result was built before strut networks were kept for export."
    return ""


def _infill(result: dict) -> _Infill:
    reason = infill_fea_unavailable_reason(result)
    if reason:
        raise ValueError(reason)
    import trimesh

    from .analytic_shapes import _voxel_origin_cell
    from .cad_features import _payload_bounds

    recovered = result["recovered_shape"]
    options = _options_from(recovered.get("resolved_structure_options") or result.get("structure_options"))
    density = np.asarray(result["density"])
    lower, cell = _voxel_origin_cell(density.shape, _payload_bounds(result))
    upper = lower + cell * np.asarray(density.shape, dtype=float)
    pitch = float(options.cell_size_voxels) * float(np.mean(cell))
    thickness = float(options.member_thickness_voxels) * float(np.mean(cell))
    sizing = recovered.get("lattice_sizing") or {}
    report = recovered.get("surface_recovery_report") or {}
    spacing = np.asarray(report.get("sampling_spacing") or cell, dtype=float)
    intervals = np.asarray(recovered.get("recovery_grid_shape") or np.round((upper - lower) / spacing), dtype=float)
    geometry = recovered["source_lattice_geometry"]
    envelope = trimesh.Trimesh(np.asarray(geometry["vertices"], dtype=float),
                               np.asarray(geometry["faces"], dtype=np.int64), process=False)
    return _Infill(
        options=options, family=options.family, lower=lower, upper=upper, cell=cell, pitch=pitch,
        thickness=thickness, shift=float(sizing.get("cell_level_offset_model_units") or 0.0),
        # The extreme samples of the build grid: graded maps take their ends there.
        extent_lower=lower - 0.5 * spacing, extent_upper=lower + (intervals + 1.5) * spacing,
        envelope=envelope, network=recovered.get("lattice_network"), result=result,
    )


def _export_axes(lo: np.ndarray, hi: np.ndarray, step: float) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    span = np.maximum(hi - lo, 1e-9)
    step = max(float(step), float(np.prod(span) / MAXIMUM_EXPORT_GRID_NODES) ** (1.0 / 3.0))
    counts = np.maximum(np.ceil(span / step).astype(int) + 1, 4)
    axes = tuple(np.linspace(lo[d], hi[d], counts[d]) for d in range(3))
    return axes, span / (counts - 1)


def _domain(infill: _Infill, axes) -> np.ndarray:
    """Positive inside the part, and outside any kept bore clearance, on a grid."""
    from .geometry_lattice import mesh_signed_distance_grid

    sdf = np.asarray(mesh_signed_distance_grid(infill.envelope, axes), dtype=float)
    void = _bore_void(infill, axes)
    return sdf if void is None else np.minimum(sdf, -void)


def _bore_void(infill: _Infill, axes) -> np.ndarray | None:
    source = infill.result.get("source_cad_shape")
    if source is None:
        return None
    try:
        from .bore_constraints import conservative_bore_void_field, source_bore_records

        records = source_bore_records(source)
        if not records:
            return None
        spacing = np.array([a[1] - a[0] for a in axes])
        void, _ = conservative_bore_void_field(axes, records, spacing)
        return np.asarray(void, dtype=float)
    except Exception:  # bore clearance is an allowance, not the part boundary
        return None


def _inside_test(infill: _Infill, axes):
    """Exact point test against the part's triangles (and bore clearances).

    A trilinear distance grid cuts corners: at a cube corner a 2 mm grid puts
    a point 0.5 mm inside outside. The triangle distance has no such error.
    A cell node on a flat face is part of the lattice, not a crossing, so a
    sliver of tolerance counts as inside.
    """
    from .geometry_lattice import _BoundaryDistance

    boundary = _BoundaryDistance(np.asarray(infill.envelope.vertices), np.asarray(infill.envelope.faces))
    void = _bore_void(infill, axes)
    void_at = None if void is None else _interpolator(axes, void, outside=-np.inf)
    touch = 1e-6 * max(infill.pitch, 1.0)

    def inside(points):
        points = np.asarray(points, dtype=float).reshape((-1, 3))
        distance = boundary.at_points(points)
        if void_at is not None:
            distance = np.minimum(distance, -void_at(points))
        return distance > -touch

    return inside


def _relative_field(infill: _Infill, axes, sdf) -> np.ndarray | None:
    options = infill.options
    shape = tuple(len(a) for a in axes)
    mode = str(getattr(options, "grading_mode", "Uniform") or "Uniform").strip()
    if not options.variable_density and mode != "Uniform":
        from .lattice_fields import evaluate_density_grading_field, load_point_field, parse_attractors

        points = values = None
        if mode in {"Field File", "FEA Field"}:
            points, values = load_point_field(getattr(options, "grading_field_path", ""))
        field = evaluate_density_grading_field(
            axes, infill.lower, infill.upper, mode=mode,
            min_density=float(getattr(options, "grading_min_density", 0.15)),
            max_density=float(getattr(options, "grading_max_density", 0.55)),
            envelope_sdf=sdf, formula=str(getattr(options, "grading_formula", "") or ""),
            attractors=parse_attractors(getattr(options, "grading_attractors", "")) if mode == "Attractor" else None,
            fea_points=points, fea_values=values,
            field_invert=bool(getattr(options, "grading_field_invert", False)),
        )
        return np.broadcast_to(np.asarray(field, dtype=float), shape)
    if options.target_relative_density > 0:
        return np.full(shape, float(options.target_relative_density))
    return None


def _interpolator(axes, values, outside: float | None = None):
    """Trilinear field; ``outside`` is the value past the grid (``None`` extrapolates)."""
    from scipy.interpolate import RegularGridInterpolator

    return RegularGridInterpolator(axes, np.asarray(values, dtype=float), bounds_error=False, fill_value=outside)


def _weld(points: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge points closer than ``tolerance``; return merged points and the index map."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(points).query_pairs(float(tolerance), output_type="ndarray")
    if not len(pairs):
        return points, np.arange(len(points))
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    _, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels)
    merged = np.column_stack([np.bincount(labels, weights=points[:, d]) / counts for d in range(3)])
    return merged, labels


# ── Beams ─────────────────────────────────────────────────────────────────────


def _periodic_strut_graph(infill: _Infill):
    """Nodes, members, middle nodes and radii of a periodic strut infill."""
    from ..manufacturing import lattice_families as families
    from .geometry_lattice import _radius_for_density, cell_coordinate_settings
    from .lattice_fields import CellCoordinateInverse, build_cell_coordinates

    options = infill.options
    settings = cell_coordinate_settings(options, infill.lower, infill.upper, infill.pitch, float(np.mean(infill.cell)))
    settings.pop("upper")
    pitches = np.asarray(settings["pitch_xyz"], dtype=float)
    smallest = float(np.min(pitches))
    if settings["cell_size_fn"] is not None:
        from .lattice_fields import cell_size_field_minimum

        smallest = min(smallest, cell_size_field_minimum(settings["cell_size_fn"], infill.lower, infill.upper))
    if settings["cell_size_grading_mode"] != "Uniform" and float(settings["cell_size_end_mm"] or 0.0) > 0.0:
        smallest = min(smallest, float(settings["cell_size_end_mm"]))
    axes, spacing = _export_axes(infill.extent_lower, infill.extent_upper, smallest / 4.0)
    shape = tuple(len(a) for a in axes)
    sdf = _domain(infill, axes)
    forward = build_cell_coordinates(axes, infill.lower, infill.upper, **settings)
    cell_values = np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), shape).ravel() for c in forward])
    near = sdf.ravel() > -float(np.linalg.norm(spacing))
    touched = np.unique(np.floor(cell_values[near]).astype(np.int64), axis=0)
    # Members listed by a neighbouring cell can reach into this one.
    ring = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.int64)
    touched = np.unique((touched[:, None, :] + ring[None, :, :]).reshape((-1, 3)), axis=0)
    if len(touched) > 400_000:
        raise ValueError(f"The infill has {len(touched):,} cells, too many for a beam model. Use a larger cell size.")

    edges = families.strut_edges(infill.family.key)  # (n, 2, 3) in one unit cell
    starts = (touched[:, None, :] + edges[None, :, 0, :]).reshape((-1, 3))
    ends = (touched[:, None, :] + edges[None, :, 1, :]).reshape((-1, 3))
    # Coincident cell-space nodes from neighbouring cells become one node.
    keys = np.round(np.vstack([starts, ends]) * 1_000_000).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    cell_nodes = unique_keys.astype(float) / 1_000_000
    members = np.column_stack([inverse[: len(starts)], inverse[len(starts):]])
    members = members[members[:, 0] != members[:, 1]]
    members = np.unique(np.sort(members, axis=1), axis=0)

    inverse_map = CellCoordinateInverse(
        infill.lower, infill.upper, settings["pitch_xyz"],
        extent_lower=infill.extent_lower, extent_upper=infill.extent_upper,
        **{key: settings[key] for key in ("coordinate_system", "rotation_deg", "phase_offset", "cylindrical_axis",
                                          "cylindrical_circumferential_cells", "cell_size_grading_mode",
                                          "cell_size_end_mm", "cell_size_fn")},
    )
    valid = inverse_map.valid(cell_nodes)
    members = members[valid[members[:, 0]] & valid[members[:, 1]]]
    nodes = inverse_map(cell_nodes)
    cell_mid = 0.5 * (cell_nodes[members[:, 0]] + cell_nodes[members[:, 1]])
    mids = inverse_map(cell_mid)

    # Local Jacobian dx/du at each member's middle, for the physical radius.
    delta = 1e-3
    jac = np.empty((len(members), 3, 3))
    for d in range(3):
        step = np.zeros(3)
        step[d] = delta
        jac[:, :, d] = (inverse_map(cell_mid + step) - inverse_map(cell_mid - step)) / (2.0 * delta)
    direction = cell_nodes[members[:, 1]] - cell_nodes[members[:, 0]]
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-30)
    cartesian = str(settings["coordinate_system"] or "Cartesian") == "Cartesian"
    stretch = pitches / pitches[0] if cartesian else np.ones(3)
    # The level field measures distance in the stretched cell (metric M =
    # diag(stretch^2)); a tube of radius rho there has physical section area
    # pi rho^2 |M^1/2 t| |det J| / (sqrt(det M) |J t|). The beam keeps that area.
    det = np.abs(np.linalg.det(jac))
    jt = np.linalg.norm(np.einsum("nij,nj->ni", jac, direction), axis=1)
    mt = np.linalg.norm(direction * stretch, axis=1)
    area_scale = mt * det / (float(np.prod(stretch)) * np.maximum(jt, 1e-30))

    relative = _relative_field(infill, axes, sdf)
    floor = infill.thickness / (2.0 * infill.pitch)
    if relative is None:
        rho = np.full(len(members), floor)
    else:
        local = np.clip(_interpolator(axes, relative)(mids), 1e-3, 0.95)
        rho = np.maximum(floor, _radius_for_density(options.mode, local) * float(options.member_scale))
    if infill.shift:
        rho = rho + infill.shift / infill.pitch
        if infill.shift < 0:
            rho = np.maximum(rho, floor)
    radius = np.maximum(rho, 1e-6) * np.sqrt(np.maximum(area_scale, 0.0))
    # Cells collapse at a cylinder axis or a pole, and so does the section
    # there; no member is thinner than the build's floor.
    radius = np.maximum(radius, max(0.5 * infill.thickness, 1e-3 * infill.pitch))
    return nodes, members, mids, radius, axes, sdf


def _network_graph(infill: _Infill):
    network = infill.network
    nodes = np.asarray(network["nodes"], dtype=float)
    members = np.asarray(network["beams"], dtype=np.int64)
    mids = 0.5 * (nodes[members[:, 0]] + nodes[members[:, 1]])
    radius = np.asarray(network["radius_mm"], dtype=float)
    lengths = np.linalg.norm(nodes[members[:, 1]] - nodes[members[:, 0]], axis=1)
    step = float(np.median(lengths)) / 4.0 if len(lengths) else infill.pitch / 4.0
    lo = np.minimum(infill.extent_lower, nodes.min(axis=0)) - step
    hi = np.maximum(infill.extent_upper, nodes.max(axis=0)) + step
    axes, _ = _export_axes(lo, hi, step)
    return nodes, members, mids, radius, axes, _domain(infill, axes)


def _quadratic(a, m, b, t):
    t = np.asarray(t, dtype=float)[..., None]
    return (1 - t) * (1 - 2 * t) * a + 4 * t * (1 - t) * m + t * (2 * t - 1) * b


def _trim_to_part(nodes, members, mids, radius, inside_fn, min_piece):
    """Keep the parts of curved members inside the part; return the trimmed graph.

    A member entirely inside is kept as it is. One that leaves the part once
    is cut at the boundary by bisection and stays one element. One that
    crosses more often is cut into four quadratic pieces first; pieces inside
    are kept, pieces crossing are cut, pieces outside are dropped.
    """
    def bisect(ca, cm, cb, t_in, t_out):
        for _ in range(30):
            t_mid = 0.5 * (t_in + t_out)
            hit = inside_fn(_quadratic(ca, cm, cb, t_mid))
            t_in = np.where(hit, t_mid, t_in)
            t_out = np.where(hit, t_out, t_mid)
        return t_in

    a, b = nodes[members[:, 0]], nodes[members[:, 1]]
    params = np.linspace(0.0, 1.0, 5)
    samples = np.stack([_quadratic(a, mids, b, t) for t in params], axis=1)
    flags = inside_fn(samples.reshape((-1, 3))).reshape((-1, 5))
    whole = np.all(flags, axis=1)
    mixed = np.any(flags, axis=1) & ~whole
    changes = np.count_nonzero(flags[:, 1:] != flags[:, :-1], axis=1)

    out_nodes = [nodes]
    out_members = [members[whole]]
    out_mids = [mids[whole]]
    out_radius = [radius[whole]]
    surface: list[np.ndarray] = []
    count = len(nodes)
    once = np.flatnonzero(mixed & (changes == 1))
    if len(once):
        ca, cm, cb = a[once], mids[once], b[once]
        from_start = flags[once, 0]
        last_in = np.where(from_start, np.argmin(flags[once], axis=1) - 1, np.argmax(flags[once], axis=1))
        first_out = np.where(from_start, last_in + 1, last_in - 1)
        t_cut = bisect(ca, cm, cb, params[last_in], params[first_out])
        cut = _quadratic(ca, cm, cb, t_cut)
        keep_end = np.where(from_start, members[once, 0], members[once, 1])
        t_keep = np.where(from_start, 0.0, 1.0)
        long_enough = np.linalg.norm(cut - nodes[keep_end], axis=1) >= min_piece
        cut_ids = count + np.arange(int(np.count_nonzero(long_enough)))
        count += len(cut_ids)
        out_nodes.append(cut[long_enough])
        surface.append(cut_ids)
        out_members.append(np.column_stack([keep_end[long_enough], cut_ids]))
        out_mids.append(_quadratic(ca[long_enough], cm[long_enough], cb[long_enough],
                                   0.5 * (t_keep + t_cut)[long_enough]))
        out_radius.append(radius[once][long_enough])
    index = np.flatnonzero(mixed & (changes > 1))
    if len(index):
        a, m, b = a[index], mids[index], b[index]
        # New nodes at t = .25, .5, .75 of every mixed member.
        interior = np.stack([_quadratic(a, m, b, t) for t in params[1:4]], axis=1)
        interior_ids = count + np.arange(3 * len(index)).reshape((-1, 3))
        out_nodes.append(interior.reshape((-1, 3)))
        count += 3 * len(index)
        ends = np.column_stack([members[index, 0], interior_ids, members[index, 1]])
        piece_flags = flags[index]
        for piece in range(4):
            t0, t1 = params[piece], params[piece + 1]
            in0, in1 = piece_flags[:, piece], piece_flags[:, piece + 1]
            both = in0 & in1
            if np.any(both):
                out_members.append(np.column_stack([ends[both, piece], ends[both, piece + 1]]))
                out_mids.append(_quadratic(a[both], m[both], b[both], np.full(np.count_nonzero(both), 0.5 * (t0 + t1))))
                out_radius.append(radius[index][both])
            cross = in0 ^ in1
            if not np.any(cross):
                continue
            ca, cm, cb = a[cross], m[cross], b[cross]
            t_in = bisect(ca, cm, cb, np.where(in0[cross], t0, t1), np.where(in0[cross], t1, t0))
            cut = _quadratic(ca, cm, cb, t_in)
            keep_end = np.where(in0[cross], ends[cross, piece], ends[cross, piece + 1])
            length = np.linalg.norm(cut - np.vstack(out_nodes)[keep_end], axis=1)
            long_enough = length >= min_piece
            if not np.any(long_enough):
                continue
            cut_ids = count + np.arange(int(np.count_nonzero(long_enough)))
            count += len(cut_ids)
            out_nodes.append(cut[long_enough])
            surface.append(cut_ids)
            t_keep = np.where(in0[cross], t0, t1)[long_enough]
            out_members.append(np.column_stack([keep_end[long_enough], cut_ids]))
            out_mids.append(_quadratic(ca[long_enough], cm[long_enough], cb[long_enough],
                                       0.5 * (t_keep + t_in[long_enough])))
            out_radius.append(radius[index][cross][long_enough])
    all_nodes = np.vstack(out_nodes)
    return (all_nodes, np.vstack(out_members).astype(np.int64), np.vstack(out_mids),
            np.concatenate(out_radius), np.concatenate(surface) if surface else np.zeros(0, dtype=np.int64))


def _section_share(boundary, nodes, members, mids, radius) -> np.ndarray:
    """Radius factor ``sqrt(f)`` for members whose section the part's surface cuts.

    A member lying in a face of the part is built as a half cylinder, one
    along an edge as a quarter: ``f`` is the share of its middle section
    inside the part, and the beam keeps that area.
    """
    factor = np.ones(len(members))
    near = np.flatnonzero(np.abs(boundary.at_points(mids)) < radius)
    if not len(near):
        return factor
    axis = nodes[members[near, 1]] - nodes[members[near, 0]]
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-30)
    helper = np.where(np.abs(axis[:, [0]]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    rings = np.array([0.3, 0.6, 0.9])
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    # Equal-area sample points of the disc: ring weights proportional to radius.
    offsets = [(ring, angle) for ring in rings for angle in angles]
    points = np.stack([mids[near] + radius[near, None] * ring * (math.cos(angle) * u + math.sin(angle) * v)
                       for ring, angle in offsets], axis=1)
    weights = np.repeat(rings, len(angles))
    inside = boundary.at_points(points.reshape((-1, 3))).reshape((len(near), -1)) > -1e-9
    share = (inside * weights).sum(axis=1) / weights.sum()
    factor[near] = np.sqrt(np.clip(share, 0.05, 1.0))
    return factor


def _components(count: int, members: np.ndarray, weights: np.ndarray):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(members)), (members[:, 0], members[:, 1])), shape=(count, count))
    n, labels = connected_components(graph, directed=False)
    size = np.bincount(labels[members[:, 0]], weights=weights, minlength=n)
    return labels, size


def infill_beam_model(result: dict) -> dict[str, Any]:
    """Beam centrelines, curved middle nodes and radii of a strut infill, trimmed to the part."""
    infill = _infill(result)
    if infill.family.is_strut:
        nodes, members, mids, radius, axes, sdf = _periodic_strut_graph(infill)
        source = "Periodic strut cells mapped through the infill's cell coordinates"
    else:
        nodes, members, mids, radius, axes, sdf = _network_graph(infill)
        source = "The infill's own strut network"
    inside_fn = _inside_test(infill, axes)

    lengths = np.linalg.norm(nodes[members[:, 1]] - nodes[members[:, 0]], axis=1)
    min_piece = 0.05 * float(np.median(lengths)) if len(lengths) else 0.0
    nodes, members, mids, radius, surface = _trim_to_part(nodes, members, mids, radius, inside_fn, min_piece)
    if not len(members):
        raise ValueError("No lattice member lies inside the part.")

    # Seams and poles of curvilinear cells map several cell nodes to one point.
    nodes, labels = _weld(nodes, 1e-6 * max(infill.pitch, 1.0))
    members = labels[members]
    surface = np.unique(labels[surface]) if len(surface) else surface
    keep = members[:, 0] != members[:, 1]
    members, mids, radius = members[keep], mids[keep], radius[keep]
    order = np.lexsort((members.max(axis=1), members.min(axis=1)))
    pair = np.sort(members[order], axis=1)
    first = np.ones(len(pair), dtype=bool)
    first[1:] = np.any(pair[1:] != pair[:-1], axis=1)
    members, mids, radius = members[order][first], mids[order][first], radius[order][first]

    lengths = np.linalg.norm(nodes[members[:, 1]] - nodes[members[:, 0]], axis=1)
    labels, size = _components(len(nodes), members, lengths)
    kept_bodies = size >= FRAGMENT_SHARE * float(size.max())
    keep = kept_bodies[labels[members[:, 0]]]
    dropped = {"fragments": int(np.count_nonzero(~kept_bodies & (size > 0))),
               "length_fraction": float(size[~kept_bodies].sum() / max(size.sum(), 1e-30))}
    members, mids, radius = members[keep], mids[keep], radius[keep]
    used = np.unique(members)
    remap = np.full(len(nodes), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    from .geometry_lattice import _BoundaryDistance

    boundary = _BoundaryDistance(np.asarray(infill.envelope.vertices), np.asarray(infill.envelope.faces))
    radius = radius * _section_share(boundary, nodes, members, mids, radius)
    # Cut ends and cell nodes that already lie on a face of the part.
    distance = boundary.at_points(nodes[used])
    on_face = np.flatnonzero(np.abs(distance) <= 1e-4 * max(infill.pitch, 1.0))
    surface = np.union1d(remap[surface[np.isin(surface, used)]] if len(surface) else np.zeros(0, dtype=np.int64),
                         on_face)
    return {
        "nodes": nodes[used], "members": remap[members], "mid_nodes": mids, "radius": radius,
        "surface_nodes": surface, "bodies": int(np.count_nonzero(kept_bodies)), "dropped": dropped,
        "source": source, "family": infill.family,
    }


# ── Shells ────────────────────────────────────────────────────────────────────


def _gradient4(field: np.ndarray, spacing) -> list[np.ndarray]:
    """Fourth-order central differences (second order at the two outer layers).

    The wall thickness is the band over the slope. At twelve samples per cell
    second-order differences read a TPMS slope 4-5 % low, which thickens every
    wall by as much; fourth order brings that under 0.3 %.
    """
    gradient = np.gradient(field, *spacing)
    for axis, h in enumerate(spacing):
        if field.shape[axis] < 5:
            continue
        def part(offset):
            index = [slice(None)] * 3
            index[axis] = slice(2 + offset, field.shape[axis] - 2 + offset)
            return field[tuple(index)]
        inner = [slice(None)] * 3
        inner[axis] = slice(2, field.shape[axis] - 2)
        gradient[axis][tuple(inner)] = (-part(2) + 8.0 * part(1) - 8.0 * part(-1) + part(-2)) / (12.0 * float(h))
    return gradient


def _isotropic_remesh(vertices: np.ndarray, faces: np.ndarray, target: float):
    """Isotropic remeshing of the midsurface (MeshLab/VCG): even, well-shaped triangles.

    Marching cubes and the boundary cut leave slivers a shell element handles
    badly. Remeshing keeps the boundary on its curve and the surface within a
    tenth of an element of the original. Without pymeshlab the cut surface is
    returned unchanged.
    """
    try:
        import pymeshlab
    except ImportError:
        return vertices, faces, False
    try:
        mesh_set = pymeshlab.MeshSet()
        mesh_set.add_mesh(pymeshlab.Mesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)))
        mesh_set.meshing_isotropic_explicit_remeshing(
            iterations=6, targetlen=pymeshlab.PureValue(float(target)), featuredeg=60.0,
            checksurfdist=True, maxsurfdist=pymeshlab.PureValue(0.1 * float(target)),
        )
        result = mesh_set.current_mesh()
        out_vertices = np.asarray(result.vertex_matrix(), dtype=float)
        out_faces = np.asarray(result.face_matrix(), dtype=np.int64)
        if not len(out_faces):
            return vertices, faces, False
        return out_vertices, out_faces, True
    except Exception:  # the cut surface is still a valid mesh
        return vertices, faces, False


def _clip_triangles(vertices: np.ndarray, faces: np.ndarray, distance: np.ndarray):
    """Cut a triangulation along the zero line of a vertex field, keeping ``distance > 0``.

    Edge crossings are shared by the two triangles of an edge, so the clipped
    surface stays conforming. Returns vertices, faces and the new boundary
    vertices (which lie on the part surface).
    """
    inside = distance > 0.0
    count = inside[faces].sum(axis=1)
    keep = [faces[count == 3]]
    partial = faces[(count == 1) | (count == 2)]
    if not len(partial):
        return vertices, np.vstack(keep), np.zeros(0, dtype=np.int64)
    # Rotate each partial triangle so its odd vertex (the lone inside or the
    # lone outside one) comes first; the cyclic order keeps the orientation.
    flags = inside[partial]
    lone = np.where(flags.sum(axis=1) == 1, np.argmax(flags, axis=1), np.argmin(flags, axis=1))
    order = (lone[:, None] + np.arange(3)[None, :]) % 3
    tri = np.take_along_axis(partial, order, axis=1)
    edges = np.vstack([tri[:, [0, 1]], tri[:, [0, 2]]])
    key = np.sort(edges, axis=1)
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    d0, d1 = distance[unique[:, 0]], distance[unique[:, 1]]
    weight = (d0 / np.where(np.abs(d0 - d1) > 1e-30, d0 - d1, 1e-30))[:, None]
    points = vertices[unique[:, 0]] + np.clip(weight, 0.0, 1.0) * (vertices[unique[:, 1]] - vertices[unique[:, 0]])
    new_ids = len(vertices) + np.arange(len(unique))
    p01 = new_ids[inverse[: len(tri)]]
    p02 = new_ids[inverse[len(tri):]]
    lone_inside = inside[tri[:, 0]]
    # One vertex inside: the corner triangle (v0, p01, p02).
    keep.append(np.column_stack([tri[lone_inside, 0], p01[lone_inside], p02[lone_inside]]))
    # Two inside: the quad (p01, v1, v2, p02) as two triangles.
    two = ~lone_inside
    keep.append(np.column_stack([p01[two], tri[two, 1], tri[two, 2]]))
    keep.append(np.column_stack([p01[two], tri[two, 2], p02[two]]))
    return np.vstack([vertices, points]), np.vstack(keep).astype(np.int64), new_ids


def infill_shell_model(result: dict) -> dict[str, Any]:
    """Midsurface triangles and nodal wall thickness of a sheet TPMS infill, trimmed to the part."""
    import trimesh
    from skimage.measure import marching_cubes

    from .geometry_lattice import _lattice_level, _tpms_member_band, cell_coordinate_settings

    infill = _infill(result)
    options = infill.options
    settings = cell_coordinate_settings(options, infill.lower, infill.upper, infill.pitch, float(np.mean(infill.cell)))
    smallest = float(np.min(settings["pitch_xyz"]))
    if settings["cell_size_fn"] is not None:
        from .lattice_fields import cell_size_field_minimum

        smallest = min(smallest, cell_size_field_minimum(settings["cell_size_fn"], infill.lower, infill.upper))
    if settings["cell_size_grading_mode"] != "Uniform" and float(settings["cell_size_end_mm"] or 0.0) > 0.0:
        smallest = min(smallest, float(settings["cell_size_end_mm"]))
    axes, spacing = _export_axes(infill.extent_lower, infill.extent_upper, smallest / 12.0)
    sdf = _domain(infill, axes)
    relative = _relative_field(infill, axes, sdf)
    _, raw, band = _lattice_level(
        axes, infill.lower, infill.pitch, infill.thickness, options, relative, None, infill.cell,
        upper=infill.upper, envelope_sdf=sdf, spacing=spacing, return_raw_tpms=True,
    )
    raw = np.asarray(raw, dtype=float)
    normalized = bool(getattr(options, "normalize_tpms_thickness", False))
    if normalized:
        # raw is a signed distance to the midsurface; band the half wall in mm.
        half_band = np.asarray(band, dtype=float) + infill.shift
        if infill.shift < 0:
            half_band = np.maximum(half_band, 0.5 * infill.thickness)
    else:
        half_band = np.asarray(band, dtype=float) + infill.shift * 2.0 * math.pi / infill.pitch
        if infill.shift < 0:
            half_band = np.maximum(half_band, _tpms_member_band(options, infill.pitch, infill.thickness, None))
    slope = np.sqrt(sum(g * g for g in _gradient4(raw, spacing)))
    half_wall = np.broadcast_to(half_band, raw.shape) / np.maximum(slope, 1e-12)

    vertices, faces, _, _ = marching_cubes(raw.astype(np.float32), level=0.0, spacing=tuple(float(v) for v in spacing),
                                           allow_degenerate=False)
    vertices = vertices.astype(float) + np.array([a[0] for a in axes])
    from .geometry_lattice import _BoundaryDistance

    distance = _BoundaryDistance(np.asarray(infill.envelope.vertices),
                                 np.asarray(infill.envelope.faces)).at_points(vertices)
    void = _bore_void(infill, axes)
    if void is not None:
        distance = np.minimum(distance, -_interpolator(axes, void, outside=-np.inf)(vertices))
    vertices, faces, _ = _clip_triangles(vertices, np.asarray(faces, dtype=np.int64), distance)
    if not len(faces):
        raise ValueError("No TPMS midsurface lies inside the part.")
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    parts = mesh.split(only_watertight=False)
    areas = np.array([part.area for part in parts])
    kept = areas >= FRAGMENT_SHARE * float(areas.max())
    dropped = {"fragments": int(np.count_nonzero(~kept)), "area_fraction": float(areas[~kept].sum() / areas.sum())}
    mesh = trimesh.util.concatenate([part for part, flag in zip(parts, kept) if flag])
    mesh.merge_vertices()
    target = float(np.mean(spacing))
    vertices, faces, remeshed = _isotropic_remesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), target)
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    boundary = trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)
    surface = np.unique(mesh.edges_sorted[boundary]) if len(boundary) else np.zeros(0, dtype=np.int64)
    if remeshed and len(surface):
        # Collapses along the cut can pull a border node off the part's face
        # where the cut turns a corner; put every border node back on it.
        from .geometry_lattice import _BoundaryDistance

        moved = np.asarray(mesh.vertices).copy()
        moved[surface] = _BoundaryDistance(np.asarray(infill.envelope.vertices),
                                           np.asarray(infill.envelope.faces)).closest_points(moved[surface])
        mesh = trimesh.Trimesh(moved, np.asarray(mesh.faces), process=False)
    thickness = 2.0 * _interpolator(axes, half_wall)(mesh.vertices)
    edges = mesh.edges_unique
    angles = np.degrees(mesh.face_angles.min(axis=1)) if len(mesh.faces) else np.zeros(0)
    return {
        "vertices": np.asarray(mesh.vertices), "faces": np.asarray(mesh.faces, dtype=np.int64),
        "thickness": np.maximum(thickness, 1e-6), "surface_nodes": surface,
        "bodies": int(np.count_nonzero(kept)), "dropped": dropped,
        "element_size": float(np.mean(mesh.edges_unique_length)) if len(edges) else 0.0,
        "remeshed": remeshed,
        "minimum_angle_deg": float(angles.min()) if len(angles) else 0.0,
        "sliver_share": float(np.mean(angles < 15.0)) if len(angles) else 0.0,
        "family": infill.family,
    }


# ── Deck ──────────────────────────────────────────────────────────────────────


def write_infill_inp(result: dict, path: str) -> dict[str, Any]:
    """Write the infill's beam or shell model as a mesh-only CalculiX/Abaqus input file."""
    from .lattice_cad import BeamLattice
    from .lattice_fea_export import beam_lattice_to_calculix_deck, tpms_midsurface_to_calculix_deck

    kind = infill_fea_kind(result)
    if kind == "beam":
        model = infill_beam_model(result)
        lattice = BeamLattice(nodes=model["nodes"], beams=model["members"], radii=model["radius"],
                              family=model["family"].key, source=model["source"])
        heading = (f"PyLCSS lattice infill, {model['family'].display_name}: {len(model['members'])} B32R beams, "
                   f"radius {float(np.min(model['radius'])):.4g}-{float(np.max(model['radius'])):.4g} mm")
        beam_lattice_to_calculix_deck(
            lattice, element_type="B32R", radius_bins=32, mid_nodes=model["mid_nodes"],
            material_name=MATERIAL_NAME, include_material=False,
            extra_node_sets={"N_SURFACE": model["surface_nodes"]}, heading=heading, output_path=path,
        )
        nodes, members = model["nodes"], model["members"]
        length = np.linalg.norm(nodes[members[:, 1]] - nodes[members[:, 0]], axis=1)
        solid = float((result.get("recovered_shape") or {}).get("volume") or 0.0)
        return {
            "beam_volume_ratio": float(np.sum(math.pi * model["radius"] ** 2 * length)) / solid if solid > 0 else None,
            "format": "inp", "path": str(path), "kind": "beam", "elements": int(len(model["members"])),
            "nodes": int(len(model["nodes"]) + len(model["members"])),
            "surface_nodes": int(len(model["surface_nodes"])), "bodies": model["bodies"],
            "dropped_fragments": model["dropped"]["fragments"],
            "dropped_share": model["dropped"]["length_fraction"],
            "radius_range_mm": [float(np.min(model["radius"])), float(np.max(model["radius"]))],
            "material_name": MATERIAL_NAME,
        }
    if kind == "shell":
        model = infill_shell_model(result)
        thickness = model["thickness"]
        heading = (f"PyLCSS lattice infill, {model['family'].display_name}: {len(model['faces'])} S3 shells, "
                   f"wall {float(np.min(thickness)):.4g}-{float(np.max(thickness)):.4g} mm")
        tpms_midsurface_to_calculix_deck(
            model["vertices"], model["faces"], float(np.mean(thickness)), element_type="S3",
            nodal_thickness=thickness, material_name=MATERIAL_NAME, include_material=False,
            extra_node_sets={"N_SURFACE": model["surface_nodes"]}, heading=heading, output_path=path,
        )
        return {
            "format": "inp", "path": str(path), "kind": "shell", "elements": int(len(model["faces"])),
            "nodes": int(len(model["vertices"])), "surface_nodes": int(len(model["surface_nodes"])),
            "bodies": model["bodies"], "dropped_fragments": model["dropped"]["fragments"],
            "dropped_share": model["dropped"]["area_fraction"],
            "thickness_range_mm": [float(np.min(thickness)), float(np.max(thickness))],
            "element_size_mm": model["element_size"], "material_name": MATERIAL_NAME,
            "remeshed": model["remeshed"], "minimum_angle_deg": model["minimum_angle_deg"],
            "sliver_share": model["sliver_share"],
        }
    raise ValueError(infill_fea_unavailable_reason(result) or "This infill has no beam or shell model.")


# ── Faceted STEP ──────────────────────────────────────────────────────────────

#: A faceted STEP costs about 0.75 ms and 2.5 kB per triangle (OCCT 7.8): past
#: this the file stops being usable in CAD, so the mesh is decimated to it.
MAXIMUM_FACETED_STEP_FACES = 60_000
#: Largest decimation deviation, as a share of the thinnest built member.
FACETED_STEP_DEVIATION_SHARE = 0.10


def faceted_step_unavailable_reason(result: Any) -> str:
    """Why the infill has no faceted STEP, or ``""``."""
    if not isinstance(result, dict) or result.get("study_kind") != "lattice_infill":
        return "Only a lattice infill result is exported as a faceted STEP here."
    recovered = result.get("recovered_shape") or {}
    if recovered.get("vertices") is None or recovered.get("faces") is None:
        return "Run the infill again: the result keeps no surface."
    if recovered.get("is_watertight") is False:
        return "The infill surface is not closed, so it does not bound a solid."
    return ""


def _member_size(result: dict) -> float:
    sizing = (result.get("recovered_shape") or {}).get("lattice_sizing") or {}
    built = sizing.get("built_member") or {}
    # The member as built; the build floor only when the fit reports none.
    for size in (built.get("value"), sizing.get("member_thickness_model_units")):
        if size is not None and float(size) > 0.0:
            return float(size)
    return 0.0


def _decimate_closed(vertices: np.ndarray, faces: np.ndarray, target: int):
    """Quadric decimation to ``target`` triangles that keeps the surface closed, or ``None``.

    MeshLab's topology-preserving edge collapse first; fast-simplification
    when MeshLab is missing or its result is not a closed volume.
    """
    import trimesh

    def closed(points, triangles):
        mesh = trimesh.Trimesh(np.asarray(points, dtype=float), np.asarray(triangles, dtype=np.int64), process=True)
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.remove_unreferenced_vertices()
        return mesh if mesh.is_volume else None

    try:
        import pymeshlab

        mesh_set = pymeshlab.MeshSet()
        mesh_set.add_mesh(pymeshlab.Mesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)))
        mesh_set.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(target), qualitythr=0.3, preserveboundary=True, preservenormal=True,
            preservetopology=True, optimalplacement=True, planarquadric=True, autoclean=True)
        result = mesh_set.current_mesh()
        mesh = closed(result.vertex_matrix(), result.face_matrix())
        if mesh is not None:
            return mesh
    except Exception:  # fall back to the second decimator
        pass
    try:
        import fast_simplification

        out_vertices, out_faces = fast_simplification.simplify(
            np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32),
            target_reduction=1.0 - float(target) / len(faces))
        return closed(out_vertices, out_faces)
    except Exception:
        return None


def write_infill_faceted_step(result: dict, path: str, *, max_faces: int = MAXIMUM_FACETED_STEP_FACES) -> dict[str, Any]:
    """Write the infill as a faceted STEP solid: planar triangles with shared edges.

    A mesh above ``max_faces`` is decimated first. The two-sided vertex
    deviation is measured against the delivered surface, and the export is
    refused when it passes a tenth of the thinnest member.
    """
    reason = faceted_step_unavailable_reason(result)
    if reason:
        raise ValueError(reason)
    import trimesh

    from .geometry_lattice import _BoundaryDistance
    from .step_export import export_cad_model, faceted_solid

    recovered = result["recovered_shape"]
    vertices = np.asarray(recovered["vertices"], dtype=float)
    faces = np.asarray(recovered["faces"], dtype=np.int64)
    source_volume = abs(float(trimesh.Trimesh(vertices, faces, process=False).volume))
    deviation = 0.0
    decimated = len(faces) > int(max_faces)
    if decimated:
        mesh = _decimate_closed(vertices, faces, int(max_faces))
        if mesh is None:
            raise ValueError(f"Reducing {len(faces):,} triangles to {max_faces:,} opened the surface. "
                             "Export STL, or a smaller part or coarser build quality.")
        original = _BoundaryDistance(vertices, faces)
        reduced = _BoundaryDistance(np.asarray(mesh.vertices), np.asarray(mesh.faces))
        sample = vertices[np.random.default_rng(0).choice(len(vertices), min(len(vertices), 200_000), replace=False)]
        deviation = max(float(np.max(np.abs(original.at_points(mesh.vertices)))),
                        float(np.max(np.abs(reduced.at_points(sample)))))
        limit = FACETED_STEP_DEVIATION_SHARE * _member_size(result)
        if limit > 0.0 and deviation > limit:
            raise ValueError(
                f"A faceted STEP is limited to {max_faces:,} triangles; reducing this infill's {len(faces):,} "
                f"moves its surface by up to {deviation:.3g} mm, more than a tenth of its thinnest member "
                f"({limit:.3g} mm). Export STL or 3MF, or a smaller part.")
        vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)
    body = faceted_solid(vertices, faces)
    export_cad_model(body, path, verify=False, product_name="Lattice infill")
    return {
        "format": "step", "path": str(path), "faces": int(len(faces)), "decimated": bool(decimated),
        "source_faces": int(len(recovered["faces"])), "deviation_mm": deviation,
        "solids": int(len(body.Solids())),
        "volume_change": float(body.Volume()) / source_volume - 1.0 if source_volume > 0 else 0.0,
    }


__all__ = [
    "MAXIMUM_FACETED_STEP_FACES",
    "faceted_step_unavailable_reason",
    "write_infill_faceted_step",
    "MATERIAL_NAME",
    "infill_beam_model",
    "infill_fea_kind",
    "infill_fea_unavailable_reason",
    "infill_shell_model",
    "write_infill_inp",
]
