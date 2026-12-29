# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Deforms a CAD solid like the morphed mesh by moving the poles of its surfaces."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..settings import StudyError


def _spread_subset(points_nx3: np.ndarray, max_points: int) -> np.ndarray:
    """Indices of at most *max_points* points spread evenly through space (one per grid cell)."""
    n = points_nx3.shape[0]
    if n <= max_points:
        return np.arange(n)
    lo = points_nx3.min(axis=0)
    span = np.maximum(points_nx3.max(axis=0) - lo, 1e-9)
    cell = float(np.cbrt(np.prod(span) / max_points))
    for _ in range(40):
        keys = np.floor((points_nx3 - lo) / cell).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        if first.size <= max_points:
            return np.sort(first)
        cell *= 1.15
    return np.sort(first[:max_points])


def build_rbf_displacement_field(
    base_points_nx3: np.ndarray,
    morphed_points_nx3: np.ndarray,
    *,
    surface_nodes: np.ndarray | None = None,
    max_points: int = 4000,
):
    """Smooth field ``u(pts) -> du`` that reproduces the mesh-morph displacement of the surface.

    One global thin-plate spline through the surface nodes (corner and mid-side), with a
    small smoothing term so neighboring nodes cannot make it oscillate. Surfaces with more
    than *max_points* nodes use an evenly spread subset. The field must be globally smooth:
    adjacent CAD faces are fitted separately and only meet if they see the same field.
    """
    from scipy.interpolate import RBFInterpolator

    base_pts = np.asarray(base_points_nx3, dtype=np.float64)
    morphed_pts = np.asarray(morphed_points_nx3, dtype=np.float64)
    du_all = morphed_pts - base_pts
    if float(np.max(np.abs(du_all))) <= 1e-9:
        return lambda query: np.zeros_like(np.asarray(query, dtype=np.float64))

    if surface_nodes is not None and surface_nodes.size >= 8:
        src_pts = base_pts[surface_nodes]
        src_du = du_all[surface_nodes]
    else:
        src_pts = base_pts
        src_du = du_all
    _, unique = np.unique(np.round(src_pts, 9), axis=0, return_index=True)
    keep = unique[_spread_subset(src_pts[unique], max_points)]
    src_pts, src_du = src_pts[keep], src_du[keep]
    rbf = RBFInterpolator(src_pts, src_du, kernel="thin_plate_spline", degree=1, smoothing=1e-2)
    return lambda query: np.asarray(rbf(np.asarray(query, dtype=np.float64)), dtype=np.float64)


def _flat_knots(bs: Any, along_u: bool) -> np.ndarray:
    if along_u:
        n, knot, mult = bs.NbUKnots(), bs.UKnot, bs.UMultiplicity
    else:
        n, knot, mult = bs.NbVKnots(), bs.VKnot, bs.VMultiplicity
    return np.repeat(
        np.array([knot(i) for i in range(1, n + 1)], dtype=np.float64),
        np.array([mult(i) for i in range(1, n + 1)], dtype=int),
    )


def _bspline_basis(params: np.ndarray, flat_knots: np.ndarray, degree: int) -> np.ndarray:
    from scipy.interpolate import BSpline

    lo, hi = flat_knots[degree], flat_knots[-degree - 1]
    x = np.clip(np.asarray(params, dtype=np.float64), lo, hi)
    return BSpline.design_matrix(x, flat_knots, degree).toarray()


def _direction_bases(bs: Any, along_u: bool, params: np.ndarray, n_poles: int) -> list[np.ndarray]:
    """Candidate basis matrices ``(n_params, n_poles)`` for one parametric direction.

    Non-periodic directions have one exact candidate. Periodic directions are
    unrolled into an open knot vector and folded modulo *n_poles*; every cyclic
    pole shift is returned and the caller keeps the one reproducing the surface.
    """
    degree = bs.UDegree() if along_u else bs.VDegree()
    periodic = bs.IsUPeriodic() if along_u else bs.IsVPeriodic()
    flat = _flat_knots(bs, along_u)
    if not periodic:
        if flat.size != n_poles + degree + 1:
            return []
        return [_bspline_basis(params, flat, degree)]
    seq0 = flat[:-1] if flat.size > n_poles else flat
    if seq0.size != n_poles or n_poles <= degree:
        return []
    period = float(flat[-1] - flat[0])
    ext = np.concatenate([seq0[n_poles - degree:] - period, seq0, seq0[: degree + 1] + period])
    b_ext = _bspline_basis(params, ext, degree)  # (n_params, n_poles + degree)
    cands = []
    for shift in range(n_poles):
        folded = np.zeros((b_ext.shape[0], n_poles), dtype=np.float64)
        for j in range(b_ext.shape[1]):
            folded[:, (j + shift) % n_poles] += b_ext[:, j]
        cands.append(folded)
    return cands


def _fit_pole_displacements(
    bs: Any,
    poles: np.ndarray,
    weights: np.ndarray,
    disp_fn: Any,
) -> np.ndarray:
    """Pole offsets that make the (rational) B-Spline surface follow *disp_fn*.

    Displacing poles directly is only exact for affine fields; for curved fields
    adjacent faces then disagree along their shared edges and the shell will not
    close. Instead, the displaced surface is least-squares fitted on a dense UV
    sample grid with the knots and weights kept fixed:
    ``sum N_i N_j w_ij dP_ij = d(u, v) * W(u, v)`` which is separable in u and v.
    The basis is verified against OpenCASCADE's own evaluation first; if it does
    not reproduce the surface, the pole-wise displacement is used instead.
    """
    from itertools import product

    nu, nv = poles.shape[:2]

    def _polewise() -> np.ndarray:
        return disp_fn(poles.reshape(-1, 3)).reshape(poles.shape)

    u1, u2, v1, v2 = bs.Bounds()
    su, sv = max(2 * nu, nu + 4), max(2 * nv, nv + 4)
    us = np.linspace(u1, u2, su)
    vs = np.linspace(v1, v2, sv)
    samples = np.empty((su, sv, 3), dtype=np.float64)
    for a, u in enumerate(us):
        for b, v in enumerate(vs):
            p = bs.Value(float(u), float(v))
            samples[a, b] = (p.X(), p.Y(), p.Z())

    cands_u = _direction_bases(bs, True, us, nu)
    cands_v = _direction_bases(bs, False, vs, nv)
    if not cands_u or not cands_v:
        return _polewise()
    scale = max(float(np.ptp(samples.reshape(-1, 3), axis=0).max()), 1.0)
    wp = poles * weights[:, :, None]
    best = None
    for bu, bv in product(cands_u, cands_v):
        w_grid = bu @ weights @ bv.T
        if np.any(np.abs(w_grid) < 1e-12):
            continue
        recon = np.einsum("ia,abk,jb->ijk", bu, wp, bv) / w_grid[:, :, None]
        err = float(np.max(np.abs(recon - samples)))
        if best is None or err < best[0]:
            best = (err, bu, bv, w_grid)
        if err <= 1e-7 * scale:
            break
    if best is None or best[0] > 1e-5 * scale:
        return _polewise()
    _err, bu, bv, w_grid = best

    disp = disp_fn(samples.reshape(-1, 3)).reshape(su, sv, 3)
    q = np.einsum(
        "ia,abk,jb->ijk",
        np.linalg.pinv(bu),
        disp * w_grid[:, :, None],
        np.linalg.pinv(bv),
    )
    return q / weights[:, :, None]


def morph_brep_solid(
    cad_shape: Any,
    disp_fn: Any,
    *,
    max_knot_span_mm: float = 18.0,
) -> tuple[Any, bool]:
    """Deform a CAD solid by moving the control points of its NURBS faces.

    Converts each face to a cubic B-Spline surface, refines knots proportionally
    to face size, displaces every control pole with *disp_fn*, rebuilds each
    face's wires and 3D edge curves directly from the original 2D UV trim
    PCurves evaluated on the deformed surface, and sews the result into a
    watertight ``TopoDS_Solid``. Returns ``(occt_shape, is_valid_solid)``.
    """
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeVertex,
        BRepBuilderAPI_NurbsConvert,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepLib import BRepLib
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomConvert import GeomConvert
    from OCP.gp import gp_Pnt
    from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Shape, ShapeFix_Solid
    from OCP.TopAbs import (
        TopAbs_FACE,
        TopAbs_FORWARD,
        TopAbs_REVERSED,
        TopAbs_SHELL,
        TopAbs_WIRE,
    )
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Wire

    def _pcurve_and_range(edge: Any, face: Any) -> tuple[Any, float, float]:
        pc = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        pf, pl = BRep_Tool.Range_s(edge, face)
        return pc, float(pf), float(pl)

    conv = BRepBuilderAPI_NurbsConvert(cad_shape.wrapped, True)
    nurbs = conv.Shape()

    builder = BRep_Builder()
    ident = TopLoc_Location()
    deformed_faces = []
    exp = TopExp_Explorer(nurbs, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRep_Tool.Surface_s(face)
        bs = GeomConvert.SurfaceToBSplineSurface_s(surf)
        # Copy so pole updates never alias a surface shared by another face.
        bs = GeomConvert.SurfaceToBSplineSurface_s(bs.Copy())
        if bs.UDegree() < 3:
            bs.IncreaseDegree(3, bs.VDegree())
        if bs.VDegree() < 3:
            bs.IncreaseDegree(bs.UDegree(), 3)

        u1, u2, v1, v2 = bs.Bounds()
        p00, p10 = bs.Value(u1, v1), bs.Value(u2, v1)
        p01, p11 = bs.Value(u1, v2), bs.Value(u2, v2)
        span_u = max(p00.Distance(p10), p01.Distance(p11))
        span_v = max(p00.Distance(p01), p10.Distance(p11))
        n_u = int(np.clip(np.ceil(span_u / max(float(max_knot_span_mm), 1.0)), 2, 48))
        n_v = int(np.clip(np.ceil(span_v / max(float(max_knot_span_mm), 1.0)), 2, 48))
        if n_u > 1:
            for ku in np.linspace(u1, u2, n_u + 1)[1:-1]:
                bs.InsertUKnot(float(ku), 1, 1e-6, False)
        if n_v > 1:
            for kv in np.linspace(v1, v2, n_v + 1)[1:-1]:
                bs.InsertVKnot(float(kv), 1, 1e-6, False)

        nu, nv = bs.NbUPoles(), bs.NbVPoles()
        poles = np.empty((nu, nv, 3), dtype=np.float64)
        weights = np.ones((nu, nv), dtype=np.float64)
        for i in range(1, nu + 1):
            for j in range(1, nv + 1):
                pt = bs.Pole(i, j)
                poles[i - 1, j - 1] = (pt.X(), pt.Y(), pt.Z())
                weights[i - 1, j - 1] = bs.Weight(i, j)
        new_poles = poles + _fit_pole_displacements(bs, poles, weights, disp_fn)
        for i in range(1, nu + 1):
            for j in range(1, nv + 1):
                p = new_poles[i - 1, j - 1]
                bs.SetPole(i, j, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))

        # Rebuild the face's trim wires directly from the exact 2D UV PCurves on the
        # deformed B-Spline surface (recomputing every 3D edge curve and vertex position).
        new_face = TopoDS_Face()
        builder.MakeFace(new_face, bs, 1e-4)
        seam_cache: list[tuple[Any, Any]] = []
        wexp = TopExp_Explorer(face, TopAbs_WIRE)
        while wexp.More():
            wire = TopoDS.Wire_s(wexp.Current())
            new_wire = TopoDS_Wire()
            builder.MakeWire(new_wire)
            we = BRepTools_WireExplorer(wire, face)
            while we.More():
                edge = we.Current()
                orient = edge.Orientation()
                if BRep_Tool.Degenerated_s(edge):
                    pc, pf, pl = _pcurve_and_range(edge, face)
                    if pc is not None:
                        uv = pc.Value(0.5 * (pf + pl))
                        vtx = BRepBuilderAPI_MakeVertex(bs.Value(uv.X(), uv.Y())).Vertex()
                        ne = TopoDS_Edge()
                        builder.MakeEdge(ne)
                        builder.UpdateEdge(ne, pc, bs, ident, 1e-4)
                        builder.Range(ne, bs, ident, pf, pl)
                        builder.Degenerated(ne, True)
                        builder.Add(ne, vtx.Oriented(TopAbs_FORWARD))
                        builder.Add(ne, vtx.Oriented(TopAbs_REVERSED))
                        builder.Add(new_wire, ne.Oriented(orient))
                elif BRep_Tool.IsClosed_s(edge, face):
                    reused = None
                    for oe, ne in seam_cache:
                        if oe.IsSame(edge):
                            reused = ne
                            break
                    if reused is None:
                        ef = TopoDS.Edge_s(edge.Oriented(TopAbs_FORWARD))
                        er = TopoDS.Edge_s(edge.Oriented(TopAbs_REVERSED))
                        pcf, pf, pl = _pcurve_and_range(ef, face)
                        pcr, _, _ = _pcurve_and_range(er, face)
                        if pcf is not None and pcr is not None:
                            uv0, uv1 = pcf.Value(pf), pcf.Value(pl)
                            p0 = bs.Value(uv0.X(), uv0.Y())
                            p1 = bs.Value(uv1.X(), uv1.Y())
                            v0 = BRepBuilderAPI_MakeVertex(p0).Vertex()
                            v1 = v0 if p0.Distance(p1) < 1e-6 else BRepBuilderAPI_MakeVertex(p1).Vertex()
                            reused = TopoDS_Edge()
                            builder.MakeEdge(reused)
                            builder.UpdateEdge(reused, pcf, pcr, bs, ident, 1e-4)
                            builder.Range(reused, bs, ident, pf, pl)
                            builder.Add(reused, v0.Oriented(TopAbs_FORWARD))
                            builder.Add(reused, v1.Oriented(TopAbs_REVERSED))
                            BRepLib.BuildCurve3d_s(reused, 1e-4)
                            seam_cache.append((edge, reused))
                    if reused is not None:
                        builder.Add(new_wire, reused.Oriented(orient))
                else:
                    pc, pf, pl = _pcurve_and_range(edge, face)
                    if pc is not None:
                        me = BRepBuilderAPI_MakeEdge(pc, bs, pf, pl)
                        if me.IsDone():
                            ne = me.Edge()
                            BRepLib.BuildCurve3d_s(ne, 1e-4)
                            builder.Add(new_wire, ne.Oriented(orient))
                we.Next()
            new_wire.Orientation(wire.Orientation())
            builder.Add(new_face, new_wire)
            wexp.Next()
        new_face.Orientation(face.Orientation())
        BRepLib.BuildCurves3d_s(new_face, 1e-4)
        sff = ShapeFix_Face(new_face)
        sff.Perform()
        deformed_faces.append(sff.Face())
        exp.Next()

    # Sew deformed NURBS faces into ONE closed shell and build a valid solid.
    # A result only counts when every face ended up in a single shell without
    # free edges and the solid has positive volume.
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_SOLID

    def _count(shape: Any, kind: Any) -> int:
        ex = TopExp_Explorer(shape, kind)
        n = 0
        while ex.More():
            n += 1
            ex.Next()
        return n

    def _volume(shape: Any) -> float:
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        return float(props.Mass())

    n_faces = len(deformed_faces)
    best_shape = None
    for tol in (0.02, 0.1, 0.5, 1.0):
        sew = BRepBuilderAPI_Sewing(tol)
        for f in deformed_faces:
            sew.Add(f)
        sew.Perform()
        sewed = sew.SewedShape()
        if best_shape is None:
            best_shape = sewed
        if sew.NbFreeEdges() > 0 or _count(sewed, TopAbs_SHELL) != 1:
            continue
        sh_exp = TopExp_Explorer(sewed, TopAbs_SHELL)
        shell = TopoDS.Shell_s(sh_exp.Current())
        if _count(shell, TopAbs_FACE) != n_faces:
            continue
        ms = BRepBuilderAPI_MakeSolid(shell)
        if not ms.IsDone():
            continue
        fixer = ShapeFix_Solid(ms.Solid())
        fixer.Perform()
        candidate = fixer.Solid()
        if not BRepCheck_Analyzer(candidate).IsValid():
            sfix = ShapeFix_Shape(candidate)
            sfix.Perform()
            candidate = sfix.Shape()
        if (
            BRepCheck_Analyzer(candidate).IsValid()
            and _count(candidate, TopAbs_SOLID) == 1
            and _volume(candidate) > 0.0
        ):
            return candidate, True
        best_shape = candidate
    if best_shape is None:
        raise StudyError("The changed shape could not be turned into a CAD solid for STEP export.")
    return best_shape, False
