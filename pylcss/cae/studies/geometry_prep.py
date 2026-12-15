# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CAD geometry preparation and mesh-level operations (split, defeature, heal, offset, thicken, merge)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _unwrap_shape(shape: Any):
    if hasattr(shape, "val"):
        shape = shape.val()
    return getattr(shape, "wrapped", shape)


def _wrap_cq(topo_shape: Any):
    import cadquery as cq

    return cq.Shape.cast(topo_shape)


def _plane_frame(origin: tuple[float, float, float], normal: tuple[float, float, float]):
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

    o = np.asarray(origin, dtype=float).reshape(3)
    n = np.asarray(normal, dtype=float).reshape(3)
    n_len = float(np.linalg.norm(n))
    if n_len <= 1e-12:
        raise ValueError("Cutting plane normal must be non-zero.")
    n = n / n_len
    return gp_Ax3(gp_Pnt(*o.tolist()), gp_Dir(*n.tolist())), o, n


def split_shape_by_plane(
    shape: Any,
    origin: tuple[float, float, float],
    normal: tuple[float, float, float],
) -> list[Any]:
    """Split a CAD solid into two halves along the plane ``(origin, normal)``."""
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut

    raw = _unwrap_shape(shape)
    cq_s = _wrap_cq(raw)
    bb = cq_s.BoundingBox()
    span = max(bb.xlen, bb.ylen, bb.zlen, 1.0) * 4.0
    _, o, n = _plane_frame(origin, normal)

    # Build a large half-space box on the +normal side
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    plane = cq.Plane(origin=tuple(o.tolist()), xDir=tuple(e1.tolist()), normal=tuple(n.tolist()))
    half_box = cq.Workplane(plane).box(span, span, span, centered=(True, True, False)).val().wrapped

    pos_op = BRepAlgoAPI_Common(raw, half_box)
    pos_op.Build()
    neg_op = BRepAlgoAPI_Cut(raw, half_box)
    neg_op.Build()

    parts: list[Any] = []
    for op in (pos_op, neg_op):
        if op.IsDone():
            res = _wrap_cq(op.Shape())
            solids = list(res.Solids()) if hasattr(res, "Solids") else [res]
            for s in solids:
                if float(s.Volume()) > 1e-9:
                    parts.append(s)
    return parts


def split_faces_by_plane(
    shape: Any,
    origin: tuple[float, float, float],
    normal: tuple[float, float, float],
) -> Any:
    """Imprint a plane onto a CAD solid's faces (BOPAlgo_Splitter) for partial-face selections."""
    import cadquery as cq
    from OCP.BOPAlgo import BOPAlgo_Splitter
    from OCP.TopTools import TopTools_ListOfShape

    raw = _unwrap_shape(shape)
    cq_s = _wrap_cq(raw)
    bb = cq_s.BoundingBox()
    span = max(bb.xlen, bb.ylen, bb.zlen, 1.0) * 4.0
    _, o, n = _plane_frame(origin, normal)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    plane = cq.Plane(origin=tuple(o.tolist()), xDir=tuple(e1.tolist()), normal=tuple(n.tolist()))
    cut_face = cq.Workplane(plane).rect(span, span).extrude(0.0).faces().val().wrapped if False else (
        cq.Face.makePlane(span, span, cq.Vector(*o.tolist()), cq.Vector(*n.tolist())).wrapped
    )

    splitter = BOPAlgo_Splitter()
    args = TopTools_ListOfShape()
    args.Append(raw)
    tools = TopTools_ListOfShape()
    tools.Append(cut_face)
    splitter.SetArguments(args)
    splitter.SetTools(tools)
    splitter.Perform()
    if splitter.HasErrors():
        raise RuntimeError("Face split operation failed in OpenCASCADE.")
    return _wrap_cq(splitter.Shape())


def heal_cad_shape(shape: Any, *, tolerance: float = 1e-4) -> Any:
    """Repair small gaps, unoriented edges, and tolerance inconsistencies via ``ShapeFix_Shape``."""
    from OCP.ShapeFix import ShapeFix_Shape

    raw = _unwrap_shape(shape)
    fixer = ShapeFix_Shape(raw)
    fixer.SetPrecision(float(tolerance))
    fixer.SetMaxTolerance(float(tolerance) * 10.0)
    fixer.Perform()
    return _wrap_cq(fixer.Shape())


def defeature_small_faces(
    shape: Any,
    *,
    max_area_mm2: float | None = None,
    max_radius_mm: float | None = None,
) -> tuple[Any, int]:
    """Remove small fillets/holes/chamfers via OCCT ``BRepAlgoAPI_Defeaturing``.

    Returns ``(defeatured_shape, removed_face_count)``.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Torus

    raw = _unwrap_shape(shape)
    cq_s = _wrap_cq(raw)
    targets = []
    for face in cq_s.Faces():
        match = False
        if max_area_mm2 is not None and float(face.Area()) <= float(max_area_mm2):
            match = True
        if not match and max_radius_mm is not None:
            surf = BRepAdaptor_Surface(face.wrapped)
            stype = surf.GetType()
            if stype == GeomAbs_Cylinder and float(surf.Cylinder().Radius()) <= float(max_radius_mm):
                match = True
            elif stype == GeomAbs_Torus and float(surf.Torus().MinorRadius()) <= float(max_radius_mm):
                match = True
        if match:
            targets.append(face.wrapped)

    if not targets:
        return cq_s, 0

    df = BRepAlgoAPI_Defeaturing()
    df.SetShape(raw)
    for f in targets:
        df.AddFaceToRemove(f)
    df.SetRunParallel(True)
    df.Build()
    if not df.IsDone() or (callable(getattr(df, "HasErrors", None)) and df.HasErrors()):
        return cq_s, 0
    return _wrap_cq(df.Shape()), len(targets)


def offset_cad_faces(shape: Any, offset_mm: float, *, tolerance: float = 1e-3) -> Any:
    """Create an offset shell/solid by ``offset_mm`` using ``BRepOffsetAPI_MakeOffsetShape``."""
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape

    raw = _unwrap_shape(shape)
    op = BRepOffsetAPI_MakeOffsetShape()
    op.PerformBySimple(raw, float(offset_mm))
    if not op.IsDone():
        raise RuntimeError(f"Face offset by {offset_mm} mm failed.")
    return _wrap_cq(op.Shape())


def merge_coincident_nodes(
    points: np.ndarray,
    cell_blocks: list[tuple[str, np.ndarray]],
    *,
    tolerance: float = 1e-4,
) -> tuple[np.ndarray, list[tuple[str, np.ndarray]], int]:
    """Weld coincident nodes within ``tolerance`` and remap all element connectivities.

    Returns ``(merged_points, remapped_blocks, num_merged)``.
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return pts, cell_blocks, 0

    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=float(tolerance))
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([_find(i) for i in range(n)], dtype=int)
    unique_roots, inverse = np.unique(roots, return_inverse=True)
    new_pts = pts[unique_roots]
    new_blocks = [(ct, inverse[np.asarray(conn, dtype=int)]) for ct, conn in cell_blocks]
    return new_pts, new_blocks, int(n - len(unique_roots))


def thicken_shell_mesh_to_solid(
    shell_mesh: Any,
    thickness: float,
    *,
    layers: int = 1,
    offset: float = 0.0,
) -> Any:
    """Extrude a linear/quadratic shell surface mesh into solid wedges (``C3D6``) or hexes (``C3D8``).

    ``offset`` shifts the mid-surface fraction in ``[-0.5, 0.5]`` (0.0 = symmetric).
    """
    from pylcss.cae.studies.meshing import VolumeSolidMesh

    t = float(thickness)
    if t <= 0.0:
        raise ValueError("Thickness must be positive.")
    n_layers = max(1, int(layers))
    pts = np.asarray(shell_mesh.p, dtype=float).T
    n_surf = len(pts)

    # Extract linear base triangles / quads from cell_blocks or mesh.t
    raw_blocks = getattr(shell_mesh, "cell_blocks", None)
    base_blocks: list[tuple[str, np.ndarray]] = []
    if raw_blocks:
        for ctype, conn in raw_blocks:
            cl = str(ctype).lower()
            arr = np.asarray(conn, dtype=int)
            if cl in ("triangle", "triangle6", "s3", "s6"):
                base_blocks.append(("triangle", arr[:, :3]))
            elif cl in ("quad", "quad8", "s4", "s4r", "s8", "s8r"):
                base_blocks.append(("quad", arr[:, :4]))
    else:
        t_arr = np.asarray(shell_mesh.t, dtype=int).T
        base_blocks.append(("quad" if t_arr.shape[1] == 4 else "triangle", t_arr[:, : (4 if t_arr.shape[1] >= 4 else 3)]))

    # Compute area-weighted vertex normals
    v_normals = np.zeros_like(pts)
    for ctype, arr in base_blocks:
        if ctype == "triangle":
            nrm = np.cross(pts[arr[:, 1]] - pts[arr[:, 0]], pts[arr[:, 2]] - pts[arr[:, 0]])
            for k in range(3):
                np.add.at(v_normals, arr[:, k], nrm)
        else:
            nrm = np.cross(pts[arr[:, 1]] - pts[arr[:, 0]], pts[arr[:, 2]] - pts[arr[:, 0]]) + np.cross(
                pts[arr[:, 2]] - pts[arr[:, 0]], pts[arr[:, 3]] - pts[arr[:, 0]]
            )
            for k in range(4):
                np.add.at(v_normals, arr[:, k], nrm)
    norms = np.linalg.norm(v_normals, axis=1, keepdims=True)
    v_normals = np.where(norms > 1e-12, v_normals / np.maximum(norms, 1e-30), np.array([0.0, 0.0, 1.0]))

    # Generate layer node sheets from z_bot to z_top
    z_bot = (-0.5 + float(offset)) * t
    z_top = (+0.5 + float(offset)) * t
    z_levels = np.linspace(z_bot, z_top, n_layers + 1)
    sheet_pts = [pts + z_val * v_normals for z_val in z_levels]
    all_pts = np.vstack(sheet_pts)

    solid_blocks: list[tuple[str, np.ndarray]] = []
    wedges_list: list[np.ndarray] = []
    hexes_list: list[np.ndarray] = []
    for lay in range(n_layers):
        off_lo = lay * n_surf
        off_hi = (lay + 1) * n_surf
        for ctype, arr in base_blocks:
            if ctype == "triangle":
                wedges_list.append(np.hstack((arr + off_lo, arr + off_hi)))
            else:
                hexes_list.append(np.hstack((arr + off_lo, arr + off_hi)))

    if hexes_list:
        solid_blocks.append(("C3D8", np.vstack(hexes_list)))
    if wedges_list:
        solid_blocks.append(("C3D6", np.vstack(wedges_list)))
    return VolumeSolidMesh(all_pts, solid_blocks)


__all__ = [
    "defeature_small_faces",
    "heal_cad_shape",
    "merge_coincident_nodes",
    "offset_cad_faces",
    "split_faces_by_plane",
    "split_shape_by_plane",
    "thicken_shell_mesh_to_solid",
]
