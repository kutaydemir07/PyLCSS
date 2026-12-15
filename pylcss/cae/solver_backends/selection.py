# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CAD geometry and coordinate-expression selection for solver decks."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import mesh_to_tet4


IntArray: TypeAlias = NDArray[np.int_]


def _as_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return [item for item in value.reshape(-1).tolist() if item is not None]
    if isinstance(value, (list, tuple, set)):
        return [item for item in value if item is not None]
    return [value]


def normalize_geometries(value: Any) -> list[Any]:
    """Normalize node output aliases into CAD entities or mesh selections."""
    if value is None:
        return []
    if isinstance(value, Mapping):
        if (
            value.get("mesh_selection")
            or value.get("node_ids") is not None
            or value.get("condition")
        ):
            return [value]
        for key in ("geometries", "entities", "faces"):
            if key in value and value[key] is not None:
                return _as_items(value[key])
        for key in ("geometry", "entity", "face"):
            if key in value and value[key] is not None:
                return [value[key]]
        return []
    return _as_items(value)


def dict_geometries(data: Mapping[str, Any]) -> list[Any]:
    """Extract every supported geometry/entity alias from a load or constraint."""
    for key in (
        "geometries",
        "entities",
        "faces",
        "geometry",
        "entity",
        "face",
    ):
        if key in data and data[key] is not None:
            return normalize_geometries(data[key])
    return []


_ALLOWED_CONDITION_FUNCS: dict[str, Any] = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "where": np.where,
    "isclose": np.isclose,
}
_ALLOWED_NP_ATTRS: dict[str, Any] = {
    **_ALLOWED_CONDITION_FUNCS,
    "logical_and": np.logical_and,
    "logical_or": np.logical_or,
    "logical_not": np.logical_not,
    "pi": np.pi,
}


class _SafeNumpy:
    """Read-only namespace for approved NumPy expression functions."""

    def __getattr__(self, name: str) -> Any:
        try:
            return _ALLOWED_NP_ATTRS[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _ConditionValidator(ast.NodeVisitor):
    """Validate the small expression language supported by saved CAD studies."""

    _ALLOWED_NODES = (
        ast.Expression,
        ast.BoolOp,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Call,
        ast.Attribute,
        ast.And,
        ast.Or,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.BitAnd,
        ast.BitOr,
        ast.BitXor,
        ast.Invert,
        ast.Not,
        ast.UAdd,
        ast.USub,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
    )
    _ALLOWED_NAMES = {"x", "y", "z", "np", *_ALLOWED_CONDITION_FUNCS}

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, self._ALLOWED_NODES):
            raise ValueError(
                f"unsupported expression element: {node.__class__.__name__}"
            )
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in self._ALLOWED_NAMES:
            raise ValueError(f"unsupported name: {node.id!r}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not isinstance(node.value, ast.Name) or node.value.id != "np":
            raise ValueError("only np.<function> attributes are allowed")
        if node.attr not in _ALLOWED_NP_ATTRS:
            raise ValueError(f"unsupported numpy function: np.{node.attr}")

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id not in _ALLOWED_CONDITION_FUNCS:
                raise ValueError(f"unsupported function: {node.func.id!r}")
        elif isinstance(node.func, ast.Attribute):
            self.visit_Attribute(node.func)
        else:
            raise ValueError("unsupported function call")
        for argument in node.args:
            self.visit(argument)
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ValueError("condition expressions do not support **kwargs")
            self.visit(keyword.value)


def _mesh_points(mesh: Any, *, label: str) -> NDArray[np.float64]:
    if mesh is None or not hasattr(mesh, "p"):
        raise SolverBackendError(f"{label} expected a mesh with node coordinates.")
    points = np.asarray(mesh.p, dtype=float)
    if points.ndim != 2 or points.shape[0] != 3 or points.shape[1] == 0:
        raise SolverBackendError(
            f"{label} expected mesh.p with shape (3, N); got {points.shape!r}."
        )
    if not np.all(np.isfinite(points)):
        raise SolverBackendError(f"{label} mesh contains non-finite coordinates.")
    return points


def nodes_matching_condition(
    mesh: Any,
    condition: str,
    warnings: list[str] | None = None,
    label: str = "condition",
) -> IntArray:
    """Return zero-based mesh nodes selected by an ``x/y/z`` expression."""
    expression = str(condition or "").strip()
    if not expression:
        return np.array([], dtype=int)

    points = _mesh_points(mesh, label="Condition-based selection")
    x, y, z = points
    try:
        expression_ast = ast.parse(expression, mode="eval")
        _ConditionValidator().visit(expression_ast)
        raw_mask = eval(  # noqa: S307 - AST and namespace are strictly whitelisted.
            compile(expression_ast, "<pylcss-condition>", "eval"),
            {"__builtins__": {}},
            {
                "x": x,
                "y": y,
                "z": z,
                "np": _SafeNumpy(),
                **_ALLOWED_CONDITION_FUNCS,
            },
        )
    except Exception as exc:
        raise SolverBackendError(
            f"{label} expression {expression!r} could not be evaluated: {exc}"
        ) from exc

    mask = np.asarray(raw_mask, dtype=bool)
    if mask.shape == ():
        mask = np.full(x.shape, bool(mask), dtype=bool)
    if mask.shape != x.shape:
        raise SolverBackendError(
            f"{label} expression {expression!r} returned shape {mask.shape}, "
            f"expected {x.shape}."
        )

    node_ids = np.flatnonzero(mask).astype(int)
    if warnings is not None and node_ids.size == 0:
        warnings.append(f"{label} expression {expression!r} matched no mesh nodes.")
    return node_ids


def nodes_matching_geometries(
    mesh: Any,
    geometries: Sequence[Any],
    tolerance: float = 1.5,
    *,
    return_facets: bool = False,
    cap_to_mesh_tolerance: bool = True,
) -> IntArray:
    """Return zero-based nodes close to CAD entities or stored selections."""
    try:
        tolerance_value = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError(
            "Geometry-selection tolerance must be numeric."
        ) from exc
    if not math.isfinite(tolerance_value) or tolerance_value < 0.0:
        raise SolverBackendError(
            "Geometry-selection tolerance must be finite and non-negative."
        )
    if cap_to_mesh_tolerance:
        resolved_tolerance = getattr(mesh, 'geometry_selection_tolerance_mm', None)
        if resolved_tolerance is not None:
            tolerance_value = min(tolerance_value, float(resolved_tolerance))
    # Midsurface shells lie half a wall thickness inside the CAD faces of the wall.
    tolerance_value += float(getattr(mesh, 'geometry_selection_offset_mm', 0.0) or 0.0)

    entities = [geometry for geometry in geometries if geometry is not None]
    if not entities:
        return np.array([], dtype=int)
    points = _mesh_points(mesh, label="Geometry-based selection")

    selected: list[int] = []
    selected_facets: list[int] = []
    cad_entities: list[Any] = []
    for entity in entities:
        if isinstance(entity, Mapping):
            if entity.get("node_ids") is not None:
                ids = np.asarray(entity["node_ids"], dtype=int).reshape(-1)
                ids = ids[(ids >= 0) & (ids < points.shape[1])]
                selected.extend(int(value) for value in ids)
                continue
            condition = str(entity.get("condition") or "").strip()
            if condition:
                selected.extend(
                    int(value) for value in nodes_matching_condition(mesh, condition)
                )
                continue
            nested = dict_geometries(entity)
            if nested:
                cad_entities.extend(nested)
                continue
        cad_entities.append(entity)

    if not cad_entities:
        if return_facets:
            raise SolverBackendError('Facet ownership requires native CAD faces.')
        return np.asarray(sorted(set(selected)), dtype=int)
    if return_facets and (selected or not getattr(mesh,'cad_face_selection_by_facets',False)
            or any(getattr(entity,'ShapeType',lambda:None)()!='Face' for entity in cad_entities)):
        raise SolverBackendError('Facet ownership requires native CAD faces and native CAD meshing.')

    cache_key = None
    if getattr(mesh, 'enable_geometry_selection_cache', False):
        try:
            import hashlib
            from pylcss.cae.design_studio.topology_optimization.geometry.cad_fingerprint import cad_shape_fingerprint
            coordinate_key = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
            boundary = getattr(mesh, 'boundary_selection_nodes', np.array([], dtype=int))
            boundary_key = hashlib.sha256(np.ascontiguousarray(boundary).tobytes()).hexdigest()
            facet_key=None
            if getattr(mesh,'cad_face_selection_by_facets',False):
                facet_key=hashlib.sha256(np.ascontiguousarray(mesh.facets[:,mesh.boundary_facets()]).tobytes()).hexdigest()
            cache_key = (coordinate_key, boundary_key, tolerance_value,facet_key,
                         getattr(mesh,'cad_face_corner_tolerance_mm',None),
                         tuple(cad_shape_fingerprint(entity) for entity in cad_entities))
            cache = getattr(mesh, '_geometry_selection_cache', {})
            lookup_key=('facets',cache_key) if return_facets else cache_key
            if lookup_key in cache:
                return np.unique(np.r_[selected, cache[lookup_key]]).astype(int)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            cache_key = None
    explicit_count = len(selected)

    try:
        from cadquery import Vector, Vertex
    except ImportError as exc:  # pragma: no cover - CadQuery is an app dependency.
        raise SolverBackendError(
            "CAD geometry selection requires CadQuery for surface-distance checks."
        ) from exc

    for entity in cad_entities:
        by_facets=(getattr(mesh,'cad_face_selection_by_facets',False)
                   and getattr(entity,'ShapeType',lambda:None)()=='Face')
        entity_tolerance=(min(tolerance_value,float(mesh.cad_face_corner_tolerance_mm))
                          if by_facets else tolerance_value)
        matched=[]
        candidates: Sequence[int] = range(points.shape[1])
        try:
            bounds = entity.BoundingBox()
            within_bounds = (
                (points[0] >= bounds.xmin - tolerance_value)
                & (points[0] <= bounds.xmax + tolerance_value)
                & (points[1] >= bounds.ymin - tolerance_value)
                & (points[1] <= bounds.ymax + tolerance_value)
                & (points[2] >= bounds.zmin - tolerance_value)
                & (points[2] <= bounds.zmax + tolerance_value)
            )
            candidates = np.flatnonzero(within_bounds).tolist()
        except Exception:
            pass

        boundary_nodes = getattr(mesh, 'boundary_selection_nodes', None)
        if boundary_nodes is not None and getattr(entity, 'ShapeType', lambda: None)() != 'Solid':
            candidates = np.intersect1d(np.asarray(list(candidates), dtype=int), boundary_nodes)
        if by_facets:
            facets=mesh.boundary_facets()
            candidates=np.intersect1d(candidates,np.unique(mesh.facets[:,facets]))

        distance = getattr(entity, "distance", None)
        distance_to = getattr(entity, "distanceTo", None)
        if not callable(distance) and not callable(distance_to):
            raise SolverBackendError(
                "Selected CAD entity does not support surface-distance checks. "
                "Use a CAD face, stored mesh selection, or coordinate condition."
            )

        for node_index in candidates:
            xyz = (
                float(points[0, node_index]),
                float(points[1, node_index]),
                float(points[2, node_index]),
            )
            try:
                separation = float(
                    distance(Vertex.makeVertex(*xyz))
                    if callable(distance)
                    else distance_to(Vector(*xyz))
                )
            except Exception as exc:
                raise SolverBackendError(
                    f"Could not measure CAD distance for mesh node {node_index}: {exc}"
                ) from exc
            if not math.isfinite(separation):
                raise SolverBackendError(
                    "CAD selection returned a non-finite distance."
                )
            if separation <= entity_tolerance:
                matched.append(int(node_index))
        if by_facets:
            # Native linear surface corners lie on the selected CAD face.
            # Straight quadratic mids lie on its chords and can be farther
            # away. Inherit all face nodes from the owning boundary facets;
            # a broad node-distance band also loads adjacent roof faces.
            belongs = np.zeros(points.shape[1], dtype=bool)
            belongs[matched] = True
            face_ids = facets[np.all(belongs[mesh.facets[:, facets]], axis=0)]
            if len(face_ids):
                xyz = points[:, mesh.facets[:, face_ids]].transpose(2, 1, 0)
                normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
                length = np.linalg.norm(normal, axis=1)
                normal /= np.maximum(length[:, None], 1e-30)
                native_list = []
                for point in xyz.mean(axis=1):
                    try:
                        native_list.append(entity.normalAt(Vector(*point)).toTuple())
                    except Exception:
                        native_list.append((0.0, 0.0, 0.0))
                native = np.asarray(native_list, dtype=float)
                native_len = np.linalg.norm(native, axis=1)
                native /= np.maximum(native_len[:, None], 1e-30)
                # Corner incidence alone is ambiguous on the cap of an outer
                # cylinder. Require facet normals to agree with the CAD face.
                aligned = (native_len == 0.0) | (
                    np.abs(np.einsum("ij,ij->i", normal, native)) >= np.sqrt(0.5)
                )
                face_ids = face_ids[(length > 0) & aligned]
            selected_facets.extend(face_ids.tolist())
            if len(face_ids):
                dofs = getattr(mesh, "dofs", None)
                if dofs is not None and callable(getattr(dofs, "get_facet_dofs", None)):
                    matched = dofs.get_facet_dofs(face_ids).all().tolist()
                else:
                    matched = np.unique(mesh.facets[:, face_ids]).tolist()
            else:
                matched = []
        selected.extend(matched)

    if cache_key is not None:
        cache = getattr(mesh, '_geometry_selection_cache', {})
        ids = np.asarray(sorted(set(selected[explicit_count:])), dtype=int)
        facet_ids=np.asarray(sorted(set(selected_facets)),dtype=int)
        added_bytes=ids.nbytes+(facet_ids.nbytes if getattr(mesh,'cad_face_selection_by_facets',False) else 0)
        if len(cache) >= 30 or sum(value.nbytes for value in cache.values()) + added_bytes > 16*1024**2:
            cache = {}
        if added_bytes<=16*1024**2:
            cache[cache_key] = ids
            if getattr(mesh,'cad_face_selection_by_facets',False):
                cache[('facets',cache_key)]=facet_ids
        mesh._geometry_selection_cache = cache
    return np.asarray(sorted(set(selected_facets if return_facets else selected)), dtype=int)


def cad_facets_matching_geometries(mesh,geometries):
    """Native face ownership, or None for coordinate/mesh/lattice selections."""
    if (not geometries or not getattr(mesh,'cad_face_selection_by_facets',False)
            or any(getattr(entity,'ShapeType',lambda:None)()!='Face' for entity in geometries)):
        return None
    return nodes_matching_geometries(mesh,geometries,return_facets=True)


TET_FACE_CORNERS = np.asarray(((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)), dtype=int)
HEX_FACE_CORNERS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (4, 7, 6, 5),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)
WEDGE_FACE_CORNERS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2),
    (3, 5, 4),
    (0, 1, 4, 3),
    (1, 2, 5, 4),
    (2, 0, 3, 5),
)


def _cell_block_face_defs(cell_type: str) -> tuple[tuple[int, ...], ...]:
    ctype = str(cell_type).strip().lower()
    if ctype in ("tetra", "tetra10", "c3d4", "c3d10", "c3d10t"):
        return tuple(tuple(int(i) for i in row) for row in TET_FACE_CORNERS)
    if ctype in ("hexahedron", "hexahedron20", "c3d8", "c3d8r", "c3d8i", "c3d20", "c3d20r"):
        return HEX_FACE_CORNERS
    if ctype in ("wedge", "wedge15", "c3d6", "c3d15"):
        return WEDGE_FACE_CORNERS
    return ()


def external_solid_face_data(
    cell_blocks: Sequence[tuple[str, np.ndarray]],
) -> list[tuple[tuple[int, ...], int, int]]:
    """Return exterior faces for multi-type solid meshes as ``(corner_nodes, elem_1based, face_1based)``."""
    face_map: dict[tuple[int, ...], list[tuple[tuple[int, ...], int, int]]] = {}
    elem_id = 1
    for ctype, conn in cell_blocks:
        fdefs = _cell_block_face_defs(ctype)
        arr = np.asarray(conn, dtype=int)
        if arr.ndim != 2 or not fdefs:
            elem_id += int(arr.shape[0]) if arr.ndim == 2 else 0
            continue
        for row in arr:
            for face_idx, fcorners in enumerate(fdefs, start=1):
                nodes = tuple(int(row[i]) for i in fcorners)
                key = tuple(sorted(nodes))
                face_map.setdefault(key, []).append((nodes, elem_id, face_idx))
            elem_id += 1
    return [entries[0] for entries in face_map.values() if len(entries) == 1]


def external_tet_face_data(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique boundary face node triples and their (element, face) owners."""
    face_nodes = np.sort(cells[:, TET_FACE_CORNERS], axis=-1).reshape(-1, 3)
    _, inverse, counts = np.unique(face_nodes, axis=0, return_inverse=True, return_counts=True)
    exterior = np.flatnonzero(counts[inverse.reshape(-1)] == 1)
    return face_nodes[exterior], np.column_stack((exterior // 4, exterior % 4 + 1))


def tet_face_sets_for_geometries(
    mesh: Any,
    geometries: Sequence[Any],
    tolerance: float = 1.5,
) -> list[tuple[int, int]]:
    """Return 1-based CalculiX element/face ids on selected CAD boundaries."""
    if mesh is None or not hasattr(mesh, "p") or not hasattr(mesh, "t"):
        return []
    if len(geometries) == 1 and isinstance(geometries[0], Mapping):
        stored_faces = geometries[0].get("tet_faces")
        if stored_faces is not None:
            return [(int(element), int(face)) for element, face in stored_faces
                    if 1 <= int(element) <= mesh.t.shape[1] and 1 <= int(face) <= 6]
    resolved_tolerance = getattr(mesh, 'geometry_selection_tolerance_mm', None)
    if resolved_tolerance is not None:
        tolerance = min(float(tolerance), float(resolved_tolerance))
    cell_blocks = getattr(mesh, "cell_blocks", None)
    if cell_blocks:
        selected_set = set(
            int(v)
            for v in nodes_matching_geometries(mesh, geometries, tolerance=tolerance).tolist()
        )
        if not selected_set:
            return []
        result: list[tuple[int, int]] = []
        for nodes, elem_id, face_idx in external_solid_face_data(cell_blocks):
            if all(n in selected_set for n in nodes):
                result.append((elem_id, face_idx))
        return result
    try:
        _, cells = mesh_to_tet4(mesh, [])
    except SolverBackendError:
        return []

    exterior_nodes, owners = external_tet_face_data(cells)
    native_facets=cad_facets_matching_geometries(mesh,geometries)
    if native_facets is not None:
        native_keys = set(map(tuple, np.sort(mesh.facets[:, native_facets].T, axis=1)))
        matched = np.fromiter((tuple(face) in native_keys for face in exterior_nodes),
                              dtype=bool, count=len(exterior_nodes))
    else:
        selected_nodes = nodes_matching_geometries(mesh, geometries, tolerance=tolerance)
        matched = np.all(np.isin(exterior_nodes, selected_nodes), axis=1)
    return [(int(element) + 1, int(face)) for element, face in owners[matched]]
