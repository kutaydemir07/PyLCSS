# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Shape and size optimization: study settings and the optimization loop.

* Shape variables morph one baseline Tet4/Tet10 mesh (region scale, face offset,
  axial taper, stress-guided offset and smooth shape modes), including bonded
  multi-body assemblies, so imported STEP/IGES/BREP or mesh files need no CAD rebuild.
* CAD dimension variables rebuild and remesh Box, Cylinder, CadQuery Script and
  FreeCAD Part geometry for every trial.
* The search is derivative-free and chosen by the run: a constrained RBF surrogate
  search (COBRA) for continuous variables, Nevergrad's TwoPointsDE for allowed-value
  lists. Every trial is a CalculiX static analysis, and morphed meshes are checked
  for element quality first.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.mesh import tet10_connectivity
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
    tet_face_sets_for_geometries,
)

from .conditions import LOCAL_FRAME_SUPPORT_TYPES
from .geometry import cad_solid_names, cad_solids
from .settings import SettingsBlock, StudyError
from .shape_morphing import (
    AXES_OPTIONS,
    DIRECTION_OPTIONS,
    FFD_REGION_OPTIONS,
    SYMMETRY_OPTIONS,
    FrozenMasks,
    SurfaceInfo,
    build_free_shape_mode_field,
    extract_surface_info,
    mesh_corner_cells,
    mesh_points_nx3,
    morph_face_offset,
    morph_ffd_axis,
    morph_region_scale,
    validate_and_repair_morphed_mesh,
)
from .shape_responses import measure_response_limits, resolve_response_nodes, validate_response_limits
from .solvers import (
    DEFORMATION_SCALES,
    FEA_VISUALIZATIONS,
    FEASolverSettings,
    run_static,
)

logger = logging.getLogger(__name__)

SHAPE_OPT_OBJECTIVES = (
    "Minimize Mass",
    "Minimize Peak Stress",
    "Minimize Compliance",
    "Minimize Displacement",
)
SHAPE_OPT_STRESS_METRICS = (
    "Peak Nodal",
    "P99.5 (Robust)",
    "P99 (Robust)",
)
# The search method is not a setting. Every trial is a full FE analysis, so continuous
# variables use a constrained RBF surrogate search (COBRA) and allowed-value lists use
# Nevergrad's TwoPointsDE. Studies saved with an "optimizer_name" load and run this way.
_METHOD_LABELS = {
    "RBF Surrogate": "RBF surrogate search (COBRA)",
    "TwoPointsDE": "Differential evolution (Nevergrad TwoPointsDE)",
}
_REJECTED_LOSS = 1e6
VARIABLE_KINDS = (
    "cad_param",
    "region_scale",
    "face_offset",
    "free_shape",
    "ffd_axis",
)
VARIABLE_KIND_LABELS = {
    "cad_param": "CAD Dimension",
    "region_scale": "Region Scale",
    "face_offset": "Face Offset",
    "free_shape": "Shape Mode (stress-guided or smooth)",
    "ffd_axis": "Taper / Bulge",
}
MORPH_VARIABLE_KINDS = frozenset({"region_scale", "face_offset", "free_shape", "ffd_axis"})

_PRIMITIVE_PARAMS: dict[str, tuple[str, ...]] = {
    "Box": ("length_x", "width_y", "height_z"),
    "Cylinder": ("diameter", "length"),
}

ProgressCallback = Callable[[dict[str, Any], Any, int, int], None]
CancelCallback = Callable[[], bool]


def normalize_design_variable(raw: Mapping[str, Any], default_part: str = "") -> dict[str, Any]:
    """Return a clean, schema-consistent design variable dictionary."""
    kind = str(raw.get("kind") or "region_scale").strip().lower()
    if kind not in VARIABLE_KINDS:
        kind = "region_scale"
    part = str(raw.get("part") or default_part or "").strip()
    name = str(raw.get("name") or "").strip()

    default_init = 1.0 if kind == "region_scale" else 0.0
    if kind == "cad_param":
        default_min = float(raw.get("min", 1.0))
        default_max = float(raw.get("max", max(default_min * 2.0, 10.0)))
        default_init = float(raw.get("initial", 0.5 * (default_min + default_max)))
    elif kind == "region_scale":
        default_min = 0.8
        default_max = 1.4
    else:
        default_min = -5.0
        default_max = 12.0

    lo = float(raw.get("min", default_min))
    hi = float(raw.get("max", default_max))
    init = float(raw.get("initial", default_init))
    if not name:
        if kind == "cad_param":
            param = str(raw.get("parameter") or "param")
            name = f"{part}: {param}" if part else param
        elif kind == "region_scale":
            ax = str(raw.get("axes") or "YZ")
            name = f"{part} Scale ({ax})" if part else f"Scale ({ax})"
        elif kind == "face_offset":
            direction = str(raw.get("direction") or "±X (Symmetric)")
            name = f"{part} Offset ({direction})" if part else f"Offset ({direction})"
        elif kind == "ffd_axis":
            region = str(raw.get("ffd_region") or "Top (+Z)")
            ax = str(raw.get("axes") or "X")
            name = f"{part} Taper {region} ({ax})" if part else f"Taper {region} ({ax})"
        else:
            mode_i = int(raw.get("mode_index", 0) or 0)
            tag = "Stress-Guided Offset" if mode_i == 0 else f"Shape Mode {mode_i}"
            name = f"{part} {tag}" if part else tag

    axes = str(raw.get("axes") or ("YZ" if kind == "region_scale" else "X")).upper()
    if axes not in AXES_OPTIONS:
        axes = "YZ" if kind == "region_scale" else "X"
    direction = str(raw.get("direction") or "±X (Symmetric)")
    if direction not in DIRECTION_OPTIONS:
        direction = "±X (Symmetric)"
    ffd_region = str(raw.get("ffd_region") or "Top (+Z)")
    if ffd_region not in FFD_REGION_OPTIONS:
        ffd_region = "Top (+Z)"
    allowed = raw.get("allowed_values") or ""
    if isinstance(allowed, (list, tuple)):
        allowed = ", ".join(str(value) for value in allowed)

    return {
        "name": name,
        "enabled": bool(raw.get("enabled", True)),
        "kind": kind,
        "part": part,
        "parameter": str(raw.get("parameter") or "").strip(),
        "axes": axes,
        "direction": direction,
        "ffd_region": ffd_region,
        "region_filter": str(raw.get("region_filter") or "").strip(),
        "region_faces": ", ".join(
            str(int(token)) for token in str(raw.get("region_faces") or "").replace(";", ",").split(",")
            if token.strip().lstrip("-").isdigit() and int(token) >= 0
        ),
        "blend_radius_mm": max(0.0, float(raw.get("blend_radius_mm", 0.0) or 0.0)),
        "mode_index": min(8, max(0, int(raw.get("mode_index", 0) or 0))),
        "coupled": bool(raw.get("coupled", kind == "region_scale")),
        "min": lo,
        "max": hi,
        "initial": init,
        "allowed_values": str(allowed).strip(),
    }


def variable_unit(var: Mapping[str, Any]) -> str:
    kind = str(var.get("kind") or "")
    if kind == "region_scale":
        return "×"
    if kind in {"face_offset", "free_shape", "ffd_axis"}:
        return "mm"
    return ""


def _part_solid(part: Any, shapes: dict[str, Any]) -> Any:
    """The part's CAD solid (cached in *shapes*), or None for mesh files and failed builds."""
    if part.name not in shapes:
        try:
            from .geometry import build_part_geometry

            built = build_part_geometry(part.geometry)
            shapes[part.name] = built.val() if hasattr(built, "val") else built
            if not hasattr(shapes[part.name], "Faces"):
                shapes[part.name] = None
        except Exception:
            shapes[part.name] = None
    return shapes[part.name]


def _part_anchor_faces(study: Any, part: Any, shapes: dict[str, Any]) -> list[list[Any]]:
    """Faces of *part* that tie it to the rest of the model, one list per support, load and neighbour.

    Sizing may resize these faces in place but must not move them apart or push them.
    """
    solid = _part_solid(part, shapes)
    groups: list[list[Any]] = []
    first = study.parts[0].name if study.parts else ""
    for condition in [*study.supports, *study.loads]:
        selection = getattr(condition, "selection", None)
        if selection is None or selection.is_condition():
            continue
        if str(selection.get_property("part") or first) != part.name:
            continue
        try:
            faces = [f for f in selection.resolve(solid).get("entities") or [] if hasattr(f, "Area")]
        except Exception:
            faces = []
        if faces:
            groups.append(faces)
    box = solid.BoundingBox()
    for other in study.parts:
        other_solid = _part_solid(other, shapes) if other is not part else None
        if other_solid is None:
            continue
        ob = other_solid.BoundingBox()
        if not _boxes_touch(box, ob):
            continue
        touching = [
            face for face in solid.Faces()
            if _boxes_touch(face.BoundingBox(), ob) and _face_lies_on(face, other_solid)
        ]
        if touching:
            groups.append(touching)
    return groups


def _boxes_touch(a: Any, b: Any, gap: float = 0.1) -> bool:
    return not (a.xmin > b.xmax + gap or a.xmax < b.xmin - gap or a.ymin > b.ymax + gap
                or a.ymax < b.ymin - gap or a.zmin > b.zmax + gap or a.zmax < b.zmin - gap)


def _face_lies_on(face: Any, other: Any, tolerance: float = 0.05) -> bool:
    """Whether part of *face* lies on *other* (shared area, not just a shared edge)."""
    import cadquery as cq

    try:
        if face.distance(other) > tolerance:
            return False
        vertices, triangles = face.tessellate(0.5, 0.5)
    except Exception:
        return False
    if not triangles:
        return False
    corners = np.array([v.toTuple() for v in vertices], dtype=float)[np.asarray(triangles, dtype=int)]
    centroids = corners.mean(axis=1)
    picks = centroids[np.linspace(0, len(centroids) - 1, min(len(centroids), 16)).astype(int)]
    on = sum(cq.Vertex.makeVertex(*point).distance(other) <= tolerance for point in picks)
    return on >= max(1, 0.15 * len(picks))


def _auto_sizing_from_geometry(
    study: Any, part: Any, shapes: dict[str, Any], multi_part: bool,
) -> list[dict[str, Any]] | None:
    """Sizing variables that suit the form of a CAD part, or None when it has no CAD solid.

    A plate (one dimension well below the others) gets a thickness change across that
    dimension, unless a support, load or contact face lies across it (the offset would push
    that face). A bar (one dimension well above the others) gets a cross-section scale
    about its length, unless its supports, loads and contacts sit at different positions
    in the section (scaling would move them apart and drag neighbours along). Other forms
    get nothing: pick faces and add variables by hand.
    """
    solid = _part_solid(part, shapes)
    if solid is None:
        return None
    box = solid.BoundingBox()
    extent = np.array([box.xlen, box.ylen, box.zlen], dtype=float)
    thin, middle, long_ = (int(i) for i in np.argsort(extent))
    anchors = _part_anchor_faces(study, part, shapes)
    axes = "XYZ"
    proposed: list[dict[str, Any]] = []
    if extent[thin] <= 0.6 * extent[middle]:
        unit = np.eye(3)[thin]
        pushed = False
        for faces in anchors:
            for face in faces:
                if face.geomType() == "PLANE":
                    normal = face.normalAt()
                    pushed |= abs(float(np.dot((normal.x, normal.y, normal.z), unit))) > 0.9
        if not pushed:
            step = 0.5
            thickness = float(extent[thin])
            proposed.append(normalize_design_variable({
                "name": f"{part.name} Thickness (±{axes[thin]})",
                "enabled": True,
                "kind": "face_offset",
                "part": part.name,
                "direction": f"±{axes[thin]} (Symmetric)",
                "min": -max(step, round(0.2 * thickness / step) * step),
                "max": max(step, round(0.5 * thickness / step) * step),
                "initial": 0.0,
                "blend_radius_mm": 0.0,
                "coupled": False,
            }))
        return proposed
    if extent[long_] >= 1.3 * extent[middle]:
        section = sorted((thin, middle))
        centres = []
        for faces in anchors:
            area = sum(float(face.Area()) for face in faces)
            centre = sum((np.array(face.Center().toTuple()) * float(face.Area()) for face in faces), np.zeros(3))
            centres.append(centre / max(area, 1e-12))
        spread = np.ptp(np.array(centres)[:, section], axis=0).max() if len(centres) > 1 else 0.0
        if spread <= 0.1 * extent[middle]:
            proposed.append(normalize_design_variable({
                "name": f"{part.name} Cross-Section Scale ({axes[section[0]]}{axes[section[1]]})",
                "enabled": True,
                "kind": "region_scale",
                "part": part.name,
                "axes": axes[section[0]] + axes[section[1]],
                "min": 0.85,
                "max": 1.3,
                "initial": 1.0,
                "blend_radius_mm": 0.0,
                "coupled": multi_part,
            }))
    return proposed


def auto_design_variables(study: Any) -> list[dict[str, Any]]:
    """Propose starter Shape Optimization or Size Optimization design variables for *study*."""
    variables: list[dict[str, Any]] = []
    if not getattr(study, "parts", None):
        return variables

    study_kind = str(getattr(study, "kind", "size_opt") or "size_opt")
    multi_part = len(study.parts) > 1
    shapes: dict[str, Any] = {}
    for part in study.parts:
        geom = part.geometry
        src = geom.source
        if study_kind == "shape_opt":
            # Shape Optimization: surface-contour & free-form morphing variables.
            variables.append(normalize_design_variable({
                "name": f"{part.name} Free-Shape (Stress-Guided)",
                "enabled": True,
                "kind": "free_shape",
                "part": part.name,
                "mode_index": 0,
                "min": -3.0,
                "max": 10.0,
                "initial": 0.0,
                "blend_radius_mm": 0.0,
                "coupled": multi_part,
            }))
            variables.append(normalize_design_variable({
                "name": f"{part.name} FFD Contour (X)",
                "enabled": True,
                "kind": "ffd_axis",
                "part": part.name,
                "axes": "X",
                "ffd_region": "Top (+Z)",
                "min": -4.0,
                "max": 10.0,
                "initial": 0.0,
                "blend_radius_mm": 0.0,
                "coupled": False,
            }))
            variables.append(normalize_design_variable({
                "name": f"{part.name} Smooth Shape Mode 1",
                "enabled": True,
                "kind": "free_shape",
                "part": part.name,
                "mode_index": 1,
                "min": -5.0,
                "max": 5.0,
                "initial": 0.0,
                "blend_radius_mm": 0.0,
                "coupled": False,
            }))
            continue

        # Size Optimization: parametric CAD dimensions or STEP cross-section/wall sizing.
        if src in {"CadQuery Script", "FreeCAD Part"}:
            params = geom.parameters()
            for pname, pval in sorted(params.items()):
                try:
                    val = float(pval)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(val):
                    continue
                if val > 0.0:
                    lo, hi = round(0.7 * val, 4), round(1.5 * val, 4)
                elif val < 0.0:
                    lo, hi = round(1.5 * val, 4), round(0.7 * val, 4)
                else:
                    lo, hi = -10.0, 10.0
                variables.append(normalize_design_variable({
                    "name": f"{part.name}: {pname}",
                    "enabled": True,
                    "kind": "cad_param",
                    "part": part.name,
                    "parameter": pname,
                    "min": lo,
                    "max": hi,
                    "initial": val,
                }))
        elif src in _PRIMITIVE_PARAMS:
            for pname in _PRIMITIVE_PARAMS[src]:
                val = float(geom.get_property(pname) or 0.0)
                if val <= 0.0:
                    continue
                variables.append(normalize_design_variable({
                    "name": f"{part.name}: {pname}",
                    "enabled": True,
                    "kind": "cad_param",
                    "part": part.name,
                    "parameter": pname,
                    "min": round(0.6 * val, 4),
                    "max": round(1.6 * val, 4),
                    "initial": val,
                }))
        else:
            proposed = _auto_sizing_from_geometry(study, part, shapes, multi_part)
            if proposed is not None:
                variables.extend(proposed)
                continue
            # A mesh file has no CAD faces to judge its form by: offer the generic pair.
            variables.append(normalize_design_variable({
                "name": f"{part.name} Cross-Section Scale (YZ)",
                "enabled": True,
                "kind": "region_scale",
                "part": part.name,
                "axes": "YZ",
                "min": 0.85,
                "max": 1.45,
                "initial": 1.0,
                "blend_radius_mm": 0.0,
                "coupled": multi_part,
            }))
            variables.append(normalize_design_variable({
                "name": f"{part.name} Wall Thickness (±X)",
                "enabled": True,
                "kind": "face_offset",
                "part": part.name,
                "direction": "±X (Symmetric)",
                "min": -4.0,
                "max": 12.0,
                "initial": 0.0,
                "blend_radius_mm": 0.0,
                "coupled": False,
            }))
    return variables


class ShapeOptSolverSettings(SettingsBlock):
    """Settings for shape and size optimization backed by CalculiX static analysis."""

    KIND = "shape_opt"
    TITLE = "Optimization"

    def declare(self) -> None:
        # Goal & constraints
        self.create_property("objective", "Minimize Mass", widget_type="combo", items=SHAPE_OPT_OBJECTIVES)
        self.create_property("stress_limit_mpa", 0.0, widget_type="float")
        # The optimizer aims this far below the stress limit; the exported design is then
        # verified against the limit itself (remeshing changes the peak by a few percent).
        self.create_property("stress_design_margin_pct", 0.0, widget_type="float")
        self.create_property("stress_metric", "Peak Nodal", widget_type="combo", items=SHAPE_OPT_STRESS_METRICS)
        self.create_property("stress_exclusion_mm", 0.0, widget_type="float")
        self.create_property("displacement_limit_mm", 0.0, widget_type="float")
        self.create_property("mass_limit_kg", 0.0, widget_type="float")
        self.create_property("response_limits", [], widget_type="response_limits")
        # Search controls
        self.create_property("budget", 24, widget_type="int")
        self.create_property("stall_limit", 0, widget_type="int")
        self.create_property("seed", 42, widget_type="int")
        # Morphing / BC protection
        self.create_property("freeze_supports", True, widget_type="bool")
        self.create_property("freeze_loads", True, widget_type="bool")
        self.create_property("protected_selection_sets", [], widget_type="selection_sets")
        self.create_property("symmetry_plane", "None", widget_type="combo", items=SYMMETRY_OPTIONS)
        self.create_property("mesh_quality_min_jacobian", 0.1, widget_type="float")
        # Design variables list (persisted directly in the .study JSON)
        self.create_property("design_variables", [], widget_type="design_variables")
        # Underlying CalculiX FEA controls (carried over when deriving from FEA)
        self.create_property("large_deflection", False, widget_type="bool")
        self.create_property(
            "assembly_connection",
            "Automatic Bonded",
            widget_type="combo",
            items=[
                "Automatic Bonded",
                "Frictionless Contact",
                "Frictional Contact",
                "None (Disconnected)",
            ],
        )
        self.create_property("connection_tolerance_mm", 0.25, widget_type="float")
        self.create_property("contact_friction", 0.15, widget_type="float")
        self.create_property("contact_stiffness", 0.0, widget_type="float")
        self.create_property("contact_pairs", [], widget_type="contact_pairs")
        self.create_property("visualization", "Von Mises Stress", widget_type="combo", items=FEA_VISUALIZATIONS)
        self.create_property("deformation_scale", "Auto", widget_type="combo", items=DEFORMATION_SCALES)
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("external_timeout_s", 3600.0, widget_type="float")

    @property
    def is_modal(self) -> bool:
        return False

    def design_variables(self) -> list[dict[str, Any]]:
        raw_list = self.get_property("design_variables") or []
        return [
            normalize_design_variable(item)
            for item in raw_list
            if isinstance(item, Mapping)
        ]

    def enabled_variables(self) -> list[dict[str, Any]]:
        return [v for v in self.design_variables() if v.get("enabled", True)]

    def rename_contact_part(self, old: str, new: str) -> None:
        pairs = []
        for pair in self.get_property("contact_pairs") or []:
            pair = dict(pair)
            pair["parts"] = [new if name == old else name for name in pair.get("parts", [])]
            pairs.append(pair)
        self.set_property("contact_pairs", pairs)
        updated_vars = []
        changed = False
        for item in self.get_property("design_variables") or []:
            if isinstance(item, Mapping):
                entry = dict(item)
                if entry.get("part") == old:
                    entry["part"] = new
                    changed = True
                updated_vars.append(entry)
        if changed:
            self.set_property("design_variables", updated_vars)

    def remove_contact_part(self, name: str) -> None:
        self.set_property(
            "contact_pairs",
            [
                dict(pair)
                for pair in self.get_property("contact_pairs") or []
                if name not in pair.get("parts", [])
            ],
        )
        self.set_property(
            "design_variables",
            [
                dict(item)
                for item in self.get_property("design_variables") or []
                if isinstance(item, Mapping) and item.get("part") != name
            ],
        )

    def fea_solver_proxy(self) -> FEASolverSettings:
        """Build an ``FEASolverSettings`` carrying this study's CalculiX/assembly settings."""
        proxy = FEASolverSettings(self.name())
        proxy._project_dir = self._project_dir
        for key in (
            "large_deflection",
            "assembly_connection",
            "connection_tolerance_mm",
            "contact_friction",
            "contact_stiffness",
            "contact_pairs",
            "visualization",
            "deformation_scale",
            "external_work_dir",
            "external_timeout_s",
        ):
            proxy.set_property(key, self.get_property(key), push_undo=False)
        return proxy


def _nodal_volumes(payload: Mapping[str, Any]) -> np.ndarray | None:
    """Volume each node stands for: every tetrahedron's volume shared equally by its nodes."""
    cached = payload.get("_node_volumes") if isinstance(payload, Mapping) else None
    if cached is not None:
        return cached
    mesh = payload.get("mesh")
    if mesh is None:
        return None
    try:
        points = mesh_points_nx3(mesh)
        corners = mesh_corner_cells(mesh)
        tet10 = tet10_connectivity(mesh)
    except Exception:
        return None
    v0, v1, v2, v3 = (points[corners[:, i]] for i in range(4))
    volume = np.abs(np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)) / 6.0
    cells = tet10.T if tet10 is not None else corners
    weights = np.zeros(points.shape[0], dtype=float)
    np.add.at(weights, cells.ravel(), np.repeat(volume / cells.shape[1], cells.shape[1]))
    if isinstance(payload, dict):
        payload["_node_volumes"] = weights
    return weights


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, percent: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    if cumulative[-1] <= 0.0:
        return float(np.percentile(values, percent))
    index = int(np.searchsorted(cumulative, percent / 100.0 * cumulative[-1]))
    return float(values[order][min(index, values.size - 1)])


def stress_exclusion_mask(payload: Mapping[str, Any], points: np.ndarray, distance_mm: float) -> np.ndarray | None:
    """Nodes of *payload*'s mesh within *distance_mm* of any of *points* (support/load nodes)."""
    mesh = payload.get("mesh")
    if mesh is None or distance_mm <= 0.0 or points is None or not len(points):
        return None
    xyz = mesh_points_nx3(mesh)
    gap, _ = cKDTree(np.asarray(points, dtype=float)).query(xyz, workers=1)
    return gap <= float(distance_mm)


def _compute_stress_metric(
    payload: Mapping[str, Any],
    metric_name: str,
    excluded: np.ndarray | None = None,
    node_indices: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return ``(metric_stress_mpa, peak_nodal_stress_mpa)`` from a CalculiX result payload.

    Percentile metrics are weighted by the volume each node stands for, so "P99.5" is the
    stress exceeded in 0.5 % of the material rather than at 0.5 % of the nodes (which would
    change with local mesh density). Nodes in *excluded* (near supports and loads) do not
    count toward the metric; the returned peak always covers every node. *node_indices*
    restricts both to a region.
    """
    peak = float(payload.get("peak_stress_nodal", payload.get("max_stress_gauss", 0.0)) or 0.0)
    stress_arr = payload.get("stress")
    if stress_arr is None:
        return peak, peak
    vals = np.asarray(stress_arr, dtype=float).reshape(-1)
    weights = _nodal_volumes(payload)
    if weights is not None and weights.size != vals.size:
        weights = None
    keep = np.isfinite(vals)
    if node_indices is not None:
        region = np.zeros(vals.size, dtype=bool)
        region[np.asarray(node_indices, dtype=int)] = True
        keep &= region
        peak = 0.0
    if not np.any(keep):
        return peak, peak
    peak = max(peak, float(np.max(vals[keep])))
    if excluded is not None and excluded.size == vals.size and np.any(keep & ~excluded):
        keep &= ~excluded
    metric_vals = vals[keep]
    key = str(metric_name or "Peak Nodal")
    for prefix, percent in (("P99.5", 99.5), ("P99", 99.0)):
        if key.startswith(prefix):
            if weights is None:
                return float(np.percentile(metric_vals, percent)), peak
            return _weighted_percentile(metric_vals, weights[keep], percent), peak
    return float(np.max(metric_vals)), peak


def _extract_metrics(
    payload: Mapping[str, Any], stress_metric: str, excluded: np.ndarray | None = None,
) -> dict[str, Any]:
    metric_stress, peak_stress = _compute_stress_metric(payload, stress_metric, excluded)
    mass_tonne = float(payload.get("mass", 0.0) or 0.0)
    mass_kg = mass_tonne * 1000.0
    peak_disp = float(payload.get("peak_displacement", 0.0) or 0.0)
    compliance = payload.get("compliance")
    min_fos = payload.get("minimum_yield_safety_factor", payload.get("min_safety_factor"))
    return {
        "mass_kg": mass_kg,
        "peak_stress_mpa": peak_stress,
        "metric_stress_mpa": metric_stress,
        "peak_displacement_mm": peak_disp,
        "compliance": float(compliance) if compliance is not None else None,
        "min_safety_factor": float(min_fos) if min_fos is not None else 0.0,
    }


def _objective_value(metrics: Mapping[str, float], objective: str) -> float:
    key = str(objective or "Minimize Mass")
    if key == "Minimize Peak Stress":
        return float(metrics["metric_stress_mpa"])
    if key == "Minimize Compliance":
        compliance = metrics.get("compliance")
        if compliance is None or not math.isfinite(compliance):
            raise StudyError("Minimize Compliance requires a linear analysis with a computed compliance.")
        return float(compliance)
    if key == "Minimize Displacement":
        return float(metrics["peak_displacement_mm"])
    return float(metrics["mass_kg"])


def _constraint_violations(
    metrics: Mapping[str, float],
    *,
    stress_limit_mpa: float,
    displacement_limit_mm: float,
    mass_limit_kg: float,
) -> list[float]:
    violations: list[float] = []
    if stress_limit_mpa > 0.0:
        violations.append(max(0.0, (metrics["metric_stress_mpa"] - stress_limit_mpa) / stress_limit_mpa))
    if displacement_limit_mm > 0.0:
        violations.append(max(0.0, (metrics["peak_displacement_mm"] - displacement_limit_mm) / displacement_limit_mm))
    if mass_limit_kg > 0.0:
        violations.append(max(0.0, (metrics["mass_kg"] - mass_limit_kg) / mass_limit_kg))
    return violations


def _interface_failures(case_results: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Counts of secondary nodes left unconstrained by CalculiX, by load case."""
    failures = {}
    for name, result in case_results.items():
        count = int((result.get("tie_diagnostics") or {}).get("missed_node_count") or 0)
        if count:
            failures[name] = count
    return failures


def _bonded_pairs(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {
        tuple(sorted((connection["component_a"], connection["component_b"])))
        for connection in payload.get("connections") or ()
        if connection.get("type") == "bonded_tie"
    }


def condition_face_points(study: Any, spacing_mm: float = 1.0) -> np.ndarray:
    """Points every *spacing_mm* on the faces of all supports and loads of *study*.

    The stress exclusion zone of an independent verification run is measured from these,
    as the optimization measures it from the support and load nodes of its own mesh.
    """
    from .geometry import build_part_geometry

    shapes: dict[str, Any] = {}
    chunks = []
    for condition in [*study.supports, *study.loads]:
        selection = getattr(condition, "selection", None)
        if selection is None or selection.is_condition():
            continue
        name = str(selection.get_property("part") or (study.parts[0].name if study.parts else ""))
        try:
            if name not in shapes:
                shapes[name] = build_part_geometry(study.part(name or None).geometry)
            entities = selection.resolve(shapes[name]).get("entities") or []
        except Exception:
            continue
        for entity in entities:
            try:
                vertices, triangles = entity.tessellate(0.05, 0.1)
            except Exception:
                continue
            verts = np.array([(v.x, v.y, v.z) for v in vertices], dtype=float)
            for a, b, c in verts[np.asarray(triangles, dtype=int)]:
                n = int(np.clip(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a)) / spacing_mm), 1, 200))
                i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
                keep = i + j <= n
                chunks.append(a + np.outer(i[keep] / n, b - a) + np.outer(j[keep] / n, c - a))
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


def evaluate_export_verification(
    specification: Mapping[str, Any], case_results: Mapping[str, Mapping[str, Any]],
    condition_points: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate the exported design against the same criteria on its independent mesh.

    With a stress exclusion distance in *specification*, stress within that distance of
    *condition_points* (points on the support and load faces) and of the rims of contact
    between bodies does not count, as in the optimization.
    """
    metric = str(specification.get("stress_metric") or "Peak Nodal")
    exclusion_mm = float(specification.get("stress_exclusion_mm") or 0.0)
    limits = {
        "Stress": float(specification.get("stress_limit_mpa") or 0.0),
        "Displacement": float(specification.get("displacement_limit_mm") or 0.0),
        "Mass": float(specification.get("mass_limit_kg") or 0.0),
    }
    checked = {}
    rows = []
    failures = []
    for name in specification["cases"]:
        result = case_results.get(name)
        if result is None or result.get("stress") is None or result.get("displacement") is None:
            failures.append(f"{name}: required results are missing.")
            continue
        points = condition_points
        if exclusion_mm > 0.0 and result.get("mesh") is not None:
            rim = merged_mesh_contact_rim_points(result["mesh"])
            points = rim if points is None else np.vstack((np.asarray(points, dtype=float).reshape(-1, 3), rim))
        excluded = stress_exclusion_mask(result, points, exclusion_mm)
        values = _extract_metrics(result, metric, excluded)
        measured = dict(zip(limits, (
            values["metric_stress_mpa"], values["peak_displacement_mm"], values["mass_kg"],
        )))
        for label, limit in limits.items():
            value = measured[label]
            if not math.isfinite(value) or (limit > 0.0 and value > limit * (1.0 + 1e-6)):
                unit = {"Stress": "MPa", "Displacement": "mm", "Mass": "kg"}[label]
                failures.append(f"{name}: {label.lower()} {value:.4g} {unit}, allowable {limit:.4g} {unit}.")
        if result.get("equilibrium_balanced") is False:
            failures.append(f"{name}: force equilibrium check failed.")
        if result.get("converged") is False:
            failures.append(f"{name}: the solver did not reach the requested load.")
        checked[name] = values
        rows.append({
            "case": name, "stress_mpa": measured["Stress"], "peak_stress_mpa": values["peak_stress_mpa"],
            "displacement_mm": measured["Displacement"], "mass_kg": measured["Mass"],
            "untied_nodes": int((result.get("tie_diagnostics") or {}).get("missed_node_count") or 0),
        })
    for name, count in _interface_failures(case_results).items():
        failures.append(f"{name}: {count:,} untied secondary nodes.")
    for name, pairs in (specification.get("bonded_pairs") or {}).items():
        missing = {tuple(pair) for pair in pairs} - _bonded_pairs(case_results.get(name, {}))
        for first, second in sorted(missing):
            failures.append(f"{name}: the bonded interface {first} / {second} is missing.")
    scoped = [
        row for name in specification["cases"]
        for row in case_results.get(name, {}).get("scoped_responses", [])
    ]
    for row in scoped:
        if row["violation"] > 1e-6:
            failures.append(
                f"{row['case']}: {row['response'].lower()} on {row['scope']} "
                f"{row['value']:.4g} {row['unit']}, allowable {row['limit']:.4g} {row['unit']}."
            )
    return {
        "status": "Failed" if failures else "Passed",
        "cases": checked,
        "results": rows,
        "scoped_responses": scoped,
        "failures": failures,
        "stress_metric": metric,
        "stress_exclusion_mm": exclusion_mm,
        "limits": limits,
        "faceted_parts": list(specification.get("faceted_parts") or []),
    }


def map_verification_selections(study: Any, opt: Mapping[str, Any], model: Any) -> tuple[list[str], float]:
    """Point the picked/indexed face selections of *model* at the exported STEP faces.

    *model* is the FEA study derived from *study* whose parts now load the exported STEP;
    its selections still carry the face numbers of the original CAD. Each is moved to the
    exported faces that carry those faces in the analysed design. Returns the selections
    that could not be mapped (they are cleared for manual picking) and the largest median
    gap between a source face's analysed nodes and its exported face.
    """
    from .geometry import build_part_geometry
    from .selection import _canonical_selector_type
    from .shape_morphing import clone_mesh_with_points, match_exported_faces

    entries = {
        str(entry.get("name") or ""): entry
        for entry in opt.get("morphed_component_meshes") or []
        if isinstance(entry, Mapping)
    }
    shapes: dict[tuple[str, str], Any] = {}

    def shape_of(owner, name):
        key = (id(owner), name)
        if key not in shapes:
            shapes[key] = build_part_geometry(owner.part(name or None).geometry)
        return shapes[key]

    unmapped: list[str] = []
    worst = 0.0
    for selection in model.selections():
        method = _canonical_selector_type(selection.get_property("selector_type"))
        if method not in {"Picked", "Index"}:
            continue
        indices = selection.picked_indices() if method == "Picked" else [int(selection.get_property("face_index") or 0)]
        if method == "Picked" and not indices:
            continue
        part = str(selection.get_property("part") or (model.parts[0].name if model.parts else ""))
        entry = entries.get(part)
        faces: list[int] = []
        if (
            str(selection.get_property("entity_type") or "Face").title() == "Face"
            and entry is not None
            and entry.get("mesh") is not None
            and entry.get("base_points") is not None
        ):
            try:
                base_mesh = clone_mesh_with_points(entry["mesh"], np.asarray(entry["base_points"], dtype=float))
                faces, gap = match_exported_faces(
                    shape_of(study, part), indices, base_mesh, mesh_points_nx3(entry["mesh"]),
                    shape_of(model, part),
                )
            except Exception as exc:
                logger.debug("Face mapping failed for %s: %s", selection.name(), exc)
                faces = []
            if faces:
                worst = max(worst, gap)
        selection.set_property("selector_type", "Picked", push_undo=False)
        selection.set_property("face_index", 0, push_undo=False)
        selection.set_picked_entities(faces)
        if not faces:
            unmapped.append(selection.name())
    return unmapped, worst


def export_verification_signature(study: Any, *, include_scopes: bool = False) -> str:
    """Bind verification to geometry, materials, loads and analysis settings."""
    data = study.to_dict()
    parts = []
    for model, record in zip(study.parts, data["parts"]):
        geometry = dict(record.get("geometry") or {})
        path = model.geometry.resolved_path()
        if path is not None:
            geometry["filepath"] = str(path.resolve())
            if path.is_file():
                with path.open("rb") as stream:
                    geometry["file_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        parts.append({"name": model.name, "geometry": geometry, "material": record.get("material")})
    solver = dict(data["solver"])
    for name in ("visualization", "deformation_scale", "external_work_dir", "external_timeout_s"):
        solver.pop(name, None)
    boundary_conditions = []
    for role in ("supports", "loads"):
        boundary_conditions.append([
            (item.get("name"), item.get("settings")) for item in data.get(role, [])
        ])
    signature = [parts, solver, boundary_conditions, data.get("load_cases")]
    if include_scopes:
        signature.append([
            [item.get("selection") for item in data.get("supports", [])],
            [item.get("selection") for item in data.get("loads", [])],
            data.get("selection_sets", {}),
        ])
    encoded = json.dumps(signature, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _build_fea_baseline(study: Any, cache: Any, progress_callback: ProgressCallback | None, cancel_callback: CancelCallback | None):
    """Build baseline FEA components, supports, and load-case payloads (with multi-solid expansion)."""
    import cadquery as cq

    from .runner import (
        _check_cancel,
        _entities_on_solid,
        _expanded_condition_payloads,
        _loads_for_case,
        _stage,
        condition_payloads,
        part_mesh_controls,
    )

    components: list[dict[str, Any]] = []
    expanded: dict[str, list[tuple[str, Any, Any]]] = {}
    used_names: set[str] = set()
    part_to_component_indices: dict[str, list[int]] = {}

    for part in study.parts:
        _check_cancel(cancel_callback)
        controls = part_mesh_controls(study, part)
        material_payload = part.material.structural_payload()
        if part.geometry.is_mesh_source():
            _stage(progress_callback, f"Meshing {part.name}")
            used_names.add(part.name)
            idx = len(components)
            components.append({
                "type": "fea_component",
                "name": part.name,
                "mesh": cache.mesh(part, study.mesh, controls=controls, cancel_callback=cancel_callback),
                "material": material_payload,
            })
            part_to_component_indices[part.name] = [idx]
            continue

        shape = cache.shape(part)
        solids = cad_solids(shape)
        if len(solids) <= 1:
            _stage(progress_callback, f"Meshing {part.name}")
            used_names.add(part.name)
            idx = len(components)
            components.append({
                "type": "fea_component",
                "name": part.name,
                "shape": shape,
                "mesh": cache.mesh(part, study.mesh, controls=controls, cancel_callback=cancel_callback),
                "material": material_payload,
            })
            part_to_component_indices[part.name] = [idx]
            continue

        resolved = part.geometry.resolved_path() if part.geometry.source == "CAD File" else None
        raw_names = (
            cad_solid_names(resolved, len(solids))
            if resolved is not None
            else [f"{part.name} - Body {i + 1}" for i in range(len(solids))]
        )
        part_ref_faces, part_extra_refs = cache._resolve_refinements(part, shape, study.mesh, controls)
        subs: list[tuple[str, Any, Any]] = []
        comp_indices: list[int] = []
        for s_idx, solid in enumerate(solids):
            _check_cancel(cancel_callback)
            sub_name = study.unique_name(raw_names[s_idx], used_names)
            used_names.add(sub_name)
            _stage(progress_callback, f"Meshing {sub_name}")
            solid_wp = cq.Workplane("XY").newObject([solid])
            sub_ref = _entities_on_solid(part_ref_faces, solid_wp, "Face") if part_ref_faces else None
            sub_extras = [
                (owned, sz)
                for grp_faces, sz in part_extra_refs
                if (owned := _entities_on_solid(grp_faces, solid_wp, "Face"))
            ]
            sub_mesh = cache.solid_mesh(
                part,
                s_idx,
                solid_wp,
                study.mesh,
                controls=controls,
                refinement_faces=sub_ref,
                extra_refinements=sub_extras or None,
                cancel_callback=cancel_callback,
            )
            comp_indices.append(len(components))
            components.append({
                "type": "fea_component",
                "name": sub_name,
                "shape": solid_wp,
                "mesh": sub_mesh,
                "material": material_payload,
            })
            subs.append((sub_name, solid_wp, sub_mesh))
        expanded[part.name] = subs
        part_to_component_indices[part.name] = comp_indices

    if expanded:
        supports, loads_by_name = _expanded_condition_payloads(study, cache, expanded, include_loads=True)
    else:
        supports, loads = condition_payloads(study, cache, use_mesh=True, include_loads=True)
        active_loads = study.enabled_loads()
        loads_by_name = dict(zip((load.name() for load in active_loads), loads))

    cases = study.load_case_list()
    case_payloads = [(case.name, _loads_for_case(case, loads_by_name)) for case in cases]
    return components, supports, case_payloads, part_to_component_indices


def _pre_resolve_conditions(
    components: Sequence[dict[str, Any]],
    records: Sequence[dict[str, Any]],
    *,
    is_load: bool,
) -> list[tuple[int, dict[str, Any], np.ndarray]]:
    """Pre-resolve each support/load record to its owning component index and local node IDs."""
    mesh_to_idx = {id(comp["mesh"]): i for i, comp in enumerate(components)}
    name_to_idx = {comp["name"]: i for i, comp in enumerate(components)}
    resolved: list[tuple[int, dict[str, Any], np.ndarray]] = []
    for rec in records:
        rec_type = str(rec.get("type", "") or "").strip().lower()
        if is_load and rec_type in {"gravity", "rotational_velocity"}:
            resolved.append((-1, dict(rec), np.array([], dtype=int)))
            continue
        comp_idx = mesh_to_idx.get(id(rec.get("mesh")))
        if comp_idx is None:
            comp_idx = name_to_idx.get(str(rec.get("part") or ""), 0)
        mesh = components[comp_idx]["mesh"]
        geoms = dict_geometries(rec)
        cond = str(rec.get("condition", "") or "").strip()
        if geoms:
            node_ids = nodes_matching_geometries(mesh, geoms)
        elif cond:
            node_ids = nodes_matching_condition(mesh, cond)
        else:
            node_ids = np.array([], dtype=int)
        template = dict(rec)
        if is_load and geoms:
            faces = tet_face_sets_for_geometries(mesh, geoms)
            if faces:
                template["_morph_tet_faces"] = faces
        resolved.append((comp_idx, template, np.asarray(node_ids, dtype=int)))
    return resolved


def _rebind_records(
    resolved_records: Sequence[tuple[int, dict[str, Any], np.ndarray]],
    morphed_components: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bind pre-resolved supports/loads onto cloned morphed component meshes via node IDs."""
    out: list[dict[str, Any]] = []
    for comp_idx, template, node_ids in resolved_records:
        rec = dict(template)
        if comp_idx < 0:
            out.append(rec)
            continue
        original_mesh = rec.get("mesh")
        rec["mesh"] = morphed_components[comp_idx]["mesh"]
        rec["part"] = morphed_components[comp_idx]["name"]
        faces = rec.pop("_morph_tet_faces", None)
        if rec.get("support_type") in LOCAL_FRAME_SUPPORT_TYPES:
            if original_mesh is None or not np.allclose(
                rec["mesh"].p[:, node_ids], original_mesh.p[:, node_ids], atol=1e-8, rtol=0.0
            ):
                raise StudyError("A local-frame or elastic support moved. Keep its selected faces fixed.")
            out.append(rec)
            continue
        for stale_key in ("geometries", "entities", "faces", "geometry", "entity", "face", "condition"):
            rec.pop(stale_key, None)
        selection = {"mesh_selection": True, "node_ids": node_ids.tolist()}
        if faces is not None:
            selection["tet_faces"] = faces
        rec["geometries"] = [selection]
        out.append(rec)
    return out


def _placed_part_boxes(study: Any) -> dict[int, np.ndarray]:
    """Bounding boxes (2x3, mm) of the parametric parts, keyed by part index."""
    from .geometry import build_part_geometry

    boxes: dict[int, np.ndarray] = {}
    for index, part in enumerate(study.parts):
        if part.geometry.is_mesh_source():
            continue
        try:
            solid = build_part_geometry(part.geometry).val()
            box = solid.BoundingBox()
        except Exception:
            continue
        boxes[index] = np.array([[box.xmin, box.ymin, box.zmin], [box.xmax, box.ymax, box.zmax]], dtype=float)
    return boxes


def _keep_parts_in_contact(study: Any, before: Mapping[int, np.ndarray]) -> None:
    """Move parts so faces that touched before a resize still touch afterwards.

    Parts are placed at fixed coordinates, so growing one part along the stacking
    direction would otherwise overlap or detach its neighbour and break the bond.
    """
    after = _placed_part_boxes(study)
    indices = sorted(set(before) & set(after))
    if len(indices) < 2:
        return
    tolerance = max(float(study.solver.get_property("connection_tolerance_mm") or 0.0), 1e-3)
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        shifts = {index: 0.0 for index in indices}
        anchored: set[int] = set()
        for j in sorted(indices, key=lambda k: before[k][0, axis]):
            for i in indices:
                if i == j or i not in anchored:
                    continue
                gap = before[j][0, axis] - before[i][1, axis]
                overlap = all(
                    min(before[i][1, o], before[j][1, o]) - max(before[i][0, o], before[j][0, o]) > tolerance
                    for o in others
                )
                if abs(gap) <= tolerance and overlap:
                    shifts[j] = after[i][1, axis] + shifts[i] + gap - after[j][0, axis]
                    break
            anchored.add(j)
        for index, shift in shifts.items():
            if abs(shift) > 1e-9:
                geometry = study.parts[index].geometry
                name = f"translate_{'xyz'[axis]}"
                geometry.set_property(name, float(geometry.get_property(name) or 0.0) + shift, push_undo=False)


def _apply_cad_param_values(study: Any, cad_vars: Sequence[dict[str, Any]], values: Sequence[float]) -> None:
    """Apply parametric CAD variable values onto a cloned *study* in place."""
    before = _placed_part_boxes(study) if len(study.parts) > 1 else {}
    _set_cad_param_values(study, cad_vars, values)
    if before:
        _keep_parts_in_contact(study, before)


def _set_cad_param_values(study: Any, cad_vars: Sequence[dict[str, Any]], values: Sequence[float]) -> None:
    for var, val in zip(cad_vars, values):
        part_name = str(var.get("part") or "")
        param = str(var.get("parameter") or "")
        if not param:
            continue
        part = study.part(part_name) if part_name else study.part()
        src = part.geometry.source
        if src in {"CadQuery Script", "FreeCAD Part"}:
            if not part.geometry.set_parameter(param, float(val)):
                raise StudyError(f"Part {part.name!r} does not expose CAD parameter {param!r}.")
        elif src in _PRIMITIVE_PARAMS and param in _PRIMITIVE_PARAMS[src]:
            part.geometry.set_property(param, float(val), push_undo=False)
        else:
            raise StudyError(f"Part {part.name!r} ({src}) does not expose CAD parameter {param!r}.")


def _resolve_target_component_index(
    var: Mapping[str, Any],
    components: Sequence[dict[str, Any]],
    part_to_comp: Mapping[str, list[int]],
) -> int:
    part_name = str(var.get("part") or "").strip()
    if part_name in part_to_comp and part_to_comp[part_name]:
        return part_to_comp[part_name][0]
    for i, comp in enumerate(components):
        if comp["name"] == part_name:
            return i
    return 0


def _contact_rim_nodes(points: np.ndarray, triangles: np.ndarray, surface_nodes: np.ndarray,
                       labels: np.ndarray) -> np.ndarray:
    """Surface nodes on the rim of a contact patch between bodies labelled differently.

    A node is in contact when it lies on the surface of another body (distance to that
    body's surface triangles). The rim runs through the triangles that have corners both in
    contact and free; all their corners are returned, so the rim is bracketed to within one
    element on either side.
    """
    from .shape_morphing import _closest_points_on_triangles

    if np.unique(labels[surface_nodes]).size < 2:
        return np.zeros(0, dtype=int)
    edge = float(np.median(np.linalg.norm(points[triangles[:, 0]] - points[triangles[:, 1]], axis=1)))
    # Bonded faces coincide up to the faceting of curved faces.
    tolerance = max(0.05, 0.08 * edge)
    owner = labels[triangles[:, 0]]
    touching = np.zeros(points.shape[0], dtype=bool)
    for label in np.unique(labels[surface_nodes]):
        own = surface_nodes[labels[surface_nodes] == label]
        foreign = triangles[owner != label]
        if not len(foreign) or not len(own):
            continue
        corners = points[foreign]
        _, candidates = cKDTree(corners.mean(axis=1)).query(points[own], k=min(12, len(foreign)), workers=1)
        candidates = np.atleast_2d(candidates.T).T if candidates.ndim == 1 else candidates
        gap = np.full(own.size, np.inf)
        for column in range(candidates.shape[1]):
            tri = corners[candidates[:, column]]
            closest = _closest_points_on_triangles(points[own], tri[:, 0], tri[:, 1], tri[:, 2])
            gap = np.minimum(gap, np.linalg.norm(points[own] - closest, axis=1))
        touching[own[gap <= tolerance]] = True
    corners = touching[triangles]
    # Triangles that cross the rim: their corners bracket it from both sides.
    mixed = corners.any(axis=1) & ~corners.all(axis=1)
    return np.unique(triangles[mixed])


def contact_rim_points(components: Sequence[dict[str, Any]]) -> np.ndarray:
    """Points where one body leaves the surface of another (a pin leaving the bore of a lug).

    A perfect bond turns that rim into a re-entrant edge whose stress grows without bound as
    the mesh is refined, so the stress exclusion zone is measured from it as well.
    """
    if len(components) < 2:
        return np.zeros((0, 3))
    points, triangles, nodes, labels, offset = [], [], [], [], 0
    for label, component in enumerate(components):
        xyz = mesh_points_nx3(component["mesh"])
        surface = extract_surface_info(component["mesh"])
        points.append(xyz)
        triangles.append(surface.triangles + offset)
        nodes.append(surface.surface_nodes + offset)
        labels.append(np.full(xyz.shape[0], label))
        offset += xyz.shape[0]
    xyz = np.vstack(points)
    rim = _contact_rim_nodes(xyz, np.vstack(triangles), np.concatenate(nodes), np.concatenate(labels))
    return xyz[rim]


def merged_mesh_contact_rim_points(mesh: Any) -> np.ndarray:
    """:func:`contact_rim_points` for one mesh holding several unconnected bodies."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = mesh_corner_cells(mesh)
    xyz = mesh_points_nx3(mesh)
    rows = np.repeat(cells[:, 0], cells.shape[1] - 1)
    cols = cells[:, 1:].reshape(-1)
    graph = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(xyz.shape[0], xyz.shape[0]))
    count, labels = connected_components(graph, directed=False)
    if count < 2:
        return np.zeros((0, 3))
    surface = extract_surface_info(mesh)
    return xyz[_contact_rim_nodes(xyz, surface.triangles, surface.surface_nodes, labels)]


def _condition_points(
    components: Sequence[dict[str, Any]],
    resolved_supports: Sequence[tuple[int, dict[str, Any], np.ndarray]],
    resolved_cases: Sequence[tuple[str, Sequence[tuple[int, dict[str, Any], np.ndarray]]]],
) -> np.ndarray:
    """Current coordinates of every support and load node."""
    chunks = []
    for records in (resolved_supports, *(records for _name, records in resolved_cases)):
        for comp_idx, _record, nodes in records:
            if comp_idx >= 0 and len(nodes):
                chunks.append(mesh_points_nx3(components[comp_idx]["mesh"])[np.asarray(nodes, dtype=int)])
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


def _solve_all_cases(
    components: list[dict[str, Any]],
    supports: list[dict[str, Any]],
    case_payloads: Sequence[tuple[str, list[dict[str, Any]]]],
    fea_proxy: FEASolverSettings,
    cancel_callback: CancelCallback | None,
    stress_metric: str,
    evaluation: int,
    selection_sets: dict,
    response_limits: Sequence[dict[str, Any]] = (),
    exclusion: tuple[np.ndarray, float] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], str]:
    """Solve every active load case and return ``(case_results, worst_metrics, worst_case_name)``.

    *exclusion* is ``(support_and_load_points, distance_mm)``: nodes that close to a support
    or load face do not count toward the stress metric.
    """
    case_results: dict[str, dict[str, Any]] = {}
    worst_metrics: dict[str, Any] | None = None
    worst_case = ""
    response_nodes = resolve_response_nodes(components, selection_sets, response_limits)
    for case_number, (cname, cloads) in enumerate(case_payloads, start=1):
        job_name = f"pylcss_opt_{evaluation:04d}_case_{case_number:03d}"
        payload = run_static(
            components, supports, cloads, fea_proxy, cancel_callback, job_name, selection_sets=selection_sets,
        )
        payload["load_case"] = cname
        if response_limits:
            payload["scoped_responses"] = measure_response_limits(
                cname, payload, response_limits, response_nodes, stress_metric,
            )
        case_results[cname] = payload
        excluded = stress_exclusion_mask(payload, *exclusion) if exclusion is not None else None
        if excluded is not None:
            payload["stress_excluded_nodes"] = excluded
        m = _extract_metrics(payload, stress_metric, excluded)
        if worst_metrics is None:
            worst_metrics = dict(m)
            worst_case = cname
        else:
            if m["metric_stress_mpa"] > worst_metrics["metric_stress_mpa"]:
                worst_metrics["metric_stress_mpa"] = m["metric_stress_mpa"]
                worst_case = cname
            worst_metrics["peak_stress_mpa"] = max(worst_metrics["peak_stress_mpa"], m["peak_stress_mpa"])
            worst_metrics["peak_displacement_mm"] = max(worst_metrics["peak_displacement_mm"], m["peak_displacement_mm"])
            compliances = (worst_metrics["compliance"], m["compliance"])
            worst_metrics["compliance"] = max(compliances) if None not in compliances else None
            if m["min_safety_factor"] > 0.0 and (
                worst_metrics["min_safety_factor"] <= 0.0
                or m["min_safety_factor"] < worst_metrics["min_safety_factor"]
            ):
                worst_metrics["min_safety_factor"] = m["min_safety_factor"]
    assert worst_metrics is not None
    return case_results, worst_metrics, worst_case


def _merge_surfaces(surfaces: Sequence[SurfaceInfo], sizes: Sequence[int]) -> SurfaceInfo:
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    bbox_min = np.min([s.bbox_min for s in surfaces], axis=0)
    bbox_max = np.max([s.bbox_max for s in surfaces], axis=0)
    return SurfaceInfo(
        triangles=np.vstack([s.triangles + off for s, off in zip(surfaces, offsets)]),
        surface_nodes=np.concatenate([s.surface_nodes + off for s, off in zip(surfaces, offsets)]),
        vertex_normals=np.vstack([s.vertex_normals for s in surfaces]),
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        diag=max(float(np.linalg.norm(bbox_max - bbox_min)), 1e-6),
    )


def _morph_part_group(
    var: Mapping[str, Any],
    val: float,
    base_coords: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    frozen_masks: Sequence[np.ndarray],
    group: Sequence[int],
    symmetry_plane: str,
) -> list[np.ndarray]:
    """Run one morphing variable on the solids in *group* treated as a single body."""
    kind = str(var["kind"])
    group = list(group)
    others = [i for i in range(len(base_coords)) if i not in group]
    if len(group) > 1:
        sizes = [base_coords[i].shape[0] for i in group]
        coords = [np.vstack([base_coords[i] for i in group])] + [base_coords[i] for i in others]
        surfs = [_merge_surfaces([surfaces[i] for i in group], sizes)] + [surfaces[i] for i in others]
        frozen = [np.concatenate([frozen_masks[i] for i in group])] + [frozen_masks[i] for i in others]
        pinned = getattr(frozen_masks, "pinned", None)
        if pinned is not None:
            pinned = [np.concatenate([pinned[i] for i in group])] + [pinned[i] for i in others]
        frozen = FrozenMasks(frozen, pinned)
    else:
        coords, surfs = list(base_coords), list(surfaces)
        frozen = FrozenMasks(frozen_masks, getattr(frozen_masks, "pinned", None))
    target = 0 if len(group) > 1 else group[0]
    blend = float(var.get("blend_radius_mm") or 0.0)
    region_nodes = None
    picked = var.get("_region_nodes")
    if picked:
        offsets = np.cumsum([0, *[base_coords[i].shape[0] for i in group]])
        region_nodes = np.concatenate([
            np.asarray(picked.get(index, ()), dtype=int) + (offsets[pos] if len(group) > 1 else 0)
            for pos, index in enumerate(group)
        ])

    if kind == "region_scale":
        du = morph_region_scale(
            coords, surfs, target, val,
            axes=str(var.get("axes") or "YZ"),
            region_filter=str(var.get("region_filter") or ""),
            blend_radius_mm=blend,
            coupled=bool(var.get("coupled", True)),
            frozen_masks=frozen,
            region_nodes=region_nodes,
        )
    elif kind == "face_offset":
        du = morph_face_offset(
            coords, surfs, target, val,
            direction=str(var.get("direction") or "±X (Symmetric)"),
            region_filter=str(var.get("region_filter") or ""),
            blend_radius_mm=blend,
            coupled=bool(var.get("coupled", False)),
            frozen_masks=frozen,
            region_nodes=region_nodes,
        )
    else:
        du = morph_ffd_axis(
            coords, surfs, target, val,
            axes=str(var.get("axes") or "X"),
            ffd_region=str(var.get("ffd_region") or "Top (+Z)"),
            symmetry_plane=symmetry_plane,
            coupled=bool(var.get("coupled", False)),
            blend_radius_mm=blend,
            frozen_masks=frozen,
        )
    if len(group) == 1:
        return du

    out = [np.zeros_like(pts) for pts in base_coords]
    pos = 0
    for i, n in zip(group, sizes):
        out[i] = du[0][pos : pos + n]
        pos += n
    for k, i in enumerate(others, start=1):
        out[i] = du[k]
    return out


_REPAIR_STEPS = 6


class _MorphRejected(ValueError):
    """A candidate geometry that cannot be meshed or would interpenetrate the assembly."""


def _penetration_depth(points: np.ndarray, coords: np.ndarray, surface: SurfaceInfo) -> np.ndarray:
    """Depth of *points* inside the body bounded by *surface* (<= 0 outside)."""
    import trimesh
    from trimesh.proximity import signed_distance

    skin = trimesh.Trimesh(vertices=coords, faces=surface.triangles, process=False)
    return np.asarray(signed_distance(skin, points), dtype=float)


def dragged_geometry(
    var: Mapping[str, Any],
    components: Sequence[dict[str, Any]],
    base_coords: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    frozen_masks: Sequence[np.ndarray],
    part_to_comp: Mapping[str, list[int]],
    resolved_supports: Sequence[tuple[int, dict[str, Any], np.ndarray]],
    resolved_cases: Sequence[tuple[str, Sequence[tuple[int, dict[str, Any], np.ndarray]]]],
    symmetry_plane: str = "None",
) -> list[str]:
    """What a morph variable moves at its bounds that sizing must leave in place.

    A variable may resize support and load faces where they are, but moving them as a whole
    changes the load path. It must not drag a neighbouring part along that is held by its
    own supports or loads either: the neighbour would bend. Both show as the mean
    displacement of the faces concerned, which stays near zero for growth in place.
    """
    if var.get("kind") in {"cad_param", "free_shape"}:
        return []
    target = _resolve_target_component_index(var, components, part_to_comp)
    group = list(part_to_comp.get(str(var.get("part") or "").strip()) or [target])
    names = [str(component.get("name") or f"Body {index + 1}") for index, component in enumerate(components)]

    def edge(index):
        triangles = surfaces[index].triangles
        points = base_coords[index]
        return float(np.median(np.linalg.norm(points[triangles[:, 0]] - points[triangles[:, 1]], axis=1)))

    tree = cKDTree(np.vstack([base_coords[i][surfaces[i].surface_nodes] for i in group]))
    touching = {}
    for index in range(len(base_coords)):
        if index in group or not np.any(frozen_masks[index]):
            continue
        nodes = surfaces[index].surface_nodes
        gap, _ = tree.query(base_coords[index][nodes], workers=1)
        near = nodes[gap <= max(0.25, 0.3 * edge(index))]
        if near.size:
            touching[index] = near
    conditions = [(comp, record, nodes, "support") for comp, record, nodes in resolved_supports]
    conditions += [(comp, record, nodes, "load") for _name, records in resolved_cases for comp, record, nodes in records]
    found: dict[str, str] = {}
    for value in dict.fromkeys((float(var["min"]), float(var["max"]))):
        deltas = _morph_part_group(var, value, base_coords, surfaces, frozen_masks, group, symmetry_plane)
        for comp, record, nodes, label in conditions:
            if comp < 0 or not len(nodes):
                continue
            shift = float(np.linalg.norm(deltas[comp][np.asarray(nodes, dtype=int)].mean(axis=0)))
            name = str(record.get("name") or label)
            if shift > max(1.0, 0.5 * edge(comp)) and name not in found:
                found[name] = f"at {value:g} it moves the {label} '{name}' by {shift:.3g} mm"
        for index, nodes in touching.items():
            shift = float(np.linalg.norm(deltas[index][nodes].mean(axis=0)))
            if shift > max(1.0, 0.5 * edge(index)) and names[index] not in found:
                found[names[index]] = (
                    f"at {value:g} it drags {names[index]} {shift:.3g} mm where the parts touch while "
                    f"{names[index]}'s supports and loads hold it in place, so {names[index]} would bend"
                )
    return list(found.values())


def _find_interfaces(
    coords: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    connection_tol_mm: float,
) -> list[tuple[int, int, np.ndarray, float]]:
    """Measure baseline penetration in both directions on the triangulated meshes."""
    found = []
    for i, surface in enumerate(surfaces):
        points = coords[i][surface.surface_nodes]
        triangles = surface.triangles
        edge = float(np.median(np.linalg.norm(coords[i][triangles[:, 0]] - coords[i][triangles[:, 1]], axis=1)))
        # Faceted curved faces differ by a fraction of the element size, not by the tie tolerance.
        tolerance = max(0.5 * connection_tol_mm, 0.25, 0.15 * edge)
        for j, other in enumerate(surfaces):
            if j == i:
                continue
            inside = np.all((points >= other.bbox_min) & (points <= other.bbox_max), axis=1)
            depth = np.zeros(len(points))
            if np.any(inside):
                depth[inside] = np.maximum(0.0, _penetration_depth(points[inside], coords[j], other))
            found.append((i, j, depth, tolerance))
    return found


def _interface_violation(
    base_coords: Sequence[np.ndarray],
    coords: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    interfaces: Sequence[tuple[int, int, np.ndarray, float]],
) -> str | None:
    """Describe the first pair of touching bodies that interpenetrate after morphing."""
    moved = [not np.array_equal(before, after) for before, after in zip(base_coords, coords)]
    for i, j, baseline_depth, allowed in interfaces:
        if not (moved[i] or moved[j]):
            continue
        nodes = surfaces[i].surface_nodes
        points = coords[i][nodes]
        other_points = coords[j][surfaces[j].surface_nodes]
        inside = np.all((points >= other_points.min(axis=0)) & (points <= other_points.max(axis=0)), axis=1)
        if not moved[j]:
            inside &= np.any(points != base_coords[i][nodes], axis=1)
        if np.any(inside):
            depth = _penetration_depth(points[inside], coords[j], surfaces[j])
            added = float(np.max(depth - baseline_depth[inside]))
            if added > allowed:
                return f"penetration between bodies {i + 1} and {j + 1} increased by {added:.2f} mm"
    return None


def _morph_components(
    base_components: Sequence[dict[str, Any]],
    base_coords: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    morph_vars: Sequence[dict[str, Any]],
    morph_values: Sequence[float],
    part_to_comp: Mapping[str, list[int]],
    frozen_masks: Sequence[np.ndarray],
    free_shape_bases: Mapping[int, list[np.ndarray]],
    symmetry_plane: str,
    min_jacobian: float,
    protected_weights: Sequence[np.ndarray] = (),
) -> tuple[list[dict[str, Any]] | None, list[np.ndarray] | None, float]:
    """Apply all active morphing variables and validate/repair element Jacobians."""
    total_du = [np.zeros_like(pts) for pts in base_coords]
    for v_idx, (var, val) in enumerate(zip(morph_vars, morph_values)):
        kind = str(var["kind"])
        target_idx = _resolve_target_component_index(var, base_components, part_to_comp)
        if kind == "free_shape":
            basis = free_shape_bases.get(v_idx)
            if basis is None:
                continue
            du = [float(val) * b for b in basis]
        elif kind in {"region_scale", "face_offset", "ffd_axis"}:
            # A part with several solids (e.g. pin + lug in one STEP) must morph as one body,
            # otherwise the first solid grows into its untouched neighbours.
            group = part_to_comp.get(str(var.get("part") or "").strip()) or [target_idx]
            if target_idx not in group:
                group = [target_idx]
            du = _morph_part_group(
                var, float(val), base_coords, surfaces, frozen_masks, group, symmetry_plane
            )
        else:
            continue
        for j in range(len(total_du)):
            total_du[j] += du[j]

    morphed_components: list[dict[str, Any]] = []
    morphed_deltas: list[np.ndarray] = []
    worst_q = 1.0
    for index, (comp, base_pts, du) in enumerate(zip(base_components, base_coords, total_du)):
        if protected_weights:
            du *= protected_weights[index][:, None]
        candidate_pts = base_pts + du
        morphed_mesh, q, n_bad = validate_and_repair_morphed_mesh(
            comp["mesh"], candidate_pts, min_jacobian=min_jacobian,
            fixed_nodes=frozen_masks[index] if index < len(frozen_masks) else None,
        )
        if morphed_mesh is None or n_bad > 0:
            return None, None, q
        worst_q = min(worst_q, q)
        new_comp = dict(comp)
        new_comp["mesh"] = morphed_mesh
        new_comp["scope_mesh"] = comp["mesh"]
        morphed_components.append(new_comp)
        morphed_deltas.append(np.linalg.norm(mesh_points_nx3(morphed_mesh) - base_pts, axis=1))
    return morphed_components, morphed_deltas, worst_q


def _attach_region_faces(variables, components, part_to_comp) -> None:
    """Resolve each variable's picked region faces to mesh nodes (``var["_region_nodes"]``)."""
    from .selection import SelectionSettings

    for var in variables:
        var.pop("_region_nodes", None)
        faces = [int(token) for token in str(var.get("region_faces") or "").split(",") if token.strip()]
        if not faces or var.get("kind") not in {"region_scale", "face_offset"}:
            continue
        indices = part_to_comp.get(str(var.get("part") or "").strip()) or []
        if len(indices) != 1 or components[indices[0]].get("shape") is None:
            raise StudyError(
                f"{var['name']}: picked region faces need a single-solid CAD part. "
                "Use a coordinate expression for this part instead."
            )
        index = indices[0]
        scope = SelectionSettings("Region")
        scope.set_property("part", var.get("part") or "")
        scope.set_property("selector_type", "Picked")
        scope.set_property("entity_type", "Face")
        scope.set_picked_entities(faces)
        entities = scope.resolve(components[index]["shape"])["entities"]
        nodes = nodes_matching_geometries(components[index]["mesh"], entities) if entities else []
        if not len(nodes):
            raise StudyError(f"{var['name']}: the picked region faces match no mesh nodes. Pick them again.")
        var["_region_nodes"] = {index: np.asarray(nodes, dtype=int)}


def _protected_motion_weights(study, components, part_to_comp) -> list[np.ndarray]:
    protected = study.solver.get_property("protected_selection_sets") or []
    if not protected:
        return []
    masks = [np.zeros(component["mesh"].p.shape[1], dtype=bool) for component in components]
    for name in protected:
        scope = study.selection_sets.get(name)
        if scope is None:
            raise StudyError(f"Optimization: protected selection set {name!r} is missing.")
        indices = part_to_comp.get(scope.get_property("part") or "")
        if not indices or len(indices) != 1:
            raise StudyError(f"Optimization: {name!r} must identify faces on one solid part.")
        index = indices[0]
        component = components[index]
        entities = scope.resolve(component["shape"])["entities"] if component.get("shape") is not None else []
        nodes = nodes_matching_geometries(component["mesh"], entities) if entities else []
        if not len(nodes):
            raise StudyError(f"Optimization: protected selection set {name!r} matched no mesh nodes.")
        masks[index][nodes] = True
    transition = float(study.mesh.get_property("element_size"))
    weights = []
    for component, mask in zip(components, masks):
        xyz = mesh_points_nx3(component["mesh"])
        if np.any(mask):
            distance, _ = cKDTree(xyz[mask]).query(xyz)
            along = np.clip(distance / transition, 0.0, 1.0)
            weights.append(along * along * (3.0 - 2.0 * along))
        else:
            weights.append(np.ones(len(xyz)))
    return weights


def _fixed_morph_nodes(coords, supports, cases, *, freeze_supports, freeze_loads):
    masks = [np.zeros(len(points), dtype=bool) for points in coords]
    pinned = [np.zeros(len(points), dtype=bool) for points in coords]
    records = list(supports) if freeze_supports else []
    if freeze_loads:
        records.extend(record for _, loads in cases for record in loads)
    for index, record, nodes in records:
        if index >= 0:
            masks[index][nodes] = True
    # Supports applied to their original faces must keep every node in place (see _rebind_records).
    for index, record, nodes in supports:
        if index >= 0 and record.get("support_type") in LOCAL_FRAME_SUPPORT_TYPES:
            masks[index][nodes] = True
            pinned[index][nodes] = True
    return FrozenMasks(masks, pinned)


def preview_design_variable(study, cache, variable, value, cancel_callback=None):
    """Build the geometry of one bound using the same morph and quality checks as Run."""
    from .runner import _check_cancel

    settings = study.solver
    if variable["kind"] == "cad_param":
        _apply_cad_param_values(study, [variable], [value])
        _check_cancel(cancel_callback)
        shapes = [cache.shape(part) for part in study.parts]
        return {"shapes": shapes, "message": "CAD preview. Review the span and load/support locations."}

    components, supports, cases, part_to_comp = _build_fea_baseline(study, cache, None, cancel_callback)
    variable = dict(variable)
    _attach_region_faces([variable], components, part_to_comp)
    coords = [mesh_points_nx3(component["mesh"]) for component in components]
    surfaces = [extract_surface_info(component["mesh"]) for component in components]
    masks = _fixed_morph_nodes(
        coords, _pre_resolve_conditions(components, supports, is_load=False),
        [(name, _pre_resolve_conditions(components, loads, is_load=True)) for name, loads in cases],
        freeze_supports=settings.get_property("freeze_supports"),
        freeze_loads=settings.get_property("freeze_loads"),
    )
    min_quality = float(settings.get_property("mesh_quality_min_jacobian"))
    symmetry = settings.get_property("symmetry_plane")
    bases = {}
    if variable["kind"] == "free_shape":
        target = _resolve_target_component_index(variable, components, part_to_comp)
        mode = int(variable.get("mode_index") or 0)
        stress = None
        if mode == 0:
            case_results, _, worst = _solve_all_cases(
                components, supports, cases, settings.fea_solver_proxy(), cancel_callback,
                settings.get_property("stress_metric"), 0, study.selection_sets,
            )
            offset = sum(len(points) for points in coords[:target])
            stress = np.asarray(case_results[worst]["stress"])[offset:offset + len(coords[target])]
        bases[0] = build_free_shape_mode_field(
            coords, surfaces, target, mode_index=mode, baseline_stress=stress,
            target_stress_mpa=settings.get_property("stress_limit_mpa"),
            blend_radius_mm=variable["blend_radius_mm"], symmetry_plane=symmetry,
            coupled=variable["coupled"], frozen_masks=masks,
        )
    _check_cancel(cancel_callback)
    result, deltas, quality = _morph_components(
        components, coords, surfaces, [variable], [value], part_to_comp, masks, bases,
        symmetry, min_quality, _protected_motion_weights(study, components, part_to_comp),
    )
    if result is None:
        raise StudyError(f"The bound produces invalid elements. Quality check returned {quality:.3g}.")
    tolerance = float(settings.get_property("connection_tolerance_mm") or 0.0)
    moved = [mesh_points_nx3(component["mesh"]) for component in result]
    problem = _interface_violation(coords, moved, surfaces, _find_interfaces(coords, surfaces, tolerance))
    movement = ", ".join(
        f"{component['name']} {float(np.max(delta)):.3g} mm"
        for component, delta in zip(result, deltas)
        if np.any(delta > 1e-8)
    ) or "none"
    held = [delta[mask] for delta, mask in zip(deltas, masks) if np.any(mask)]
    held_move = max((float(np.max(values)) for values in held), default=0.0)
    message = f"Minimum mean ratio {quality:.3g}. Maximum movement by part · {movement}."
    if held:
        message += f" Support and load faces held fixed move {held_move:.3g} mm."
    if problem:
        message += f" Interface check · {problem}."
    supports_resolved = _pre_resolve_conditions(components, supports, is_load=False)
    cases_resolved = [(name, _pre_resolve_conditions(components, loads, is_load=True)) for name, loads in cases]
    dragging = dragged_geometry(
        {**variable, "min": value, "max": value}, components, coords, surfaces, masks, part_to_comp,
        supports_resolved, cases_resolved, symmetry,
    )
    if dragging:
        message += " Not allowed in a run · " + "; ".join(dragging) + "."
    return {"meshes": [(component["name"], component["mesh"]) for component in result], "message": message}


def _free_shape_amplitude_limit(
    components: Sequence[dict[str, Any]],
    base_coords: Sequence[np.ndarray],
    basis: Sequence[np.ndarray],
    sign: float,
    max_amp: float,
    min_jacobian: float,
    frozen_masks: Sequence[np.ndarray] = (),
) -> float:
    """Largest amplitude (<= *max_amp*) at which *basis* still yields valid morphed meshes."""

    def valid(amp: float) -> bool:
        for index, (comp, pts, field) in enumerate(zip(components, base_coords, basis)):
            if not np.any(field):
                continue
            mesh, _q, n_bad = validate_and_repair_morphed_mesh(
                comp["mesh"], pts + sign * amp * field, min_jacobian=min_jacobian,
                fixed_nodes=frozen_masks[index] if index < len(frozen_masks) else None,
            )
            if mesh is None or n_bad > 0:
                return False
        return True

    if valid(max_amp):
        return max_amp
    lo, hi = 0.0, max_amp
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        if valid(mid):
            lo = mid
        else:
            hi = mid
    return lo


def run_shape_optimization(
    study: Any,
    cache: Any,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> Any:
    """Run a shape or size optimization and return a ``StudyResult``."""
    try:
        import nevergrad as ng
        from nevergrad.common.errors import TellNotAskedNotSupportedError
    except ImportError as exc:
        raise StudyError(
            "Nevergrad is required for Shape & Size Optimization (pip install nevergrad)."
        ) from exc

    from .model import Study
    from .runner import StudyCancelled, StudyResult, _check_cancel, _stage

    settings: ShapeOptSolverSettings = study.solver
    response_limits = settings.get_property("response_limits") or []
    validate_response_limits(study, response_limits)
    active_vars = settings.enabled_variables()
    if not active_vars:
        raise StudyError(
            "Add and enable at least one design variable on the Optimization page before running."
        )
    for var in active_vars:
        if not (math.isfinite(var["min"]) and math.isfinite(var["max"])) or var["min"] >= var["max"]:
            raise StudyError(
                f"Design variable {var['name']!r} requires finite bounds with Min < Max."
            )
    protected_parts = set()
    for name in settings.get_property("protected_selection_sets") or []:
        scope = study.selection_sets.get(name)
        if scope is None or scope.get_property("entity_type") != "Face" or scope.is_condition():
            raise StudyError(f"Optimization: protected selection set {name!r} must select CAD faces.")
        protected_parts.add(scope.get_property("part"))
    if any(var["kind"] == "cad_param" and study.part(var["part"] or None).name in protected_parts
           for var in active_vars):
        raise StudyError("Optimization: protected faces require mesh-morph variables on their part.")
    size_choices: dict[int, np.ndarray] = {}
    for index, var in enumerate(active_vars):
        if not var["allowed_values"]:
            continue
        try:
            values = np.unique([float(value.strip()) for value in var["allowed_values"].split(",")])
        except ValueError as exc:
            raise StudyError(f"{var['name']}: enter comma-separated numeric sizes.") from exc
        if not np.all(np.isfinite(values) & (values >= var["min"]) & (values <= var["max"])):
            raise StudyError(f"{var['name']}: allowed sizes must be finite and within the bounds.")
        size_choices[index] = values

    objective_name = str(settings.get_property("objective") or "Minimize Mass")
    stress_requirement = max(0.0, float(settings.get_property("stress_limit_mpa") or 0.0))
    design_margin_pct = min(max(0.0, float(settings.get_property("stress_design_margin_pct") or 0.0)), 50.0)
    stress_limit = stress_requirement * (1.0 - design_margin_pct / 100.0)
    stress_metric = str(settings.get_property("stress_metric") or "Peak Nodal")
    stress_exclusion = max(0.0, float(settings.get_property("stress_exclusion_mm") or 0.0))
    disp_limit = max(0.0, float(settings.get_property("displacement_limit_mm") or 0.0))
    mass_limit = max(0.0, float(settings.get_property("mass_limit_kg") or 0.0))
    # Continuous variables: surrogate models of the objective and constraints. Allowed-value
    # lists need a sampling method instead.
    optimizer_name = "TwoPointsDE" if size_choices else "RBF Surrogate"
    budget = max(2, int(settings.get_property("budget") or 24))
    stall_limit = max(0, int(settings.get_property("stall_limit") or 0))
    seed_val = int(settings.get_property("seed") or 0)
    freeze_supports = bool(settings.get_property("freeze_supports"))
    freeze_loads = bool(settings.get_property("freeze_loads"))
    symmetry_plane = str(settings.get_property("symmetry_plane") or "None")
    min_jacobian = max(1e-4, float(settings.get_property("mesh_quality_min_jacobian") or 0.1))
    fea_proxy = settings.fea_solver_proxy()

    cad_indices = [i for i, v in enumerate(active_vars) if v["kind"] == "cad_param"]
    morph_indices = [i for i, v in enumerate(active_vars) if v["kind"] in MORPH_VARIABLE_KINDS]
    has_cad_vars = bool(cad_indices)
    has_morph_vars = bool(morph_indices)

    lower = np.array([float(v["min"]) for v in active_vars], dtype=float)
    upper = np.array([float(v["max"]) for v in active_vars], dtype=float)
    x0 = np.clip(np.array([float(v["initial"]) for v in active_vars], dtype=float), lower, upper)
    for index, values in size_choices.items():
        x0[index] = values[np.argmin(np.abs(values - x0[index]))]
    span = np.maximum(upper - lower, 1e-12)
    baseline_values = np.zeros(len(active_vars))
    for index, var in enumerate(active_vars):
        kind = var["kind"]
        if kind == "region_scale":
            baseline_values[index] = 1.0
        elif kind == "cad_param":
            geometry = study.part(var["part"] or None).geometry
            parameter = var["parameter"]
            if geometry.source in _PRIMITIVE_PARAMS and parameter in _PRIMITIVE_PARAMS[geometry.source]:
                value = geometry.get_property(parameter)
            else:
                value = geometry.parameter_values().get(parameter) if geometry.source in {
                    "CadQuery Script", "FreeCAD Part",
                } else None
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise StudyError(f"Design variable {var['name']!r} must target a numeric CAD dimension.")
            baseline_values[index] = float(value)
    baseline_in_bounds = bool(np.all((lower <= baseline_values) & (baseline_values <= upper))) and all(
        np.any(np.isclose(baseline_values[index], values, rtol=0.0, atol=1e-12))
        for index, values in size_choices.items()
    )

    # 1. Baseline build & FEA solve (Eval 0)
    _stage(progress_callback, "Evaluating baseline design (0/%d)" % budget, 0, budget)
    _check_cancel(cancel_callback)
    base_components, base_supports, base_cases, part_to_comp = _build_fea_baseline(
        study, cache, progress_callback, cancel_callback
    )
    _attach_region_faces(active_vars, base_components, part_to_comp)
    resolved_supports = _pre_resolve_conditions(base_components, base_supports, is_load=False)
    resolved_cases = [
        (cname, _pre_resolve_conditions(base_components, cloads, is_load=True))
        for cname, cloads in base_cases
    ]

    def _exclusion(components, supports_resolved, cases_resolved):
        if stress_exclusion <= 0.0:
            return None
        points = np.vstack((
            _condition_points(components, supports_resolved, cases_resolved),
            contact_rim_points(components),
        ))
        return points, stress_exclusion

    base_case_results, base_metrics, base_worst_case = _solve_all_cases(
        base_components, base_supports, base_cases, fea_proxy, cancel_callback, stress_metric, 0,
        study.selection_sets, response_limits,
        _exclusion(base_components, resolved_supports, resolved_cases),
    )
    base_obj = max(abs(_objective_value(base_metrics, objective_name)), 1e-9)

    # Mesh-morphing variables reuse this one baseline mesh for every trial.
    base_coords = [mesh_points_nx3(c["mesh"]) for c in base_components]
    base_surfaces = [extract_surface_info(c["mesh"]) for c in base_components]
    protected_weights = _protected_motion_weights(study, base_components, part_to_comp)

    frozen_masks = _fixed_morph_nodes(
        base_coords, resolved_supports, resolved_cases,
        freeze_supports=freeze_supports, freeze_loads=freeze_loads,
    )
    dragging = []
    for var_idx in morph_indices:
        var = active_vars[var_idx]
        problems = dragged_geometry(
            var, base_components, base_coords, base_surfaces, frozen_masks, part_to_comp,
            resolved_supports, resolved_cases, symmetry_plane,
        )
        if problems:
            dragging.append(f"{var['name']}: " + "; ".join(problems) + ".")
    if dragging:
        raise StudyError(
            "These variables move geometry that sizing must leave in place:\n"
            + "\n".join(dragging)
            + "\nLimit each to a region that excludes those faces (region or picked faces), "
            "turn off Coupled, or disable it."
        )

    # Precompute Free-Shape mode displacement fields (including Stress-Guided Mode 0 from baseline!).
    free_shape_bases: dict[int, list[np.ndarray]] = {}
    per_comp_stress: list[np.ndarray | None] = []
    limited_bounds: dict[int, tuple[float, float]] = {}
    if has_morph_vars:
        base_primary = base_case_results[base_worst_case]
        full_stress = np.asarray(base_primary.get("stress", []), dtype=float).reshape(-1)
        offset = 0
        for pts in base_coords:
            n = pts.shape[0]
            if full_stress.size >= offset + n:
                per_comp_stress.append(full_stress[offset : offset + n])
            else:
                per_comp_stress.append(None)
            offset += n
        for m_pos, var_idx in enumerate(morph_indices):
            var = active_vars[var_idx]
            if var["kind"] != "free_shape":
                continue
            target_idx = _resolve_target_component_index(var, base_components, part_to_comp)
            free_shape_bases[m_pos] = build_free_shape_mode_field(
                base_coords,
                base_surfaces,
                target_idx,
                mode_index=int(var.get("mode_index", 0) or 0),
                baseline_stress=per_comp_stress[target_idx],
                target_stress_mpa=stress_limit,
                blend_radius_mm=float(var.get("blend_radius_mm") or 0.0),
                symmetry_plane=symmetry_plane,
                coupled=bool(var.get("coupled", False)),
                frozen_masks=frozen_masks,
            )

        # Free-Shape fields move whole surfaces, so large amplitudes fold thin tetrahedra.
        # Keep each variable inside the range its mesh can take instead of wasting evaluations.
        if not has_cad_vars and free_shape_bases:
            _stage(progress_callback, "Checking mesh limits of free-shape variables")
            for m_pos, basis in free_shape_bases.items():
                var_idx = morph_indices[m_pos]
                new_lo, new_hi = lower[var_idx], upper[var_idx]
                if new_hi > 0.0:
                    pos = _free_shape_amplitude_limit(
                        base_components, base_coords, basis, 1.0, float(new_hi), min_jacobian, frozen_masks
                    )
                    new_hi = min(new_hi, 0.85 * pos)
                if new_lo < 0.0:
                    neg = _free_shape_amplitude_limit(
                        base_components, base_coords, basis, -1.0, float(-new_lo), min_jacobian, frozen_masks
                    )
                    new_lo = max(new_lo, -0.85 * neg)
                if new_hi - new_lo > 1e-6:
                    if new_lo > lower[var_idx] + 1e-9 or new_hi < upper[var_idx] - 1e-9:
                        limited_bounds[var_idx] = (float(new_lo), float(new_hi))
                        logger.info(
                            "Free-shape variable %r limited to [%.3g, %.3g] by mesh quality.",
                            active_vars[var_idx]["name"], new_lo, new_hi,
                        )
                    lower[var_idx], upper[var_idx] = new_lo, new_hi
            x0 = np.clip(x0, lower, upper)
            span = np.maximum(upper - lower, 1e-12)

    interfaces: list[tuple[int, int, np.ndarray, float]] = []
    if (
        has_morph_vars
        and len(base_components) > 1
    ):
        interfaces = _find_interfaces(
            base_coords,
            base_surfaces,
            float(settings.get_property("connection_tolerance_mm") or 0.0),
        )

    history: list[dict[str, Any]] = []
    evaluated: dict[tuple[float, ...], tuple[dict[str, Any], float, list[float]]] = {}
    check_interfaces = len(base_components) > 1
    expected_bonds = {name: _bonded_pairs(payload) for name, payload in base_case_results.items()}

    def missing_bonds(case_results):
        return {
            name: sorted(missing)
            for name, pairs in expected_bonds.items()
            if (missing := pairs - _bonded_pairs(case_results[name]))
        }

    def violations_for(metrics, case_results):
        violations = _constraint_violations(
            metrics, stress_limit_mpa=stress_limit, displacement_limit_mm=disp_limit, mass_limit_kg=mass_limit,
        )
        if check_interfaces:
            violations.append(float(bool(_interface_failures(case_results) or missing_bonds(case_results))))
        scoped = [0.0] * len(response_limits)
        for payload in case_results.values():
            for measured in payload.get("scoped_responses", ()):
                index = measured["id"]
                scoped[index] = max(scoped[index], measured["violation"])
        violations.extend(scoped)
        return violations

    def margins_for(metrics, case_results):
        """Signed constraint margins (positive = inside the limit), in active_constraint_names order."""
        margins = [
            1.0 - float(metrics[key]) / limit
            for key, limit in (
                ("metric_stress_mpa", stress_limit),
                ("peak_displacement_mm", disp_limit),
                ("mass_kg", mass_limit),
            )
            if limit > 0.0
        ]
        if check_interfaces:
            margins.append(-1.0 if (_interface_failures(case_results) or missing_bonds(case_results)) else 1.0)
        scoped = [math.inf] * len(response_limits)
        for payload in case_results.values():
            for measured in payload.get("scoped_responses", ()):
                index = measured["id"]
                scoped[index] = min(scoped[index], 1.0 - float(measured["value"]) / float(measured["limit"]))
        margins.extend(value if math.isfinite(value) else 1.0 for value in scoped)
        return margins

    base_violations = violations_for(base_metrics, base_case_results)

    best_feasible: dict[str, Any] | None = None
    best_infeasible: dict[str, Any] | None = None
    baseline_record: dict[str, Any] | None = None
    last_improvement_eval = 0

    def _record_candidate(
        eval_num: int,
        x_vec: np.ndarray,
        metrics: dict[str, Any],
        violations: list[float],
        case_results: dict[str, dict[str, Any]],
        components_used: list[dict[str, Any]],
        shape_change_parts: list[np.ndarray] | None,
        unmorphed_coords: list[np.ndarray] | None = None,
    ) -> tuple[float, list[float]]:
        nonlocal best_feasible, best_infeasible, baseline_record, last_improvement_eval
        obj_raw = _objective_value(metrics, objective_name)
        norm_obj = obj_raw / base_obj
        max_v = max(violations) if violations else 0.0
        sum_v = float(sum(violations))
        eligible = eval_num != 0 or baseline_in_bounds
        feasible = eligible and max_v <= 1e-6
        # Any infeasible design scores worse than every feasible one, so a sampler
        # satisfies the constraints before it minimizes the objective.
        loss = norm_obj if feasible else (10.0 + 100.0 * sum_v + 0.05 * norm_obj)
        entry = {
            "eval": eval_num,
            "mass_kg": metrics["mass_kg"],
            "peak_stress_mpa": metrics["peak_stress_mpa"],
            "metric_stress_mpa": metrics["metric_stress_mpa"],
            "peak_displacement_mm": metrics["peak_displacement_mm"],
            "compliance": metrics["compliance"],
            "min_safety_factor": metrics["min_safety_factor"],
            "objective": obj_raw,
            "violation": sum_v,
            "constraint_violations": dict(zip(active_constraint_names, violations)),
            "constraint_margins": dict(zip(active_constraint_names, margins_for(metrics, case_results))),
            "untied_nodes_by_case": _interface_failures(case_results),
            "missing_bonds_by_case": missing_bonds(case_results),
            "feasible": feasible,
            "values": [float(v) for v in x_vec.tolist()],
            "status": ("baseline outside bounds" if not eligible else
                       "feasible" if feasible else "infeasible"),
        }
        history.append(entry)
        evaluated[tuple(x_vec)] = (entry, loss, violations)
        record = {
            "entry": entry,
            "x": x_vec.copy(),
            "metrics": dict(metrics),
            "case_results": case_results,
            "components": components_used,
            "base_coords": (
                [pts.copy() for pts in unmorphed_coords]
                if unmorphed_coords is not None
                else None
            ),
            "shape_change": (
                np.concatenate(shape_change_parts)
                if shape_change_parts is not None and len(shape_change_parts) > 0
                else None
            ),
        }
        if eval_num == 0:
            baseline_record = record
        if not eligible:
            return loss, violations
        if feasible:
            if best_feasible is None or obj_raw < best_feasible["entry"]["objective"] * (1.0 - 1e-4):
                last_improvement_eval = eval_num
            if best_feasible is None or obj_raw < best_feasible["entry"]["objective"]:
                best_feasible = record
        elif best_feasible is None:
            if best_infeasible is None or (sum_v, obj_raw) < (
                best_infeasible["entry"]["violation"],
                best_infeasible["entry"]["objective"],
            ):
                last_improvement_eval = eval_num
                best_infeasible = record
        else:
            if best_infeasible is None or (sum_v, obj_raw) < (
                best_infeasible["entry"]["violation"],
                best_infeasible["entry"]["objective"],
            ):
                best_infeasible = record
        return loss, violations

    active_constraint_names = [
        name for name, limit in (("Stress", stress_limit), ("Displacement", disp_limit), ("Mass", mass_limit))
        if limit > 0.0
    ]
    if check_interfaces:
        active_constraint_names.append("Bonded interfaces")
    active_constraint_names.extend(
        f"{i}. {row['response']} · {row.get('case') or 'all cases'} · {row.get('scope') or 'whole model'}"
        for i, row in enumerate(response_limits, start=1)
    )
    _record_candidate(
        0,
        baseline_values,
        base_metrics,
        base_violations,
        base_case_results,
        base_components,
        [np.zeros(pts.shape[0], dtype=float) for pts in base_coords] if not has_cad_vars else None,
        unmorphed_coords=base_coords if has_morph_vars else None,
    )

    # Cached template dict when parametric CAD rebuilds are needed
    base_study_dict = study.to_dict() if has_cad_vars else None
    eval_counter = 0

    def _evaluate_candidate(x_vec: np.ndarray) -> tuple[float, list[float]]:
        previous = evaluated.get(tuple(x_vec))
        if previous is not None:
            entry, loss, violations = previous
            history.append({**entry, "eval": eval_counter, "reused_evaluation": entry["eval"]})
            return loss, violations

        # Build candidate meshes (either via parametric CAD rebuild or fast mesh morphing)
        unmorphed_used: list[np.ndarray] | None = None
        cand_resolved = None
        if has_cad_vars:
            cad_vals = [float(x_vec[i]) for i in cad_indices]
            cad_vars_list = [active_vars[i] for i in cad_indices]
            cand_study = Study.from_dict(base_study_dict, study.project_dir)
            _apply_cad_param_values(cand_study, cad_vars_list, cad_vals)
            cand_cache = cache.fork()
            cand_components, cand_supports, cand_cases, cand_p2c = _build_fea_baseline(
                cand_study, cand_cache, None, cancel_callback
            )
            shape_deltas = None
            if has_morph_vars:
                cand_coords = [mesh_points_nx3(c["mesh"]) for c in cand_components]
                unmorphed_used = cand_coords
                cand_surfs = [extract_surface_info(c["mesh"]) for c in cand_components]
                cand_res_supp = _pre_resolve_conditions(cand_components, cand_supports, is_load=False)
                cand_res_cases = [
                    (cn, _pre_resolve_conditions(cand_components, cl, is_load=True))
                    for cn, cl in cand_cases
                ]
                cand_frozen = _fixed_morph_nodes(
                    cand_coords, cand_res_supp, cand_res_cases,
                    freeze_supports=freeze_supports, freeze_loads=freeze_loads,
                )
                morph_vars_list = [dict(active_vars[i]) for i in morph_indices]
                _attach_region_faces(morph_vars_list, cand_components, cand_p2c)
                morph_vals = [float(x_vec[i]) for i in morph_indices]
                cand_bases = {}
                for m_pos, var in enumerate(morph_vars_list):
                    if var["kind"] == "free_shape":
                        ti = _resolve_target_component_index(var, cand_components, cand_p2c)
                        mode = int(var.get("mode_index", 0) or 0)
                        # The rebuilt part has a new mesh: carry the baseline stress over by
                        # nearest node so the stress-guided mode keeps its meaning.
                        mapped_stress = None
                        if mode == 0 and ti < len(per_comp_stress) and per_comp_stress[ti] is not None:
                            _, nearest = cKDTree(base_coords[ti]).query(cand_coords[ti], workers=1)
                            mapped_stress = per_comp_stress[ti][nearest]
                        cand_bases[m_pos] = build_free_shape_mode_field(
                            cand_coords, cand_surfs, ti,
                            mode_index=mode,
                            baseline_stress=mapped_stress,
                            target_stress_mpa=stress_limit,
                            blend_radius_mm=float(var.get("blend_radius_mm") or 0.0),
                            symmetry_plane=symmetry_plane,
                            coupled=bool(var.get("coupled", False)),
                            frozen_masks=cand_frozen,
                        )
                morphed_comps, shape_deltas, _q = _morph_components(
                    cand_components, cand_coords, cand_surfs, morph_vars_list, morph_vals,
                    cand_p2c, cand_frozen, cand_bases, symmetry_plane, min_jacobian,
                    _protected_motion_weights(cand_study, cand_components, cand_p2c),
                )
                if morphed_comps is None:
                    raise _MorphRejected("Morphed mesh failed Jacobian quality check.")
                if len(cand_coords) > 1:
                    problem = _interface_violation(
                        cand_coords, [mesh_points_nx3(c["mesh"]) for c in morphed_comps],
                        cand_surfs, _find_interfaces(
                            cand_coords, cand_surfs, float(settings.get_property("connection_tolerance_mm") or 0.0),
                        ),
                    )
                    if problem:
                        raise _MorphRejected(f"Morphed assembly rejected: {problem}.")
                cand_components = morphed_comps
                cand_supports = _rebind_records(cand_res_supp, cand_components)
                cand_cases = [(cn, _rebind_records(rls, cand_components)) for cn, rls in cand_res_cases]
                cand_resolved = (cand_res_supp, cand_res_cases)
            elif stress_exclusion > 0.0:
                cand_resolved = (
                    _pre_resolve_conditions(cand_components, cand_supports, is_load=False),
                    [(cn, _pre_resolve_conditions(cand_components, cl, is_load=True)) for cn, cl in cand_cases],
                )
        else:
            morph_vars_list = [active_vars[i] for i in morph_indices]
            morph_vals = [float(x_vec[i]) for i in morph_indices]
            morphed_comps, shape_deltas, _q = _morph_components(
                base_components,
                base_coords,
                base_surfaces,
                morph_vars_list,
                morph_vals,
                part_to_comp,
                frozen_masks,
                free_shape_bases,
                symmetry_plane,
                min_jacobian,
                protected_weights,
            )
            if morphed_comps is None:
                raise _MorphRejected("Morphed mesh failed Jacobian quality check.")
            if interfaces:
                problem = _interface_violation(
                    base_coords, [mesh_points_nx3(c["mesh"]) for c in morphed_comps],
                    base_surfaces, interfaces,
                )
                if problem:
                    raise _MorphRejected(f"Morphed assembly rejected: {problem}.")
            cand_components = morphed_comps
            unmorphed_used = base_coords
            cand_supports = _rebind_records(resolved_supports, cand_components)
            cand_cases = [
                (cn, _rebind_records(rls, cand_components)) for cn, rls in resolved_cases
            ]
            cand_resolved = (resolved_supports, resolved_cases)

        case_results, metrics, _worst = _solve_all_cases(
            cand_components, cand_supports, cand_cases, fea_proxy, cancel_callback, stress_metric, eval_counter,
            study.selection_sets, response_limits,
            _exclusion(cand_components, *cand_resolved) if cand_resolved is not None else None,
        )
        violations = violations_for(metrics, case_results)
        return _record_candidate(
            eval_counter,
            x_vec,
            metrics,
            violations,
            case_results,
            cand_components,
            shape_deltas,
            unmorphed_coords=unmorphed_used,
        )

    optimizer_label = _METHOD_LABELS[optimizer_name]

    def _evaluate_physical(x_vec: np.ndarray) -> tuple[float, list[float], np.ndarray]:
        """Evaluate *x_vec*; return its loss, violations and the design actually analysed.

        A step the mesh cannot take is pulled back toward the baseline design and the pulled-back
        design is analysed instead. Rejection happens before the FEA solve, so retries are cheap.
        The caller must not credit the asked design with the repaired design's result.
        """
        nonlocal eval_counter
        _check_cancel(cancel_callback)
        eval_counter += 1
        cur_best = best_feasible or best_infeasible
        best_tag = ""
        if cur_best is not None:
            bm = cur_best["metrics"]
            feas_txt = "feasible" if cur_best["entry"]["feasible"] else "not yet feasible"
            best_tag = f" · Best: {bm['mass_kg']:.3g} kg, {bm['metric_stress_mpa']:.1f} MPa ({feas_txt})"
        _stage(
            progress_callback,
            f"{optimizer_label} · Trial {eval_counter}/{budget}{best_tag}",
            eval_counter,
            budget,
        )
        x_try = x_vec.copy()
        for attempt in range(_REPAIR_STEPS + 1):
            try:
                loss, violations = _evaluate_candidate(x_try)
            except _MorphRejected:
                if attempt == _REPAIR_STEPS:
                    raise
                x_try = baseline_values + 0.5 * (x_try - baseline_values)
                for index, values in size_choices.items():
                    x_try[index] = values[np.argmin(np.abs(values - x_try[index]))]
                continue
            if attempt:
                history[-1]["repaired_from"] = [float(v) for v in x_vec.tolist()]
            return loss, violations, x_try
        raise AssertionError("unreachable")

    def _record_rejection(x_val: np.ndarray, exc: Exception) -> None:
        history.append({
            "eval": eval_counter,
            "mass_kg": None,
            "peak_stress_mpa": None,
            "metric_stress_mpa": None,
            "peak_displacement_mm": None,
            "compliance": None,
            "min_safety_factor": None,
            "objective": None,
            "violation": None,
            "feasible": False,
            "values": [float(v) for v in x_val.tolist()],
            "status": f"rejected: {exc}",
        })

    def _stalled() -> bool:
        return stall_limit > 0 and eval_counter - last_improvement_eval >= stall_limit

    # 2. Run the optimizer in normalized [0, 1] coordinates
    u0 = (x0 - lower) / span
    baseline_u = (baseline_values - lower) / span
    dim = int(u0.size)
    stop_reason = "Evaluation budget used"
    fallback_note = ""

    if optimizer_name == "RBF Surrogate":
        from .shape_surrogate import SurrogateSample, rbf_constrained_search

        # Last margin: mesh validity of the asked design (+0.5 when it meshed as asked,
        # below -0.5 when it had to be pulled back toward the baseline or was rejected).
        n_margins = len(active_constraint_names) + 1
        known: dict[tuple[float, ...], tuple[float, np.ndarray]] = {}
        samples: list[SurrogateSample] = []

        def _key(u: np.ndarray) -> tuple[float, ...]:
            return tuple(np.round(np.clip(np.asarray(u, dtype=float), 0.0, 1.0), 12).tolist())

        def _margins(entry: Mapping[str, Any], mesh_margin: float) -> np.ndarray:
            return np.array([*entry["constraint_margins"].values(), mesh_margin], dtype=float)

        if baseline_in_bounds and baseline_record is not None:
            entry = baseline_record["entry"]
            known[_key(baseline_u)] = (float(entry["objective"]) / base_obj, _margins(entry, 0.5))
            samples.append(SurrogateSample(np.array(_key(baseline_u)), *known[_key(baseline_u)]))

        def _analyse(u: np.ndarray) -> list[SurrogateSample]:
            key = _key(u)
            u_key = np.array(key)
            if key in known:
                return [SurrogateSample(u_key, *known[key])]
            x_val = lower + u_key * span
            try:
                _loss, _violations, x_used = _evaluate_physical(x_val)
            except StudyCancelled:
                raise
            except Exception as exc:
                logger.debug("Shape/Size candidate rejected at %s: %s", x_val, exc)
                _record_rejection(x_val, exc)
                unknown = np.full(n_margins, np.nan)
                unknown[-1] = -1.0
                worst = max((value[0] for value in known.values()), default=1.0)
                known[key] = (worst + 1.0, np.where(np.isnan(unknown), -1.0, unknown))
                return [SurrogateSample(u_key, None, unknown)]
            entry = history[-1]
            objective = float(entry["objective"]) / base_obj
            if np.allclose(x_used, x_val, rtol=0.0, atol=1e-12):
                known[key] = (objective, _margins(entry, 0.5))
                return [SurrogateSample(u_key, *known[key])]
            # The asked design could not be meshed; the pulled-back design was analysed.
            pulled_back = float(np.linalg.norm((x_val - x_used) / span))
            u_used = np.clip((x_used - lower) / span, 0.0, 1.0)
            known[_key(u_used)] = (objective, _margins(entry, 0.5))
            known[key] = (objective, _margins(entry, -0.5 - pulled_back))
            asked = np.full(n_margins, np.nan)
            asked[-1] = -0.5 - pulled_back
            return [SurrogateSample(u_key, None, asked), SurrogateSample(u_used, *known[_key(u_used)])]

        def _stall_reason() -> str | None:
            return f"No improvement in {stall_limit} trials" if _stalled() else None

        stop_reason = rbf_constrained_search(
            _analyse, samples, dim, budget - eval_counter,
            n_initial=max(dim + 1, min(2 * (dim + 1), budget // 3)),
            seed=seed_val if seed_val > 0 else 42,
            stop_reason=_stall_reason,
        )
        used_optimizer = optimizer_name
    else:
        u_init = np.full(dim, 0.5, dtype=float)
        opt_names = [optimizer_name]

        # Space-filling start: the centre, a stiff corner (all variables at 85 % of their range,
        # which finds a feasible design quickly when the baseline is overstressed) and a Latin
        # hypercube sample across [0.1, 0.9].
        warm_suggestions: list[np.ndarray] = []
        if budget >= 4:
            warm_suggestions.append(np.full(dim, 0.5, dtype=float))
            warm_suggestions.append(np.full(dim, 0.85, dtype=float))
            if budget >= 8:
                from scipy.stats import qmc

                n_lhs = min(max(dim, 2), max(2, budget // 4))
                sampler = qmc.LatinHypercube(d=dim, rng=seed_val if seed_val > 0 else 42)
                for point in sampler.random(n_lhs):
                    warm_suggestions.append(0.1 + 0.8 * point)

        def _tell(optimizer, candidate, loss, violations):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if violations:
                    optimizer.tell(candidate, float(loss), [float(v) for v in violations])
                else:
                    optimizer.tell(candidate, float(loss))

        base_loss = (
            1.0
            if not base_violations or max(base_violations) <= 1e-6
            else (10.0 + 100.0 * float(sum(base_violations)) + 0.05)
        )
        remaining = max(1, budget)
        used_optimizer = optimizer_name
        for attempt_name in opt_names:
            used_optimizer = attempt_name
            parametrization = ng.p.Array(init=u_init.copy())
            parametrization.set_mutation(sigma=0.3)
            parametrization.set_bounds(0.0, 1.0)
            if seed_val > 0:
                parametrization.random_state.seed(seed_val)
            opt_cls = ng.optimizers.registry[attempt_name]
            optimizer = opt_cls(parametrization=parametrization, budget=remaining, num_workers=1)
            # Inform Nevergrad of the already-evaluated baseline and queue space-filling seeds.
            if baseline_in_bounds:
                base_cand = optimizer.parametrization.spawn_child(new_value=baseline_u.copy())
                try:
                    _tell(optimizer, base_cand, base_loss, base_violations)
                except TellNotAskedNotSupportedError:
                    optimizer.suggest(baseline_u.copy())
            if eval_counter == 0:
                for u_seed in warm_suggestions:
                    if float(np.linalg.norm(u_seed - baseline_u)) > 1e-3:
                        try:
                            optimizer.suggest(u_seed)
                        except Exception:
                            break
                if not np.allclose(u0, baseline_u):
                    optimizer.suggest(u0.copy())
            try:
                while eval_counter < budget:
                    _check_cancel(cancel_callback)
                    if _stalled():
                        stop_reason = f"No improvement in {stall_limit} trials"
                        break
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        candidate = optimizer.ask()
                    u_val = np.clip(np.asarray(candidate.value, dtype=float), 0.0, 1.0)
                    x_val = lower + u_val * span
                    for index, values in size_choices.items():
                        x_val[index] = values[np.argmin(np.abs(values - x_val[index]))]
                    try:
                        loss, violations, x_used = _evaluate_physical(x_val)
                    except StudyCancelled:
                        raise
                    except Exception as exc:
                        err_text = str(exc)
                        if "0-dimensional arrays" in err_text or "size-1 arrays" in err_text:
                            raise
                        logger.debug("Shape/Size candidate rejected at %s: %s", x_val, exc)
                        _record_rejection(x_val, exc)
                        _tell(optimizer, candidate, _REJECTED_LOSS, [10.0] * len(active_constraint_names))
                        continue
                    if np.allclose(x_used, x_val, rtol=0.0, atol=1e-12):
                        _tell(optimizer, candidate, loss, violations)
                        continue
                    # The asked design cannot be meshed: report it as rejected, and report the
                    # pulled-back design under its own coordinates when the optimizer allows it.
                    _tell(optimizer, candidate, _REJECTED_LOSS, [10.0] * len(active_constraint_names))
                    try:
                        child = optimizer.parametrization.spawn_child(
                            new_value=np.clip((x_used - lower) / span, 0.0, 1.0)
                        )
                        _tell(optimizer, child, loss, violations)
                    except TellNotAskedNotSupportedError:
                        pass
                break
            except StudyCancelled:
                raise
            except Exception as exc:
                err_text = str(exc)
                if attempt_name != "TwoPointsDE" and (
                    "0-dimensional arrays" in err_text or "size-1 arrays" in err_text
                ):
                    logger.warning("Nevergrad %s hit metamodel edge case; continuing with TwoPointsDE.", attempt_name)
                    fallback_note = f"{attempt_name} failed after {eval_counter} trials; TwoPointsDE finished the run."
                    remaining = max(1, budget - eval_counter)
                    continue
                raise

    # 3. Assemble final StudyResult using the winning feasible (or lowest-violation) design
    winner = best_feasible or best_infeasible or baseline_record
    assert winner is not None
    opt_metrics = winner["metrics"]
    feasible = bool(winner["entry"]["feasible"])
    opt_x = winner["x"]

    def _pct_change(old: float, new: float) -> float:
        return 100.0 * (new - old) / old if abs(old) > 1e-12 else 0.0

    best_vars_summary = []
    for index, (var, init_v, opt_v) in enumerate(zip(active_vars, x0.tolist(), opt_x.tolist())):
        best_vars_summary.append({
            "name": var["name"],
            "kind": var["kind"],
            "part": var["part"],
            "parameter": var.get("parameter", ""),
            "initial": float(init_v),
            "optimal": float(opt_v),
            "min": float(var["min"]),
            "max": float(var["max"]),
            "searched_min": float(lower[index]),
            "searched_max": float(upper[index]),
            "limited_by_mesh": index in limited_bounds,
            "unit": variable_unit(var),
            "allowed_values": size_choices[index].tolist() if index in size_choices else [],
        })

    valid_evals = sum(1 for h in history[1:] if h["status"] in {"feasible", "infeasible"})
    feasible_evals = sum(1 for h in history[1:] if h["feasible"])
    baseline_retained = bool(np.allclose(opt_x, baseline_values, atol=1e-12, rtol=0.0))
    if not valid_evals:
        status = "No valid trials · Baseline retained"
    elif baseline_retained:
        status = "Baseline retained" if feasible else "Baseline retained · Constraint not met"
    else:
        status = "Feasible candidate" if feasible else "Constraint not met"

    shape_opt_report = {
        "feasible": feasible,
        "status": status,
        "baseline_retained": baseline_retained,
        "baseline_in_bounds": baseline_in_bounds,
        "selected_evaluation": winner["entry"]["eval"],
        "optimizer": _METHOD_LABELS.get(used_optimizer, used_optimizer),
        "stop_reason": stop_reason,
        "optimizer_note": fallback_note,
        "notes": [
            note for note in (
                fallback_note,
                *(
                    f"{active_vars[i]['name']}: searched {lo:.3g} to {hi:.3g} "
                    f"{variable_unit(active_vars[i])} instead of {active_vars[i]['min']:.3g} to "
                    f"{active_vars[i]['max']:.3g}, because larger amplitudes push elements "
                    f"below the mesh quality limit ({min_jacobian:g})."
                    for i, (lo, hi) in limited_bounds.items()
                ),
            ) if note
        ],
        "budget": budget,
        "evaluations": len(history) - 1,
        "valid_evaluations": valid_evals,
        "feasible_evaluations": feasible_evals,
        "objective": objective_name,
        "stress_limit_mpa": stress_requirement,
        "stress_design_limit_mpa": stress_limit,
        "stress_design_margin_pct": design_margin_pct,
        "stress_metric": stress_metric,
        "stress_exclusion_mm": stress_exclusion,
        "displacement_limit_mm": disp_limit,
        "mass_limit_kg": mass_limit,
        "response_limits": response_limits,
        "baseline": dict(base_metrics),
        "optimized": dict(opt_metrics),
        "mass_change_pct": _pct_change(base_metrics["mass_kg"], opt_metrics["mass_kg"]),
        "stress_change_pct": _pct_change(
            base_metrics["metric_stress_mpa"], opt_metrics["metric_stress_mpa"]
        ),
        "displacement_change_pct": _pct_change(
            base_metrics["peak_displacement_mm"], opt_metrics["peak_displacement_mm"]
        ),
        "best_variables": best_vars_summary,
        "history": history,
        "constraint_violations": winner["entry"]["constraint_violations"],
        "untied_nodes_by_case": winner["entry"]["untied_nodes_by_case"],
        "missing_bonds_by_case": winner["entry"]["missing_bonds_by_case"],
        "bonded_pairs": {name: sorted(pairs) for name, pairs in expected_bonds.items() if pairs},
        "verification": {"status": "Pending"},
        "has_parametric_variables": has_cad_vars,
        "has_morphed_meshes": has_morph_vars,
        "morphed_component_meshes": [
            {
                "name": c["name"],
                "mesh": c["mesh"],
                "base_points": (
                    winner["base_coords"][i]
                    if winner.get("base_coords") is not None and i < len(winner["base_coords"])
                    else None
                ),
            }
            for i, c in enumerate(winner["components"])
        ],
    }

    result = StudyResult(study.kind)
    for cname, payload in winner["case_results"].items():
        enriched = dict(payload)
        enriched["shape_opt"] = shape_opt_report
        enriched["_baseline_contour"] = {
            key: base_case_results[cname].get(key)
            for key in ("mesh", "stress", "displacement", "stress_location")
        }
        if winner["shape_change"] is not None:
            enriched["shape_change_mm"] = winner["shape_change"]
        if not valid_evals or not feasible:
            enriched["warnings"] = [
                *(payload.get("warnings") or []),
                "All trials were rejected. Review their reasons in Detailed Results." if not valid_evals
                else f"No candidate met every constraint within {budget} trials.",
            ]
        result.results[cname] = enriched
    _stage(
        progress_callback,
        f"{status} · {opt_metrics['mass_kg']:.3g} kg, {opt_metrics['metric_stress_mpa']:.1f} MPa",
        budget,
        budget,
    )
    return result
