# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Shape & Size Optimization study settings and Meta Nevergrad solver engine.

Supports:
* **FreeCAD-free Shape & Size Optimization** directly on imported STEP/IGES/BREP
  or mesh files via C² smooth mesh morphing (Region Scale, Face Offset, FFD Box,
  and Stress-Guided Free-Shape modes), including coupled multi-body assemblies.
* **Parametric Size Optimization** on Box, Cylinder, CadQuery Script, and
  FreeCAD Part geometries (and shell thicknesses).
* **Meta Nevergrad** (MIT) gradient-free optimization with native constraint
  handling, progress streaming, clean cancellation, and Jacobian validation.
"""

from __future__ import annotations

import logging
import math
import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
)

from .geometry import cad_solid_names, cad_solids
from .settings import SettingsBlock, StudyError
from .shape_morphing import (
    AXES_OPTIONS,
    DIRECTION_OPTIONS,
    FFD_REGION_OPTIONS,
    SYMMETRY_OPTIONS,
    SurfaceInfo,
    build_free_shape_mode_field,
    extract_surface_info,
    mesh_points_nx3,
    morph_face_offset,
    morph_ffd_axis,
    morph_region_scale,
    validate_and_repair_morphed_mesh,
)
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
SHAPE_OPT_OPTIMIZERS = (
    "NGOpt",
    "CMA",
    "TwoPointsDE",
    "Powell",
    "Cobyla",
    "PSO",
)
VARIABLE_KINDS = (
    "cad_param",
    "region_scale",
    "face_offset",
    "free_shape",
    "ffd_axis",
)
VARIABLE_KIND_LABELS = {
    "cad_param": "CAD Dimension",
    "region_scale": "Cross-Section Scale",
    "face_offset": "Wall Thickness / Face Offset",
    "free_shape": "Auto Stress Reshape / Free-Shape",
    "ffd_axis": "Contour Bulge / Taper (FFD)",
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
            name = f"{part} FFD {region} ({ax})" if part else f"FFD {region} ({ax})"
        else:
            mode_i = int(raw.get("mode_index", 0) or 0)
            tag = "Stress-Guided" if mode_i == 0 else f"Mode {mode_i}"
            name = f"{part} Free-Shape ({tag})" if part else f"Free-Shape ({tag})"

    axes = str(raw.get("axes") or ("YZ" if kind == "region_scale" else "X")).upper()
    if axes not in AXES_OPTIONS:
        axes = "YZ" if kind == "region_scale" else "X"
    direction = str(raw.get("direction") or "±X (Symmetric)")
    if direction not in DIRECTION_OPTIONS:
        direction = "±X (Symmetric)"
    ffd_region = str(raw.get("ffd_region") or "Top (+Z)")
    if ffd_region not in FFD_REGION_OPTIONS:
        ffd_region = "Top (+Z)"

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
        "blend_radius_mm": max(0.0, float(raw.get("blend_radius_mm", 0.0) or 0.0)),
        "mode_index": max(0, int(raw.get("mode_index", 0) or 0)),
        "coupled": bool(raw.get("coupled", kind == "region_scale")),
        "min": lo,
        "max": hi,
        "initial": init,
    }


def variable_unit(var: Mapping[str, Any]) -> str:
    kind = str(var.get("kind") or "")
    if kind == "region_scale":
        return "×"
    if kind in {"face_offset", "free_shape", "ffd_axis"}:
        return "mm"
    return ""


def auto_design_variables(study: Any) -> list[dict[str, Any]]:
    """Propose starter Shape Optimization or Size Optimization design variables for *study*."""
    variables: list[dict[str, Any]] = []
    if not getattr(study, "parts", None):
        return variables

    study_kind = str(getattr(study, "kind", "size_opt") or "size_opt")
    multi_part = len(study.parts) > 1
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
            # FreeCAD-free raw CAD File / Mesh File sizing variables.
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
    """Settings for Meta Nevergrad Shape & Size Optimization backed by CalculiX FEA."""

    KIND = "shape_opt"
    TITLE = "Optimization"

    def declare(self) -> None:
        # Goal & constraints
        self.create_property("objective", "Minimize Mass", widget_type="combo", items=SHAPE_OPT_OBJECTIVES)
        self.create_property("stress_limit_mpa", 0.0, widget_type="float")
        self.create_property("stress_metric", "Peak Nodal", widget_type="combo", items=SHAPE_OPT_STRESS_METRICS)
        self.create_property("displacement_limit_mm", 0.0, widget_type="float")
        self.create_property("mass_limit_kg", 0.0, widget_type="float")
        # Meta Nevergrad optimizer controls
        self.create_property("optimizer_name", "NGOpt", widget_type="combo", items=SHAPE_OPT_OPTIMIZERS)
        self.create_property("budget", 24, widget_type="int")
        self.create_property("seed", 42, widget_type="int")
        # Morphing / BC protection
        self.create_property("freeze_supports", True, widget_type="bool")
        self.create_property("freeze_loads", True, widget_type="bool")
        self.create_property("symmetry_plane", "None", widget_type="combo", items=SYMMETRY_OPTIONS)
        self.create_property("mesh_quality_min_jacobian", 0.05, widget_type="float")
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


def _compute_stress_metric(payload: Mapping[str, Any], metric_name: str) -> tuple[float, float]:
    """Return ``(metric_stress_mpa, peak_nodal_stress_mpa)`` from a CalculiX result payload."""
    peak = float(payload.get("peak_stress_nodal", payload.get("max_stress_gauss", 0.0)) or 0.0)
    stress_arr = payload.get("stress")
    if stress_arr is None:
        return peak, peak
    vals = np.asarray(stress_arr, dtype=float).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return peak, peak
    peak = max(peak, float(np.max(vals)))
    key = str(metric_name or "Peak Nodal")
    if key.startswith("P99.5"):
        return float(np.percentile(vals, 99.5)), peak
    if key.startswith("P99"):
        return float(np.percentile(vals, 99.0)), peak
    return peak, peak


def _extract_metrics(payload: Mapping[str, Any], stress_metric: str) -> dict[str, float]:
    metric_stress, peak_stress = _compute_stress_metric(payload, stress_metric)
    mass_tonne = float(payload.get("mass", 0.0) or 0.0)
    mass_kg = mass_tonne * 1000.0
    peak_disp = float(payload.get("peak_displacement", 0.0) or 0.0)
    compliance = float(payload.get("compliance", payload.get("strain_energy", 0.0)) or 0.0)
    min_fos = payload.get("minimum_yield_safety_factor", payload.get("min_safety_factor"))
    return {
        "mass_kg": mass_kg,
        "peak_stress_mpa": peak_stress,
        "metric_stress_mpa": metric_stress,
        "peak_displacement_mm": peak_disp,
        "compliance": compliance,
        "min_safety_factor": float(min_fos) if min_fos is not None else 0.0,
    }


def _objective_value(metrics: Mapping[str, float], objective: str) -> float:
    key = str(objective or "Minimize Mass")
    if key == "Minimize Peak Stress":
        return float(metrics["metric_stress_mpa"])
    if key == "Minimize Compliance":
        return float(metrics["compliance"])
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
        resolved.append((comp_idx, dict(rec), np.asarray(node_ids, dtype=int)))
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
        rec["mesh"] = morphed_components[comp_idx]["mesh"]
        rec["part"] = morphed_components[comp_idx]["name"]
        for stale_key in ("geometries", "entities", "faces", "geometry", "entity", "face", "condition"):
            rec.pop(stale_key, None)
        rec["geometries"] = [{"mesh_selection": True, "node_ids": node_ids.tolist()}]
        out.append(rec)
    return out


def _apply_cad_param_values(study: Any, cad_vars: Sequence[dict[str, Any]], values: Sequence[float]) -> None:
    """Apply parametric CAD variable values onto a cloned *study* in place."""
    for var, val in zip(cad_vars, values):
        part_name = str(var.get("part") or "")
        param = str(var.get("parameter") or "")
        if not param:
            continue
        part = study.part(part_name) if part_name else study.part()
        src = part.geometry.source
        if src in {"CadQuery Script", "FreeCAD Part"}:
            part.geometry.set_parameter(param, float(val))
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


def _solve_all_cases(
    components: list[dict[str, Any]],
    supports: list[dict[str, Any]],
    case_payloads: Sequence[tuple[str, list[dict[str, Any]]]],
    fea_proxy: FEASolverSettings,
    cancel_callback: CancelCallback | None,
    stress_metric: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, float], str]:
    """Solve every active load case and return ``(case_results, worst_metrics, worst_case_name)``."""
    case_results: dict[str, dict[str, Any]] = {}
    worst_metrics: dict[str, float] | None = None
    worst_case = ""
    for cname, cloads in case_payloads:
        payload = run_static(components, supports, cloads, fea_proxy, cancel_callback, "pylcss_shape_opt")
        payload["load_case"] = cname
        case_results[cname] = payload
        m = _extract_metrics(payload, stress_metric)
        if worst_metrics is None:
            worst_metrics = dict(m)
            worst_case = cname
        else:
            if m["metric_stress_mpa"] > worst_metrics["metric_stress_mpa"]:
                worst_metrics["metric_stress_mpa"] = m["metric_stress_mpa"]
                worst_case = cname
            worst_metrics["peak_stress_mpa"] = max(worst_metrics["peak_stress_mpa"], m["peak_stress_mpa"])
            worst_metrics["peak_displacement_mm"] = max(worst_metrics["peak_displacement_mm"], m["peak_displacement_mm"])
            worst_metrics["compliance"] = max(worst_metrics["compliance"], m["compliance"])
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
    else:
        coords, surfs, frozen = list(base_coords), list(surfaces), list(frozen_masks)
    target = 0 if len(group) > 1 else group[0]
    blend = float(var.get("blend_radius_mm") or 0.0)

    if kind == "region_scale":
        du = morph_region_scale(
            coords, surfs, target, val,
            axes=str(var.get("axes") or "YZ"),
            region_filter=str(var.get("region_filter") or ""),
            blend_radius_mm=blend,
            coupled=bool(var.get("coupled", True)),
            frozen_masks=frozen,
            freeze_untargeted_bc=False,
        )
    elif kind == "face_offset":
        du = morph_face_offset(
            coords, surfs, target, val,
            direction=str(var.get("direction") or "±X (Symmetric)"),
            region_filter=str(var.get("region_filter") or ""),
            blend_radius_mm=blend,
            coupled=bool(var.get("coupled", False)),
            frozen_masks=frozen,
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


def _penetration_depth(points: np.ndarray, coords: np.ndarray, surface: SurfaceInfo) -> np.ndarray:
    """Depth of *points* inside the body bounded by *surface* (<= 0 outside)."""
    import trimesh
    from trimesh.proximity import signed_distance

    skin = trimesh.Trimesh(vertices=coords, faces=surface.triangles, process=False)
    return np.asarray(signed_distance(skin, points), dtype=float)


def _find_interfaces(
    coords: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    connection_tol_mm: float,
) -> list[tuple[int, int, np.ndarray, float]]:
    """Find touching body pairs as ``(i, j, nodes_on_i, allowed_penetration_mm)``."""
    found: list[tuple[int, int, np.ndarray, float]] = []
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            tol = max(connection_tol_mm, 0.02 * min(surfaces[i].diag, surfaces[j].diag), 0.5)
            si = surfaces[i].surface_nodes
            gap = np.abs(_penetration_depth(coords[i][si], coords[j], surfaces[j]))
            touching = gap <= tol
            if np.count_nonzero(touching) >= 3:
                found.append((i, j, si[touching], max(0.5 * tol, 0.25)))
    return found


def _interface_violation(
    coords: Sequence[np.ndarray],
    surfaces: Sequence[SurfaceInfo],
    interfaces: Sequence[tuple[int, int, np.ndarray, float]],
) -> str | None:
    """Describe the first pair of touching bodies that interpenetrate after morphing."""
    for i, j, nodes, allowed in interfaces:
        depth = float(np.max(_penetration_depth(coords[i][nodes], coords[j], surfaces[j])))
        if depth > allowed:
            return f"bodies {i + 1} and {j + 1} overlap by {depth:.2f} mm"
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
    for comp, base_pts, du in zip(base_components, base_coords, total_du):
        candidate_pts = base_pts + du
        morphed_mesh, q, n_bad = validate_and_repair_morphed_mesh(
            comp["mesh"], candidate_pts, min_jacobian=min_jacobian
        )
        if morphed_mesh is None or n_bad > 0:
            return None, None, q
        worst_q = min(worst_q, q)
        new_comp = dict(comp)
        new_comp["mesh"] = morphed_mesh
        morphed_components.append(new_comp)
        morphed_deltas.append(np.linalg.norm(mesh_points_nx3(morphed_mesh) - base_pts, axis=1))
    return morphed_components, morphed_deltas, worst_q


def run_shape_optimization(
    study: Any,
    cache: Any,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> Any:
    """Run Meta Nevergrad Shape & Size Optimization and return a ``StudyResult``."""
    try:
        import nevergrad as ng
    except ImportError as exc:
        raise StudyError(
            "Nevergrad is required for Shape & Size Optimization (pip install nevergrad)."
        ) from exc

    from .model import Study
    from .runner import GeometryCache, StudyCancelled, StudyResult, _check_cancel, _stage

    settings: ShapeOptSolverSettings = study.solver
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

    objective_name = str(settings.get_property("objective") or "Minimize Mass")
    stress_limit = max(0.0, float(settings.get_property("stress_limit_mpa") or 0.0))
    stress_metric = str(settings.get_property("stress_metric") or "Peak Nodal")
    disp_limit = max(0.0, float(settings.get_property("displacement_limit_mm") or 0.0))
    mass_limit = max(0.0, float(settings.get_property("mass_limit_kg") or 0.0))
    optimizer_name = str(settings.get_property("optimizer_name") or "NGOpt")
    budget = max(2, int(settings.get_property("budget") or 24))
    seed_val = int(settings.get_property("seed") or 0)
    freeze_supports = bool(settings.get_property("freeze_supports"))
    freeze_loads = bool(settings.get_property("freeze_loads"))
    symmetry_plane = str(settings.get_property("symmetry_plane") or "None")
    min_jacobian = max(1e-4, float(settings.get_property("mesh_quality_min_jacobian") or 0.05))
    fea_proxy = settings.fea_solver_proxy()

    cad_indices = [i for i, v in enumerate(active_vars) if v["kind"] == "cad_param"]
    morph_indices = [i for i, v in enumerate(active_vars) if v["kind"] in MORPH_VARIABLE_KINDS]
    has_cad_vars = bool(cad_indices)
    has_morph_vars = bool(morph_indices)

    lower = np.array([float(v["min"]) for v in active_vars], dtype=float)
    upper = np.array([float(v["max"]) for v in active_vars], dtype=float)
    x0 = np.clip(np.array([float(v["initial"]) for v in active_vars], dtype=float), lower, upper)
    span = np.maximum(upper - lower, 1e-12)

    # 1. Baseline build & FEA solve (Eval 0)
    _stage(progress_callback, "Evaluating baseline design (0/%d)" % budget, 0, budget)
    _check_cancel(cancel_callback)
    base_components, base_supports, base_cases, part_to_comp = _build_fea_baseline(
        study, cache, progress_callback, cancel_callback
    )
    base_case_results, base_metrics, base_worst_case = _solve_all_cases(
        base_components, base_supports, base_cases, fea_proxy, cancel_callback, stress_metric
    )
    base_obj = max(abs(_objective_value(base_metrics, objective_name)), 1e-9)

    # Precompute mesh-morphing structures when pure morphing is active (huge speedup: 1 mesh total!).
    base_coords = [mesh_points_nx3(c["mesh"]) for c in base_components]
    base_surfaces = [extract_surface_info(c["mesh"]) for c in base_components]
    resolved_supports = _pre_resolve_conditions(base_components, base_supports, is_load=False)
    resolved_cases = [
        (cname, _pre_resolve_conditions(base_components, cloads, is_load=True))
        for cname, cloads in base_cases
    ]

    frozen_masks = [np.zeros(pts.shape[0], dtype=bool) for pts in base_coords]
    if freeze_supports:
        for comp_idx, _rec, nids in resolved_supports:
            if comp_idx >= 0 and nids.size:
                frozen_masks[comp_idx][nids] = True
    if freeze_loads:
        for _cname, rloads in resolved_cases:
            for comp_idx, _rec, nids in rloads:
                if comp_idx >= 0 and nids.size:
                    frozen_masks[comp_idx][nids] = True

    # Precompute Free-Shape mode displacement fields (including Stress-Guided Mode 0 from baseline!).
    free_shape_bases: dict[int, list[np.ndarray]] = {}
    if has_morph_vars:
        base_primary = base_case_results[base_worst_case]
        full_stress = np.asarray(base_primary.get("stress", []), dtype=float).reshape(-1)
        per_comp_stress: list[np.ndarray | None] = []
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

    interfaces: list[tuple[int, int, np.ndarray, float]] = []
    if (
        has_morph_vars
        and len(base_components) > 1
        and str(settings.get_property("assembly_connection") or "") != "None (Disconnected)"
    ):
        interfaces = _find_interfaces(
            base_coords,
            base_surfaces,
            float(settings.get_property("connection_tolerance_mm") or 0.0),
        )

    history: list[dict[str, Any]] = []
    base_violations = _constraint_violations(
        base_metrics,
        stress_limit_mpa=stress_limit,
        displacement_limit_mm=disp_limit,
        mass_limit_kg=mass_limit,
    )

    best_feasible: dict[str, Any] | None = None
    best_infeasible: dict[str, Any] | None = None

    def _record_candidate(
        eval_num: int,
        x_vec: np.ndarray,
        metrics: dict[str, float],
        violations: list[float],
        case_results: dict[str, dict[str, Any]],
        components_used: list[dict[str, Any]],
        shape_change_parts: list[np.ndarray] | None,
        unmorphed_coords: list[np.ndarray] | None = None,
    ) -> tuple[float, list[float]]:
        nonlocal best_feasible, best_infeasible
        obj_raw = _objective_value(metrics, objective_name)
        norm_obj = obj_raw / base_obj
        max_v = max(violations) if violations else 0.0
        sum_v = float(sum(violations))
        feasible = max_v <= 1e-6
        # Guarantee every Nevergrad sub-optimizer (including Powell/Cobyla/CMA inside NGOpt)
        # strictly prioritizes satisfying constraints before minimizing the objective.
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
            "feasible": feasible,
            "values": [float(v) for v in x_vec.tolist()],
            "status": "feasible" if feasible else "infeasible",
        }
        history.append(entry)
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
        if feasible:
            if best_feasible is None or obj_raw < best_feasible["entry"]["objective"]:
                best_feasible = record
        else:
            if best_infeasible is None or (sum_v, obj_raw) < (
                best_infeasible["entry"]["violation"],
                best_infeasible["entry"]["objective"],
            ):
                best_infeasible = record
        return loss, violations

    _record_candidate(
        0,
        x0,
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

    def _evaluate_physical(x_vec: np.ndarray) -> tuple[float, list[float]]:
        nonlocal eval_counter
        _check_cancel(cancel_callback)
        eval_counter += 1
        cur_best = best_feasible or best_infeasible
        best_tag = ""
        if cur_best is not None:
            bm = cur_best["metrics"]
            feas_txt = "OK" if cur_best["entry"]["feasible"] else "searching"
            best_tag = f" · Best: {bm['mass_kg']:.3g} kg, {bm['metric_stress_mpa']:.1f} MPa ({feas_txt})"
        _stage(
            progress_callback,
            f"Nevergrad {optimizer_name} · Eval {eval_counter}/{budget}{best_tag}",
            eval_counter,
            budget,
        )

        # Build candidate meshes (either via parametric CAD rebuild or fast mesh morphing)
        unmorphed_used: list[np.ndarray] | None = None
        if has_cad_vars:
            cad_vals = [float(x_vec[i]) for i in cad_indices]
            cad_vars_list = [active_vars[i] for i in cad_indices]
            cand_study = Study.from_dict(base_study_dict, study.project_dir)
            _apply_cad_param_values(cand_study, cad_vars_list, cad_vals)
            cand_cache = GeometryCache()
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
                cand_frozen = [np.zeros(p.shape[0], dtype=bool) for p in cand_coords]
                if freeze_supports:
                    for ci, _r, nids in cand_res_supp:
                        if ci >= 0 and nids.size:
                            cand_frozen[ci][nids] = True
                if freeze_loads:
                    for _cn, rls in cand_res_cases:
                        for ci, _r, nids in rls:
                            if ci >= 0 and nids.size:
                                cand_frozen[ci][nids] = True
                morph_vars_list = [active_vars[i] for i in morph_indices]
                morph_vals = [float(x_vec[i]) for i in morph_indices]
                cand_bases = {}
                for m_pos, var in enumerate(morph_vars_list):
                    if var["kind"] == "free_shape":
                        ti = _resolve_target_component_index(var, cand_components, cand_p2c)
                        cand_bases[m_pos] = build_free_shape_mode_field(
                            cand_coords, cand_surfs, ti,
                            mode_index=max(1, int(var.get("mode_index", 1) or 1)),
                            blend_radius_mm=float(var.get("blend_radius_mm") or 0.0),
                            symmetry_plane=symmetry_plane,
                            coupled=bool(var.get("coupled", False)),
                            frozen_masks=cand_frozen,
                        )
                morphed_comps, shape_deltas, _q = _morph_components(
                    cand_components, cand_coords, cand_surfs, morph_vars_list, morph_vals,
                    cand_p2c, cand_frozen, cand_bases, symmetry_plane, min_jacobian,
                )
                if morphed_comps is None:
                    raise ValueError("Morphed mesh failed Jacobian quality check.")
                cand_components = morphed_comps
                cand_supports = _rebind_records(cand_res_supp, cand_components)
                cand_cases = [(cn, _rebind_records(rls, cand_components)) for cn, rls in cand_res_cases]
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
            )
            if morphed_comps is None:
                raise ValueError("Morphed mesh failed Jacobian quality check.")
            if interfaces:
                problem = _interface_violation(
                    [mesh_points_nx3(c["mesh"]) for c in morphed_comps], base_surfaces, interfaces
                )
                if problem:
                    raise ValueError(f"Morphed assembly rejected: {problem}.")
            cand_components = morphed_comps
            unmorphed_used = base_coords
            cand_supports = _rebind_records(resolved_supports, cand_components)
            cand_cases = [
                (cn, _rebind_records(rls, cand_components)) for cn, rls in resolved_cases
            ]

        case_results, metrics, _worst = _solve_all_cases(
            cand_components, cand_supports, cand_cases, fea_proxy, cancel_callback, stress_metric
        )
        violations = _constraint_violations(
            metrics,
            stress_limit_mpa=stress_limit,
            displacement_limit_mm=disp_limit,
            mass_limit_kg=mass_limit,
        )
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

    # 2. Run Meta Nevergrad optimization in normalized [0, 1] coordinates
    u0 = np.clip((x0 - lower) / span, 0.0, 1.0)
    dim = int(u0.size)
    u_init = np.full(dim, 0.5, dtype=float)
    opt_names = [optimizer_name]
    if optimizer_name != "TwoPointsDE":
        opt_names.append("TwoPointsDE")

    # Deterministic space-filling warm-start suggestions so low-budget 3D FEA runs
    # immediately sample the interior & upper-stiffness region instead of hugging u0=0.
    warm_suggestions: list[np.ndarray] = []
    if budget >= 4:
        warm_suggestions.append(np.full(dim, 0.5, dtype=float))
        warm_suggestions.append(np.full(dim, 0.85, dtype=float))
        if budget >= 8:
            rng = np.random.default_rng(seed_val if seed_val > 0 else 42)
            n_lhs = min(max(dim, 2), max(2, budget // 4))
            for k in range(n_lhs):
                # Stratified sampling across [0.1, 0.9]
                pt = (k + rng.uniform(0.15, 0.85, size=dim)) / n_lhs
                warm_suggestions.append(np.clip(0.1 + 0.8 * pt, 0.05, 0.95))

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
        opt_cls = ng.optimizers.registry.get(attempt_name, ng.optimizers.registry["NGOpt"])
        optimizer = opt_cls(parametrization=parametrization, budget=remaining, num_workers=1)
        # Inform Nevergrad of the already-evaluated baseline and queue space-filling seeds.
        try:
            base_cand = optimizer.parametrization.spawn_child(new_value=u0.copy())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if base_violations:
                    optimizer.tell(base_cand, float(base_loss), [float(v) for v in base_violations])
                else:
                    optimizer.tell(base_cand, float(base_loss))
        except Exception:
            pass
        if eval_counter == 0:
            for u_seed in warm_suggestions:
                if float(np.linalg.norm(u_seed - u0)) > 1e-3:
                    try:
                        optimizer.suggest(u_seed)
                    except Exception:
                        break
        try:
            while eval_counter < budget:
                _check_cancel(cancel_callback)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    candidate = optimizer.ask()
                u_val = np.clip(np.asarray(candidate.value, dtype=float), 0.0, 1.0)
                x_val = lower + u_val * span
                try:
                    loss, violations = _evaluate_physical(x_val)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        if violations:
                            optimizer.tell(candidate, float(loss), [float(v) for v in violations])
                        else:
                            optimizer.tell(candidate, float(loss))
                except StudyCancelled:
                    raise
                except Exception as exc:
                    err_text = str(exc)
                    if "0-dimensional arrays" in err_text or "size-1 arrays" in err_text:
                        raise
                    logger.debug("Shape/Size candidate rejected at %s: %s", x_val, exc)
                    history.append({
                        "eval": eval_counter,
                        "mass_kg": float("nan"),
                        "peak_stress_mpa": float("nan"),
                        "metric_stress_mpa": float("nan"),
                        "peak_displacement_mm": float("nan"),
                        "compliance": float("nan"),
                        "min_safety_factor": 0.0,
                        "objective": float("inf"),
                        "violation": 10.0,
                        "feasible": False,
                        "values": [float(v) for v in x_val.tolist()],
                        "status": f"rejected: {exc}",
                    })
                    n_con = (
                        int(stress_limit > 0.0)
                        + int(disp_limit > 0.0)
                        + int(mass_limit > 0.0)
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        if n_con > 0:
                            optimizer.tell(candidate, 1e6, [10.0] * n_con)
                        else:
                            optimizer.tell(candidate, 1e6)
            break
        except StudyCancelled:
            raise
        except Exception as exc:
            err_text = str(exc)
            if attempt_name != "TwoPointsDE" and (
                "0-dimensional arrays" in err_text or "size-1 arrays" in err_text
            ):
                logger.warning("Nevergrad %s hit metamodel edge case; continuing with TwoPointsDE.", attempt_name)
                remaining = max(1, budget - eval_counter)
                continue
            raise

    # 3. Assemble final StudyResult using the winning feasible (or lowest-violation) design
    winner = best_feasible or best_infeasible
    assert winner is not None
    opt_metrics = winner["metrics"]
    feasible = bool(winner["entry"]["feasible"])
    opt_x = winner["x"]

    def _pct_change(old: float, new: float) -> float:
        return 100.0 * (new - old) / old if abs(old) > 1e-12 else 0.0

    best_vars_summary = []
    for var, init_v, opt_v in zip(active_vars, x0.tolist(), opt_x.tolist()):
        best_vars_summary.append({
            "name": var["name"],
            "kind": var["kind"],
            "part": var["part"],
            "parameter": var.get("parameter", ""),
            "initial": float(init_v),
            "optimal": float(opt_v),
            "min": float(var["min"]),
            "max": float(var["max"]),
            "unit": variable_unit(var),
        })

    valid_evals = sum(1 for h in history if str(h.get("status", "")).startswith(("feasible", "infeasible")))
    feasible_evals = sum(1 for h in history if h.get("feasible"))

    shape_opt_report = {
        "feasible": feasible,
        "status": "Feasible" if feasible else "Constraint not met",
        "optimizer": f"Nevergrad ({used_optimizer})",
        "budget": budget,
        "evaluations": len(history) - 1,
        "valid_evaluations": valid_evals,
        "feasible_evaluations": feasible_evals,
        "objective": objective_name,
        "stress_limit_mpa": stress_limit,
        "stress_metric": stress_metric,
        "displacement_limit_mm": disp_limit,
        "mass_limit_kg": mass_limit,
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
        if winner["shape_change"] is not None:
            enriched["shape_change_mm"] = winner["shape_change"]
        if not feasible:
            enriched.setdefault("warnings", []).append(
                f"No design satisfied all constraints within {budget} evaluations; "
                "showing the lowest-violation design. Widen variable bounds or increase budget."
            )
        result.results[cname] = enriched
    if not feasible:
        result.warnings.append(
            f"No design satisfied all constraints within {budget} evaluations "
            f"(best stress {opt_metrics['metric_stress_mpa']:.1f} MPa vs limit {stress_limit:.1f} MPa)."
        )
    _stage(
        progress_callback,
        f"Optimization complete · {opt_metrics['mass_kg']:.3g} kg, {opt_metrics['metric_stress_mpa']:.1f} MPa",
        budget,
        budget,
    )
    return result
