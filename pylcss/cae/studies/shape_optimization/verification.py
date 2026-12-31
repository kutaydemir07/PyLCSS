# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Checks the exported STEP file with its own mesh and analysis."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .dimensions import optimized_study
from .surface import clone_mesh_with_points, mesh_points_nx3
from .responses import bonded_pairs, design_metrics, untied_nodes
from .settings import SHAPE_OPT_STRESS_METRICS
from .surface_distance import surface_deviation

logger = logging.getLogger(__name__)


def evaluate_export_verification(
    specification: Mapping[str, Any], case_results: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate the exported design against the same criteria on its independent mesh."""
    metric = str(specification.get("stress_metric"))
    if metric not in SHAPE_OPT_STRESS_METRICS:  # older files can name a percentile of the volume
        metric = "Peak Nodal"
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
        values = design_metrics(result, metric)
        measured = dict(zip(limits, (
            values["metric_stress_mpa"], values["peak_displacement_mm"], values["mass_kg"],
        )))
        for label, limit in limits.items():
            value = measured[label]
            if not math.isfinite(value) or (limit > 0.0 and value > limit * (1.0 + 1e-6)):
                unit = {"Stress": "MPa", "Displacement": "mm", "Mass": "kg"}[label]
                failures.append(f"{name}: {label.lower()} {value:.4g} {unit}, allowable {limit:.4g} {unit}.")
        lowest = float(specification.get("safety_factor_min") or 0.0)
        if lowest > 0.0 and (values["min_safety_factor"] or 0.0) < lowest * (1.0 - 1e-6):
            failures.append(f"{name}: safety factor {values['min_safety_factor'] or 0.0:.3g}, at least {lowest:.3g} needed.")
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
    for name, count in untied_nodes(case_results).items():
        failures.append(f"{name}: {count:,} untied secondary nodes.")
    for name, pairs in (specification.get("bonded_pairs") or {}).items():
        missing = {tuple(pair) for pair in pairs} - bonded_pairs(case_results.get(name, {}))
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
        # The verification is a static analysis.
        "not_checked": [name for key, name in (("frequency_min_hz", "Natural frequency"),
                                               ("buckling_factor_min", "Buckling load factor"))
                        if float(specification.get(key) or 0.0) > 0.0],
        "stress_metric": metric,
        "limits": limits,
        "faceted_parts": list(specification.get("faceted_parts") or []),
    }


_COLLECTIONS = {"Face": "faces", "Edge": "edges", "Vertex": "vertices"}


def _entities(shape: Any, entity: str) -> list[Any]:
    """All faces, edges or vertices of a CadQuery shape, in the order of their numbers."""
    return getattr(shape, _COLLECTIONS[entity])().vals()


def match_exported_entities(
    source_shape: Any,
    entity: str,
    numbers: Sequence[int],
    base_mesh: Any,
    morphed_points: np.ndarray,
    exported_shape: Any,
) -> tuple[list[int], float]:
    """Faces, edges or vertices of *exported_shape* that carry the source ones, and the worst gap.

    The analyzed mesh links the two: the mesh nodes of a source face, at their morphed
    positions, lie on the exported face. A faceted export is built from those very nodes,
    so a triangle belongs to the selection when all of its corners are selected nodes. A
    smooth export keeps one face per source face; each source face maps to the exported face
    its nodes lie closest to (median distance, which is returned as the gap).
    """
    from pylcss.cae.solver_backends.selection import nodes_matching_geometries

    source, exported = _entities(source_shape, entity), _entities(exported_shape, entity)
    faceted = len(exported_shape.faces().vals()) > 3 * max(len(source_shape.faces().vals()), 1)
    matched: set[int] = set()
    worst = 0.0
    corners = None
    for number in numbers:
        if not 0 <= int(number) < len(source):
            return [], float("inf")
        nodes = nodes_matching_geometries(
            base_mesh, [source[int(number)]], tolerance=0.02, cap_to_mesh_tolerance=False,
        )
        if not len(nodes):
            return [], float("inf")
        points = np.asarray(morphed_points, dtype=np.float64)[np.asarray(nodes, dtype=int)]
        if faceted:
            if corners is None:
                corners = [
                    [tuple(np.round((v.X, v.Y, v.Z), 5)) for v in candidate.Vertices()] for candidate in exported
                ]
            selected = {tuple(key) for key in np.round(points, 5)}
            hits = [i for i, keys in enumerate(corners) if keys and all(key in selected for key in keys)]
            if not hits:
                return [], float("inf")
            matched.update(hits)
            continue
        gaps = [_median_gap(candidate, points) for candidate in exported]
        best = int(np.argmin(gaps))
        matched.add(best)
        worst = max(worst, gaps[best])
    return sorted(matched), worst


def _median_gap(entity: Any, points: np.ndarray) -> float:
    if entity.ShapeType() == "Face":
        return float(np.median(surface_deviation(entity, points)))
    import cadquery as cq

    few = points[np.linspace(0, len(points) - 1, min(len(points), 9)).astype(int)]
    return float(np.median([cq.Vertex.makeVertex(*map(float, point)).distance(entity) for point in few]))


def map_verification_selections(study: Any, opt: Mapping[str, Any], model: Any) -> tuple[list[str], float]:
    """Point the selections of *model* that depend on the original CAD at the exported STEP file.

    *model* is the FEA study derived from *study* whose parts now load the exported STEP;
    its selections still carry the numbers or tags of the original CAD. Each is moved to the
    exported faces, edges or vertices that carry them in the analyzed design. Returns the
    selections that could not be mapped (they are cleared for manual picking) and the largest
    median gap between the analyzed nodes of a source face and its exported face.
    """
    from ..geometry import build_part_geometry
    from ..selection import canonical_selector_type

    source = optimized_study(study, opt)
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
        method = canonical_selector_type(selection.get_property("selector_type"))
        if method not in {"Picked", "Index", "Tag"} or (method == "Picked" and not selection.picked_indices()):
            continue
        part = str(selection.get_property("part") or (model.parts[0].name if model.parts else ""))
        entity = str(selection.get_property("entity_type") or "Face").title()
        entry = entries.get(part)
        found: list[int] = []
        if entry is not None and entry.get("mesh") is not None:
            try:
                shape = shape_of(source, part)
                base_mesh = entry["mesh"]
                if entry.get("base_points") is not None:
                    base_mesh = clone_mesh_with_points(base_mesh, np.asarray(entry["base_points"], dtype=float))
                found, gap = match_exported_entities(
                    shape, entity, _selected_numbers(selection, method, shape, entity), base_mesh,
                    mesh_points_nx3(entry["mesh"]), shape_of(model, part))
            except Exception as exc:
                logger.debug("No match on the exported design for %s: %s", selection.name(), exc)
                found = []
            if found:
                worst = max(worst, gap)
        selection.set_property("selector_type", "Picked", push_undo=False)
        selection.set_property("face_index", 0, push_undo=False)
        selection.set_picked_entities(found)
        if not found:
            unmapped.append(selection.name())
    return unmapped, worst


def _selected_numbers(selection: Any, method: str, shape: Any, entity: str) -> list[int]:
    if method == "Picked":
        return selection.picked_indices()
    if method == "Index":
        return [int(selection.get_property("face_index") or 0)]
    tagged = getattr(shape, _COLLECTIONS[entity])(tag=selection.get_property("tag")).vals()
    return [number for number, one in enumerate(_entities(shape, entity)) if any(map(one.isSame, tagged))]


def export_verification_signature(study: Any, *, include_scopes: bool = False) -> str:
    """Return a hash of the geometry, materials, loads and settings that a verification belongs to."""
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
