# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The analysis model of one design: bodies, supports, loads and its solution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
    tet_face_sets_for_geometries,
)

from ..analysis_model import build_analysis_model
from ..conditions import LOCAL_FRAME_SUPPORT_TYPES
from ..load_factors import loads_of_case
from ..run_control import CancelCallback, ProgressCallback
from ..settings import StudyError
from ..solvers import FEASolverSettings
from .analyses import lowest_buckling_factor, lowest_natural_frequency, solve_load_case
from .responses import design_metrics, measure_response_limits, resolve_response_nodes, worst_metrics

Conditions = list[tuple[int, dict[str, Any], np.ndarray]]


@dataclass
class DesignModel:
    """Meshed bodies of one design with their supports and load cases."""

    components: list[dict[str, Any]]
    supports: list[dict[str, Any]]
    cases: list[tuple[str, list[dict[str, Any]]]]
    part_bodies: dict[str, list[int]]

    def bodies_of(self, variable: Mapping[str, Any]) -> list[int]:
        """Bodies of the part that *variable* changes."""
        name = str(variable.get("part") or "") or next(iter(self.part_bodies))
        if name not in self.part_bodies:
            raise StudyError(f"{variable['name']}: the study has no part {name!r}.")
        return self.part_bodies[name]


def build_design_model(
    study: Any, cache: Any, progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> DesignModel:
    """Mesh the parts of *study* and find its supports and loads. A part with several solids gives several bodies."""
    model = build_analysis_model(study, cache, progress_callback, cancel_callback)
    cases = [(case.name, loads_of_case(case, model.loads)) for case in study.load_case_list()]
    return DesignModel(model.components, model.supports, cases, model.part_bodies)


def resolve_conditions(
    components: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]], *, is_load: bool,
) -> Conditions:
    """Body and node numbers of each support or load; body -1 stands for a load on the whole model."""
    by_mesh = {id(component["mesh"]): index for index, component in enumerate(components)}
    by_name = {component["name"]: index for index, component in enumerate(components)}
    resolved: Conditions = []
    for record in records:
        if is_load and str(record.get("type") or "").strip().lower() in {"gravity", "rotational_velocity"}:
            resolved.append((-1, dict(record), np.array([], dtype=int)))
            continue
        body = by_mesh.get(id(record.get("mesh")), by_name.get(str(record.get("part") or ""), 0))
        mesh = components[body]["mesh"]
        geometries = dict_geometries(record)
        condition = str(record.get("condition") or "").strip()
        nodes = np.array([], dtype=int)
        template = dict(record)
        if geometries:
            nodes = np.asarray(nodes_matching_geometries(mesh, geometries), dtype=int)
            if is_load and (faces := tet_face_sets_for_geometries(mesh, geometries)):
                template["_element_faces"] = faces
        elif condition:
            nodes = np.asarray(nodes_matching_condition(mesh, condition), dtype=int)
        resolved.append((body, template, nodes))
    return resolved


def rebind_conditions(resolved: Conditions, components: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The supports or loads for morphed meshes, which keep their node and element numbers."""
    out = []
    for body, template, nodes in resolved:
        record = dict(template)
        faces = record.pop("_element_faces", None)
        if body < 0:
            out.append(record)
            continue
        record["mesh"] = components[body]["mesh"]
        record["part"] = components[body]["name"]
        # These supports read the axes of their CAD faces, which stay where they are.
        if record.get("support_type") not in LOCAL_FRAME_SUPPORT_TYPES:
            for key in ("geometries", "entities", "faces", "geometry", "entity", "face", "condition"):
                record.pop(key, None)
            selection = {"mesh_selection": True, "node_ids": nodes.tolist()}
            if faces is not None:
                selection["tet_faces"] = faces
            record["geometries"] = [selection]
        out.append(record)
    return out


@dataclass
class Solution:
    """Results of all load cases of a design and its governing values."""

    cases: dict[str, dict[str, Any]]
    metrics: dict[str, Any]
    governing_case: str


def solve_design(
    model: DesignModel, study: Any, solver: FEASolverSettings, *, trial: int = 0,
    cancel_callback: CancelCallback | None = None,
) -> Solution:
    """Solve every load case of a design."""
    settings = study.solver
    stress_metric = str(settings.get_property("stress_metric"))
    limits = settings.get_property("response_limits") or []
    scopes = resolve_response_nodes(model.components, study.selection_sets, limits)
    results, metrics = {}, {}
    job = f"pylcss_opt_{trial:04d}"  # trials run at the same time, maybe in one folder
    for number, (name, loads) in enumerate(model.cases, start=1):
        payload = solve_load_case(study, model, loads, solver, f"{job}_case_{number:03d}", cancel_callback)
        payload["load_case"] = name
        if limits:
            payload["scoped_responses"] = measure_response_limits(name, payload, limits, scopes, stress_metric)
        results[name] = payload
        metrics[name] = design_metrics(payload, stress_metric)
        if settings.positive_limit("buckling_factor_min"):
            metrics[name]["buckling_factor"] = lowest_buckling_factor(
                study, model, loads, f"{job}_buckling_{number:03d}", cancel_callback)
    governing = max(metrics, key=lambda name: metrics[name]["metric_stress_mpa"])
    worst = worst_metrics(list(metrics.values()))
    if settings.positive_limit("frequency_min_hz") or settings.get_property("objective") == "Maximize Natural Frequency":
        worst["frequency_hz"] = lowest_natural_frequency(study, model, f"{job}_modal", cancel_callback)
    return Solution(results, worst, governing)
