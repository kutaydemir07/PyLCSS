# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Run a crash study: mesh the parts, apply the supports and the impact, and start OpenCourant."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .condition_payloads import Body, ConditionPayloads, resolve_selection, selection_target
from .crash_assembly import assemble_crash_meshes, localize_condition, overlap_warnings
from .crash_solver import run_crash
from .crash_spot_welds import spot_weld_groups
from .meshing import CRASH_MESH_TYPES
from .run_control import CancelCallback, ProgressCallback, check_cancel, stage
from .settings import StudyError
from .shell_mesh import apply_shell_section
from .study_result import StudyResult

if TYPE_CHECKING:
    from .geometry_cache import GeometryCache
    from .model import Study


def run_crash_study(
    study: Study, cache: GeometryCache, progress_callback: ProgressCallback | None,
    cancel_callback: CancelCallback | None,
) -> StudyResult:
    if study.mesh.get_property("mesh_type") not in CRASH_MESH_TYPES:
        raise StudyError("A crash study needs shells or linear tetrahedra. Choose one under Mesh.")
    meshes = dict(zip((part.name for part in study.parts),
                      crash_part_meshes(study, cache, progress_callback, cancel_callback)))
    supports = ConditionPayloads(
        study, cache, {name: [Body(name, None, mesh)] for name, mesh in meshes.items()}).supports()
    combine = _single_part if len(study.parts) == 1 else _assembly
    mesh, material, supports, impact, warnings = combine(
        study, meshes, supports, _impact_payload(study, cache), progress_callback)
    check_cancel(cancel_callback)
    end_time = float(study.solver.get_property("end_time"))

    def report(text: str, time_ms: float | None) -> None:
        if time_ms is None:
            stage(progress_callback, text)
        else:
            step = round(1000 * min(max(time_ms / end_time, 0.0), 1.0))
            stage(progress_callback, f"{text} · {time_ms:.1f} / {end_time:g} ms", step, 1000)

    payload = run_crash(mesh, material, supports, impact, study.solver, cancel_callback,
                        report if progress_callback is not None else None)
    payload["warnings"][:0] = warnings
    return StudyResult("crash", {"Impact": payload})


def crash_part_meshes(
    study: Study, cache: GeometryCache, progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> list[Any]:
    """The mesh of every part of a crash model, with the thickness of its shells."""
    meshes = []
    for part in study.parts:
        stage(progress_callback, f"Meshing {part.name}")
        mesh = cache.mesh(part, study.mesh, controls=study.part_mesh_controls(part), cancel_callback=cancel_callback)
        apply_shell_section(mesh, part.section)
        meshes.append(mesh)
        check_cancel(cancel_callback)
    return meshes


def _impact_payload(study: Study, cache: GeometryCache) -> dict[str, Any]:
    impact = study.impact
    if not impact.needs_selection():
        return impact.payload()
    _part, target = selection_target(study, impact, cache)
    return impact.payload(resolve_selection(impact, target))


def _single_part(study, meshes, supports, impact, progress_callback):
    part = study.part()
    return meshes[part.name], part.material.impact_payload(), supports, impact, []


def _assembly(study, meshes, supports, impact, progress_callback):
    """All parts in one mesh.

    Every condition selected nodes on the mesh of its own part, so a face does not pick up nodes of
    a neighboring part that touches it. Here the nodes get their numbers in the whole mesh.
    """
    names = list(meshes)
    materials = [part.material.impact_payload() for part in study.parts]
    assembly = assemble_crash_meshes(names, list(meshes.values()), materials)
    first_node = {part.name: part.node_start for part in assembly.crash_parts}

    def in_assembly(condition: Any, record: dict[str, Any], **options: Any) -> dict[str, Any]:
        name = study.part(condition.selection.get_property("part") or None).name
        return localize_condition(record, meshes[name], first_node[name], **options)

    supports = [in_assembly(support, record, label=support.name())
                for support, record in zip(study.acting_supports(), supports)]
    if study.impact.needs_selection():
        impact = in_assembly(study.impact, impact, key="face_list", label="Impact")
    stage(progress_callback, "Placing spot welds")
    assembly.crash_spot_welds = spot_weld_groups(
        study.solver.get_property("spot_welds") or [], names, list(meshes.values()))
    warnings = (overlap_warnings(names, list(meshes.values())) if study.impact.get_property("self_contact_enabled")
                else ["Self-contact is off, so the parts pass through each other. Only spot welds join them."])
    return assembly, materials[0], supports, impact, warnings
