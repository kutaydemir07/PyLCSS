# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Solver settings and calls for FEA (CalculiX) and crash (OpenCourant)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable

from .settings import SettingsBlock, StudyError

logger = logging.getLogger(__name__)

FEA_ANALYSIS_TYPES = ("Linear", "Nonlinear (Geometric)", "Nonlinear (Plastic)", "Modal")
FEA_VISUALIZATIONS = ("Von Mises Stress", "Displacement", "Safety Factor")
DEFORMATION_SCALES = ("Auto", "1x", "5x", "10x", "50x", "100x", "200x")
CRASH_VISUALIZATIONS = ("Von Mises Stress", "Displacement", "Plastic Strain", "Failed Elements")
CFC_CLASSES = ("60", "180", "600", "1000")
# Hourglass control is solver policy, not a study setting.
INDUSTRIAL_HOURGLASS_IHQ = 4
INDUSTRIAL_HOURGLASS_COEFFICIENT = 0.10

CancelCallback = Callable[[], bool]


def _project_path(value: Any, project_dir: str | None) -> str | None:
    text = str(value or "").strip() or None
    if text and project_dir and not Path(text).is_absolute():
        return str(Path(project_dir) / text)
    return text


class FEASolverSettings(SettingsBlock):
    """CalculiX static (linear or nonlinear) or modal analysis."""

    KIND = "fea_solver"
    TITLE = "Solver"

    def declare(self) -> None:
        self.create_property("analysis_type", "Linear", widget_type="combo", items=FEA_ANALYSIS_TYPES)
        self.create_property("num_modes", 6, widget_type="int")
        self.create_property("active_mode", 1, widget_type="int")
        self.create_property("visualization", "Von Mises Stress", widget_type="combo", items=FEA_VISUALIZATIONS)
        self.create_property("deformation_scale", "Auto", widget_type="combo", items=DEFORMATION_SCALES)
        self.create_property("initial_increment", 0.1, widget_type="float")
        self.create_property("min_increment", 1e-5, widget_type="float")
        self.create_property("max_increment", 1.0, widget_type="float")
        self.create_property("max_increments", 200, widget_type="int")
        self.create_property(
            "assembly_connection", "Automatic Bonded", widget_type="combo",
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
        self.create_property("external_solver_path", "", widget_type="file")
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("deck_only", False, widget_type="bool")
        self.create_property("external_timeout_s", 3600.0, widget_type="float")

    @property
    def is_modal(self) -> bool:
        return str(self.get_property("analysis_type") or "Linear") == "Modal"

    def run_config(self, job_name: str, cancel_callback: CancelCallback | None = None):
        from pylcss.cae.solver_backends.base import ExternalRunConfig

        timeout = self.get_property("external_timeout_s")
        config = ExternalRunConfig(
            executable=_project_path(self.get_property("external_solver_path"), self._project_dir),
            work_dir=_project_path(self.get_property("external_work_dir"), self._project_dir),
            run_solver=not bool(self.get_property("deck_only")),
            timeout_s=3600.0 if timeout is None else timeout,
            job_name=job_name,
            cancel_callback=cancel_callback,
        )
        config.timeout_s = config.validated_timeout()
        return config


def _has_prescribed_displacement(constraints: list[dict[str, Any]]) -> bool:
    for constraint in constraints:
        displacement = constraint.get("displacement")
        if displacement is None:
            continue
        for dof in constraint.get("fixed_dofs", range(len(displacement))):
            try:
                if abs(float(displacement[int(dof)])) > 1e-15:
                    return True
            except (IndexError, TypeError, ValueError):
                continue
    return False


def _check_solid_meshes(meshes: list[Any]) -> None:
    for mesh in meshes:
        if getattr(getattr(mesh, "t", None), "shape", (0,))[0] == 3:
            raise StudyError(
                "CalculiX FEA needs Tet or Tet10 solid meshes; shell meshes are for crash studies."
            )
        if getattr(mesh, "topology_requires_connection_model", False):
            raise StudyError(
                "This mesh has separate bodies joined only by an idealized joint. "
                "Export it to a solver model with explicit joints or contact."
            )


def run_static(
    components: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    settings: FEASolverSettings,
    cancel_callback: CancelCallback | None = None,
) -> dict[str, Any]:
    """Solve one static load case on one part or a bonded assembly."""
    from pylcss.cae.solver_backends import (
        SolverBackendError,
        run_calculix_assembly,
        run_calculix_static,
    )

    _check_solid_meshes([component["mesh"] for component in components])
    if not constraints:
        raise StudyError("Add at least one support.")
    if not loads and not _has_prescribed_displacement(constraints):
        raise StudyError("Add at least one load or a non-zero prescribed displacement.")
    analysis_type = str(settings.get_property("analysis_type") or "Linear")
    step_controls = {
        "initial_increment": settings.get_property("initial_increment"),
        "min_increment": settings.get_property("min_increment"),
        "max_increment": settings.get_property("max_increment"),
        "max_increments": settings.get_property("max_increments"),
    }
    common = {
        "constraints": constraints,
        "loads": loads,
        "config": settings.run_config("pylcss_calculix", cancel_callback),
        "visualization_mode": settings.get_property("visualization"),
        "analysis_type": analysis_type,
        "deformation_scale": settings.get_property("deformation_scale"),
        "step_controls": step_controls,
    }
    try:
        if len(components) == 1:
            return run_calculix_static(
                mesh=components[0]["mesh"], material=components[0]["material"], **common
            )
        raw_tol = settings.get_property("connection_tolerance_mm")
        return run_calculix_assembly(
            components=components,
            connection_mode=settings.get_property("assembly_connection") or "Automatic Bonded",
            connection_tolerance_mm=0.25 if raw_tol is None else float(raw_tol),
            contact_friction=float(settings.get_property("contact_friction") or 0.0),
            contact_stiffness=float(settings.get_property("contact_stiffness") or 0.0),
            **common,
        )
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc


def run_modal(
    component: dict[str, Any],
    constraints: list[dict[str, Any]],
    settings: FEASolverSettings,
    cancel_callback: CancelCallback | None = None,
) -> dict[str, Any]:
    """Natural frequencies and mode shapes of one part."""
    from pylcss.cae.solver_backends import SolverBackendError
    from pylcss.cae.solver_backends.calculix_modal import run_calculix_modal
    from pylcss.cae.solver_backends.validation import integer

    _check_solid_meshes([component["mesh"]])
    material = component["material"]
    rho = float(material.get("rho", 0.0) or 0.0)
    if not math.isfinite(rho) or rho <= 0.0:
        raise StudyError("Modal analysis needs a material density greater than zero.")
    try:
        return run_calculix_modal(
            mesh=component["mesh"],
            material=material,
            constraints=constraints,
            num_modes=integer(settings.get_property("num_modes"), label="Number of modes", minimum=1),
            active_mode=integer(settings.get_property("active_mode"), label="Active mode", minimum=1),
            config=settings.run_config("pylcss_modal", cancel_callback),
            deformation_scale=settings.get_property("deformation_scale"),
        )
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc


class CrashSolverSettings(SettingsBlock):
    """OpenCourant explicit dynamics: duration, output and time step."""

    KIND = "crash_solver"
    TITLE = "Solver"

    def declare(self) -> None:
        self.create_property("end_time", 2.0, widget_type="float")
        self.create_property("n_frames", 30, widget_type="int")
        # Time histories resolve force and acceleration peaks more finely
        # than the animation frames.
        self.create_property("history_samples", 1001, widget_type="int")
        self.create_property("acceleration_cfc", "60", widget_type="combo", items=CFC_CLASSES)
        self.create_property("force_cfc", "600", widget_type="combo", items=CFC_CLASSES)
        self.create_property("visualization", "Von Mises Stress", widget_type="combo", items=CRASH_VISUALIZATIONS)
        self.create_property("disp_scale", 1.0, widget_type="float")
        self.create_property("enable_mass_scaling", False, widget_type="bool")
        self.create_property("mass_scaling_target_dt", 0.0, widget_type="float")
        self.create_property("time_steps", 500, widget_type="int")
        # Courant safety factor of the mass-neutral time-step policy.
        self.create_property("time_step_scale", 0.9, widget_type="float")
        self.create_property("opencourant_starter_path", "", widget_type="file")
        self.create_property("opencourant_engine_path", "", widget_type="file")
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("deck_only", False, widget_type="bool")
        self.create_property("external_timeout_s", 1800.0, widget_type="float")


def run_crash(
    mesh: Any,
    material: dict[str, Any],
    constraints: list[dict[str, Any]],
    impact: dict[str, Any],
    settings: CrashSolverSettings,
    cancel_callback: CancelCallback | None = None,
    progress_callback: Callable[[str, float | None], None] | None = None,
) -> dict[str, Any]:
    """Explicit impact analysis of one part."""
    from pylcss.cae.solver_backends import (
        ExternalRunConfig,
        SolverBackendError,
        run_opencourant_crash,
    )

    if getattr(mesh, "topology_requires_connection_model", False):
        raise StudyError("This mesh has idealized joints; a crash study needs explicit contact.")
    scope = str(impact.get("application_scope") or "").strip().lower()
    if not scope.startswith("moving body") and not scope.startswith("prescribed") and not constraints:
        raise StudyError("A fixed specimen hit by a moving impactor needs a support.")
    def _parse_cfc(raw_value: Any, default: int) -> int:
        text = str(default if raw_value in (None, "") else raw_value).strip().upper()
        if text.startswith("CFC"):
            text = text[3:].strip()
        return int(text)

    mass_scaling = bool(settings.get_property("enable_mass_scaling"))
    try:
        n_frames = int(settings.get_property("n_frames") or 0)
        history_samples = int(settings.get_property("history_samples") or 0)
        end_time = float(settings.get_property("end_time") or 0.0)
        timeout_s = float(settings.get_property("external_timeout_s") or 0.0)
        time_step_scale = 0.9 if mass_scaling else float(settings.get_property("time_step_scale"))
        acceleration_cfc = _parse_cfc(settings.get_property("acceleration_cfc"), 60)
        force_cfc = _parse_cfc(settings.get_property("force_cfc"), 600)
    except (TypeError, ValueError) as exc:
        raise StudyError("Crash solver settings must be numeric.") from exc
    if not math.isfinite(time_step_scale) or time_step_scale <= 0.0 or time_step_scale > 0.9:
        raise StudyError("Time-step safety factor (Courant factor) must be between 0 and 0.9.")
    if n_frames < 1 or not math.isfinite(end_time) or end_time <= 0.0:
        raise StudyError("End time must be positive and result frames at least 1.")
    if history_samples < 2:
        raise StudyError("The time history needs at least two samples.")
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise StudyError("The OpenCourant timeout must be greater than zero.")
    warnings = []
    material_card = dict(material)
    dropped_preset = material_card.pop("_dropped_flow_curve_preset", None)
    if dropped_preset:
        warnings.append(
            f"Material preset {dropped_preset!r} switched to Custom after editing "
            "a property; its 8-point saturating flow curve (*MAT_024) was replaced "
            "by the bilinear yield/tangent law (*MAT_003)."
        )
    if history_samples < 50:
        warnings.append("Low time-history resolution; peaks may be unresolved.")

    mass_scaling_dt = 0.0
    if mass_scaling:
        target = float(settings.get_property("mass_scaling_target_dt") or 0.0)
        if not math.isfinite(target) or target < 0.0:
            raise StudyError("The mass-scaling target time step must be non-negative.")
        steps = max(int(settings.get_property("time_steps") or 500), 1)
        mass_scaling_dt = target if target > 0.0 else end_time / steps

    project_dir = settings._project_dir
    config = ExternalRunConfig(
        executable=_project_path(settings.get_property("opencourant_starter_path"), project_dir),
        secondary_executable=_project_path(settings.get_property("opencourant_engine_path"), project_dir),
        work_dir=_project_path(settings.get_property("external_work_dir"), project_dir),
        run_solver=not bool(settings.get_property("deck_only")),
        timeout_s=timeout_s,
        job_name="pylcss_opencourant",
        cancel_callback=cancel_callback,
    )
    try:
        result = run_opencourant_crash(
            mesh=mesh,
            material=material_card,
            constraints=constraints,
            impact=impact,
            config=config,
            end_time=end_time,
            output_dt=end_time / n_frames,
            history_dt=end_time / max(history_samples - 1, 1),
            visualization_mode=settings.get_property("visualization"),
            disp_scale=settings.get_property("disp_scale"),
            mass_scaling_dt=mass_scaling_dt,
            mass_scaling_scale=0.67,
            time_step_scale=time_step_scale,
            impactor_mass=float(impact.get("impactor_mass_kg") or 0.0),
            hourglass_ihq=INDUSTRIAL_HOURGLASS_IHQ,
            hourglass_coefficient=INDUSTRIAL_HOURGLASS_COEFFICIENT,
            acceleration_cfc=acceleration_cfc,
            force_cfc=force_cfc,
            progress_callback=progress_callback,
        )
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc
    result.setdefault("warnings", []).extend(warnings)
    return result
