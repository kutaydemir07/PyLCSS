# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Settings of a crash run, and the call of OpenCourant."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .settings import SettingsBlock, StudyError, require_number

if TYPE_CHECKING:
    from pylcss.cae.solver_backends.opencourant_deck import RunControls

CFC_CLASSES = ("60", "180", "600", "1000")
MASS_SCALING = ("Automatic", "Off", "Set time step")
# One sample every 0.02 ms, or 1000 of a short run, is fine enough for every filter class.
_HISTORY_STEP_MS = 0.02
_FEWEST_SAMPLES = 1000


class CrashSolverSettings(SettingsBlock):
    """OpenCourant explicit dynamics: duration, output and time step."""

    KIND = "crash_solver"
    TITLE = "Solver"

    # Folder of a Write Input File request; see FEASolverSettings.
    input_file_dir: str | None = None

    def declare(self) -> None:
        # 10 ms lets a 10 m/s impactor travel 100 mm; it usually takes 10 to 60 ms to stop it.
        self.create_property("end_time", 10.0, widget_type="float")
        self.create_property("n_frames", 50, widget_type="int")
        self.create_property("acceleration_cfc", "60", widget_type="combo", items=CFC_CLASSES)
        self.create_property("force_cfc", "600", widget_type="combo", items=CFC_CLASSES)
        self.create_property("mass_scaling", "Automatic", widget_type="combo", items=MASS_SCALING)
        self.create_property("mass_scaling_target_dt", 0.0, widget_type="float")
        self.create_property("time_step_scale", 0.9, widget_type="float")
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("external_timeout_s", 1800.0, widget_type="float")
        # Spot-weld connections of a multi-part model: rows of {"parts": [A, B],
        # "pitch_mm", "diameter_mm", "normal_failure_kN", "shear_failure_kN"}.
        self.create_property("spot_welds", [], widget_type="spot_welds")

    def migrate_saved_settings(self, saved: dict[str, Any]) -> list[str]:
        """Carry over the settings of an older file; returns what changed, for the user."""
        if "enable_mass_scaling" in saved:
            self.set_property("mass_scaling", "Set time step" if saved["enable_mass_scaling"] else "Off")
        if int(saved.get("history_samples") or 1001) > 1001:
            return ["The number of history samples is no longer a setting. PyLCSS writes one at least every 0.02 ms."]
        return []

    def rename_contact_part(self, old: str, new: str) -> None:
        """Keep the spot-weld connections of a renamed part."""
        self.set_property("spot_welds", [
            {**row, "parts": [new if str(name) == old else name for name in row.get("parts") or []]}
            for row in self.get_property("spot_welds") or []])

    def remove_contact_part(self, name: str) -> None:
        """Drop the spot-weld connections of a removed part."""
        self.set_property("spot_welds", [
            row for row in self.get_property("spot_welds") or []
            if name not in [str(part) for part in row.get("parts") or []]])

    def filter_class(self, signal: str) -> int:
        """Channel class of the "force" or the "acceleration"; a file may hold "CFC 600" for "600"."""
        return int(str(self.get_property(f"{signal}_cfc")).upper().replace("CFC", ""))

    def _number(self, name: str, title: str) -> float:
        return require_number(self.get_property(name), title, positive=True)

    def controls(self) -> RunControls:
        """Times and mass scaling of a run."""
        from pylcss.cae.solver_backends.opencourant_deck import RunControls

        end_time = self._number("end_time", "End time")
        frames = int(self._number("n_frames", "Result frames"))
        scale = self._number("time_step_scale", "Time-step safety factor")
        if scale > 0.9:
            raise StudyError("The time-step safety factor must not exceed 0.9.")
        mode = self.get_property("mass_scaling")
        return RunControls(
            end_time=end_time, animation_step=end_time / max(frames, 1),
            history_step=min(_HISTORY_STEP_MS, end_time / _FEWEST_SAMPLES), time_step_scale=scale,
            mass_scaling_step=None if mode == "Automatic" else 0.0 if mode == "Off"
            else self._number("mass_scaling_target_dt", "Time step of mass scaling"))


def run_crash(
    mesh: Any,
    material: dict[str, Any],
    supports: list[dict[str, Any]],
    impact: dict[str, Any],
    settings: CrashSolverSettings,
    cancel_callback: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, float | None], None] | None = None,
) -> dict[str, Any]:
    """Explicit impact analysis of one part or of an assembly."""
    from pylcss.cae.solver_backends import ExternalRunConfig, SolverBackendError, run_opencourant_crash

    from .shell_mesh import shell_thickness_warning
    from .solvers import _project_path

    config = ExternalRunConfig(
        work_dir=settings.input_file_dir or _project_path(settings.get_property("external_work_dir"), settings._project_dir),
        run_solver=not settings.input_file_dir,
        timeout_s=require_number(settings.get_property("external_timeout_s"), "Time limit", positive=True),
        job_name="pylcss_opencourant",
        cancel_callback=cancel_callback,
    )
    try:
        result = run_opencourant_crash(
            mesh, material, supports, impact, config, settings.controls(),
            acceleration_cfc=settings.filter_class("acceleration"), force_cfc=settings.filter_class("force"),
            progress_callback=progress_callback)
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc
    # The plastic strain shows where a part folds and absorbs energy.
    result["visualization_mode"] = "Plastic Strain"
    if thin := shell_thickness_warning(mesh):
        result["warnings"].append(thin)
    return result
