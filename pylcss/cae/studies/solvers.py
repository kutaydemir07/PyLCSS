# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Solver settings and calls for FEA (CalculiX)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable

from .settings import SettingsBlock, StudyError, require_number
from .stress_peaks import singular_peak

logger = logging.getLogger(__name__)

FEA_ANALYSIS_TYPES = (
    "Static Structural",
    "Modal",
    "Linear Buckling",
    "Heat Transfer",
    "Coupled Thermo-Mechanical",
    "Uncoupled Thermo-Mechanical",
    "Dynamic",
    "Modal Dynamic",
    "Steady-State Dynamics",
    "Complex Frequency",
    "Submodel",
    "Slip Wear",
    "Multi-Step",
)
# Analyses that compute a number of modes.
MODE_COUNT_ANALYSES = frozenset(
    {"Modal", "Linear Buckling", "Modal Dynamic", "Steady-State Dynamics", "Complex Frequency"})
# First and largest increment of a step as a share of its time period. A static step starts with the
# whole load, and CalculiX shortens an increment that does not converge. Contact with friction,
# large deflections, plasticity and rubber end within 0.3% of steps in twenty increments.
_TRANSIENT_INCREMENTS = {
    # The time integration has no error control of its own, so its increments stay small
    # (Abaqus limits those of a dynamic step to 1/100 of the period as well).
    "Dynamic": (0.01, 0.01),
    "Modal Dynamic": (0.01, 0.01),
    "Heat Transfer": (0.01, 0.02),
    "Coupled Thermo-Mechanical": (0.01, 0.02),
    "Uncoupled Thermo-Mechanical": (0.01, 0.02),
}
# Analyses and steps that run through a time period.
TIMED_STEP_TYPES = frozenset({"Static Structural", "Static", "Submodel", "Slip Wear", *_TRANSIENT_INCREMENTS})
ROOM_TEMPERATURE_C = 20.0
THERMAL_ANALYSES = frozenset({"Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical"})
DAMPING_MODELS = ("Damping Ratio", "Rayleigh")
EQUATION_SOLVERS = (
    "Default",
    "PaStiX",
    "Pardiso",
    "SPOOLES",
    "Iterative Scaling",
    "Iterative Cholesky",
)
CONTACT_FORMULATIONS = ("Surface-to-Surface", "Node-to-Surface", "Mortar")
CONTACT_SURFACE_BEHAVIORS = ("Linear", "Hard", "Exponential", "Tabular", "Tied")
# Settings of every contact interface of an assembly, beside its connection type,
# friction and stiffness. Studies that solve an assembly declare all of them.
CONTACT_OPTION_NAMES = (
    "contact_formulation",
    "contact_surface_behavior",
    "contact_exponential_c0",
    "contact_exponential_p0",
    "contact_pressure_table",
    "contact_small_sliding",
    "contact_adjust",
    "contact_gap_conductance",
    "self_contact",
)
STEP_CONTROL_MODES = ("Program Controlled", "Manual")
FEA_VISUALIZATIONS = (
    "Von Mises Stress",
    "Displacement",
    "Safety Factor",
    "Temperature",
    "Heat Flux",
    "Contact Pressure",
    "Contact Shear",
    "Contact Slip",
    "Plastic Strain",
    "Wear Depth",
)
DEFORMATION_SCALES = ("Auto", "1x", "5x", "10x", "50x", "100x", "200x")

CancelCallback = Callable[[], bool]


def declare_contact_options(block: SettingsBlock) -> None:
    """Declare the settings listed in ``CONTACT_OPTION_NAMES``."""
    block.create_property("contact_formulation", "Surface-to-Surface", widget_type="combo", items=CONTACT_FORMULATIONS)
    block.create_property("contact_surface_behavior", "Linear", widget_type="combo", items=CONTACT_SURFACE_BEHAVIORS)
    # Exponential law: the pressure is p0 (MPa) at contact and 1 % of it at the clearance c0 (mm).
    block.create_property("contact_exponential_c0", 1e-3, widget_type="float")
    block.create_property("contact_exponential_p0", 1.0, widget_type="float")
    # Tabular law: "pressure, overclosure" points in MPa and mm, separated by semicolons.
    block.create_property("contact_pressure_table", "", widget_type="string")
    block.create_property("contact_small_sliding", False, widget_type="bool")
    block.create_property("contact_adjust", 0.0, widget_type="float")
    block.create_property("contact_gap_conductance", 0.0, widget_type="float")
    block.create_property("self_contact", False, widget_type="bool")


def _pressure_table(text: Any) -> tuple[tuple[float, float], ...]:
    """Points of a ``pressure, overclosure; ...`` table."""
    points = []
    for entry in str(text or "").split(";"):
        if not entry.strip():
            continue
        try:
            pressure, overclosure = (float(value) for value in entry.split(","))
        except ValueError:
            raise StudyError(
                f"Connections: {entry.strip()!r} is not a pressure, overclosure point. "
                "Write the table as 0, 0; 100, 0.001."
            ) from None
        points.append((pressure, overclosure))
    return tuple(points)


def _project_path(value: Any, project_dir: str | None) -> str | None:
    text = str(value or "").strip() or None
    if text and project_dir and not Path(text).is_absolute():
        return str(Path(project_dir) / text)
    return text


class FEASolverSettings(SettingsBlock):
    """Settings of an analysis with CalculiX."""

    KIND = "fea_solver"
    TITLE = "Solver"

    def declare(self) -> None:
        self.create_property("analysis_type", "Static Structural", widget_type="combo", items=FEA_ANALYSIS_TYPES)
        self.create_property("large_deflection", False, widget_type="bool")
        self.create_property("num_modes", 6, widget_type="int")
        # Modal search band in Hz; zero leaves that end open.
        self.create_property("min_frequency_hz", 0.0, widget_type="float")
        self.create_property("max_frequency_hz", 0.0, widget_type="float")
        # Modal analysis about the state the loads put the part in.
        self.create_property("prestressed_modal", False, widget_type="bool")
        self.create_property("active_mode", 1, widget_type="int")
        self.create_property("visualization", "Von Mises Stress", widget_type="combo", items=FEA_VISUALIZATIONS)
        self.create_property("deformation_scale", "Auto", widget_type="combo", items=DEFORMATION_SCALES)
        self.create_property("step_controls", "Program Controlled", widget_type="combo", items=STEP_CONTROL_MODES)
        self.create_property("initial_increment", 0.1, widget_type="float")
        self.create_property("min_increment", 1e-5, widget_type="float")
        self.create_property("max_increment", 1.0, widget_type="float")
        self.create_property("max_increments", 200, widget_type="int")
        self.create_property("time_period", 1.0, widget_type="float")
        self.create_property("direct_increment", False, widget_type="bool")
        self.create_property("equation_solver", "Default", widget_type="combo", items=EQUATION_SOLVERS)
        self.create_property("allow_partial_results", False, widget_type="bool")
        # Settings for thermal, dynamic, harmonic, buckling, submodel and wear analyses
        self.create_property("steady_state", True, widget_type="bool")
        self.create_property("dynamic_alpha", -0.05, widget_type="float")
        self.create_property("damping_model", "Damping Ratio", widget_type="combo", items=DAMPING_MODELS)
        self.create_property("modal_damping_ratio", 0.02, widget_type="float")
        self.create_property("rayleigh_alpha", 0.0, widget_type="float")
        self.create_property("rayleigh_beta", 0.0, widget_type="float")
        self.create_property("ssd_min_freq_hz", 10.0, widget_type="float")
        self.create_property("ssd_max_freq_hz", 1000.0, widget_type="float")
        self.create_property("ssd_data_points", 20, widget_type="int")
        self.create_property("submodel_global_frd", "", widget_type="string")
        self.create_property("submodel_step", 1, widget_type="int")
        self.create_property("slip_wear_cycles", 5, widget_type="int")
        self.create_property("slip_wear_coeff", 1e-8, widget_type="float")
        self.create_property("slip_wear_hardness", 1.0, widget_type="float")
        self.create_property("slip_wear_scale", 1.0, widget_type="float")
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
        declare_contact_options(self)
        # Per-pair overrides of the connection type:
        # [{"parts": [a, b], "type": "Bonded" | "Frictionless" | "Frictional"
        # | "None", "friction": mu}]. Other touching pairs use assembly_connection.
        self.create_property("contact_pairs", [], widget_type="contact_pairs")
        # Steps of a Multi-Step analysis, solved in order:
        # [{"name": "Step-1", "step_type": "Static", "time_period": 1.0,
        #   "nlgeom": False, "steady_state": True}]. A support or load acts in
        # the steps its Target step names, or in every step when it names none.
        self.create_property("analysis_steps", [], widget_type="analysis_steps")
        # Temperature of the whole model before the first step. It sets where
        # temperature-dependent material data are read and where thermal
        # strain starts; Body Temperature loads then change it.
        self.create_property("initial_temperature_enabled", False, widget_type="bool")
        self.create_property("initial_temperature_c", ROOM_TEMPERATURE_C, widget_type="float")
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("external_timeout_s", 3600.0, widget_type="float")

    def update(self, values: dict[str, Any]) -> list[str]:
        unknown = super().update(values)
        # Files without a damping model used the Rayleigh factors when the damping ratio was zero.
        if "damping_model" not in values and not values.get("modal_damping_ratio", 0.02) and (
                values.get("rayleigh_alpha") or values.get("rayleigh_beta")):
            self.set_property("damping_model", "Rayleigh")
        return unknown

    def set_property(self, name: str, value: Any, push_undo: bool = True) -> None:
        super().set_property(name, value, push_undo=push_undo)
        if name == "initial_temperature_c":
            super().set_property("initial_temperature_enabled", True, push_undo=False)

    def migrate_saved_settings(self, saved: dict[str, Any]) -> list[str]:
        """Older files can hold an initial temperature that was switched off."""
        if "initial_temperature_c" in saved and not saved.get("initial_temperature_enabled"):
            self.set_property("initial_temperature_c", ROOM_TEMPERATURE_C, push_undo=False)
        return []

    # Folder of a Write Input File request: the solver input is written there
    # and the solver is not started. Never saved with the study.
    input_file_dir: str | None = None

    @property
    def is_modal(self) -> bool:
        return str(self.get_property("analysis_type") or "") == "Modal"

    def time_increments(
        self, step_type: str, period: float, *,
        steady_state: bool = False, history: bool = False,
    ) -> dict[str, Any]:
        """First, smallest and largest increment (s), and how many there may be, of a step of *period* s.

        *history* is for loads that follow an amplitude, which needs increments short enough to see it.
        """
        if self.get_property("step_controls") == "Manual":
            initial = float(self.get_property("initial_increment"))
            fixed = bool(self.get_property("direct_increment"))
            return {
                "initial_increment": initial,
                "min_increment": initial if fixed else float(self.get_property("min_increment")),
                "max_increment": initial if fixed else float(self.get_property("max_increment")),
                "max_increments": math.ceil(period / initial) + 1 if fixed else int(self.get_property("max_increments")),
                "direct": fixed,
            }
        first = largest = 1.0
        if not (steady_state and step_type in THERMAL_ANALYSES):
            first, largest = _TRANSIENT_INCREMENTS.get(step_type, (first, largest))
        if history:
            first, largest = min(first, 0.02), min(largest, 0.02)
        return {
            "initial_increment": first * period,
            "min_increment": 1e-5 * period,
            "max_increment": largest * period,
            "max_increments": 1000,
            "direct": False,
        }

    def procedures(self) -> frozenset[str]:
        """The analysis type, or the step types of a Multi-Step analysis."""
        analysis_type = str(self.get_property("analysis_type") or "Static Structural")
        if analysis_type != "Multi-Step":
            return frozenset({analysis_type})
        return frozenset(
            str(step.get("step_type") or "Static")
            for step in self.get_property("analysis_steps") or []
            if isinstance(step, dict)
        )

    def conducts_heat(self) -> bool:
        """Whether the temperatures are a result, which needs the thermal conductivity."""
        return bool(self.procedures() & THERMAL_ANALYSES)

    def stores_heat(self) -> bool:
        """Whether they change over time, which needs the specific heat too."""
        if self.get_property("analysis_type") == "Multi-Step":
            return any(step.get("step_type") in THERMAL_ANALYSES and not step.get("steady_state", True)
                       for step in self.get_property("analysis_steps") or [] if isinstance(step, dict))
        return self.conducts_heat() and not self.get_property("steady_state")

    def contact_options(self):
        """The settings all contact interfaces share, for the CalculiX input."""
        from pylcss.cae.solver_backends.calculix_connections import ContactOptions

        def number(name: str, label: str) -> float:
            try:
                return float(self.get_property(name) or 0.0)
            except (TypeError, ValueError):
                raise StudyError(f"Connections: {label} must be numeric.") from None

        behavior = str(self.get_property("contact_surface_behavior") or "Linear")
        return ContactOptions(
            formulation=str(self.get_property("contact_formulation") or "Surface-to-Surface"),
            behavior=behavior,
            c0=number("contact_exponential_c0", "the clearance c0"),
            p0=number("contact_exponential_p0", "the pressure p0"),
            table=_pressure_table(self.get_property("contact_pressure_table")) if behavior == "Tabular" else (),
            small_sliding=bool(self.get_property("contact_small_sliding")),
            adjust=number("contact_adjust", "the initial gap adjust"),
            gap_conductance=number("contact_gap_conductance", "the thermal gap conductance"),
            self_contact=bool(self.get_property("self_contact")),
            procedures=self.procedures(),
        )

    def rename_contact_part(self, old: str, new: str) -> None:
        """Follow a part rename in the per-pair connections."""
        pairs = []
        for pair in self.get_property("contact_pairs") or []:
            pair = dict(pair)
            pair["parts"] = [new if name == old else name for name in pair.get("parts", [])]
            pairs.append(pair)
        self.set_property("contact_pairs", pairs)

    def remove_contact_part(self, name: str) -> None:
        """Drop the per-pair connections of a deleted part."""
        self.set_property(
            "contact_pairs",
            [
                dict(pair)
                for pair in self.get_property("contact_pairs") or []
                if name not in pair.get("parts", [])
            ],
        )

    def run_config(self, job_name: str, cancel_callback: CancelCallback | None = None):
        from pylcss.cae.solver_backends.base import ExternalRunConfig

        timeout = self.get_property("external_timeout_s")
        config = ExternalRunConfig(
            work_dir=self.input_file_dir or _project_path(self.get_property("external_work_dir"), self._project_dir),
            run_solver=not self.input_file_dir,
            timeout_s=3600.0 if timeout is None else timeout,
            job_name=job_name,
            cancel_callback=cancel_callback,
            allow_partial_results=bool(self.get_property("allow_partial_results")),
        )
        config.timeout_s = config.validated_timeout()
        return config

    def initial_temperature(self) -> float:
        """Temperature of the model in °C at the start; thermal strain is measured from it."""
        value = require_number(self.get_property("initial_temperature_c"), "Initial temperature")
        if value <= -273.15:
            raise StudyError("Initial temperature must be above absolute zero (-273.15 °C).")
        return value


def _scoped_contact_pairs(components, pairs, selection_sets) -> list[dict[str, Any]]:
    from pylcss.cae.solver_backends.selection import tet_face_sets_for_geometries

    by_name = {component["name"]: component for component in components}
    result = []
    for pair in pairs:
        scope_names = pair.get("selection_sets") or ()
        scoped_faces = {}
        for part_name, scope_name in zip(pair.get("parts", ()), scope_names):
            if not scope_name or pair.get("type") == "None":
                continue
            component = by_name.get(part_name)
            scope = selection_sets.get(scope_name)
            if component is None or scope is None or scope.get_property("part") != part_name:
                raise StudyError(f"Connection {part_name}: check the selection {scope_name!r}.")
            shape = component.get("shape")
            if shape is None or scope.is_condition() or scope.get_property("entity_type") != "Face":
                raise StudyError(f"Connection {part_name}: {scope_name!r} must select CAD faces.")
            entities = scope.resolve(shape)["entities"]
            mesh = component.get("scope_mesh", component["mesh"])
            faces = tet_face_sets_for_geometries(mesh, entities) if entities else []
            if not faces:
                raise StudyError(f"Connection {part_name}: {scope_name!r} matched no mesh faces.")
            scoped_faces[part_name] = [(element - 1, face) for element, face in faces]
        result.append({**pair, "scoped_faces": scoped_faces})
    return result


def solve_fea(
    components: list[dict[str, Any]],
    supports: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    settings: FEASolverSettings,
    cancel_callback: CancelCallback | None = None,
    job_name: str = "pylcss_calculix",
    *,
    selection_sets: dict | None = None,
    **model_options: Any,
) -> dict[str, Any]:
    """Solve one load case with CalculiX. *model_options* are the other ones of ``solve_study``."""
    from pylcss.cae.solver_backends.base import SolverBackendError
    from pylcss.cae.solver_backends.calculix_study import solve_study

    pairs = []
    if len(components) > 1:
        pairs = _scoped_contact_pairs(components, settings.get_property("contact_pairs") or [], selection_sets or {})
    try:
        payload = solve_study(
            components, supports, loads, settings, contact_pairs=pairs, cancel_callback=cancel_callback,
            job_name=job_name, **model_options)
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc
    payload["singular_peak"] = singular_peak(payload)
    return payload


def solve_solid(
    mesh: Any, material: dict[str, Any], supports: list[dict[str, Any]], loads: list[dict[str, Any]], *,
    job_name: str, cancel_callback: CancelCallback | None = None, work_dir: str = "", timeout_s: float = 3600.0,
    equation_solver: str = "Default",
) -> dict[str, Any]:
    """Linear static result of one solid part, with the default settings."""
    settings = FEASolverSettings(values={
        "external_work_dir": work_dir, "external_timeout_s": timeout_s, "equation_solver": equation_solver})
    return solve_fea([{"name": "Part", "mesh": mesh, "material": material}], supports, loads, settings,
                     cancel_callback, job_name)
