# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Solver settings and calls for FEA (CalculiX) and crash (OpenCourant)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable

from .settings import SettingsBlock, StudyError, require_number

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
    "Composite Failure Index",
    "Wear Depth",
)
DEFORMATION_SCALES = ("Auto", "1x", "5x", "10x", "50x", "100x", "200x")
CRASH_VISUALIZATIONS = ("Von Mises Stress", "Displacement", "Plastic Strain", "Failed Elements")
CFC_CLASSES = ("60", "180", "600", "1000")
# Hourglass control is solver policy, not a study setting.
INDUSTRIAL_HOURGLASS_IHQ = 4
INDUSTRIAL_HOURGLASS_COEFFICIENT = 0.10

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
    """CalculiX static or modal analysis.

    A static analysis is nonlinear when large deflection is on or a part
    material has bilinear isotropic hardening; CalculiX then solves it in
    increments.
    """

    KIND = "fea_solver"
    TITLE = "Solver"

    def declare(self) -> None:
        self.create_property("analysis_type", "Static Structural", widget_type="combo", items=FEA_ANALYSIS_TYPES)
        self.create_property("large_deflection", False, widget_type="bool")
        self.create_property("num_modes", 6, widget_type="int")
        # Modal search band in Hz; zero leaves that end open.
        self.create_property("min_frequency_hz", 0.0, widget_type="float")
        self.create_property("max_frequency_hz", 0.0, widget_type="float")
        # Modal analysis about the state the loads of the first load case put the part in.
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
        self.create_property("output_format", "ASCII", widget_type="combo", items=("ASCII", "Binary"))
        self.create_property("allow_partial_results", False, widget_type="bool")
        # Thermal / Dynamics / Harmonic / Buckling / Submodel / Wear settings
        self.create_property("steady_state", True, widget_type="bool")
        self.create_property("dynamic_explicit", False, widget_type="bool")
        self.create_property("dynamic_alpha", -0.05, widget_type="float")
        self.create_property("modal_damping_ratio", 0.02, widget_type="float")
        self.create_property("rayleigh_alpha", 0.0, widget_type="float")
        self.create_property("rayleigh_beta", 0.0, widget_type="float")
        self.create_property("ssd_min_freq_hz", 10.0, widget_type="float")
        self.create_property("ssd_max_freq_hz", 1000.0, widget_type="float")
        self.create_property("ssd_data_points", 20, widget_type="int")
        self.create_property("ssd_bias", 3.0, widget_type="float")
        self.create_property("ssd_harmonic", True, widget_type="bool")
        self.create_property("coriolis", False, widget_type="bool")
        self.create_property("submodel_global_frd", "", widget_type="string")
        self.create_property("submodel_step", 1, widget_type="int")
        self.create_property("slip_wear_cycles", 5, widget_type="int")
        self.create_property("slip_wear_coeff", 1e-8, widget_type="float")
        self.create_property("slip_wear_hardness", 1.0, widget_type="float")
        self.create_property("slip_wear_scale", 1.0, widget_type="float")
        # *CONTROLS overrides (comma-separated values or blank for default)
        self.create_property("controls_reset", False, widget_type="bool")
        self.create_property("controls_time_inc", "", widget_type="string")
        self.create_property("controls_field", "", widget_type="string")
        self.create_property("controls_contact", "", widget_type="string")
        self.create_property("controls_line_search", "", widget_type="string")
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
        self.create_property("initial_temperature_c", 20.0, widget_type="float")
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("external_timeout_s", 3600.0, widget_type="float")

    # Folder of a Write Input File request: the solver input is written there
    # and the solver is not started. Never saved with the study.
    input_file_dir: str | None = None

    @property
    def is_modal(self) -> bool:
        return str(self.get_property("analysis_type") or "") == "Modal"

    def calculix_analysis_type(self, *, plastic: bool) -> str:
        """CalculiX step of a static analysis with or without plastic materials."""
        if plastic:
            return "Nonlinear (Plastic)"
        return "Nonlinear (Geometric)" if bool(self.get_property("large_deflection")) else "Linear"

    def _parse_controls_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if bool(self.get_property("controls_reset")):
            out["reset"] = True
        for prop, key in (
            ("controls_time_inc", "time_incrementation"),
            ("controls_field", "field"),
            ("controls_contact", "contact"),
            ("controls_line_search", "line_search"),
        ):
            raw = str(self.get_property(prop) or "").strip()
            if raw:
                out[key] = [tok.strip() or None for tok in raw.split(",")]
        return out

    def step_control_values(self) -> dict[str, Any]:
        """Manual increment controls, equation solver, and *CONTROLS overrides."""
        out: dict[str, Any] = {}
        if str(self.get_property("step_controls") or "") == "Manual":
            for name in ("initial_increment", "min_increment", "max_increment", "max_increments"):
                out[name] = self.get_property(name)
            tp = float(self.get_property("time_period") or 1.0)
            if abs(tp - 1.0) > 1e-12:
                out["time_period"] = tp
        if bool(self.get_property("direct_increment")):
            out["direct"] = True
        eq_solver = str(self.get_property("equation_solver") or "Default").strip()
        if eq_solver and eq_solver != "Default":
            out["equation_solver"] = eq_solver
        ctrls = self._parse_controls_dict()
        if ctrls:
            out["controls"] = ctrls
        return out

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

    def contact_options(self):
        """The settings all contact interfaces share, for the CalculiX input."""
        from pylcss.cae.solver_backends.calculix_assembly import ContactOptions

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
            initial_temperature=self.initial_temperature(),
        )
        config.timeout_s = config.validated_timeout()
        return config

    def initial_temperature(self) -> float | None:
        """The initial temperature of the model in °C, or None when it is not set."""
        if not self.has_property("initial_temperature_enabled") or not bool(
            self.get_property("initial_temperature_enabled")
        ):
            return None
        value = require_number(self.get_property("initial_temperature_c"), "Initial temperature")
        if value <= -273.15:
            raise StudyError("Initial temperature must be above absolute zero (-273.15 °C).")
        return value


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
                raise StudyError(f"Connection {part_name}: review the selection set {scope_name!r}.")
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


def run_static(
    components: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    settings: FEASolverSettings,
    cancel_callback: CancelCallback | None = None,
    job_name: str = "pylcss_calculix",
    *,
    selection_sets: dict | None = None,
) -> dict[str, Any]:
    """Solve one static load case on one part or a bonded assembly."""
    from pylcss.cae.solver_backends import (
        SolverBackendError,
        run_calculix_assembly,
        run_calculix_static,
    )

    sectioned = len(components) == 1 and (
        components[0].get("beam_section") is not None or hasattr(components[0]["mesh"], "shell_thickness")
    )
    if not sectioned:
        _check_solid_meshes([component["mesh"] for component in components])
    if not constraints:
        raise StudyError("Add at least one support.")
    if not loads and not _has_prescribed_displacement(constraints):
        raise StudyError("Add at least one load or a non-zero prescribed displacement.")
    has_gap = any(
        str(c.get("support_type") or c.get("type") or "").strip().lower() in ("compression-only", "compression_only")
        for c in constraints
    )
    analysis_type = settings.calculix_analysis_type(
        plastic=any(bool(component["material"].get("plastic")) for component in components)
    )
    if has_gap and analysis_type == "Linear":
        analysis_type = "Nonlinear (Geometric)"
    step_controls = settings.step_control_values()
    common = {
        "constraints": constraints,
        "loads": loads,
        "config": settings.run_config(job_name, cancel_callback),
        "visualization_mode": settings.get_property("visualization"),
        "analysis_type": analysis_type,
        "deformation_scale": settings.get_property("deformation_scale"),
        "step_controls": step_controls,
    }
    try:
        if len(components) == 1:
            if components[0].get("beam_section") is not None:
                common["beam_section"] = components[0]["beam_section"]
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
            contact_pairs=_scoped_contact_pairs(
                components, settings.get_property("contact_pairs") or [], selection_sets or {},
            ),
            contact_options=settings.contact_options(),
            **common,
        )
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc


def run_modal(
    component: dict[str, Any],
    constraints: list[dict[str, Any]],
    settings: FEASolverSettings,
    cancel_callback: CancelCallback | None = None,
    loads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Natural frequencies and mode shapes of one part.

    ``loads`` prestress the part: the modes are those of the loaded state.
    """
    from pylcss.cae.solver_backends import SolverBackendError
    from pylcss.cae.solver_backends.calculix_modal import run_calculix_modal
    from pylcss.cae.solver_backends.validation import integer

    _check_solid_meshes([component["mesh"]])
    material = component["material"]
    rho = float(material.get("rho", 0.0) or 0.0)
    if not math.isfinite(rho) or rho <= 0.0:
        raise StudyError("Modal analysis needs a material density greater than zero.")
    prestress = list(loads or []) if bool(settings.get_property("prestressed_modal")) else []
    if bool(settings.get_property("prestressed_modal")) and not prestress:
        raise StudyError("Prestressed modal analysis needs a load to stress the part.")
    try:
        return run_calculix_modal(
            mesh=component["mesh"],
            material=material,
            constraints=constraints,
            num_modes=integer(settings.get_property("num_modes"), label="Number of modes", minimum=1),
            active_mode=integer(settings.get_property("active_mode"), label="Active mode", minimum=1),
            config=settings.run_config("pylcss_modal", cancel_callback),
            deformation_scale=settings.get_property("deformation_scale"),
            loads=prestress or None,
            min_frequency_hz=float(settings.get_property("min_frequency_hz") or 0.0),
            max_frequency_hz=float(settings.get_property("max_frequency_hz") or 0.0),
        )
    except SolverBackendError as exc:
        raise StudyError(str(exc)) from exc


def parse_cfc(raw_value: Any, default: int) -> int:
    """Channel frequency class from a setting such as "600" or "CFC 600"."""
    text = str(default if raw_value in (None, "") else raw_value).strip().upper()
    if text.startswith("CFC"):
        text = text[3:].strip()
    return int(text)


class CrashSolverSettings(SettingsBlock):
    """OpenCourant explicit dynamics: duration, output and time step."""

    KIND = "crash_solver"
    TITLE = "Solver"

    def declare(self) -> None:
        # 10 ms lets a 10 m/s impactor travel 100 mm; crush events usually
        # need 10 to 60 ms to bring the impactor to rest.
        self.create_property("end_time", 10.0, widget_type="float")
        self.create_property("n_frames", 50, widget_type="int")
        # Time histories resolve force and acceleration peaks more finely
        # than the animation frames.
        self.create_property("history_samples", 1001, widget_type="int")
        self.create_property("acceleration_cfc", "60", widget_type="combo", items=CFC_CLASSES)
        self.create_property("force_cfc", "600", widget_type="combo", items=CFC_CLASSES)
        # Effective plastic strain shows where a crash part folds and absorbs energy.
        self.create_property("visualization", "Plastic Strain", widget_type="combo", items=CRASH_VISUALIZATIONS)
        self.create_property("disp_scale", 1.0, widget_type="float")
        self.create_property("enable_mass_scaling", False, widget_type="bool")
        # Target time step of nodal mass scaling (Radioss /DT/NODA/CST).
        self.create_property("mass_scaling_target_dt", 0.0, widget_type="float")
        # Courant safety factor of the mass-neutral time-step policy.
        self.create_property("time_step_scale", 0.9, widget_type="float")
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("external_timeout_s", 1800.0, widget_type="float")
        # Spot-weld connections of a multi-part model: rows of {"parts": [A, B],
        # "pitch_mm", "diameter_mm", "normal_failure_kN", "shear_failure_kN"}.
        self.create_property("spot_welds", [], widget_type="spot_welds")

    # Folder of a Write Input File request; see FEASolverSettings.
    input_file_dir: str | None = None

    def rename_contact_part(self, old: str, new: str) -> None:
        """Keep the spot-weld connections of a renamed part."""
        rows = []
        for row in self.get_property("spot_welds") or []:
            parts = [new if str(name) == old else name for name in row.get("parts") or []]
            rows.append({**row, "parts": parts})
        self.set_property("spot_welds", rows)

    def remove_contact_part(self, name: str) -> None:
        """Drop the spot-weld connections of a removed part."""
        self.set_property(
            "spot_welds",
            [row for row in self.get_property("spot_welds") or []
             if name not in [str(part) for part in row.get("parts") or []]],
        )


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
    mass_scaling = bool(settings.get_property("enable_mass_scaling"))
    try:
        n_frames = int(settings.get_property("n_frames") or 0)
        history_samples = int(settings.get_property("history_samples") or 0)
        end_time = float(settings.get_property("end_time") or 0.0)
        timeout_s = float(settings.get_property("external_timeout_s") or 0.0)
        time_step_scale = 0.9 if mass_scaling else float(settings.get_property("time_step_scale"))
        acceleration_cfc = parse_cfc(settings.get_property("acceleration_cfc"), 60)
        force_cfc = parse_cfc(settings.get_property("force_cfc"), 600)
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
    if history_samples < 50:
        warnings.append("Low time-history resolution; peaks may be unresolved.")
    from .meshing import shell_thickness_warning, solid_skin_warning

    for mesh_warning in (solid_skin_warning(mesh), shell_thickness_warning(mesh)):
        if mesh_warning:
            warnings.append(mesh_warning)

    mass_scaling_dt = 0.0
    if mass_scaling:
        mass_scaling_dt = float(settings.get_property("mass_scaling_target_dt") or 0.0)
        if not math.isfinite(mass_scaling_dt) or mass_scaling_dt <= 0.0:
            raise StudyError("Mass scaling needs a target time step greater than zero.")

    project_dir = settings._project_dir
    config = ExternalRunConfig(
        work_dir=settings.input_file_dir or _project_path(settings.get_property("external_work_dir"), project_dir),
        run_solver=not settings.input_file_dir,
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
