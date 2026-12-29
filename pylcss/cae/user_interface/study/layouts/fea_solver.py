# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The analysis of an FEA study."""

from __future__ import annotations

from pylcss.cae.studies.model import Study
from pylcss.cae.studies.plane_model import PLANE_ANALYSES
from pylcss.cae.studies.solvers import FEA_ANALYSIS_TYPES, MODE_COUNT_ANALYSES, THERMAL_ANALYSES
from pylcss.cae.studies.time_curves import starts_at_once
from pylcss.translation import tr

from ..analysis_steps import AnalysisStepList
from ..forms import Field, Section
from .rules import one_of
from .solver_run import LARGE_DEFLECTION_TIP, solver_run_fields


def _analysis_types(study: Study) -> list[str]:
    if not study.is_plane:
        return list(FEA_ANALYSIS_TYPES)
    possible = PLANE_ANALYSES | {"Multi-Step", study.fea_solver.get_property("analysis_type")}
    return [name for name in FEA_ANALYSIS_TYPES if name in possible]


def fea_solver_layout(study: Study) -> list:
    modal = one_of("analysis_type", "Modal")

    def modes_based(block) -> bool:
        return bool(block.procedures() & (MODE_COUNT_ANALYSES | {"Buckling"}))

    thermal_type = one_of("analysis_type", "Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical")
    modal_dyn = one_of("analysis_type", "Modal Dynamic", "Steady-State Dynamics")
    ssd = one_of("analysis_type", "Steady-State Dynamics")
    submod = one_of("analysis_type", "Submodel")
    wear = one_of("analysis_type", "Slip Wear")

    def uses_increments(_block) -> bool:
        return study.solves_in_increments()

    def manual_increments(block) -> bool:
        return block.get_property("step_controls") == "Manual"

    def bounded_increments(block) -> bool:
        return manual_increments(block) and not block.get_property("direct_increment")

    def direct_dynamic(block) -> bool:
        return "Dynamic" in block.procedures()

    def rayleigh(block) -> bool:
        return direct_dynamic(block) or modal_dyn(block) and block.get_property("damping_model") == "Rayleigh"

    def has_temperatures(block) -> bool:
        return bool(block.procedures() & THERMAL_ANALYSES) or any(
            load.get_property("load_type") == "Body Temperature" for load in study.acting_loads()
        ) or any(part.material.depends_on_temperature() for part in study.parts)

    def has_duration(block) -> bool:
        """The time of a static analysis only counts the load up, unless a load follows a curve over it."""
        return block.get_property("analysis_type") != "Multi-Step" and (
            starts_at_once(study) or block.get_property("time_period") != 1.0
            or any(condition.get_property("time_curve") for condition in [*study.supports, *study.loads]))

    fields: list = [
        Field("analysis_type", tr("Analysis type"), items=_analysis_types(study)),
        Field("analysis_steps", tr("Steps"), one_of("analysis_type", "Multi-Step"),
              tooltip=tr("A support or load acts in its target step, or in every step if it has none."),
              titled=False, editor=lambda block, commit: AnalysisStepList(block, commit)),
        Field("large_deflection", tr("Large deflection"),
              one_of("analysis_type", "Static Structural", "Dynamic", "Coupled Thermo-Mechanical",
                  "Uncoupled Thermo-Mechanical", "Submodel", "Slip Wear", "Complex Frequency"),
              tooltip=LARGE_DEFLECTION_TIP),
        Field("steady_state", tr("Steady state"), thermal_type,
              tooltip=tr("Off: transient thermal or thermo-mechanical analysis.")),
        Field("time_period", tr("Duration (s)"), has_duration, minimum=0.0),
        Field("num_modes", tr("Number of modes"), modes_based, minimum=1, maximum=200),
        Field("min_frequency_hz", tr("Range minimum (Hz)"), modal, minimum=0.0, special_zero=tr("None")),
        Field("max_frequency_hz", tr("Range maximum (Hz)"), modal, minimum=0.0, special_zero=tr("None")),
        Field("initial_temperature_c", tr("Initial temperature (°C)"), has_temperatures, minimum=-273.0,
              tooltip=tr("Temperature of the parts at the start. Thermal strain is measured from it.")),
        Field("prestressed_modal", tr("Prestressed"), modal,
              tooltip=tr("Computes the modes of the part under its static loads.")),
        Field("dynamic_alpha", tr("Numerical damping α (HHT)"), direct_dynamic, minimum=-1.0 / 3.0, maximum=0.0),
        Field("damping_model", tr("Damping"), modal_dyn),
        Field("modal_damping_ratio", tr("Damping ratio ζ"), lambda block: modal_dyn(block) and not rayleigh(block),
              minimum=0.0, maximum=1.0),
        Field("rayleigh_alpha", tr("Rayleigh α (1/s)"), rayleigh, minimum=0.0),
        Field("rayleigh_beta", tr("Rayleigh β (s)"), rayleigh, minimum=0.0),
        Field("ssd_min_freq_hz", tr("Lowest frequency (Hz)"), ssd, minimum=0.0),
        Field("ssd_max_freq_hz", tr("Highest frequency (Hz)"), ssd, minimum=0.0),
        Field("ssd_data_points", tr("Frequency points"), ssd, minimum=2, maximum=500,
              tooltip=tr("Points between two neighboring natural frequencies. They lie closer together near "
                         "the natural frequencies.")),
        Field("submodel_global_frd", tr("Global FRD file"), submod),
        Field("submodel_step", tr("Global step number"), submod, minimum=1),
        Field("slip_wear_cycles", tr("Wear cycles"), wear, minimum=1, maximum=500,
              tooltip=tr("Number of analyses in a row. After each one the wear is removed from the "
                         "contact surface.")),
        Field("slip_wear_coeff", tr("Archard wear coefficient k"), wear, minimum=0.0,
              tooltip=tr("Dimensionless. The wear depth is k / H times the contact pressure integrated "
                         "over the sliding distance of the step.")),
        Field("slip_wear_hardness", tr("Surface hardness H (MPa)"), wear, minimum=0.0,
              tooltip=tr("Hardness of the worn surface. Leave it at 1 to enter k as a specific wear rate in mm²/N.")),
        Field("slip_wear_scale", tr("Load cycles per wear cycle"), wear, minimum=0.0,
              tooltip=tr("Number of load cycles that one wear cycle stands for (cycle jump). Its "
                         "wear depth is multiplied by this number. If it is too large, the contact "
                         "pressure jumps from cycle to cycle.")),
    ]
    fields.append(Section(tr("Increments"), [
        Field("step_controls", tr("Increment size")),
        Field("direct_increment", tr("Fixed increments"), manual_increments),
        Field("initial_increment", tr("Initial increment (s)"), bounded_increments, minimum=0.0),
        Field("initial_increment", tr("Increment (s)"),
              lambda block: manual_increments(block) and not bounded_increments(block), minimum=0.0),
        Field("min_increment", tr("Minimum increment (s)"), bounded_increments, minimum=0.0),
        Field("max_increment", tr("Maximum increment (s)"), bounded_increments, minimum=0.0),
        Field("max_increments", tr("Maximum number of increments"), bounded_increments, minimum=1),
    ], visible=uses_increments, collapsed=study.solver.get_property("step_controls") != "Manual"))
    fields.append(Section(tr("Solver"), [
        Field("equation_solver", tr("Equation solver")),
        Field("allow_partial_results", tr("Load results even if not converged"),
              tooltip=tr("Reads the increments that were solved before CalculiX stopped.")),
        *solver_run_fields(),
    ], collapsed=True))
    return fields
