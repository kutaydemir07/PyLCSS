# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The design criteria of a generative study, on their page and in the report."""

from __future__ import annotations

from functools import partial

from pylcss.cae.design_studio.topology_optimization.optimization.problem import CONVERGENCE_WINDOW
from pylcss.cae.studies.generative_design.bodies import design_part
from pylcss.cae.studies.generative_design.job import MOST_CORRECTIONS
from pylcss.cae.studies.generative_design.methods import ADDITIVE, CASTING, CUTTING, DIRECTIONS, METHODS, MILLING
from pylcss.cae.studies.generative_design.settings import MASS_UNITS, SHARE_OF_SPACE
from pylcss.cae.user_interface.study.forms import Field, Section
from pylcss.cae.user_interface.topology.layout import MIRROR_PLANES
from pylcss.translation import tr

from .editors import MaterialList, PriceTable, RateTable, SeveralChoices, choices_text, prices_text, rates_text


def _maximizes_stiffness(settings) -> bool:
    return not settings.minimizes_mass


def _uses(method: str):
    return lambda settings: method in (settings.get_property("methods") or ())


def _estimates(settings) -> bool:
    return bool(settings.get_property("estimate_cost"))


def _choices(name: str, label: str, choices, *, visible=None, tooltip: str = "", rows: int) -> Field:
    return Field(name, label, visible=visible, tooltip=tooltip, wide=True,
                 editor=partial(SeveralChoices, name=name, choices=choices, rows=rows),
                 text=lambda settings: choices_text(settings, name))


def _directions(method: str, label: str, tooltip: str) -> Field:
    name, choices, _message = DIRECTIONS[method]
    # The directions along one axis are below each other.
    return _choices(name, label, choices, visible=_uses(method), tooltip=tooltip, rows=len(choices) // 3)


def criteria_layout(study) -> list[Section]:
    """The sections of the page, in the order of the work."""
    main = lambda: str(design_part(study).material.get_property("preset"))  # noqa: E731
    materials = lambda: list(dict.fromkeys(  # noqa: E731
        [main(), *(study.solver.get_property("additional_materials") or [])]))
    return [
        Section(tr("Goal"), [
            Field("goal", tr("Objective"),
                  tooltip=tr("Minimize mass subject to stress and displacement limits, or maximize stiffness "
                             "at each specified mass.")),
            Field("mass_targets", tr("Mass limits"), visible=_maximizes_stiffness, numbers="list",
                  tooltip=tr("Separate limits with commas. Use a decimal point for fractional values.")),
            Field("mass_unit", tr("Mass unit"), visible=_maximizes_stiffness, items=MASS_UNITS,
                  labels={SHARE_OF_SPACE: tr("% of the design space")}),
            Field("validation_yield_safety_factor", tr("Minimum safety factor"), minimum=1.0,
                  tooltip=tr("Yield strength divided by the design stress in each load case.")),
            Field("validation_displacement_limit_mm", tr("Displacement limit (mm)"), minimum=0.0,
                  special_zero=tr("No limit")),
            Field("load_aggregation", tr("Load cases"), visible=lambda _settings: len(study.load_cases) > 1,
                  labels={"Weighted Sum": tr("Weighted sum"), "Worst Case": tr("Worst case")},
                  tooltip=tr("Weighted sum adds the compliances of the load cases with their weights. Worst case "
                             "improves the load case with the largest compliance.")),
        ]),
        Section(tr("Manufacturing"), [
            _choices("methods", tr("Methods"), METHODS, rows=len(METHODS),
                     tooltip=tr("Generate a separate design for each manufacturing method.")),
            _directions(ADDITIVE, tr("Build directions"), tr("Generate one design per build direction.")),
            Field("overhang_angle", tr("Overhang angle (°)"), visible=_uses(ADDITIVE), minimum=30.0, maximum=70.0,
                  tooltip=tr("Minimum unsupported surface angle measured from the build plate.")),
            _directions(MILLING, tr("Tool directions"),
                        tr("All selected tool approaches apply to the same part.")),
            Field("tool_diameter", tr("Tool diameter (mm)"), visible=_uses(MILLING), minimum=0.001,
                  tooltip=tr("Cutter diameter used to estimate pocket access.")),
            Field("tool_length", tr("Tool length (mm)"), visible=_uses(MILLING), minimum=0.001,
                  tooltip=tr("From the tip to the tool holder. The holder does not fit into deeper pockets that are "
                             "narrower than itself.")),
            Field("head_diameter", tr("Tool holder diameter (mm)"), visible=_uses(MILLING), minimum=0.001),
            _directions(CUTTING, tr("Cutting axes"),
                        tr("Waterjet, laser or wire cut a plate along this axis. Each axis gives a design of its own.")),
            _directions(CASTING, tr("Draw directions"),
                        tr("The mold opens in this direction, so the design gets no undercuts. ± has one half on each "
                           "side. Draft angles are added later in CAD.")),
            Field("topology_minimum_solid_size_mm", tr("Minimum member size (mm)"), minimum=0.0,
                  special_zero=tr("Automatic"),
                  tooltip=tr("Ribs and walls get about this thick or thicker. Automatic is three elements.")),
            Field("symmetry_axes", tr("Mirror symmetry"), labels=MIRROR_PLANES,
                  tooltip=tr("The planes go through the middle of the design space.")),
        ]),
        Section(tr("Materials"), [
            Field("additional_materials", tr("Materials"), titled=False, wide=True,
                  editor=partial(MaterialList, main),
                  text=lambda settings: choices_text(settings, "additional_materials")),
        ]),
        Section(tr("Cost"), [
            Field("estimate_cost", tr("Estimate cost per part"),
                  tooltip=tr("Enter material prices, fixed costs and processing rates.")),
            Field("currency", tr("Currency"), visible=_estimates),
            Field("material_prices", tr("Material prices"), visible=_estimates, wide=True,
                  editor=partial(PriceTable, materials), text=prices_text),
            Field("method_costs", tr("Processing"), visible=_estimates, wide=True, editor=RateTable, text=rates_text),
        ], collapsed=lambda settings: not _estimates(settings)),
        Section(tr("Mesh"), [
            Field("voxel_size", tr("Element size (mm)"), minimum=0.0, special_zero=tr("Automatic")),
            Field("voxel_mesh_quality", tr("Resolution"),
                  visible=lambda settings: not float(settings.get_property("voxel_size") or 0.0)),
        ]),
        Section(tr("Solver settings"), [
            Field("parallel_designs", tr("Parallel designs"), minimum=0, maximum=16, special_zero=tr("Automatic"),
                  tooltip=tr("Automatic uses available memory and physical CPU cores.")),
            Field("max_iter", tr("Maximum iterations"), minimum=1, maximum=10000,
                  tooltip=tr("After its FEA a design can go back to the optimization up to {count} times. The "
                             "iterations are counted anew each time.", count=MOST_CORRECTIONS)),
            Field("tol", tr("Convergence tolerance (%)"), minimum=1e-7, maximum=1.0, scale=100.0,
                  tooltip=tr("The run ends when the objective has changed by less than this over the last "
                             "{count} iterations.", count=CONVERGENCE_WINDOW)),
        ], collapsed=True),
    ]


__all__ = ["criteria_layout"]
