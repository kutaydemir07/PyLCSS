# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A load."""

from __future__ import annotations

from pylcss.cae.solver_backends.plane_section import AXISYMMETRIC
from pylcss.cae.studies.acting_conditions import load_types
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.time_curves import can_have_phase
from pylcss.translation import tr

from ..entries import large_force
from ..forms import Field
from .acting_time import axes_fields, in_multi_step, step_and_time_fields
from .rules import both, one_of


def _load(*types: str):
    return one_of("load_type", *types)


def _by_components(block) -> bool:
    return block.load_type == "Bearing Load" or (
        block.load_type == "Force" and block.get_property("force_definition") != "Magnitude and Direction")


def _directions(study: Study) -> list[str]:
    """Where a weight can pull. A body of revolution is loaded along its axis only."""
    axes = "Y" if study.mesh.get_property("mesh_type") == AXISYMMETRIC else study.axes.upper()
    return [f"{sign}{axis}" for axis in reversed(axes) for sign in "-+"]


def load_layout(study: Study) -> list:
    fields = [Field("load_type", tr("Type"), items=list(load_types(study)))]
    by_components = _load("Force", "Bearing Load")
    if study.uses_calculix:
        by_components = _by_components
        by_magnitude = both(_load("Force"), one_of("force_definition", "Magnitude and Direction"))
        fields += [
            Field("force_definition", tr("Define by"), _load("Force")),
            Field("force_magnitude", tr("Magnitude (N)"), by_magnitude, minimum=0.0, restate=large_force),
            Field("force_direction", tr("Direction"), by_magnitude,
                  items=["-Y", "+Y", "-X", "+X"] if study.is_plane else None),
        ]
    fields += [Field(f"force_{axis}", f"F{axis} (N)", by_components, restate=large_force,
                     tooltip=tr("Total for the selection.")) for axis in study.axes]
    if study.kind != "crash":
        fields += [Field(f"moment_{axis}", f"M{axis} (N·mm)", _load("Moment")) for axis in "xyz"]
    if study.uses_calculix:
        fields.append(
            Field("moment_behavior", tr("Behavior"), _load("Moment"),
                  items=["Deformable"] if study.has_sections else None,
                  tooltip=None if study.has_sections else
                  tr("Deformable: the faces can deform. Rigid: they keep their shape.")))
    fields += [
        Field("pressure", tr("Pressure (MPa)"), _load("Pressure"), minimum=0.0),
        Field("direction", tr("Direction"), _load("Pressure")),
        Field("gravity_accel", tr("Acceleration (m/s²)"), _load("Gravity"), minimum=0.0, scale=1e-3),
        Field("gravity_direction", tr("Direction"), _load("Gravity"), items=_directions(study)),
    ]
    if study.uses_calculix:
        fields += [
            *_pressure_and_body_fields(study),
            *_bolt_fields(study),
            *_heat_fields(),
            Field("phase_deg", tr("Phase angle (°)"), lambda block: can_have_phase(study, block),
                  tooltip=tr("By how much of a cycle the load runs ahead of a load with 0°.")),
            *axes_fields(study),
            *step_and_time_fields(study),
        ]
    return fields


def _pressure_and_body_fields(study: Study) -> list[Field]:
    rotation = _load("Rotational Velocity")
    hydrostatic = _load("Hydrostatic Pressure")
    mapped = _load("Mapped Pressure")
    return [
        Field("rotational_speed_rpm", tr("Speed (rpm)"), rotation, minimum=0.0),
        *([] if study.is_plane else [Field("rotation_axis", tr("Axis"), rotation)]),
        *(Field(f"rotation_origin_{axis}", tr("Axis point {axis} (mm)", axis=axis.upper()), rotation)
          for axis in ("" if study.mesh.get_property("mesh_type") == AXISYMMETRIC else study.axes)),
        Field("fluid_density", tr("Fluid density (kg/m³)"), hydrostatic, minimum=0.0, scale=1e12),
        Field("hydrostatic_direction", tr("Gravity direction"), hydrostatic, items=_directions(study)),
        *(Field(f"zero_level_{axis}", tr("Free surface {axis} (mm)", axis=axis.upper()), hydrostatic)
          for axis in study.axes),
        Field("pressure_expression", tr("Pressure p(x,y,z) (MPa)"), _load("Variable Pressure")),
        Field("mapped_csv_path", tr("Mapped CSV file (x,y,z,p)"), mapped),
        Field("mapped_power", tr("Exponent of the inverse-distance weighting"), mapped, minimum=0.5),
        *(Field(f"edge_load_{axis}", tr("Force {axis} (N/mm)", axis=axis.upper()), _load("Shell Edge Load"))
          for axis in "xyz"),
        *(Field(f"body_force_{axis}", tr("Body force {axis} (N/mm³)", axis=axis.upper()), _load("Body Force"))
          for axis in study.axes),
    ]


def _bolt_fields(study: Study) -> list[Field]:
    bolt = _load("Bolt Pre-Tension")
    return [
        Field("pretension_force", tr("Pretension force (N)"), bolt, minimum=0.0,
              tooltip=tr("Select the cylindrical face of the shank. With several shanks, each bolt gets this force.")),
        Field("pretension_lock_step", tr("Lock from step"), both(bolt, in_multi_step(study)), minimum=2,
              tooltip=tr("From this step on the bolt keeps its length, and its force follows the loads.")),
    ]


def _heat_fields() -> list[Field]:
    convection, radiation = _load("Convection"), _load("Radiation")
    return [
        Field("temperature_c", tr("Temperature (°C)"), _load("Body Temperature")),
        Field("heat_flux_w_mm2", tr("Heat flux (kW/m²)"), _load("Heat Flux")),
        Field("heat_power_w", tr("Heat flow (W)"), _load("Concentrated Heat Flux"), scale=1e-3),
        Field("heat_generation_w_mm3", tr("Heat per volume (kW/m³)"), _load("Body Heat Generation"), scale=1e3),
        Field("film_coefficient", tr("Film coefficient h (W/m²·K)"), convection, minimum=0.0, scale=1e3),
        Field("sink_temperature_c", tr("Sink temperature (°C)"), convection),
        Field("emissivity", tr("Emissivity ε"), radiation, minimum=0.0, maximum=1.0),
        Field("ambient_temperature_c", tr("Ambient temperature (°C)"), radiation),
    ]
