# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A support."""

from __future__ import annotations

from functools import partial

from pylcss.cae.studies.acting_conditions import support_types
from pylcss.cae.studies.conditions import CRASH_SUPPORT_LABELS, SUPPORT_LABELS
from pylcss.cae.studies.model import Study
from pylcss.translation import tr

from ..forms import Field
from ..motion_entry import motion_field
from .acting_time import axes_fields, step_and_time_fields
from .rules import one_of


def support_layout(study: Study) -> list:
    sectioned = study.has_sections
    labels = CRASH_SUPPORT_LABELS if sectioned or study.kind == "crash" else SUPPORT_LABELS
    fields: list = [Field("support_type", tr("Type"), items=list(support_types(study)), labels=labels)]
    if study.uses_calculix and not sectioned:
        fields += _solid_support_fields()
    displacement = one_of("support_type", "Displacement")
    fields += [motion_field(f"displacement_{axis}", tr("Displacement {axis} (mm)", axis=axis.upper()), displacement)
               for axis in study.axes]
    if sectioned:
        fields += [motion_field(f"rotation_{axis}", tr("Rotation {axis} (rad)", axis=axis.upper()), displacement)
                   for axis in "xyz"]
    if study.uses_calculix:
        fields += [*axes_fields(study), *step_and_time_fields(study)]
    return fields


def _solid_support_fields() -> list[Field]:
    cylindrical = one_of("support_type", "Cylindrical")
    elastic = one_of("support_type", "Elastic Support")
    compression_only = one_of("support_type", "Compression-Only")
    submodel = one_of("support_type", "Submodel")
    return [
        Field("cylindrical_radial_fixed", tr("Radial fixed"), cylindrical),
        Field("cylindrical_axial_fixed", tr("Axial fixed"), cylindrical),
        Field("cylindrical_tangential_fixed", tr("Tangential fixed"), cylindrical),
        Field("stiffness_direction", tr("Direction"), elastic),
        Field("stiffness_mode", tr("Given as"), elastic),
        *_stiffness_fields(elastic),
        Field("gap_spring_stiffness", tr("Gap stiffness (N/mm³)"), compression_only, minimum=0.0),
        Field("gap_clearance", tr("Initial clearance (mm)"), compression_only, minimum=0.0),
        Field("temperature_c", tr("Temperature (°C)"), one_of("support_type", "Fixed Temperature")),
        Field("submodel_global_frd", tr("Global FRD file"), submodel),
        Field("submodel_step", tr("Global step number"), submodel, minimum=1),
    ]


def _stiffness_fields(elastic) -> list[Field]:
    """The stiffness of an elastic support, per area or for the whole face."""
    fields = []
    for mode, unit in (("Per Area", "N/mm³"), ("Total", "N/mm")):
        def shown(block, mode=mode, *, along_axes: bool) -> bool:
            return (elastic(block) and block.get_property("stiffness_mode") == mode
                    and (block.get_property("stiffness_direction") == "Global Axes") == along_axes)

        fields.append(Field("foundation_stiffness", tr("Stiffness ({unit})", unit=unit),
                            partial(shown, along_axes=False), minimum=0.0))
        fields += [
            Field(f"foundation_stiffness{suffix}", tr("Stiffness {axis} ({unit})", axis=axis, unit=unit),
                  partial(shown, along_axes=True), minimum=0.0)
            for axis, suffix in (("X", ""), ("Y", "_y"), ("Z", "_z"))]
    return fields
