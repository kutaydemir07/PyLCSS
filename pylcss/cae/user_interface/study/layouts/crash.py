# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The impact and the run of a crash study."""

from __future__ import annotations

from typing import Callable

from pylcss.cae.studies.model import Study
from pylcss.translation import tr

from ..entries import speed_in_km_h
from ..forms import Field, Section
from ..spot_welds import SpotWeldEditor
from .rules import is_on, one_of
from .solver_run import solver_run_fields


def impact_layout() -> list:
    pole = one_of("impactor_shape", "Rigid pole")
    return [
        Field("application_scope", tr("Scenario"), labels={
            "Fixed specimen + moving impactor": tr("Moving impactor"),
            "Moving body + fixed wall": tr("Moving body"),
            "Prescribed moving wall": tr("Prescribed wall motion"),
        }, tooltip=tr("Moving impactor: a rigid wall with a mass hits the supported part. Moving "
                       "body: the part hits a fixed rigid wall. Prescribed wall motion: the wall "
                       "moves at constant speed.")),
        *(Field(f"velocity_{axis}", tr("Velocity {axis} (m/s)", axis=axis.upper()), restate=speed_in_km_h)
          for axis in "xyz"),
        Field("impactor_mass_kg", tr("Impactor mass (kg)"),
              lambda impact: impact.has_mass() and not impact.moving_body, minimum=0.0),
        Field("impactor_mass_kg", tr("Added mass (kg)"), lambda impact: impact.moving_body, minimum=0.0,
              tooltip=tr("Mass behind the part, for example of the vehicle. It sits at the rear end.")),
        Field("impactor_shape", tr("Impactor shape"),
              tooltip=tr("A pole has no mass. It stands still for a moving body and keeps its speed otherwise.")),
        Field("pole_diameter_mm", tr("Pole diameter (mm)"), pole, minimum=0.0,
              tooltip=tr("FMVSS 214 and Euro NCAP side-pole tests use 254 mm.")),
        Field("pole_axis", tr("Pole axis"), pole),
        Section(tr("Contact"), [
            Field("wall_friction", tr("Wall friction"), minimum=0.0),
            Field("self_contact_enabled", tr("Self-contact"),
                  tooltip=tr("Contact between the folds of a part and between the parts.")),
            Field("self_contact_friction", tr("Self-contact friction"), is_on("self_contact_enabled"), minimum=0.0),
        ]),
    ]


def crash_filter_layout(study: Study) -> list:
    """CFC filters of a crash result: post-processing, set on the Results page."""
    hint = (tr("Channel frequency class of SAE J211 and ISO 6487. A change filters the stored "
               "histories again without a new run."))
    fields = [Field("force_cfc", tr("Force CFC"), tooltip=tr("Rigid-wall force. {hint}", hint=hint))]
    if study.impact.has_mass():
        fields.append(Field("acceleration_cfc", tr("Acceleration CFC"),
                            tooltip=tr("Deceleration pulse. {hint}", hint=hint)))
    return [Section(tr("CFC filters"), fields)]


def crash_solver_layout(study: Study, show_welds: Callable[[], None] | None = None) -> list:
    def weld_editor(block, commit) -> SpotWeldEditor:
        return SpotWeldEditor(block, [part.name for part in study.parts], commit, show_welds)

    return [
        Field("end_time", tr("End time (ms)"), minimum=0.001,
              tooltip=tr("Long enough for the impactor to stop or rebound.")),
        Field("n_frames", tr("Result frames"), minimum=1, maximum=10000),
        *([Section(tr("Spot welds"), [Field("spot_welds", tr("Spot welds"), titled=False, editor=weld_editor)])]
          if len(study.parts) > 1 else []),
        Section(tr("Time step"), [
            Field("mass_scaling", tr("Mass scaling"),
                  tooltip=tr("Adds a little mass at the smallest elements, so that the run takes larger time "
                             "steps. Automatic adds up to 0.2% of the mass at the start.")),
            Field("mass_scaling_target_dt", tr("Time step (ms)"), one_of("mass_scaling", "Set time step"), minimum=0.0),
            Field("time_step_scale", tr("Time-step safety factor"), minimum=0.01, maximum=0.9),
        ]),
        Section(tr("Solver"), solver_run_fields()),
    ]
