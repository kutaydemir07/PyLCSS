# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Along which axes and when a load or support acts, and by which curve it changes."""

from __future__ import annotations

from functools import partial

from pylcss.cae.studies.coordinate_systems import takes_angles, takes_axes
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.time_curves import can_follow_time, curve_points, starts_at_once
from pylcss.translation import tr

from ..axes_choice import AxesChoice
from ..curve_table import CurveTable
from ..forms import Field, Section
from .rules import Rule


def in_multi_step(study: Study) -> Rule:
    """Shown while the analysis has several steps, whatever the condition says."""
    return lambda _block: study.kind == "fea" and study.solver.get_property("analysis_type") == "Multi-Step"


def _curve_problem(rows) -> str | None:
    try:
        curve_points(rows)
    except StudyError as exc:
        return str(exc)
    return None


def step_and_time_fields(study: Study) -> list:
    def curve_editor(block, commit):
        return CurveTable(
            block, "time_curve", commit,
            headers=(tr("Time (s)"), tr("Factor")),
            check=_curve_problem,
            empty_text=tr("Empty: the full value acts from the start.") if starts_at_once(study) else
            tr("Empty: the value grows evenly over the step."),
        )

    return [
        Field("step_name", tr("Target step"), in_multi_step(study),
              tooltip=tr("Steps in which this acts, for example Step-2 or Step-1, Step-3. Empty: every step. It is "
                         "removed in all other steps.")),
        Section(tr("Change over time"), [
            Field("time_curve", tr("Time curve"),
                  tooltip=tr("The factor multiplies the entered value. The time counts from the start of the step. "
                             "After the last point the factor stays."),
                  wide=True, editor=curve_editor),
        ], visible=lambda block: can_follow_time(study, block), collapsed=True),
    ]


def axes_fields(study: Study) -> list[Field]:
    """Along which axes the components of a load or support count."""
    def turned(block) -> bool:
        return takes_angles(block) and block.get_property("vector_frame") == "Rotated Cartesian"

    return [
        Field("csys_name", tr("Axes"),
              lambda block: takes_axes(study, block) or bool(block.get_property("csys_name")) or turned(block),
              editor=partial(AxesChoice, study, name="csys_name")),
        *(Field(f"vector_angle_{axis}", tr("Rotation {axis} (°)", axis=axis.upper()), turned,
                tooltip=None if study.is_plane else tr("Turned about the global axes, first X, then Y, then Z."))
          for axis in ("z" if study.is_plane else "xyz")),
    ]
