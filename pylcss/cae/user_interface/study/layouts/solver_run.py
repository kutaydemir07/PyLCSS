# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Settings of every program that solves a study."""

from __future__ import annotations

from pylcss.translation import tr

from ..forms import Field


LARGE_DEFLECTION_TIP = tr(
    "The stiffness follows the deformed shape (NLGEOM). Hyperelastic materials and kinematic or combined "
    "hardening always use it.")


def solver_run_fields() -> list[Field]:
    return [
        Field("external_work_dir", tr("Working folder"), special_zero=tr("Temporary"),
              tooltip=tr("Empty: a temporary folder for each run.")),
        Field("external_timeout_s", tr("Time limit (s)"), minimum=1.0),
    ]
