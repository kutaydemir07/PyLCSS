# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Connection to the external solvers. The modules here write the input files from the mesh,
materials and loads of a study, start the solver, and read its results.
"""

from pylcss.cae.solver_backends.base import ExternalRunConfig, SolverBackendError
from pylcss.cae.solver_backends.opencourant import run_opencourant_crash

__all__ = [
    "ExternalRunConfig",
    "SolverBackendError",
    "run_opencourant_crash",
]
