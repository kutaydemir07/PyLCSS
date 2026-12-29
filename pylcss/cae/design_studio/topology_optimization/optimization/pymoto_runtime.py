# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Import pyMOTO without changing the Matplotlib backend."""

from __future__ import annotations

import importlib
import logging
import sys
import threading
from types import ModuleType
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)
_PYMOTO_IMPORT_LOCK = threading.RLock()


class PyMotoDomain(Protocol):
    """Structural interface used from pyMOTO's structured voxel domain."""

    nel: int
    nnodes: int
    dim: int
    elements: np.ndarray
    nodes: np.ndarray

    def get_dofnumber(
        self,
        nodes: np.ndarray,
        dofs: list[int],
        *,
        ndof: int,
    ) -> np.ndarray:
        """Return global degree-of-freedom numbers for the selected nodes."""
        ...


def import_pymoto() -> ModuleType:
    """Import pyMOTO and keep the Matplotlib backend. pyMOTO calls ``matplotlib.use("TkAgg")`` when
    it is imported, which raises an ImportError in a running Qt application. PyLCSS does not use its
    plots.
    """
    with _PYMOTO_IMPORT_LOCK:
        module = sys.modules.get("pymoto") or _import_without_backend()
        module.core_objects.get_init_loc = _caller_of_pymoto
        return module


def _import_without_backend() -> ModuleType:
    import matplotlib

    original_use = matplotlib.use

    def guarded_use(backend: object, *args: object, **kwargs: object) -> object:
        if str(backend or "").strip().lower() == "tkagg":
            logger.debug("Ignored pyMOTO TkAgg request; retaining Matplotlib %s.", matplotlib.get_backend())
            return None
        return original_use(backend, *args, **kwargs)

    matplotlib.use = guarded_use
    try:
        return importlib.import_module("pymoto")
    finally:
        matplotlib.use = original_use


def _caller_of_pymoto() -> tuple[str, int, str]:
    """File, line and function of the first caller outside pyMOTO's core.

    pyMOTO asks for it at every call of a module, for its error messages. Its own version reads the
    source of the whole call stack from disk, which took a tenth of a run.
    """
    core = sys._getframe(1).f_code.co_filename
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename == core:
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name
