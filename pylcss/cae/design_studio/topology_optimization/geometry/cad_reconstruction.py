# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Build the CAD body of a topology result."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cadquery as cq

from .export_formats import topopt_export_formats


def build_topology_cad(
    result: dict[str, Any], stage: Callable[[str], None] = lambda label: None, recovery: Any = None,
) -> tuple[cq.Shape, dict[str, Any]]:
    """The CAD body of a topology result, and a report about it.

    With the *recovery* that its surface was made from, it does not have to be calculated again.
    """
    if 'STEP' not in topopt_export_formats(result):
        raise ValueError('A lattice has no CAD body with smooth faces. Export it as STL or 3MF.')
    from .cad_body.build import build_cad_body

    return build_cad_body(result, stage, recovery)


def built_cad(result: Any) -> Any:
    """The CAD body that was already built for a result, or None."""
    if not isinstance(result, dict) or 'STEP' not in topopt_export_formats(result):
        return None
    report = result.get('cad_reconstruction')
    if not isinstance(report, dict) or not report.get('valid') or report.get('export_ready') is False:
        return None
    return result.get('cad_shape') or result.get('shape')
