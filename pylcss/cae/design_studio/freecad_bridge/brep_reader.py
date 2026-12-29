# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Read the BREP file that FreeCAD exported, and the JSON file beside it with the spreadsheet
parameters, objects and FEM definitions. Missing or outdated geometry is told apart from an empty
document.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# CadQuery is imported only here, because it is slow and FreeCAD may not be used at all
def _occt_modules():
    """Return the BREP reader, shape, builder, and CadQuery wrapper classes."""
    from cadquery.occ_impl.shapes import Shape as ShapeCls  # type: ignore

    try:
        from OCP.BRepTools import BRepTools  # type: ignore
        from OCP.TopoDS import TopoDS_Shape  # type: ignore
        from OCP.BRep import BRep_Builder  # type: ignore
    except ImportError as exc:  # pragma: no cover - OCP shape mismatch
        raise ImportError(
            "The BREP file cannot be read because OCP, the OpenCASCADE module of CadQuery, cannot "
            "be imported. Is cadquery installed? Original error: " + str(exc)
        ) from exc
    return BRepTools, TopoDS_Shape, BRep_Builder, ShapeCls


@dataclass
class FreeCadImportedShape:
    """Geometry and data of one FreeCAD document."""

    shape: Any  # cadquery.Shape
    sidecar: Dict[str, Any] = field(default_factory=dict)
    brep_path: Optional[Path] = None
    fcstd_path: Optional[Path] = None

    @property
    def parameters(self) -> Dict[str, float]:
        return dict(self.sidecar.get("parameters", {}) or {})


def read_brep_from_fcstd(fcstd_path: Path | str) -> Optional[FreeCadImportedShape]:
    """Load the BREP and JSON files beside ``fcstd_path``.

    Returns None if neither BREP nor metadata is available. When only metadata
    is available, or geometry is stale/unreadable, returns a container with
    shape=None so callers can distinguish pending documents from bad exports.
    """
    fcstd_path = Path(fcstd_path).resolve()
    brep_path = fcstd_path.with_suffix(".brep")
    sidecar_path = fcstd_path.with_suffix(".fcmeta.json")

    sidecar: Dict[str, Any] = {}
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Sidecar JSON %s unreadable: %s", sidecar_path, exc)

    if not brep_path.is_file():
        logger.debug(
            "No BREP file next to %s. The document has not been saved in FreeCAD yet, or the "
            "export macro is not installed.",
            fcstd_path.name,
        )
        if sidecar:
            # The JSON file is still useful, for example for the parameters.
            return FreeCadImportedShape(
                shape=None,
                sidecar=sidecar,
                brep_path=None,
                fcstd_path=fcstd_path,
            )
        return None

    # Do not use geometry that is older than the FreeCAD document.
    # This happens when the save observer failed or FreeCAD was closed before
    # the BREP export completed.
    try:
        if (
            fcstd_path.is_file()
            and brep_path.stat().st_mtime_ns < fcstd_path.stat().st_mtime_ns
        ):
            logger.warning(
                "BREP %s is older than %s, so it is not used.",
                brep_path.name,
                fcstd_path.name,
            )
            return FreeCadImportedShape(
                shape=None,
                sidecar=sidecar,
                brep_path=brep_path,
                fcstd_path=fcstd_path,
            )
    except OSError:
        pass

    try:
        BRepTools, TopoDS_Shape, BRep_Builder, ShapeCls = _occt_modules()
    except ImportError:
        logger.exception("The BREP file cannot be read because OCP cannot be imported.")
        return FreeCadImportedShape(
            shape=None,
            sidecar=sidecar,
            brep_path=brep_path,
            fcstd_path=fcstd_path,
        )

    occ_shape = TopoDS_Shape()
    builder = BRep_Builder()
    ok = BRepTools.Read_s(occ_shape, str(brep_path), builder)
    if not ok or occ_shape.IsNull():
        logger.warning("BRepTools.Read failed for %s", brep_path)
        # Without a BREP file the document is still empty; a BREP file that cannot be read is an error.
        return FreeCadImportedShape(
            shape=None,
            sidecar=sidecar,
            brep_path=brep_path,
            fcstd_path=fcstd_path,
        )

    cq_shape = ShapeCls.cast(occ_shape)
    return FreeCadImportedShape(
        shape=cq_shape,
        sidecar=sidecar,
        brep_path=brep_path,
        fcstd_path=fcstd_path,
    )
