# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Non-design layers on chosen CAD faces."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape, BRepOffsetAPI_MakeThickSolid
from OCP.TopAbs import TopAbs_REVERSED

# Height of a layer above its face, as a share of the size of the part
REACH = 1e-3
CHANGED_FACE = "The selected non-design face has changed. Select its faces again."


def design_domain_shape(value: Any) -> cq.Shape:
    """Resolve the same CAD face order used by the viewer, including assemblies."""
    if isinstance(value, dict):
        value = value.get("shape", value.get("components", value.get("geometry")))
    if hasattr(value, "toCompound"):
        value = value.toCompound()
    if isinstance(value, (list, tuple)):
        shapes = [design_domain_shape(item) for item in value if item is not None]
        if not shapes:
            raise ValueError("Add a CAD solid as design space before you select faces.")
        return shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    if hasattr(value, "val"):
        value = value.val()
    if not isinstance(value, cq.Shape) or not value.Solids():
        raise ValueError("Non-design faces need a closed CAD solid as design space.")
    return value


def read_non_design_regions(value: Any) -> list[dict[str, Any]]:
    """Check the chosen faces and the thickness of their layers."""
    try:
        regions = json.loads(value or "[]") if isinstance(value, str) else value
    except (TypeError, ValueError) as exc:
        raise ValueError("A saved selection of non-design faces is not valid.") from exc
    if not isinstance(regions, list):
        raise ValueError("Non-design regions must be a list of face selections.")
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("A non-design region is not valid.")
        indices = region.get("face_indices")
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(index) is not int or index < 0 for index in indices)
        ):
            raise ValueError("Select at least one CAD face for each non-design region.")
        try:
            thickness = float(region["thickness_mm"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Enter the thickness of the non-design layer in mm.") from exc
        if not math.isfinite(thickness) or thickness <= 0.0:
            raise ValueError("The thickness of a non-design layer must be greater than zero.")
    return regions


def face_signature(face: cq.Face) -> dict[str, Any]:
    return {
        "type": face.geomType(),
        "area": face.Area(),
        "center": list(face.Center().toTuple()),
    }


def _matches_signature(face: cq.Face, signature: dict[str, Any]) -> bool:
    current = face_signature(face)
    return (
        current["type"] == signature.get("type")
        and math.isclose(
            current["area"],
            float(signature.get("area", -1)),
            rel_tol=1e-6,
            abs_tol=1e-7,
        )
        and all(
            math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-6)
            for a, b in zip(current["center"], signature.get("center", []))
        )
        and len(signature.get("center", [])) == 3
    )


def face_layer(face: cq.Face, reach: float, thickness: float) -> cq.Shape:
    """The material down to *thickness* below a face of the part.

    The layer starts at the distance *reach* above the face, so that it crosses the part and no two
    faces coincide. It can also leave a thin part at the other side. Everything that uses a layer cuts
    it with the part.
    """
    radius = _smallest_convex_radius(face)
    if thickness >= radius:
        raise ValueError(f"A layer on this face must be thinner than the radius of the face, {radius:.4g} mm.")
    shape = _offset_solid(face, reach, thickness)
    if shape is None:
        raise ValueError("This face cannot have a layer. Select another face.")
    return shape


def _smallest_convex_radius(face: cq.Face) -> float:
    """The smallest radius of an outward curve of the face. A thicker layer would fold there."""
    surface = BRepAdaptor_Surface(face.wrapped)
    outward = -1.0 if face.wrapped.Orientation() == TopAbs_REVERSED else 1.0
    largest = 0.0
    for u in np.linspace(surface.FirstUParameter(), surface.LastUParameter(), 9):
        for v in np.linspace(surface.FirstVParameter(), surface.LastVParameter(), 9):
            shape = BRepLProp_SLProps(surface, float(u), float(v), 2, 1e-9)
            if shape.IsCurvatureDefined():
                largest = max(largest, -outward * shape.MinCurvature(), -outward * shape.MaxCurvature())
    return 1.0 / largest if largest > 0.0 else math.inf


def _offset_solid(face: cq.Face, reach: float, thickness: float) -> cq.Shape | None:
    """The solid between the offsets *reach* above and *thickness* below a face, or None."""
    try:
        raised = BRepOffsetAPI_MakeOffsetShape()
        raised.PerformBySimple(face.wrapped, reach)
        layer = BRepOffsetAPI_MakeThickSolid()
        layer.MakeThickSolidBySimple(raised.Shape(), -(reach + thickness))
        shape = cq.Shape.cast(layer.Shape())
        if shape.Volume() < 0.0:
            shape = cq.Shape.cast(shape.wrapped.Reversed())
        return shape if shape.isValid() and shape.Solids() else None
    except Exception:  # OpenCASCADE reports a failed offset with several exception types.
        return None


@dataclass(frozen=True)
class NonDesignLayers:
    """The layers of a part, one for each chosen face."""

    regions: str
    part: cq.Shape | None
    shapes: tuple[cq.Shape, ...]
    # The points and triangles of the layers inside the part, for the 3D view
    mesh: tuple[np.ndarray, np.ndarray] | None


def layer_mesh(part: Any, layers: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """The points and triangles of all *layers* together, cut with the part."""
    from .part_boundary import PartBoundary, mesh_from_solid

    return mesh_from_solid(PartBoundary(part, layers).kept())


def cached_non_design_layers(settings: Any, design_domain: Any) -> NonDesignLayers | None:
    """The layers if they were already built, or None."""
    regions = settings.get_property("non_design_regions")
    if not settings.get_property("non_design_enabled") or not read_non_design_regions(regions):
        return NonDesignLayers("[]", None, (), None)
    kept = getattr(settings, "_non_design_layers", None)
    if kept is not None and kept.regions == regions and design_domain_shape(design_domain).isSame(kept.part):
        return kept
    return None


def keep_non_design_layers(settings: Any, layers: NonDesignLayers) -> None:
    """Keep *layers*, so that the run does not build them again."""
    settings._non_design_layers = layers


def non_design_layers(settings: Any, design_domain: Any) -> NonDesignLayers:
    """The layers of the preview and the optimization."""
    layers = cached_non_design_layers(settings, design_domain)
    if layers is None:
        layers = build_non_design_layers(settings.get_property("non_design_regions"), design_domain)
        keep_non_design_layers(settings, layers)
    return layers


def build_non_design_layers(regions: str, design_domain: Any) -> NonDesignLayers:
    part = design_domain_shape(design_domain)
    faces = part.Faces()
    reach = REACH * part.BoundingBox().DiagonalLength
    shapes = []
    for region in read_non_design_regions(regions):
        indices, signatures = region["face_indices"], region.get("face_signatures")
        if signatures and len(signatures) != len(indices):
            raise ValueError(CHANGED_FACE)
        for index, signature in zip(indices, signatures or [None] * len(indices)):
            if index >= len(faces) or signature is not None and not _matches_signature(faces[index], signature):
                raise ValueError(CHANGED_FACE)
            shapes.append(face_layer(faces[index], reach, float(region["thickness_mm"])))
    return NonDesignLayers(regions, part, tuple(shapes), layer_mesh(part, shapes))
