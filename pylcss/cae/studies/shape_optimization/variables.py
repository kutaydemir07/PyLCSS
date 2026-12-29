# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Design variables: their kinds, options and valid values."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..settings import StudyError

VARIABLE_KINDS = (
    "cad_param",
    "section",
    "region_scale",
    "face_offset",
    "free_shape",
    "ffd_axis",
)

VARIABLE_KIND_LABELS = {
    "cad_param": "Dimension",
    "section": "Section dimension",
    "region_scale": "Scale",
    "face_offset": "Moved faces",
    "free_shape": "Smooth shape",
    "ffd_axis": "Taper or bulge",
}

MORPH_VARIABLE_KINDS = frozenset({"region_scale", "face_offset", "free_shape", "ffd_axis"})
DIMENSION_KINDS = frozenset({"cad_param", "section"})  # variables with a parameter of the part

AXES_OPTIONS = ("X", "Y", "Z", "XY", "YZ", "XZ", "XYZ")

DIRECTION_OPTIONS = (
    "±X (Symmetric)",
    "±Y (Symmetric)",
    "±Z (Symmetric)",
    "+X",
    "-X",
    "+Y",
    "-Y",
    "+Z",
    "-Z",
    "Outward Normal",
)

FFD_REGION_OPTIONS = (
    "All",
    "Center",
    "Top (+Z)",
    "Bottom (-Z)",
    "Left (-Y)",
    "Right (+Y)",
    "Front (+X)",
    "Back (-X)",
)

PRIMITIVE_DIMENSIONS: dict[str, tuple[str, ...]] = {
    "Box": ("length_x", "width_y", "height_z"),
    "Cylinder": ("diameter", "length"),
    "Tube": ("tube_width", "tube_height", "wall_thickness", "corner_radius", "length"),
}


# Dimensions of the beam profiles that CalculiX computes, and of a shell
_PROFILE_DIMENSIONS = {
    "Rect": ("width", "height"),
    "Circ": ("radius",),
    "Pipe": ("radius", "wall_thickness"),
    "Box": ("width", "height", "wall_thickness"),
}

DIMENSION_LABELS = {
    "length_x": "Length X",
    "width_y": "Width Y",
    "height_z": "Height Z",
    "diameter": "Diameter",
    "length": "Length",
    "shell_thickness": "Thickness",
    "width": "Width",
    "height": "Height",
    "tube_width": "Width",
    "tube_height": "Height",
    "corner_radius": "Corner radius",
    "radius": "Outer radius",
    "wall_thickness": "Wall thickness",
}


def is_length(part: Any, kind: str) -> bool:
    """Whether the dimensions are lengths of a section, box, cylinder or tube, not parameters of a script."""
    return kind == "section" or part.geometry.source in PRIMITIVE_DIMENSIONS


def dimension_label(part: Any, kind: str, name: str) -> str:
    """Name to show for a dimension; the parameters of a script or a FreeCAD part keep their own."""
    return DIMENSION_LABELS.get(name, name) if is_length(part, kind) else name


def section_dimensions(study: Any, part: Any) -> tuple[Any, tuple[str, ...]]:
    """Settings block that holds the section of *part*, and the names of its dimensions."""
    mesh_type = str(study.mesh.get_property("mesh_type"))
    if mesh_type == "Shell":
        return part.section, ("shell_thickness",)
    if mesh_type in {"Beam", "Truss"}:
        return part.beam_section, _PROFILE_DIMENSIONS.get(str(part.beam_section.get_property("profile")), ())
    return None, ()


def part_dimensions(study: Any, part: Any, kind: str = "cad_param") -> dict[str, float]:
    """Dimensions of *part* that a variable can change, with their current values.

    Parameters that the CadQuery script never reads are left out, because they change nothing.
    """
    geometry = part.geometry
    if kind == "section":
        block, names = section_dimensions(study, part)
        values = {name: block.get_property(name) for name in names}
    elif geometry.source in PRIMITIVE_DIMENSIONS:
        values = {name: geometry.get_property(name) for name in PRIMITIVE_DIMENSIONS[geometry.source]}
    elif geometry.source in {"CadQuery Script", "FreeCAD Part"}:
        values = {name: value for name, value in geometry.parameter_values().items() if geometry.uses_parameter(name)}
    else:
        values = {}
    return {name: float(value) for name, value in values.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)}


def normalize_design_variable(raw: Mapping[str, Any], default_part: str = "") -> dict[str, Any]:
    """Return the variable with all its fields and valid values."""
    kind = str(raw.get("kind") or "region_scale").strip().lower()
    if kind not in VARIABLE_KINDS:
        kind = "region_scale"
    part = str(raw.get("part") or default_part or "").strip()
    name = str(raw.get("name") or "").strip()

    if kind in DIMENSION_KINDS:
        default_min = float(raw.get("min", 1.0))
        default_max = float(raw.get("max", max(default_min * 2.0, 10.0)))
    elif kind == "region_scale":
        default_min = 0.8
        default_max = 1.4
    else:
        default_min = -5.0
        default_max = 12.0

    lo = float(raw.get("min", default_min))
    hi = float(raw.get("max", default_max))
    if not name:
        if kind in DIMENSION_KINDS:
            param = str(raw.get("parameter") or "param")
            name = f"{part}: {param}" if part else param
        elif kind == "region_scale":
            ax = str(raw.get("axes") or "YZ")
            name = f"{part} Scale ({ax})" if part else f"Scale ({ax})"
        elif kind == "face_offset":
            direction = str(raw.get("direction") or "±X (Symmetric)")
            name = f"{part} Offset ({direction})" if part else f"Offset ({direction})"
        elif kind == "ffd_axis":
            region = str(raw.get("ffd_region") or "Top (+Z)")
            ax = str(raw.get("axes") or "X")
            name = f"{part} Taper {region} ({ax})" if part else f"Taper {region} ({ax})"
        else:
            mode_i = int(raw.get("mode_index", 0) or 0)
            tag = "Stress-guided offset" if mode_i == 0 else f"Shape mode {mode_i}"
            name = f"{part} {tag}" if part else tag

    axes = str(raw.get("axes") or ("YZ" if kind == "region_scale" else "X")).upper()
    if axes not in AXES_OPTIONS:
        axes = "YZ" if kind == "region_scale" else "X"
    direction = str(raw.get("direction") or "±X (Symmetric)")
    if direction not in DIRECTION_OPTIONS:
        direction = "±X (Symmetric)"
    ffd_region = str(raw.get("ffd_region") or "Top (+Z)")
    if ffd_region not in FFD_REGION_OPTIONS:
        ffd_region = "Top (+Z)"
    allowed = raw.get("allowed_values") or ""
    if isinstance(allowed, (list, tuple)):
        allowed = ", ".join(str(value) for value in allowed)

    return {
        "name": name,
        "enabled": bool(raw.get("enabled", True)),
        "kind": kind,
        "part": part,
        "parameter": str(raw.get("parameter") or "").strip(),
        "axes": axes,
        "direction": direction,
        "ffd_region": ffd_region,
        "region_filter": str(raw.get("region_filter") or "").strip(),
        "region_faces": ", ".join(
            str(int(token)) for token in str(raw.get("region_faces") or "").replace(";", ",").split(",")
            if token.strip().lstrip("-").isdigit() and int(token) >= 0
        ),
        "blend_radius_mm": max(0.0, float(raw.get("blend_radius_mm", 0.0) or 0.0)),
        "mode_index": min(8, max(0, int(raw.get("mode_index", 0) or 0))),
        "coupled": bool(raw.get("coupled", kind == "region_scale")),
        "min": lo,
        "max": hi,
        "allowed_values": str(allowed).strip(),
    }


def variable_unit(variable: Mapping[str, Any], study: Any) -> str:
    """Unit of the values; a parameter of a script can be anything, so it has none."""
    if variable["kind"] == "region_scale":
        return "×"
    if variable["kind"] != "cad_param":
        return "mm"
    part = next((part for part in study.parts if part.name == variable["part"]), None)
    return "mm" if part is not None and is_length(part, "cad_param") else ""


def picked_faces(variable: Mapping[str, Any]) -> list[int]:
    """Numbers of the CAD faces that a variable is limited to."""
    return [int(token) for token in str(variable.get("region_faces") or "").split(",") if token.strip()]


def allowed_values(variable: Mapping[str, Any]) -> np.ndarray | None:
    """The sizes that a variable may take, or None for any value between its limits."""
    text = str(variable.get("allowed_values") or "").strip()
    if not text:
        return None
    try:
        sizes = np.unique([float(token) for token in text.replace(";", ",").split(",") if token.strip()])
    except ValueError as exc:
        raise StudyError(f"{variable['name']}: enter the allowed values as numbers with commas between them.") from exc
    if not sizes.size or not np.all(np.isfinite(sizes) & (sizes >= variable["min"]) & (sizes <= variable["max"])):
        raise StudyError(f"{variable['name']}: the allowed values must lie between Min and Max.")
    return sizes


def neutral_value(variable: Mapping[str, Any]) -> float:
    """Value of a morphing variable that leaves the mesh as it is."""
    return 1.0 if variable["kind"] == "region_scale" else 0.0
