# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Part geometry: primitives, CadQuery scripts, CAD/mesh files, FreeCAD parts."""

from __future__ import annotations

import ast
import builtins
import functools
import logging
import math
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .parameters import PARAMETER_NAME_RE, format_parameter_text, parse_parameter_text
from .settings import SettingsBlock, StudyError, require_number

if TYPE_CHECKING:
    from .model import Study

logger = logging.getLogger(__name__)

# Built by the program itself; the other sources read a file.
BUILT_SOURCES = frozenset({"Box", "Cylinder", "Tube", "Plate Surface", "Beam Centerline", "CadQuery Script"})
GEOMETRY_SOURCES = (
    "Box",
    "Cylinder",
    "Tube",
    "Plate Surface",
    "Beam Centerline",
    "CadQuery Script",
    "CAD File",
    "Mesh File",
    "FEA Mesh File",
    "Shell Mesh (NPZ)",
    "FreeCAD Part",
)
# Sources that give a mesh and no CAD solid.
MESH_SOURCES = frozenset({"Mesh File", "FEA Mesh File", "Shell Mesh (NPZ)"})
_DRAWN_SOURCES = frozenset({"CadQuery Script", "CAD File", "FreeCAD Part"})

DEFAULT_CADQUERY_CODE = """# Names available: cq, math, np, params and every parameter below.
# Assign the part to `result`.
body = cq.Workplane("XY").box(L, W, H)
if hole_d > 0:
    body = body.faces(">Z").workplane().hole(hole_d)
result = body
"""
DEFAULT_CADQUERY_PARAMETERS = "L=100.0\nW=40.0\nH=20.0\nhole_d=10.0"

_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "filter",
        "frozenset", "getattr", "hasattr", "isinstance", "issubclass", "iter",
        "int", "len", "list", "map", "max", "min", "next", "pow", "range",
        "reversed", "slice", "sorted", "round", "set", "str", "sum", "tuple",
        "zip", "Exception", "ValueError", "TypeError", "RuntimeError",
    )
}


def sources_for(study: Study) -> tuple[str, ...]:
    """The kinds of geometry that the elements of the study can mesh."""
    if study.kind == "cfd":
        usable = _DRAWN_SOURCES | {"Box", "Cylinder", "Tube", "Mesh File"}
        return tuple(source for source in GEOMETRY_SOURCES if source in usable)
    if not study.uses_calculix and study.kind not in {"topopt", "generative"}:
        return GEOMETRY_SOURCES
    elements = study.mesh.get_property("mesh_type") if study.uses_calculix else ""
    if elements in {"Beam", "Truss"}:
        usable = _DRAWN_SOURCES | {"Beam Centerline"}
    elif study.is_plane:
        usable = _DRAWN_SOURCES | {"Plate Surface"}
    elif elements == "Shell":
        usable = set(GEOMETRY_SOURCES) - {"Mesh File", "FEA Mesh File", "Beam Centerline"}
    else:
        usable = set(GEOMETRY_SOURCES) - {*MESH_SOURCES, "Plate Surface", "Beam Centerline"}
    if study.kind == "fea" and elements not in {"Beam", "Truss"}:
        usable = usable | {"FEA Mesh File"}
    return tuple(source for source in GEOMETRY_SOURCES if source in usable)


class GeometrySettings(SettingsBlock):
    """Where a part's geometry comes from, plus its placement."""

    KIND = "geometry"
    TITLE = "Geometry"

    def declare(self) -> None:
        self.create_property("source", "Box", widget_type="combo", items=GEOMETRY_SOURCES)
        # Box
        self.create_property("length_x", 100.0, widget_type="float")
        self.create_property("width_y", 40.0, widget_type="float")
        self.create_property("height_z", 20.0, widget_type="float")
        # Tube: outer size of its cross section
        self.create_property("tube_width", 60.0, widget_type="float")
        self.create_property("tube_height", 60.0, widget_type="float")
        self.create_property("wall_thickness", 1.5, widget_type="float")
        self.create_property("corner_radius", 4.0, widget_type="float")
        # Cylinder; the length and the axis are those of the tube too
        self.create_property("diameter", 20.0, widget_type="float")
        self.create_property("length", 40.0, widget_type="float")
        self.create_property("axis", "Z", widget_type="combo", items=["X", "Y", "Z"])
        self.create_property("centered", True, widget_type="bool")
        # CadQuery script and FreeCAD spreadsheet parameters (name=value lines)
        self.create_property("code", DEFAULT_CADQUERY_CODE, widget_type="code")
        self.create_property("parameters", DEFAULT_CADQUERY_PARAMETERS, widget_type="text")
        # Files: CAD file, mesh file, NPZ shell mesh, FreeCAD document
        self.create_property("filepath", "", widget_type="file")
        # 0-based solid index inside a multi-body CAD file (-1 keeps every solid).
        self.create_property("solid_index", -1, widget_type="int")
        self.create_property("parameter_timeout_s", 60.0, widget_type="float")
        # Placement
        self.create_property("translate_x", 0.0, widget_type="float")
        self.create_property("translate_y", 0.0, widget_type="float")
        self.create_property("translate_z", 0.0, widget_type="float")
        self.create_property("rotation_axis", "Z", widget_type="combo", items=["X", "Y", "Z"])
        self.create_property("rotation_angle_deg", 0.0, widget_type="float")
        # The flow region of a CFD study is the space inside the part, with its openings covered.
        self.create_property("inner_space", False, widget_type="bool")

    @property
    def source(self) -> str:
        return str(self.get_property("source") or "Box")

    def is_mesh_source(self) -> bool:
        return self.source in MESH_SOURCES

    def parameter_values(self) -> dict[str, Any]:
        try:
            values = parse_parameter_text(str(self.get_property("parameters") or ""))
        except (SyntaxError, ValueError) as exc:
            raise StudyError(f"Geometry parameters: {exc}") from exc
        for name in values:
            if not PARAMETER_NAME_RE.fullmatch(str(name)):
                raise StudyError(f"Invalid geometry parameter name {name!r}.")
        return values

    def parameter_names(self) -> list[str]:
        if self.source not in {"CadQuery Script", "FreeCAD Part"}:
            return []
        try:
            return [
                name
                for name, value in self.parameter_values().items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            ]
        except StudyError:
            return []

    def uses_parameter(self, name: str) -> bool:
        """Whether the geometry reads the parameter; a script may leave out some of them."""
        if self.source != "CadQuery Script":
            return self.source == "FreeCAD Part"
        try:
            script = ast.parse(str(self.get_property("code") or ""))
        except SyntaxError:
            return True
        names = {node.id for node in ast.walk(script) if isinstance(node, ast.Name)}
        return name in names or "params" in names

    def set_parameter(self, name: str, value: float) -> bool:
        values = self.parameter_values()
        if name not in values:
            return False
        # A script may need a whole number, for example for the number of holes.
        whole = isinstance(values[name], int) and float(value).is_integer()
        values[name] = int(value) if whole else float(value)
        self.set_property("parameters", format_parameter_text(values))
        return True

    def resolved_path(self) -> Path | None:
        return resolve_data_path(self.get_property("filepath"), self._project_dir)


def resolve_data_path(value: Any, project_dir: str | None = None) -> Path | None:
    """Resolve an absolute, project-relative, cwd or repository-relative path."""
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    # The project comes first: other folders can hold a file of the same name.
    candidates = [Path(project_dir) / path] if project_dir else []
    candidates.append(path)
    try:
        from pylcss.config import BASE_DIR

        candidates.append(Path(os.path.dirname(BASE_DIR)) / path)
    except Exception:
        logger.debug("The PyLCSS folder was not found.", exc_info=True)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _axis_vector(axis: str):
    import cadquery as cq

    return {
        "X": cq.Vector(1.0, 0.0, 0.0),
        "Y": cq.Vector(0.0, 1.0, 0.0),
        "Z": cq.Vector(0.0, 0.0, 1.0),
    }[str(axis or "Z").upper()]


def is_cad_shape(value: Any) -> bool:
    """Return whether *value* looks like CadQuery geometry."""
    if value is None:
        return False
    if callable(getattr(value, "toCompound", None)) or callable(
        getattr(value, "tessellate", None)
    ):
        return True
    if not callable(getattr(value, "val", None)):
        return False
    return any(callable(getattr(value, name, None)) for name in ("edges", "extrude", "faces"))


def build_part_geometry(settings: GeometrySettings) -> Any:
    """Return the part as a CadQuery Workplane, mesh data, or shell mesh."""
    source = settings.source
    builders = {
        "Box": _build_box,
        "Cylinder": _build_cylinder,
        "Tube": _build_tube,
        "Plate Surface": _build_plate_surface,
        "Beam Centerline": _build_beam_centerline,
        "CadQuery Script": _build_cadquery,
        "CAD File": _import_file,
        "Mesh File": _import_file,
        "FEA Mesh File": _load_fea_mesh_file,
        "Shell Mesh (NPZ)": _load_npz_shell_mesh,
        "FreeCAD Part": _load_freecad_part,
    }
    try:
        builder = builders[source]
    except KeyError as exc:
        raise StudyError(f"Unknown geometry source {source!r}.") from exc
    geometry = builder(settings)
    if source in MESH_SOURCES:
        return geometry
    if settings.get_property("inner_space"):
        import cadquery as cq

        from .flow_volume import enclosed_space

        geometry = cq.Workplane("XY").newObject([enclosed_space(geometry)])
    return _place(geometry, settings)


def _place(shape: Any, settings: GeometrySettings) -> Any:
    import cadquery as cq

    dx, dy, dz = (
        require_number(settings.get_property(f"translate_{axis}"), f"Translation {axis.upper()}")
        for axis in "xyz"
    )
    angle = require_number(settings.get_property("rotation_angle_deg"), "Rotation angle")
    if abs(angle) <= 1e-12 and max(abs(dx), abs(dy), abs(dz)) <= 1e-12:
        return shape
    result = shape if isinstance(shape, cq.Workplane) else cq.Workplane("XY").newObject([shape])
    if abs(angle) > 1e-12:
        vector = _axis_vector(str(settings.get_property("rotation_axis") or "Z"))
        result = result.rotate((0.0, 0.0, 0.0), (vector.x, vector.y, vector.z), angle)
    if max(abs(dx), abs(dy), abs(dz)) > 1e-12:
        result = result.translate((dx, dy, dz))
    return result


def _build_box(settings: GeometrySettings) -> Any:
    import cadquery as cq

    length = require_number(settings.get_property("length_x"), "Length X", positive=True)
    width = require_number(settings.get_property("width_y"), "Width Y", positive=True)
    height = require_number(settings.get_property("height_z"), "Height Z", positive=True)
    centered = bool(settings.get_property("centered"))
    return cq.Workplane("XY").box(length, width, height, centered=(centered,) * 3)


def _build_plate_surface(settings: GeometrySettings) -> Any:
    import cadquery as cq

    length = require_number(settings.get_property("length_x"), "Length X", positive=True)
    width = require_number(settings.get_property("width_y"), "Width Y", positive=True)
    wire = cq.Workplane("XY").rect(length, width, centered=bool(settings.get_property("centered"))).val()
    return cq.Workplane("XY").newObject([cq.Face.makeFromWires(wire)])


def _build_beam_centerline(settings: GeometrySettings) -> Any:
    import cadquery as cq

    length = require_number(settings.get_property("length"), "Beam length", positive=True)
    axis = _axis_vector(str(settings.get_property("axis")))
    start = axis.multiply(-0.5 * length if settings.get_property("centered") else 0.0)
    return cq.Workplane("XY").newObject([cq.Edge.makeLine(start, start + axis.multiply(length))])


def _build_cylinder(settings: GeometrySettings) -> Any:
    import cadquery as cq

    diameter = require_number(settings.get_property("diameter"), "Diameter", positive=True)
    length = require_number(settings.get_property("length"), "Length", positive=True)
    direction = _axis_vector(str(settings.get_property("axis") or "Z"))
    start = (
        direction.multiply(-0.5 * length)
        if bool(settings.get_property("centered"))
        else cq.Vector(0.0, 0.0, 0.0)
    )
    solid = cq.Solid.makeCylinder(0.5 * diameter, length, start, direction)
    return cq.Workplane("XY").newObject([solid])


def _build_tube(settings: GeometrySettings) -> Any:
    """A tube with a rectangular cross section; a corner radius of half the width makes it round."""
    import cadquery as cq

    width = require_number(settings.get_property("tube_width"), "Width", positive=True)
    height = require_number(settings.get_property("tube_height"), "Height", positive=True)
    wall = require_number(settings.get_property("wall_thickness"), "Wall thickness", positive=True)
    radius = require_number(settings.get_property("corner_radius"), "Corner radius")
    length = require_number(settings.get_property("length"), "Length", positive=True)
    half = 0.5 * min(width, height)
    if wall >= half:
        raise StudyError("The wall of the tube is thicker than half of its width.")
    if not 0.0 <= radius <= half:
        raise StudyError("The corner radius of the tube must lie between 0 and half of its width.")
    direction = _axis_vector(str(settings.get_property("axis") or "Z"))
    start = direction.multiply(-0.5 * length if settings.get_property("centered") else 0.0)
    # The width lies along X, or along Y for a tube along X.
    across = cq.Vector(0.0, 1.0, 0.0) if abs(direction.x) > 0.5 else cq.Vector(1.0, 0.0, 0.0)
    plane = cq.Plane(origin=start, xDir=across, normal=direction)

    def column(inset: float) -> Any:
        wide, high, round_ = width - 2.0 * inset, height - 2.0 * inset, radius - inset
        if round_ >= 0.5 * max(wide, high) * (1.0 - 1.0e-9):
            return cq.Workplane(plane).circle(0.5 * wide).extrude(length)
        body = cq.Workplane(plane).rect(wide, high).extrude(length)
        if round_ <= 0.0:
            return body
        if round_ >= 0.5 * min(wide, high) * (1.0 - 1.0e-9):
            slot = cq.Workplane(plane).slot2D(max(wide, high), min(wide, high), 0.0 if wide > high else 90.0)
            return slot.extrude(length)
        return body.edges(cq.selectors.ParallelDirSelector(direction)).fillet(round_)

    return column(0.0).cut(column(wall))


def _build_cadquery(settings: GeometrySettings) -> Any:
    import cadquery as cq

    params = settings.parameter_values()
    for name, value in params.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise StudyError(f"Parameter {name!r} must be finite.")
    namespace = {
        **params,
        "__builtins__": _SAFE_BUILTINS,
        "cq": cq,
        "math": math,
        "np": np,
        "params": params,
    }
    code = str(settings.get_property("code") or "")
    try:
        exec(compile(code, "<pylcss-cadquery-part>", "exec"), namespace, namespace)
    except Exception as exc:
        raise StudyError(f"CadQuery script error: {exc}") from exc
    missing = object()
    result = namespace.get("result", missing)
    if result is missing:
        result = namespace.get("shape", missing)
    if result is missing:
        result = namespace.get("assembly", None)
    if isinstance(result, dict):
        for key in ("shape", "assembly", "result"):
            if result.get(key) is not None:
                result = result[key]
                break
    if not is_cad_shape(result):
        raise StudyError(
            "The CadQuery script must assign `result` to a Workplane, Shape or Assembly."
        )
    return _drawn_lines(result)


def _drawn_lines(shape: Any) -> Any:
    """All lines of a drawing that ends without ``wire()``; its Workplane holds only the last one."""
    import cadquery as cq

    edges = shape.ctx.pendingEdges if isinstance(shape, cq.Workplane) else []
    if len(edges) > 1 and any(edge is shape.val() for edge in edges):
        return cq.Workplane("XY").newObject([cq.Compound.makeCompound(edges)])
    return shape


_GENERIC_CAD_BODY_RE = re.compile(
    r"^(?:|\d+|none|document|compound|solid(?:[_ -]?\d+)?|body(?:[_ -]?\d+)?|"
    r"part(?:[_ -]?\d+)?|shape(?:[_ -]?\d+)?|brep[_ -]?\d+|"
    r"open\s+cascade.*|step\s+translator.*)$",
    re.IGNORECASE,
)


def cad_solids(shape: Any) -> list[Any]:
    """Return the closed solid bodies contained in a CAD shape or Workplane."""
    if shape is None or not is_cad_shape(shape):
        return []
    if callable(getattr(shape, "solids", None)):
        try:
            return list(shape.solids().vals())
        except Exception:
            pass
    if callable(getattr(shape, "Solids", None)):
        try:
            return list(shape.Solids())
        except Exception:
            pass
    return []


def select_cad_solid(shape: Any, solid_index: int, *, source_name: str = "CAD file") -> Any:
    """Return a Workplane containing only the 0-based solid *solid_index*."""
    import cadquery as cq

    solids = cad_solids(shape)
    if not solids:
        raise StudyError(
            f"{source_name} has no closed solid bodies to select (body index {solid_index})."
        )
    if solid_index < 0 or solid_index >= len(solids):
        raise StudyError(
            f"Body index {solid_index} is out of range. Number of solid bodies in {source_name}: {len(solids)}."
        )
    return cq.Workplane("XY").newObject([solids[solid_index]])


_STEP_BREP_NAME_RE = re.compile(r"MANIFOLD_SOLID_BREP\s*\(\s*'([^']*)'")
_STEP_NAUO_NAME_RE = re.compile(r"NEXT_ASSEMBLY_USAGE_OCCURRENCE\s*\(\s*'[^']*'\s*,\s*'([^']*)'")
_STEP_PRODUCT_NAME_RE = re.compile(r"PRODUCT\s*\(\s*'[^']*'\s*,\s*'([^']*)'")


def _step_solid_names(path: Path | str, expected_count: int) -> list[str] | None:
    """Read solid or assembly-component names from STEP text without OCCT XCAF."""
    path = Path(path)
    if path.suffix.lower() not in {".step", ".stp"} or expected_count <= 1:
        return None
    try:
        if path.stat().st_size > 64 * 1024 * 1024:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    # Unwrap STEP statements that span multiple lines inside DATA;.
    data_pos = text.find("DATA;")
    body = text[data_pos:] if data_pos >= 0 else text
    flat = re.sub(r"\s*\r?\n\s*", " ", body)

    def _accept(candidates: list[str]) -> list[str] | None:
        if len(candidates) != expected_count:
            return None
        cleaned = [name.strip() for name in candidates]
        if all(name and not _GENERIC_CAD_BODY_RE.match(name) for name in cleaned):
            return cleaned
        return None

    for pattern in (_STEP_BREP_NAME_RE, _STEP_NAUO_NAME_RE):
        matched = _accept(pattern.findall(flat))
        if matched is not None:
            return matched

    products = _STEP_PRODUCT_NAME_RE.findall(flat)
    matched = _accept(products)
    if matched is not None:
        return matched
    if len(products) == expected_count + 1:
        # Assembly STEP files declare one root assembly PRODUCT before the child parts.
        matched = _accept(products[1:])
        if matched is not None:
            return matched
    return None


def cad_solid_names(path: Path, count: int) -> list[str]:
    """Return names for the *count* solid bodies of *path*."""
    if count <= 0:
        return []
    if count == 1:
        return [path.stem]
    step_names = _step_solid_names(path, count)
    if step_names is not None:
        return step_names
    return [f"{path.stem} - Body {index + 1}" for index in range(count)]


def body_names(geometry: GeometrySettings, count: int) -> list[str]:
    """Names for the solid bodies of a part, from its CAD file if it has names."""
    path = geometry.resolved_path() if geometry.source == "CAD File" else None
    if path is not None:
        return cad_solid_names(path, count)
    return [f"{geometry.name()} - Body {number + 1}" for number in range(count)]


@functools.lru_cache(maxsize=8)
def _import_cad_cached(resolved_path: str, mtime_ns: int, file_size: int) -> Any:
    del mtime_ns, file_size
    from pylcss.io_manager.cad_io import CADImporter

    return CADImporter.import_file(resolved_path)


def _import_file(settings: GeometrySettings) -> Any:
    path = settings.resolved_path()
    if path is None:
        raise StudyError(
            f"Geometry file not found: {settings.get_property('filepath')!r}."
        )
    from pylcss.io_manager.cad_io import CADImporter

    if settings.source != "CAD File":
        try:
            return CADImporter.import_file(path)
        except Exception as exc:
            raise StudyError(f"Could not import {path.name}: {exc}") from exc

    raw_index = settings.get_property("solid_index")
    try:
        solid_index = int(-1 if raw_index is None else raw_index)
    except (TypeError, ValueError) as exc:
        raise StudyError("Body index must be an integer.") from exc

    try:
        if solid_index >= 0:
            stat = path.stat()
            imported = _import_cad_cached(str(path), int(stat.st_mtime_ns), int(stat.st_size))
        else:
            imported = CADImporter.import_file(path)
    except Exception as exc:
        raise StudyError(f"Could not import {path.name}: {exc}") from exc

    if solid_index < 0:
        return imported
    return select_cad_solid(imported, solid_index, source_name=path.name)


def _load_npz_shell_mesh(settings: GeometrySettings) -> Any:
    from .shell_mesh import load_shell_mesh_npz

    path = settings.resolved_path()
    if path is None:
        raise StudyError(
            "Shell mesh not found. Select a .npz file with points and triangles or quads "
            f"(checked {settings.get_property('filepath')!r})."
        )
    return load_shell_mesh_npz(path)


def freecad_document_path(settings: GeometrySettings, part_name: str = "") -> Path:
    """Return the part's FreeCAD document, created in the data folder if unset."""
    from pylcss.cae.design_studio.freecad_bridge.paths import freecad_data_dir

    raw = str(settings.get_property("filepath") or "").strip()
    if raw:
        resolved = resolve_data_path(raw, settings._project_dir)
        if resolved is not None:
            return resolved
        path = Path(raw)
        if path.is_absolute():
            return path
        if settings._project_dir:
            return Path(settings._project_dir) / path
        return freecad_data_dir() / path.name
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in part_name)
    name = f"{stem.strip('_') or 'FreeCAD_Part'}.FCStd"
    settings.set_property("filepath", name)
    return freecad_data_dir() / name


def _numeric_parameters(values: dict[str, Any]) -> dict[str, float]:
    result = {}
    for name, raw in dict(values or {}).items():
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if str(name).strip() and math.isfinite(value):
            result[str(name).strip()] = value
    return result


def _load_freecad_part(settings: GeometrySettings) -> Any:
    """Read the FreeCAD export, pushing changed spreadsheet parameters first."""
    from pylcss.cae.design_studio.freecad_bridge.brep_reader import read_brep_from_fcstd
    from pylcss.cae.design_studio.freecad_bridge.param_writer import (
        write_parameters_to_fcstd,
    )

    target = freecad_document_path(settings, settings.name())
    imported = read_brep_from_fcstd(target)
    if imported is None or imported.shape is None:
        raise StudyError(
            f"No FreeCAD geometry in {target.name} yet. Open the part in FreeCAD, "
            "model it and save the document."
        )
    on_disk = _numeric_parameters(imported.parameters)
    requested = {
        name: float(value)
        for name, value in settings.parameter_values().items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    changed = {
        name: value
        for name, value in requested.items()
        if name in on_disk and abs(on_disk[name] - value) > 1e-9 * max(1.0, abs(value))
    }
    unknown = sorted(set(requested) - set(on_disk))
    if unknown:
        names = ", ".join(unknown)
        raise StudyError(f"The FreeCAD spreadsheet has no aliases named {names}.")
    if not changed:
        return imported.shape
    timeout_s = require_number(
        settings.get_property("parameter_timeout_s"), "Parameter update timeout", positive=True
    )
    if not write_parameters_to_fcstd(target, {**on_disk, **changed}, timeout_s=timeout_s):
        raise StudyError(
            "FreeCAD parameter update failed. Check FreeCADCmd and the spreadsheet aliases."
        )
    imported = read_brep_from_fcstd(target)
    if imported is None or imported.shape is None:
        raise StudyError("FreeCAD saved the parameters but wrote no readable BREP file.")
    written = _numeric_parameters(imported.parameters)
    mismatched = [
        name
        for name, value in changed.items()
        if name not in written or abs(written[name] - value) > 1e-9 * max(1.0, abs(value))
    ]
    if mismatched:
        names = ", ".join(mismatched)
        raise StudyError(f"FreeCAD did not take over the new values of {names}.")
    return imported.shape


def _load_fea_mesh_file(settings: GeometrySettings) -> Any:
    """Import an FEA volume or shell mesh (.inp, .msh, .unv, .bdf, .vtk, .vtu)."""
    from pylcss.cae.solver_backends.mesh_import import import_fea_mesh

    path = settings.resolved_path()
    if path is None:
        raise StudyError("FEA mesh file: choose an .inp, .msh, .unv, .bdf, .vtk or .vtu file.")
    try:
        return import_fea_mesh(path)
    except Exception as exc:
        raise StudyError(f"Could not import FEA mesh {path.name}: {exc}") from exc


