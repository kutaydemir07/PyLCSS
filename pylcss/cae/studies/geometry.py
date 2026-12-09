# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Part geometry: primitives, CadQuery scripts, CAD/mesh files, FreeCAD parts."""

from __future__ import annotations

import builtins
import functools
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from .parameters import PARAMETER_NAME_RE, format_parameter_text, parse_parameter_text
from .settings import SettingsBlock, StudyError, require_number

logger = logging.getLogger(__name__)

GEOMETRY_SOURCES = (
    "Box",
    "Cylinder",
    "CadQuery Script",
    "CAD File",
    "Mesh File",
    "Shell Mesh (NPZ)",
    "FreeCAD Part",
)
# Sources whose analysis representation is a mesh rather than a CAD solid.
MESH_SOURCES = frozenset({"Mesh File", "Shell Mesh (NPZ)"})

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
        # Cylinder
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

    def set_parameter(self, name: str, value: float) -> bool:
        values = self.parameter_values()
        if name not in values:
            return False
        values[name] = float(value)
        self.set_property("parameters", format_parameter_text(values))
        return True

    def resolved_path(self) -> Path | None:
        return resolve_data_path(self.get_property("filepath"), self._project_dir)


def resolve_data_path(value: Any, project_dir: str | None = None) -> Path | None:
    """Resolve an absolute, project-relative, repository-relative or cwd path."""
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    candidates = [path]
    if project_dir:
        candidates.append(Path(project_dir) / path)
    try:
        from pylcss.config import BASE_DIR

        candidates.append(Path(os.path.dirname(BASE_DIR)) / path)
    except Exception:
        logger.debug("Repository root is unavailable.", exc_info=True)
    candidates.append(Path.cwd() / path)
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
        "CadQuery Script": _build_cadquery,
        "CAD File": _import_file,
        "Mesh File": _import_file,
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
    return result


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
            f"{source_name} contains {len(solids)} solid "
            f"{'body' if len(solids) == 1 else 'bodies'}; body index {solid_index} is out of range."
        )
    return cq.Workplane("XY").newObject([solids[solid_index]])


def _step_xcaf_solid_names(path: Path, expected_count: int) -> list[str] | None:
    """Read component/body names from an assembly STEP file via OpenCASCADE XCAF."""
    if path.suffix.lower() not in {".step", ".stp"} or expected_count <= 1:
        return None
    try:
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPCAFControl import STEPCAFControl_Reader
        from OCP.TCollection import TCollection_ExtendedString
        from OCP.TDataStd import TDataStd_Name
        from OCP.TDF import TDF_Label, TDF_LabelSequence
        from OCP.TDocStd import TDocStd_Document
        from OCP.TopAbs import TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        from OCP.XCAFDoc import XCAFDoc_DocumentTool
    except Exception:
        return None

    try:
        doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
        reader = STEPCAFControl_Reader()
        reader.SetNameMode(True)
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            return None
        if not reader.Transfer(doc):
            return None
        tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

        def label_name(lbl: TDF_Label) -> str:
            attr = TDataStd_Name()
            if lbl.FindAttribute(TDataStd_Name.GetID_s(), attr):
                return str(attr.Get().ToExtString()).strip()
            return ""

        def solid_count(shape) -> int:
            exp = TopExp_Explorer(shape, TopAbs_SOLID)
            n = 0
            while exp.More():
                n += 1
                exp.Next()
            return n

        names: list[str] = []

        def collect(lbl: TDF_Label, inherited: str = "") -> None:
            ref = TDF_Label()
            target = ref if tool.GetReferredShape_s(lbl, ref) else lbl
            own = label_name(lbl) or label_name(target) or inherited
            if tool.IsAssembly_s(target):
                children = TDF_LabelSequence()
                tool.GetComponents_s(target, children)
                for idx in range(1, children.Length() + 1):
                    collect(children.Value(idx), own)
                return
            shp = tool.GetShape_s(target)
            if shp.IsNull():
                return
            n = solid_count(shp)
            if n == 1:
                names.append(own)
            elif n > 1:
                subs = TDF_LabelSequence()
                tool.GetSubShapes_s(target, subs)
                sub_names: list[str] = []
                for idx in range(1, subs.Length() + 1):
                    sub_lbl = subs.Value(idx)
                    sub_shp = tool.GetShape_s(sub_lbl)
                    if not sub_shp.IsNull() and solid_count(sub_shp) == 1:
                        sub_names.append(label_name(sub_lbl) or own)
                if len(sub_names) == n:
                    names.extend(sub_names)
                else:
                    names.extend([own] * n)

        roots = TDF_LabelSequence()
        tool.GetFreeShapes(roots)
        for idx in range(1, roots.Length() + 1):
            collect(roots.Value(idx))
    except Exception:
        logger.debug("XCAF STEP body name lookup failed for %s.", path, exc_info=True)
        return None

    if len(names) != expected_count:
        return None
    cleaned = [name.strip() for name in names]
    if all(name and not _GENERIC_CAD_BODY_RE.match(name) for name in cleaned):
        return cleaned
    return None


def cad_solid_names(path: Path, count: int) -> list[str]:
    """Return human-readable names for the *count* solid bodies of *path*."""
    if count <= 0:
        return []
    if count == 1:
        return [path.stem]
    xcaf = _step_xcaf_solid_names(path, count)
    if xcaf is not None:
        return xcaf
    return [f"{path.stem} - Body {index + 1}" for index in range(count)]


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
    from .meshing import load_shell_mesh_npz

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
        raise StudyError(
            "FreeCAD spreadsheet has no aliases named " + ", ".join(unknown) + "."
        )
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
        raise StudyError("FreeCAD saved the parameters but exported no readable BREP.")
    written = _numeric_parameters(imported.parameters)
    mismatched = [
        name
        for name, value in changed.items()
        if name not in written or abs(written[name] - value) > 1e-9 * max(1.0, abs(value))
    ]
    if mismatched:
        raise StudyError(
            "FreeCAD did not confirm the updated aliases: " + ", ".join(mismatched)
        )
    return imported.shape


def sync_freecad_parameters(settings: GeometrySettings) -> dict[str, float]:
    """Copy the spreadsheet aliases saved in FreeCAD into the part parameters."""
    from pylcss.cae.design_studio.freecad_bridge.brep_reader import read_brep_from_fcstd

    imported = read_brep_from_fcstd(freecad_document_path(settings, settings.name()))
    values = _numeric_parameters(getattr(imported, "parameters", None) or {})
    settings.set_property("parameters", format_parameter_text(values) if values else "")
    return values
