# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Optional, self-contained result section of a JSON study file.

Only data is stored. In particular, never unpickle solver objects from a study.
Arrays shared by cases, frames or the TopOpt solver are written just once.
"""
from __future__ import annotations

import base64
import io
import math
import zlib
from dataclasses import fields, is_dataclass
from types import SimpleNamespace

import numpy as np

from .runner import StudyResult
from .settings import StudyError


def _record_type(name):
    # Keep optional solver dependencies lazy and the set of constructors fixed.
    if name in {"CrashPart", "SpotWeldGroup"}:
        from .crash_assembly import CrashPart, SpotWeldGroup

        return CrashPart if name == "CrashPart" else SpotWeldGroup
    if name == "TopologyOptVoxelResult":
        from ..design_studio.topology_optimization.optimization.results import TopologyOptVoxelResult

        return TopologyOptVoxelResult
    if name == "ManufacturingStructureOptions":
        from ..design_studio.topology_optimization.manufacturing.structures import ManufacturingStructureOptions

        return ManufacturingStructureOptions
    if name == "OptimizedMemberPlan":
        from ..design_studio.topology_optimization.manufacturing.member_sizing import OptimizedMemberPlan

        return OptimizedMemberPlan
    raise StudyError(f"Unknown result record {name}.")


def _mesh_data(mesh):
    """Keep the viewer/probe mesh, including quadratic export connectivity, without runtime caches."""
    from ..solver_backends.mesh import tet10_connectivity

    data = {"p": np.asarray(mesh.p), "t": np.asarray(mesh.t)}
    for key in ("cell_blocks", "crash_parts", "crash_spot_welds", "quality_report",
                "element_quality_fields", "model_space", "node_sets", "element_sets", "surfaces",
                "shell_quad_triangles", "shell_triangles6", "shell_quads8", "shell_thickness", "shell_nip"):
        if hasattr(mesh, key):
            data[key] = getattr(mesh, key)
    if data["t"].shape[0] == 4:
        quadratic = tet10_connectivity(mesh)
        if quadratic is not None:
            data["element_dofs"] = quadratic
    return data


def _pack(raw):
    if len(raw) > 2**31:
        raise StudyError("A single result block exceeds the 2 GiB limit.")
    return base64.b64encode(zlib.compress(raw, 1)).decode("ascii")


def _unpack(data, size):
    if not 0 <= size <= 2**31:
        raise ValueError("Invalid result block size.")
    stream = zlib.decompressobj()
    raw = stream.decompress(base64.b64decode(data, validate=True), size + 1)
    if len(raw) != size or not stream.eof or stream.unused_data:
        raise ValueError("Incomplete or oversized result block.")
    return raw


def encode_result(result: StudyResult, active_case: str | None) -> dict:
    blocks = []
    seen = {}

    def encode(value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return {"$": "float", "value": str(value)}
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, list):
            return [encode(item) for item in value]
        if isinstance(value, tuple):
            return {"$": "tuple", "items": [encode(item) for item in value]}
        if isinstance(value, dict):
            if "$" in value or any(not isinstance(key, str) for key in value):
                return {"$": "map", "items": [[encode(k), encode(v)] for k, v in value.items()]}
            # Sampling certificates are private to a trusted CAD process. Recompute
            # them from the stored BREP and triangles if the user exports again.
            return {k: encode(v) for k, v in value.items()
                    if k not in {"preserved_surface_sampling", "_beam_lattice_surface", "_geometry_fingerprint_cache"}}
        if id(value) in seen:
            return {"$": "ref", "index": seen[id(value)][0]}
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biufcUS":
                raise StudyError(f"Unsupported result array type {value.dtype}.")
            raw = np.ascontiguousarray(value).reshape(-1).view(np.uint8)
            block = {"type": "array", "dtype": value.dtype.str, "shape": value.shape, "data": _pack(raw)}
        elif hasattr(value, "p") and hasattr(value, "t"):
            block = {"type": "mesh", "data": encode(_mesh_data(value))}
        elif is_dataclass(value) and type(value) is _record_type(type(value).__name__):
            block = {"type": type(value).__name__,
                     "data": {f.name: encode(getattr(value, f.name)) for f in fields(value) if f.init}}
        elif type(value).__module__.startswith("cadquery."):
            import cadquery as cq

            if isinstance(value, cq.Workplane):
                block = {"type": "workplane", "data": encode(value.vals())}
            else:
                stream = io.BytesIO()
                if not isinstance(value, cq.Shape) or not value.exportBrep(stream):
                    raise StudyError("Could not save result CAD geometry.")
                block = {"type": "brep", "size": stream.tell(), "data": _pack(stream.getvalue())}
        else:
            raise StudyError(f"Unsupported result data {type(value).__name__}.")
        index = len(blocks)
        seen[id(value)] = (index, value)  # retain temporary arrays until encoding finishes
        blocks.append(block)
        return {"$": "ref", "index": index}

    return {"version": 1, "kind": result.kind, "active_case": active_case,
            "elapsed_s": result.elapsed_s, "warnings": result.warnings,
            "cases": {name: encode(case) for name, case in result.results.items()}, "blocks": blocks}


def decode_result(section: dict, kind: str) -> tuple[StudyResult, str]:
    if section["version"] != 1 or section["kind"] != kind:
        raise StudyError("Incompatible saved results.")
    blocks = []

    def decode(value):
        if isinstance(value, list):
            return [decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "$" not in value:
            return {k: decode(v) for k, v in value.items()}
        tag = value["$"]
        if tag == "ref":
            return blocks[value["index"]]
        if tag == "tuple":
            return tuple(decode(v) for v in value["items"])
        if tag == "map":
            return {decode(k): decode(v) for k, v in value["items"]}
        if tag == "float":
            return float(value["value"])
        raise StudyError("Unknown result value.")

    for block in section["blocks"]:
        tag, data = block["type"], block["data"]
        if tag == "array":
            dtype = np.dtype(block["dtype"])
            shape = tuple(block["shape"])
            if dtype.kind not in "biufcUS" or not dtype.itemsize or any(n < 0 for n in shape):
                raise StudyError("Invalid result array.")
            raw = _unpack(data, math.prod(shape) * dtype.itemsize)
            obj = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        elif tag == "mesh":
            attrs = decode(data)
            p, t = attrs["p"], attrs["t"]
            if (p.ndim != 2 or p.shape[0] not in (2, 3) or t.ndim != 2
                    or t.dtype.kind not in "iu" or (t.size and (t.min() < 0 or t.max() >= p.shape[1]))):
                raise StudyError("Invalid result mesh.")
            if "element_dofs" in attrs:
                attrs["dofs"] = SimpleNamespace(element_dofs=attrs.pop("element_dofs"))
            obj = SimpleNamespace(**attrs)
        elif tag in {"brep", "workplane"}:
            import cadquery as cq

            if tag == "brep":
                obj = cq.Shape.importBrep(io.BytesIO(_unpack(data, block["size"])))
            else:
                obj = cq.Workplane().newObject(decode(data))
        else:
            obj = _record_type(tag)(**decode(data))
        blocks.append(obj)
    cases = {name: decode(case) for name, case in section["cases"].items()}
    if not cases or not all(isinstance(v, dict) for v in cases.values()):
        raise StudyError("Invalid saved result cases.")
    active = section.get("active_case")
    result = StudyResult(kind, cases, list(section["warnings"]), float(section["elapsed_s"]))
    return result, active if active in cases else next(iter(cases))
