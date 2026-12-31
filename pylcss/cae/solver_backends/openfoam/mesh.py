# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The mesh of a flow region: a block of cubes that snappyHexMesh refines, fits to the walls and layers.

A region with two-dimensional flow is refined as a slab of one cube. ``extrudeMesh`` then replaces it by
one layer of cells, which is fitted to the walls, so that no cells are wasted across the flow. It runs
once more at the end, because the fitting leaves the two ends a hair apart.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base import SolverBackendError
from .dictionary import write_dictionary
from .surface import FlowSurface

__all__ = [
    "BACKGROUND", "FRONT_BACK", "Layers", "MeshPlan", "cell_estimate", "layer_report", "layers_for", "mesh_report",
    "forget_refinement", "mesh_tools", "set_patch_types", "write_mesh_files",
]

SIDES = ("-x", "+x", "-y", "+y", "-z", "+z")
BACKGROUND = "background"  # what the cube block leaves over; nothing, if the region is closed
FRONT_BACK = ("front", "back")
_SURFACE = "region"
_CORNERS_OF_SIDE = {"-x": "(0 4 7 3)", "+x": "(1 2 6 5)", "-y": "(0 1 5 4)", "+y": "(3 7 6 2)",
                    "-z": "(0 3 2 1)", "+z": "(4 5 6 7)"}
_CELLS_BETWEEN_LEVELS = 3
_OUTWARD_GROWTH = 1.15  # of the cubes beyond the core
_FIT, _THIN = "snappyHexMeshDict.fit", "extrudeMeshDict.thin"


@dataclass(frozen=True)
class Layers:
    """Thin cells along a wall."""

    count: int
    first: float  # height of the first one in m
    growth: float


@dataclass
class MeshPlan:
    low: np.ndarray  # corners of the region that is meshed, in m
    high: np.ndarray
    cell: float  # edge of the cubes before any refinement
    wall_level: int  # how often the cubes are halved at the surface
    inside: np.ndarray  # a point in the flow
    encloses: bool = True  # the surface encloses the flow, instead of standing in it
    outer: dict[str, str] = field(default_factory=dict)  # patches on the sides of the block
    patch_kinds: dict[str, str] = field(default_factory=dict)  # OpenFOAM type of a patch of the surface
    layers: dict[str, Layers] = field(default_factory=dict)
    shells: list[tuple[float, int]] = field(default_factory=list)  # (distance from the surface, level)
    boxes: list[tuple[np.ndarray, np.ndarray, int]] = field(default_factory=list)
    local: list[tuple[FlowSurface, float, int]] = field(default_factory=list)  # (faces, distance, level)
    flat_axis: int | None = None  # across a two-dimensional flow
    core: tuple[np.ndarray, np.ndarray] | None = None  # around a body; the cells grow from here to the far sides

    @property
    def wall_cell(self) -> float:
        return self.cell / 2 ** self.wall_level

    def divisions(self, axis: int) -> list[tuple[float, int, float]]:
        """``(length, cells, last size / first size)`` of the parts of a side of the block."""
        low, high = float(self.low[axis]), float(self.high[axis])
        inner_low, inner_high = low, high
        if self.core is not None and axis != self.flat_axis:
            room = 3.0 * self.cell  # less is not worth a part of its own
            inner_low, inner_high = float(self.core[0][axis]), float(self.core[1][axis])
            inner_low = inner_low if inner_low - low > room else low
            inner_high = inner_high if high - inner_high > room else high
        count = max(round((inner_high - inner_low) / self.cell), 1)
        edge = (inner_high - inner_low) / count
        parts = [(inner_high - inner_low, count, 1.0)]
        if inner_low > low:
            cells, ratio = _growing(inner_low - low, edge)
            parts.insert(0, (inner_low - low, cells, 1.0 / ratio))
        if inner_high < high:
            cells, ratio = _growing(high - inner_high, edge)
            parts.append((high - inner_high, cells, ratio))
        return parts

    def block(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(low, high, counts)`` of the cubes. Around an enclosed flow it is one cube larger on every side."""
        size = self.high - self.low
        counts = np.array([sum(part[1] for part in self.divisions(axis)) for axis in range(3)])
        low, high = self.low.copy(), self.high.copy()
        if self.encloses:
            edge = size / counts
            low, high, counts = low - edge, high + edge, counts + 2
        if self.flat_axis is not None:
            axis = self.flat_axis
            middle = 0.5 * (self.low[axis] + self.high[axis])
            low[axis], high[axis], counts[axis] = middle - 0.5 * self.cell, middle + 0.5 * self.cell, 1
        return low, high, counts


def _growing(length: float, edge: float) -> tuple[int, float]:
    """How many cells fill *length* beside a cell of size *edge*, and the last one divided by the first one."""
    count = max(math.ceil(math.log(1.0 + length * (_OUTWARD_GROWTH - 1.0) / (edge * _OUTWARD_GROWTH))
                          / math.log(_OUTWARD_GROWTH)), 1)
    few, many = 1.0 + 1e-9, 2.0
    for _step in range(60):  # the growth with which this whole number of cells fits
        growth = 0.5 * (few + many)
        if edge * growth * (growth ** count - 1.0) / (growth - 1.0) < length:
            few = growth
        else:
            many = growth
    return count, growth ** (count - 1)


def layers_for(first: float, growth: float, wall_cell: float, room: float, *, most: int = 25) -> Layers | None:
    """Layers from the first height up to about the size of the cells beside them.

    Together they get no thicker than *room*. None if the cells at the wall are already flat enough.
    """
    if first <= 0.0 or first >= 0.6 * wall_cell:
        return None
    count = int(round(math.log(0.6 * wall_cell / first) / math.log(growth))) + 1
    fitting = int(math.log(1.0 + max(room, first) * (growth - 1.0) / first) / math.log(growth))
    return Layers(int(np.clip(min(count, fitting), 1, most)), first, growth)


def cell_estimate(volume: float, area: float, plan: MeshPlan) -> int:
    """Roughly how many cells the mesh gets, from the volume of the flow and the area of its walls."""
    if plan.flat_axis is not None:
        volume, area = volume / plan.cell, area / plan.cell
        cells = volume / plan.cell ** 2
        per_wall = [area * _CELLS_BETWEEN_LEVELS / (plan.cell / 2 ** level) for level in range(1, plan.wall_level + 1)]
        layered = area / plan.wall_cell
    else:
        cells = volume / plan.cell ** 3
        per_wall = [area * _CELLS_BETWEEN_LEVELS / (plan.cell / 2 ** level) ** 2
                    for level in range(1, plan.wall_level + 1)]
        layered = area / plan.wall_cell ** 2
    for low, high, level in plan.boxes:
        size = np.maximum(np.minimum(high, plan.high) - np.maximum(low, plan.low), 0.0)
        if plan.flat_axis is not None:
            size[plan.flat_axis] = 1.0
        power = 3 if plan.flat_axis is None else 2
        cells += float(np.prod(size)) / (plan.cell / 2 ** level) ** power
    count = max((layer.count for layer in plan.layers.values()), default=0)
    for faces, distance, level in plan.local:
        size = plan.cell / 2 ** level
        if size < plan.wall_cell:
            power = 2 if plan.flat_axis is None else 1
            covered = float(np.linalg.norm(faces.area_vectors(), axis=1).sum()) / (1.0 if power == 2 else plan.cell)
            cells += covered / size ** power * (distance / size + _CELLS_BETWEEN_LEVELS)
            layered += covered * (1.0 / size ** power - 1.0 / plan.wall_cell ** power)
    return int(cells + sum(per_wall) + layered * count)


# -- dictionaries --------------------------------------------------------------------------
def _write_block(folder: Path, plan: MeshPlan) -> None:
    low, high, counts = plan.block()
    (x0, y0, z0), (x1, y1, z1) = low, high
    corners = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
               (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    sides: dict[str, list[str]] = {}
    for side in SIDES:
        sides.setdefault(plan.outer.get(side, BACKGROUND), []).append(_CORNERS_OF_SIDE[side])
    patches = "\n".join(
        f"    {name} {{ type {plan.patch_kinds.get(name, 'patch')}; faces ({' '.join(faces)}); }}"
        for name, faces in sides.items())
    # An enclosed flow has cubes throughout.
    grading = "1 1 1" if plan.core is None else " ".join(
        "(" + " ".join(f"({length:.12g} {cells} {ratio:.12g})" for length, cells, ratio in plan.divisions(axis)) + ")"
        for axis in range(3))
    vertices = " ".join("(" + " ".join(f"{value:.12g}" for value in corner) + ")" for corner in corners)
    write_dictionary(folder / "system/blockMeshDict", {
        "scale": 1, "vertices": f"({vertices})",
        "blocks": f"(hex (0 1 2 3 4 5 6 7) ({counts[0]} {counts[1]} {counts[2]}) simpleGrading ({grading}))",
        "edges": "()", "boundary": f"(\n{patches}\n)", "mergePatchPairs": "()"})


_QUALITY = {
    "maxNonOrtho": 65, "maxBoundarySkewness": 4, "maxInternalSkewness": 4, "maxConcave": 80,
    "minVol": "1e-20", "minTetQuality": "-1e30", "minArea": -1, "minTwist": 0.02, "minDeterminant": "1e-8",
    "minFaceWeight": 0.05, "minVolRatio": 0.01, "minTriangleTwist": -1, "nSmoothScale": 4, "errorReduction": 0.75,
    # For the layers, which are thin on purpose. The stricter limits remove them from the corners of a square channel.
    "relaxed": {"maxNonOrtho": 70, "maxConcave": 180, "minTwist": -1, "minFaceWeight": 0.02, "minVolRatio": 0.001,
                "minDeterminant": "1e-12"},
}


def write_mesh_files(folder: Path, surface: FlowSurface, plan: MeshPlan) -> None:
    """Everything that the programs of :func:`mesh_tools` read."""
    if plan.flat_axis is not None:
        surface = _through(surface, plan)
    geometry_dir = folder / "constant/triSurface"
    surface.write_obj(geometry_dir / f"{_SURFACE}.obj")
    edges = surface.write_feature_edges(geometry_dir / f"{_SURFACE}.eMesh")
    _write_block(folder, plan)
    names = list(surface.patches)
    level = plan.wall_level
    geometry: dict[str, Any] = {f"{_SURFACE}.obj": {
        "type": "triSurfaceMesh", "name": _SURFACE, "regions": {name: {"name": name} for name in names}}}
    regions: dict[str, Any] = {}
    if plan.shells:
        regions[_SURFACE] = {"mode": "distance", "levels": "(" + " ".join(
            f"({distance:.8g} {step})" for distance, step in sorted(plan.shells)) + ")"}
    for number, (low, high, step) in enumerate(plan.boxes, 1):
        geometry[f"box{number}"] = {"type": "searchableBox", "min": list(low), "max": list(high)}
        regions[f"box{number}"] = {"mode": "inside", "levels": f"((1 {step}))"}
    for number, (faces, distance, step) in enumerate(plan.local, 1):
        faces = _through(faces, plan) if plan.flat_axis is not None else faces
        faces.write_obj(geometry_dir / f"local{number}.obj")
        geometry[f"local{number}.obj"] = {"type": "triSurfaceMesh", "name": f"local{number}"}
        regions[f"local{number}"] = {"mode": "distance", "levels": f"(({distance:.8g} {step}))"}
    first = min((layer.first for layer in plan.layers.values()), default=0.1 * plan.wall_cell)
    flat = plan.flat_axis is not None
    controls = {
        "castellatedMesh": True, "snap": not flat, "addLayers": bool(plan.layers) and not flat, "geometry": geometry,
        "castellatedMeshControls": {
            "maxLocalCells": 20_000_000, "maxGlobalCells": 60_000_000, "minRefinementCells": 0,
            "maxLoadUnbalance": 0.1, "nCellsBetweenLevels": _CELLS_BETWEEN_LEVELS,
            "features": [{"file": f'"{_SURFACE}.eMesh"', "level": level}] if edges else "()",
            "refinementSurfaces": {_SURFACE: {
                "level": f"({level} {level})",
                "regions": {name: {"level": f"({level} {level})", "patchInfo": {
                    "type": plan.patch_kinds.get(name, "wall")}} for name in names}}},
            "resolveFeatureAngle": 30, "refinementRegions": regions,
            "locationInMesh": list(plan.inside), "allowFreeStandingZoneFaces": True},
        "snapControls": {
            "nSmoothPatch": 3, "tolerance": 2.0, "nSolveIter": 50, "nRelaxIter": 5, "nFeatureSnapIter": 15,
            "implicitFeatureSnap": False, "explicitFeatureSnap": bool(edges), "multiRegionFeatureSnap": True},
        "addLayersControls": {
            "relativeSizes": False, "expansionRatio": 1.2, "firstLayerThickness": first, "minThickness": 0.1 * first,
            "layers": {name: {
                "nSurfaceLayers": layer.count, "expansionRatio": layer.growth, "firstLayerThickness": layer.first,
                "minThickness": 0.1 * layer.first} for name, layer in plan.layers.items()},
            # Layers go around corners up to 130 degrees. Without its own angle, the two faces of a cell at such a
            # corner would be merged into one that cuts the corner off.
            "nGrow": 0, "featureAngle": 130, "mergePatchFacesAngle": 45, "slipFeatureAngle": 30, "nRelaxIter": 5,
            "nSmoothSurfaceNormals": 10,
            "nSmoothNormals": 3, "nSmoothThickness": 0, "maxFaceThicknessRatio": 0.5,
            "maxThicknessToMedialRatio": 0.6, "minMedialAxisAngle": 100,
            # Where a wall face gets no layers, the count falls by one per face around it (0) or at once (-1). A
            # channel is too narrow for the first way; around a thin trailing edge the second one distorts cells.
            "nBufferCellsNoExtrude": -1 if plan.encloses else 0, "nLayerIter": 50, "nRelaxedIter": 0},
        "meshQualityControls": _QUALITY, "mergeTolerance": "1e-6"}
    write_dictionary(folder / "system/snappyHexMeshDict", controls)
    if flat:
        write_dictionary(folder / f"system/{_FIT}", {
            **controls, "castellatedMesh": False, "snap": True, "addLayers": bool(plan.layers)})
        # As thin as the cells at the wall are wide, because a flat cube is fitted best.
        for name, thickness in ((_THIN, plan.wall_cell), ("extrudeMeshDict", plan.cell)):
            write_dictionary(folder / f"system/{name}", {
                "constructFrom": "patch", "sourceCase": '"<case>"', "sourcePatches": f"({FRONT_BACK[0]})",
                "exposedPatchName": FRONT_BACK[1], "flipNormals": False, "extrudeModel": "linearNormal", "nLayers": 1,
                "expansionRatio": 1, "linearNormalCoeffs": {"thickness": thickness}, "mergeFaces": False,
                "mergeTol": 0})


def _through(surface: FlowSurface, plan: MeshPlan) -> FlowSurface:
    """The surface without its two ends and stretched across the slab, so that the slab cuts it cleanly."""
    axis = plan.flat_axis
    middle = 0.5 * (plan.low[axis] + plan.high[axis])
    thickness = float(np.ptp(surface.points[:, axis]))
    points = surface.points.copy()
    points[:, axis] = middle + (points[:, axis] - middle) * max(4.0 * plan.cell / thickness, 1.0)
    vectors = surface.area_vectors()
    sides = np.abs(vectors[:, axis]) < 0.5 * np.linalg.norm(vectors, axis=1)
    rows = np.cumsum(sides) - 1
    patches = {name: rows[members[sides[members]]] for name, members in surface.patches.items()}
    return FlowSurface(points, surface.triangles[sides], {name: rows for name, rows in patches.items() if rows.size},
                       surface.faces[sides] if surface.faces.size else surface.faces)


def mesh_tools(plan: MeshPlan) -> list[list[str]]:
    """The programs that build the mesh, in their order."""
    tools = [["blockMesh"], ["snappyHexMesh", "-overwrite"]]
    if plan.flat_axis is not None:
        tools += [["extrudeMesh", "-dict", f"system/{_THIN}"],
                  ["snappyHexMesh", "-overwrite", "-dict", f"system/{_FIT}"], ["extrudeMesh"]]
    return tools


def forget_refinement(folder: Path) -> None:
    """Drop the record of which cube a cell came from, which no longer fits after ``extrudeMesh``."""
    for name in ("cellLevel", "pointLevel", "level0Edge", "refinementHistory", "surfaceIndex"):
        (folder / "constant/polyMesh" / name).unlink(missing_ok=True)


# -- the finished mesh ---------------------------------------------------------------------
def set_patch_types(folder: Path, kinds: dict[str, str]) -> dict[str, int]:
    """Give patches their type and drop the ones without faces. Returns the number of faces of each patch."""
    path = folder / "constant/polyMesh/boundary"
    text = path.read_text(encoding="ascii", errors="replace")
    head, _bracket, body = text.partition("(")
    found = re.findall(r"([\w.:-]+)\s*\{([^{}]*)\}", body)
    faces, blocks = {}, []
    for name, inside in found:
        count = int(re.search(r"nFaces\s+(\d+)", inside)[1])
        if count == 0 and name not in kinds.keys() & set(FRONT_BACK):
            continue
        kind = kinds.get(name)
        if kind:
            inside = re.sub(r"\n?\s*inGroups[^;]*;", "", re.sub(r"type\s+\w+;", f"type            {kind};", inside))
        faces[name] = count
        blocks.append(f"    {name}\n    {{{inside}}}\n")
    head = re.sub(r"\d+\s*$", "", head)
    path.write_text(f"{head}{len(blocks)}\n(\n{''.join(blocks)})\n", encoding="ascii", newline="\n")
    return faces


def _last_value(pattern: str, text: str) -> float | None:
    found = re.findall(pattern, text)
    return float(found[-1]) if found else None


def mesh_report(log: str) -> dict[str, Any]:
    """Size and quality from the output of checkMesh."""
    report = {
        "cells": _last_value(r"\n\s*cells:\s+(\d+)", log),
        "points": _last_value(r"\n\s*points:\s+(\d+)", log),
        "hexahedra": _last_value(r"\n\s*hexahedra:\s+(\d+)", log),
        "polyhedra": _last_value(r"\n\s*polyhedra:\s+(\d+)", log),
        "max_aspect_ratio": _last_value(r"[Mm]ax aspect ratio\s*[=:]\s*([\d.eE+-]+)", log),
        "max_non_orthogonality": _last_value(r"non-orthogonality Max:\s*([\d.eE+-]+)", log),
        "mean_non_orthogonality": _last_value(r"non-orthogonality Max:.*average:\s*([\d.eE+-]+)", log),
        "max_skewness": _last_value(r"[Mm]ax skewness\s*=\s*([\d.eE+-]+)", log),
        "failed_checks": _last_value(r"Failed (\d+) mesh checks", log) or 0,
        "regions": _last_value(r"\*?Number of regions:\s+(\d+)", log) or 1,
    }
    for name in ("cells", "points", "hexahedra", "polyhedra", "failed_checks", "regions"):
        report[name] = int(report[name] or 0)
    if not report["cells"]:
        raise SolverBackendError("The mesh has no cells.")
    return report


def layer_report(log: str) -> dict[str, dict[str, float]]:
    """For each wall with layers, how many it got on average and how much of the wanted thickness."""
    table = log.rpartition("overall thickness")[2]
    number = r"([\d.eE+-]+)"
    rows = re.findall(rf"^(\S+)\s+(\d+)\s+{number}\s+{number}\s+{number}\s+{number}\s*$", table, re.M)
    return {name: {"faces": int(faces), "wanted": float(wanted), "layers": float(layers),
                   "thickness_mm": 1000.0 * float(thickness), "share_pct": float(share)}
            for name, faces, wanted, layers, thickness, share in rows if int(faces)}
