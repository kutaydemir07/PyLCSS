# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""One run in its case folder: mesh, solution, and the watch over the values that the user asks for."""

from __future__ import annotations

import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base import SolverBackendError
from ..execution import run_in_progress
from .case import Boundary, FlowCase, write_case
from .dictionary import write_dictionary
from .fluids import ABSOLUTE_ZERO, ATMOSPHERE
from .mesh import (
    BACKGROUND,
    FRONT_BACK,
    MeshPlan,
    forget_refinement,
    layer_report,
    mesh_report,
    mesh_tools,
    set_patch_types,
    write_mesh_files,
)
from .monitors import TURBULENCE_RESIDUALS, TableReader
from .runtime import run_tool
from .surface import FlowSurface

__all__ = ["Outcome", "Quantity", "Simulation", "quantities"]

Progress = Callable[[str, dict[str, Any] | None], None]
_WINDOW = 100  # iterations over which a steady value may not move any more
_STILL = 0.01  # how much of itself a value may still move when the residuals have reached their limit
_MOST_RESIDUAL = 1e-3  # above it a value that stands still says nothing
_PRESSURE_SHARE = 0.1  # the pressure may have ten times the residual of the rest, as in the examples of OpenFOAM
_POLL_S = 1.0


@dataclass
class Quantity:
    """A value of the flow over the iterations or over time."""

    key: str
    title: str
    unit: str
    values: np.ndarray  # rows of (step or time, value)
    scale: float = 0.0  # size of a value that matters, so that a value around zero can count as settled
    subject: str = ""  # name of the boundary it belongs to

    def record(self) -> dict[str, Any]:
        return {"key": self.key, "title": self.title, "unit": self.unit, "subject": self.subject,
                "values": self.values, "scale": self.scale}

    @property
    def last(self) -> float:
        return float(self.values[-1, 1])

    def settled(self) -> tuple[float, float]:
        """Mean over the last tenth, and half the range that the value covers there."""
        rows = max(len(self.values) // 10, min(20, len(self.values)))
        tail = self.values[-rows:, 1]
        return float(tail.mean()), 0.5 * float(np.ptp(tail))

    def moves(self, window: int = _WINDOW) -> float:
        """Range over the last iterations, relative to the size of the value."""
        if len(self.values) < window:
            return np.inf
        tail = self.values[-window:, 1]
        size = max(abs(float(tail.mean())), self.scale)
        return float(np.ptp(tail)) / size if size > 0.0 else 0.0


@dataclass
class Outcome:
    mesh: dict[str, Any] = field(default_factory=dict)
    layers: dict[str, Any] = field(default_factory=dict)
    residuals: dict[str, np.ndarray] = field(default_factory=dict)
    quantities: list[Quantity] = field(default_factory=list)
    ended_by: str = ""  # residuals, values, user, limit or time
    steps: int = 0
    mesh_seconds: float = 0.0
    solve_seconds: float = 0.0
    log: str = ""


class Simulation:
    def __init__(self, folder: Path, *, processes: int = 1, timeout: float = 86400.0,
                 cancel: Callable[[], bool] | None = None, finish: Callable[[], bool] | None = None,
                 progress: Progress | None = None) -> None:
        self.folder = Path(folder).resolve()
        self.processes = max(int(processes), 1)
        self._cancel, self._finish = cancel or (lambda: False), finish or (lambda: False)
        self._progress = progress or (lambda _text, _state: None)
        self._deadline = time.monotonic() + timeout
        self._logs = self.folder / "logs"
        self.outcome = Outcome()

    # -- programs -----------------------------------------------------------------------
    def _run(self, args: list[str], *, processes: int = 1, watch: Callable[[], None] | None = None) -> str:
        self._logs.mkdir(parents=True, exist_ok=True)
        next_look = [time.monotonic() + _POLL_S]

        def cancelled() -> bool:
            if watch is not None and time.monotonic() >= next_look[0]:
                watch()
                next_look[0] = time.monotonic() + _POLL_S
            return self._cancel()

        log = self._logs / f"{args[0]}.log"
        run_tool(self.folder, args, log=log, timeout=max(self._deadline - time.monotonic(), 1.0), cancel=cancelled,
                 processes=processes)
        return log.read_text(encoding="utf-8", errors="replace")

    # -- mesh ---------------------------------------------------------------------------
    def build_mesh(self, surface: FlowSurface, plan: MeshPlan) -> None:
        started = time.monotonic()
        write_mesh_files(self.folder, surface, plan)
        _write_mesh_settings(self.folder)
        texts = {"blockMesh": "Building the background mesh", "snappyHexMesh": "Refining the mesh",
                 "extrudeMesh": "Making the mesh two-dimensional"}
        for tool in mesh_tools(plan):
            self._progress(texts[tool[0]], None)
            output = self._run(tool, watch=self._watch_mesh if tool[0] == "snappyHexMesh" else None)
            if tool[0] == "extrudeMesh":
                forget_refinement(self.folder)
            elif tool[0] == "snappyHexMesh":
                self.outcome.layers = layer_report(output)
        kinds = dict(plan.patch_kinds)
        if plan.flat_axis is not None:
            kinds.update(dict.fromkeys(FRONT_BACK, "empty"))
        faces = set_patch_types(self.folder, kinds)
        if plan.encloses and faces.get(BACKGROUND):
            raise SolverBackendError(
                "The mesh leaks out of the flow region. Close the gaps in the geometry or use smaller cells.")
        missing = [name for name in surface.patches if name not in faces and plan.flat_axis is None]
        if missing:
            raise SolverBackendError(f"The mesh has no faces on {', '.join(missing)}. Use smaller cells.")
        self._progress("Checking the mesh", None)
        self.outcome.mesh = mesh_report(self._run(["checkMesh"]))
        self.outcome.mesh["patches"] = faces
        if self.outcome.mesh["regions"] > 1:
            raise SolverBackendError("The mesh consists of separate regions. Close the gaps in the geometry or use smaller cells.")
        self.outcome.mesh_seconds = time.monotonic() - started

    def _watch_mesh(self) -> None:
        """Say which part of the meshing runs, and how many cells there are."""
        try:
            with (self._logs / "snappyHexMesh.log").open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(stream.tell() - 20000, 0))
                text = stream.read().decode("utf-8", errors="replace")
        except OSError:
            return
        stages = (("Adding layers", "Adding wall layers"), ("Morphing phase", "Fitting the mesh to the surface"),
                  ("iteration", "Refining the mesh"))
        cells = re.findall(r"cells:(\d+)", text)
        for sign, title in stages:
            if sign in text:
                self._progress(title, {"cells": int(cells[-1])} if cells else None)
                return

    # -- solution -----------------------------------------------------------------------
    def solve(self, case: FlowCase, goals: Callable[[TableReader], list[Quantity]], *, tolerance: float = 0.0) -> None:
        """Run the solver.

        A steady run ends when no value moves by more than *tolerance*, a fraction, or when the residuals are
        below the limit of the case. Residuals alone are not enough: the lift of a wing can still grow then.
        """
        started = time.monotonic()
        write_case(self.folder, case)
        reader, ending = TableReader(self.folder), []

        def look() -> None:
            changed = reader.update()
            if changed:
                self._note(reader, goals)
                self._progress("Solving", self.state(case))
            if ending:
                return
            if self._finish():
                ending.append("user")
            elif case.steady and changed and tolerance > 0.0 and self._is_settled(tolerance):
                ending.append("values")
            elif case.steady and changed and self._has_converged(case.tolerance):
                ending.append("residuals")
            if ending:
                self._end_now()

        with run_in_progress(self.folder):
            if case.potential_start:
                self._progress("Initializing the flow", None)
                self._run(["potentialFoam"])
            if self.processes > 1:
                write_dictionary(self.folder / "system/decomposeParDict", {
                    "numberOfSubdomains": self.processes, "method": "scotch"})
                self._progress("Distributing the mesh to the cores", None)
                self._run(["decomposePar", "-force"])
            self._progress("Solving", None)
            log = self._run([case.solver], processes=self.processes, watch=look)
            if self.processes > 1:
                self._progress("Merging the results", None)
                self._run(["reconstructPar", *(["-latestTime"] if case.steady else ["-newTimes"])])
                for part in self.folder.glob("processor*"):
                    shutil.rmtree(part, ignore_errors=True)
        reader.update()
        self._note(reader, goals)
        self.outcome.ended_by = ending[0] if ending else "limit" if case.steady else "time"
        self.outcome.log = log[-6000:]
        self.outcome.solve_seconds = time.monotonic() - started

    def _note(self, reader: TableReader, goals: Callable[[TableReader], list[Quantity]]) -> None:
        self.outcome.residuals = reader.residuals()
        self.outcome.quantities = goals(reader)
        self.outcome.steps = max((len(rows) for rows in self.outcome.residuals.values()), default=0)

    def state(self, case: FlowCase) -> dict[str, Any]:
        """What the window shows while the solver runs."""
        rows = max(self.outcome.residuals.values(), key=len, default=np.zeros((0, 2)))
        now = float(rows[-1, 0]) if len(rows) else 0.0
        return {"residuals": self.outcome.residuals, "quantities": [item.record() for item in self.outcome.quantities],
                "steady": case.steady, "limit": case.tolerance, "now": now,
                "end": float(case.iterations) if case.steady else case.end_time}

    def _highest_residual(self) -> float:
        finals = {name: float(rows[-1, 1]) for name, rows in self.outcome.residuals.items() if len(rows)}
        # The residual of a direction in which nothing flows compares noise with noise and stays high.
        along = min((value for name, value in finals.items() if name in {"Ux", "Uy", "Uz"}), default=0.0)
        others = [value * (_PRESSURE_SHARE if name.startswith("p") else 1.0) for name, value in finals.items()
                  if name not in {"Ux", "Uy", "Uz", *TURBULENCE_RESIDUALS}]
        return max([along, *others]) if finals else np.inf

    def _is_settled(self, tolerance: float) -> bool:
        return (bool(self.outcome.quantities) and self._highest_residual() < _MOST_RESIDUAL
                and self.outcome.steps >= 2 * _WINDOW
                and all(item.moves() < tolerance for item in self.outcome.quantities))

    def _has_converged(self, limit: float) -> bool:
        window = min(_WINDOW, max(self.outcome.steps // 2, 10))
        return (self._highest_residual() < limit
                and all(item.moves(window) < _STILL for item in self.outcome.quantities))

    def _end_now(self) -> None:
        """OpenFOAM reads its control file again when it changes, writes the fields and ends."""
        path = self.folder / "system/controlDict"
        text = path.read_text(encoding="utf-8")
        path.write_text(re.sub(r"(\n\s*stopAt\s+)\w+;", r"\1writeNow;", text), encoding="utf-8", newline="\n")


def _write_mesh_settings(folder: Path) -> None:
    """The files that every OpenFOAM program wants to see, before the physics is known."""
    write_dictionary(folder / "system/controlDict", {
        "application": "snappyHexMesh", "startTime": 0, "endTime": 1, "deltaT": 1, "writeInterval": 1,
        "writeFormat": "binary", "writePrecision": 12})
    write_dictionary(folder / "system/fvSchemes", {
        "ddtSchemes": {"default": "steadyState"}, "gradSchemes": {"default": "Gauss linear"}, "divSchemes": {},
        "laplacianSchemes": {"default": "Gauss linear corrected"}, "interpolationSchemes": {"default": "linear"},
        "snGradSchemes": {"default": "corrected"}})
    write_dictionary(folder / "system/fvSolution", {})


# -- values of the flow --------------------------------------------------------------------
def quantities(reader: TableReader, case: FlowCase, reference: dict[str, Any]) -> list[Quantity]:
    """What the monitors say about openings, walls and the whole flow, in the units of the results.

    The mesh of a two-dimensional flow is thinner than the part. ``depths`` of *reference* says how often
    it fits into it, so that flow rates, forces and heat are those of the part.
    """
    depths = float(reference.get("depths", 1.0))
    rho = depths * (1.0 if case.heat else case.fluid.rho)
    dynamic = 0.5 * case.fluid.rho * case.speed ** 2
    found: list[Quantity] = []

    def add(key: str, title: str, unit: str, table: np.ndarray, values: np.ndarray, scale: float = 0.0,
            subject: str = "") -> None:
        if len(table):
            found.append(Quantity(key, title, unit, np.column_stack((table[:, 0], values)), scale, subject))

    openings = [boundary for boundary in case.boundaries if boundary.is_open and not boundary.outer]
    flows = {boundary.patch: reader.table(f"flow_{boundary.patch}") for boundary in openings}
    through = max((float(np.abs(table[-1, 1])) for table in flows.values() if len(table)), default=0.0) * rho
    level = ATMOSPHERE if case.heat else 0.0
    factor = 1.0 if case.heat else case.fluid.rho
    losses: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"in": [], "out": []}
    for boundary in openings:
        name, table = boundary.patch, flows[boundary.patch]
        if not len(table):
            continue
        add(f"flow:{name}", "Mass flow", "kg/s", table, -table[:, 1] * rho, 0.01 * through, boundary.name)
        mean = reader.table(f"mean_{name}")
        if len(mean):
            add(f"pressure:{name}", "Mean pressure", "Pa", mean, mean[:, 1] * factor - level, 0.05 * dynamic, boundary.name)
        carried = reader.table(f"carried_{name}")
        if len(carried) and case.heat and carried.shape[1] > 2:
            add(f"temperature:{name}", "Mean temperature", "°C", carried, carried[:, 2] + ABSOLUTE_ZERO, 1.0, boundary.name)
        if len(carried) == len(table):
            losses["in" if table[-1, 1] < 0.0 else "out"].append((np.abs(table[:, 1]), carried[:, 1]))
    if losses["in"] and losses["out"]:
        rows = min(len(flow) for side in losses.values() for flow, _pressure in side)
        entering, leaving = (
            sum(flow[:rows] * pressure[:rows] for flow, pressure in side)
            / np.maximum(sum(flow[:rows] for flow, _pressure in side), 1e-300) for side in losses.values())
        table = next(iter(flows.values()))[:rows]
        add("loss", "Total pressure loss", "Pa", table, entering - leaving, 0.05 * dynamic)
    walls = [boundary for boundary in case.boundaries if boundary.kind == "wall" and not boundary.outer]
    _add_forces(add, reader, walls, reference, dynamic, depths)
    for boundary in walls:
        heat = reader.table(f"heat_{boundary.patch}")
        if len(heat):
            size = 0.01 * depths * max(float(np.abs(heat[-1, 1])), 1e-6)
            add(f"heat:{boundary.patch}", "Heat into the fluid", "W", heat, heat[:, 1] * depths, size, boundary.name)
        mean = reader.table(f"wall_{boundary.patch}")
        if len(mean) and boundary.heat != "temperature":
            add(f"wall:{boundary.patch}", "Mean wall temperature", "°C", mean, mean[:, 1] + ABSOLUTE_ZERO, 1.0, boundary.name)
    return found


def _add_components(add, key: str, title: str, steps: np.ndarray, force: np.ndarray, size: float, name: str = "") -> None:
    """The components of a force that count beside the largest one."""
    lately = np.abs(force[-max(len(force) // 10, 1):]).max(axis=0)
    largest = float(lately.max())
    for axis, letter in enumerate("XYZ"):
        if lately[axis] > max(0.01 * largest, 1e-6 * size):
            add(f"force:{letter}{key}", title.format(letter), "N", steps, force[:, axis], 0.05 * largest, name)


def _add_forces(add, reader: TableReader, walls: list[Boundary], reference: dict[str, Any], dynamic: float,
                depths: float) -> None:
    """The force on the walls, or drag and lift of a body in a stream, and the torque on turning walls."""
    for boundary in walls:
        turned = reader.table(f"force_{boundary.patch}.moment")
        if boundary.motion == "rotating" and len(turned):
            torque = depths * turned[:, 1:4] @ np.asarray(boundary.axis, float)
            add(f"torque:{boundary.patch}", "Torque", "N·m", turned, torque,
                0.01 * float(np.abs(torque[-1])), boundary.name)
    tables = {boundary.patch: reader.table(f"force_{boundary.patch}.force") for boundary in walls}
    tables = {name: table for name, table in tables.items() if len(table)}
    if not tables:
        return
    rows = min(len(table) for table in tables.values())
    steps = next(iter(tables.values()))[:rows]
    total = depths * sum(table[:rows, 1:4] for table in tables.values())
    if reference.get("stream") is None:
        chosen = [boundary for boundary in walls if boundary.patch in tables and boundary.patch != "walls"]
        for boundary in chosen:
            _add_components(add, f":{boundary.patch}", "Force {}", steps, depths * tables[boundary.patch][:rows, 1:4],
                            dynamic * boundary.area, boundary.name)
        if not chosen:
            _add_components(add, "", "Force on the walls, {}", steps, total, dynamic * sum(wall.area for wall in walls))
        return
    area = reference["area"]
    size = 0.05 * dynamic * area
    stream, lift = np.asarray(reference["stream"], float), np.asarray(reference["lift"], float)
    if (mirror := reference.get("mirror")) is not None:
        total = 2.0 * total  # of the whole body; across the symmetry plane the two halves cancel
    parts = [("drag", "Drag", stream), ("lift", "Lift", lift)]
    if not reference.get("depths"):
        parts.append(("side", "Side force", np.cross(lift, stream)))
    for key, title, along in parts:
        if mirror is not None and abs(float(np.dot(along, mirror))) > 0.9:
            continue
        force = total @ along
        add(key, title, "N", steps, force, size)
        add(f"{key} coefficient", f"{title} coefficient", "", steps, force / (dynamic * area), 0.05)
