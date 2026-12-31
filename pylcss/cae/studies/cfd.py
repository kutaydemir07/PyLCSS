# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""CFD studies: their settings, their run with OpenFOAM, and the numbers and checks of the result."""

from __future__ import annotations

import logging
import math
import shutil
from dataclasses import replace
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.execution import make_work_dir
from pylcss.cae.solver_backends.openfoam import case as physics
from pylcss.cae.solver_backends.openfoam.fluids import ABSOLUTE_ZERO, FLUIDS, Fluid, fluid_at
from pylcss.cae.solver_backends.openfoam.polymesh import patch_faces
from pylcss.cae.solver_backends.openfoam.runtime import native_program, parallel_issue, physical_cores
from pylcss.cae.solver_backends.openfoam.simulation import Outcome, Simulation, quantities
from pylcss.cae.solver_backends.openfoam.solution import read_mesh, read_solution, stored_times

from .conditions import AXIS_DIRECTIONS
from .flow_checks import flow_checks, has_converged
from .flow_setup import FINENESS, GRAVITY, FlowSetup, flow_setup
from .run_control import check_cancel, stage
from .settings import SettingsBlock, StudyError, require_number
from .study_result import StudyResult

if TYPE_CHECKING:
    from .model import Study

logger = logging.getLogger(__name__)

PART, INSIDE, AROUND = "The part is the fluid", "Space inside the part", "Space around the part"
CUSTOM_FLUID = "Custom"
FLUID_NAMES = (*FLUIDS, CUSTOM_FLUID)
WALL_TREATMENTS = ("Automatic", "Wall functions", "Resolved")
STEADY, TRANSIENT = "Steady", "Transient"
SYMMETRY_PLANES = ("None", "Through the middle of the part", "At the side of the part")
GROUND_KINDS = ("None", "Moving with the freestream", "Stationary")
_CELLS_PER_CORE = 25_000  # with fewer the cores wait for each other
_MOST_CORES = 16
_Y_PLUS = {"Wall functions": 40.0, "Resolved": 0.8}


class CFDSettings(SettingsBlock):
    KIND = "cfd"
    TITLE = "CFD"
    input_file_dir = None

    def declare(self) -> None:
        # Flow region
        self.create_property("region", PART, items=(PART, INSIDE, AROUND))
        self.create_property("two_dimensional", False, "bool")
        self.create_property("across_axis", "Z", items=("X", "Y", "Z"))
        self.create_property("stl_unit", "mm", items=("mm", "cm", "m"))
        # Stream around a body
        self.create_property("stream_direction", "+X", items=(*AXIS_DIRECTIONS, "Components"))
        self.create_property("stream_speed", 20.0, "float")
        for axis, value in zip("xyz", (20.0, 0.0, 0.0)):
            self.create_property(f"stream_{axis}", value, "float")
        self.create_property("stream_intensity", 0.5, "float")  # %
        self.create_property("stream_viscosity_ratio", 2.0, "float")
        for name in ("ahead", "behind", "beside"):
            self.create_property(f"room_{name}", 0.0, "float")  # mm; 0 follows from the size of the body
        self.create_property("ground", "None", items=GROUND_KINDS)
        self.create_property("ground_side", "-Z", items=tuple(AXIS_DIRECTIONS))
        self.create_property("ground_clearance", 0.0, "float")  # mm below the lowest point of the body
        self.create_property("symmetry", "None", items=SYMMETRY_PLANES)
        self.create_property("symmetry_side", "-Y", items=tuple(AXIS_DIRECTIONS))
        self.create_property("reference_area_by", "Frontal area",
                             items=("Frontal area", "Planform area", "Custom"))
        self.create_property("reference_area", 10000.0, "float")  # mm²
        # Fluid
        self.create_property("fluid", "Air", items=FLUID_NAMES)
        self.create_property("temperature", 20.0, "float")  # °C
        self.create_property("density", 1.204, "float")
        self.create_property("viscosity", 0.01813, "float")  # mPa·s
        self.create_property("heat_capacity", 1006.0, "float")
        self.create_property("conductivity", 0.0257, "float")
        self.create_property("expansion", 0.00341, "float")
        self.create_property("heat_transfer", False, "bool")
        self.create_property("buoyancy", True, "bool")
        self.create_property("gravity_direction", "-Z", items=tuple(AXIS_DIRECTIONS))
        self.create_property("turbulence", physics.SST, items=physics.TURBULENCE_MODELS)
        self.create_property("wall_treatment", "Automatic", items=WALL_TREATMENTS)
        # Mesh
        self.create_property("fineness", "Medium", items=FINENESS)
        self.create_property("cell_size", 10.0, "float")  # mm
        self.create_property("wall_cell_size", 5.0, "float")  # mm
        self.create_property("wall_layers", True, "bool")
        self.create_property("first_layer", 0.0, "float")  # mm; 0 follows from the wall treatment
        self.create_property("layer_growth", 1.2, "float")
        self.create_property("refine_wake", True, "bool")
        self.create_property("refine_curved", True, "bool")
        # Solution
        self.create_property("time", STEADY, items=(STEADY, TRANSIENT))
        self.create_property("iterations", 2000, "int")
        self.create_property("stop_when_steady", True, "bool")
        self.create_property("steady_tolerance", 0.1, "float")  # %
        self.create_property("residual_tolerance", 1e-5, "float")
        self.create_property("relaxation", "Standard", items=("Standard", "Conservative"))
        self.create_property("accuracy", "Second order", items=("Second order", "First order"))
        self.create_property("end_time", 1.0, "float")
        self.create_property("saved_times", 20, "int")
        self.create_property("courant", 1.0, "float")
        self.create_property("cores", 0, "int")  # 0: as many as pay off
        self.create_property("external_work_dir", "", "folder")
        self.create_property("time_limit_h", 24.0, "float")

    # -- what is chosen -----------------------------------------------------------------
    @property
    def is_external(self) -> bool:
        return self.get_property("region") == AROUND

    @property
    def is_steady(self) -> bool:
        return self.get_property("time") == STEADY

    @property
    def has_heat(self) -> bool:
        return bool(self.get_property("heat_transfer"))

    @property
    def is_turbulent(self) -> bool:
        return self.get_property("turbulence") != physics.LAMINAR

    def flat_axis(self) -> int | None:
        return "XYZ".index(self.get_property("across_axis")) if self.get_property("two_dimensional") else None

    def kelvin(self) -> float:
        return require_number(self.get_property("temperature"), "Temperature") - ABSOLUTE_ZERO

    def fluid(self) -> Fluid:
        get = self.get_property
        name = get("fluid")
        if name != CUSTOM_FLUID:
            try:
                return fluid_at(name, require_number(get("temperature"), "Temperature"))
            except ValueError as exc:
                raise StudyError(str(exc)) from exc
        return Fluid(
            require_number(get("density"), "Density", positive=True),
            1e-3 * require_number(get("viscosity"), "Viscosity", positive=True),
            require_number(get("heat_capacity"), "Heat capacity", positive=True),
            require_number(get("conductivity"), "Thermal conductivity", positive=True),
            require_number(get("expansion"), "Thermal expansion", minimum=0.0))

    def gravity(self) -> tuple[float, float, float]:
        if not (self.has_heat and self.get_property("buoyancy")):
            return (0.0, 0.0, 0.0)
        return tuple(GRAVITY * part for part in AXIS_DIRECTIONS[self.get_property("gravity_direction")])

    def stream(self) -> np.ndarray:
        get = self.get_property
        if get("stream_direction") == "Components":
            vector = np.array([require_number(get(f"stream_{axis}"), f"Velocity {axis.upper()}") for axis in "xyz"])
            if float(np.linalg.norm(vector)) <= 0.0:
                raise StudyError("Enter the freestream velocity.")
            return vector
        return require_number(get("stream_speed"), "Velocity", positive=True) * np.asarray(
            AXIS_DIRECTIONS[get("stream_direction")])

    def uses_number(self, name: str) -> bool:
        """Whether a number has an effect with the present choices."""
        get = self.get_property
        if name.startswith(("stream_", "room_", "ground_")) and not self.is_external:
            return False
        if name in {"density", "viscosity"}:
            return get("fluid") == CUSTOM_FLUID
        if name in {"heat_capacity", "conductivity", "expansion"}:
            return get("fluid") == CUSTOM_FLUID and self.has_heat
        if name in {"stream_x", "stream_y", "stream_z"}:
            return get("stream_direction") == "Components"
        return {
            "stream_speed": get("stream_direction") != "Components",
            "ground_clearance": get("ground") != "None",
            "temperature": get("fluid") != CUSTOM_FLUID or self.has_heat,
            "cell_size": get("fineness") == "Custom", "wall_cell_size": get("fineness") == "Custom",
            "end_time": not self.is_steady,
        }.get(name, True)

    # -- mesh sizes ---------------------------------------------------------------------
    def sizes(self, automatic: float, level: int) -> tuple[float, int]:
        """``(cell at the wall in m, how often the cells away from the walls are halved to get there)``."""
        if self.get_property("fineness") != "Custom":
            return automatic, level
        wide = 1e-3 * require_number(self.get_property("cell_size"), "Cell size in the flow", positive=True)
        narrow = 1e-3 * require_number(self.get_property("wall_cell_size"), "Cell size at the walls", positive=True)
        level = max(int(round(math.log2(max(wide / narrow, 1.0)))), 0)
        return wide / 2 ** level, level

    def resolves_walls(self, friction: float, fluid: Fluid, wall_cell: float) -> bool:
        """Whether the mesh goes down to the viscous sublayer.

        Wall functions need the first cell in the logarithmic layer. In a slow or narrow flow that layer
        lies so far from the wall that hardly any cells would be left, so the automatic choice resolves it.
        """
        model, wanted = self.get_property("turbulence"), self.get_property("wall_treatment")
        if model == physics.K_EPSILON or not self.is_turbulent:
            return False
        if wanted != "Automatic":
            return wanted == "Resolved"
        return bool(self.get_property("wall_layers")) and self._height(_Y_PLUS["Wall functions"], friction, fluid) > 0.6 * wall_cell

    @staticmethod
    def _height(y_plus: float, friction: float, fluid: Fluid) -> float:
        """Height of a cell whose centre lies at *y_plus*."""
        return 2.0 * y_plus * fluid.nu / max(friction, 1e-12)

    def first_layer(self, friction: float, fluid: Fluid, wall_cell: float, thickness: float = math.inf) -> float:
        """Height of the first layer in m. *thickness* is that of the boundary layer."""
        given = 1e-3 * require_number(self.get_property("first_layer"), "First layer", minimum=0.0)
        if given:
            return given
        if not self.is_turbulent:
            return 0.3 * wall_cell
        if self.resolves_walls(friction, fluid, wall_cell):
            return self._height(_Y_PLUS["Resolved"], friction, fluid)
        # Wall functions hold up to y+ 300. A thicker first layer saves layers that would not fit on a coarse mesh.
        growth = float(self.get_property("layer_growth"))
        few_layers = 0.6 * wall_cell / growth ** 6
        thinnest, thickest = (self._height(y_plus, friction, fluid) for y_plus in (_Y_PLUS["Wall functions"], 120.0))
        return min(max(min(few_layers, 0.1 * thickness), thinnest), thickest)

    def processes(self, cells: int) -> int:
        """Processor cores that a run with so many cells uses."""
        if parallel_issue():
            return 1
        wanted = int(self.get_property("cores") or 0)
        if wanted > 0:
            return wanted
        return max(min(physical_cores(), cells // _CELLS_PER_CORE, _MOST_CORES), 1)

    def migrate_saved_settings(self, saved: dict[str, Any]) -> list[str]:
        """Files from before the boundary conditions were items of the study held a channel, cavity or tunnel."""
        if "geometry" not in saved and "commands" not in saved:
            return []
        if saved.get("geometry") == "external":
            self.set_property("region", AROUND)
        return ["This CFD study was saved by a test version. Check the flow region and add its boundary conditions again."]

    # -- checks before the run ----------------------------------------------------------
    def installation_issue(self) -> str | None:
        return None if native_program() else (
            "OpenFOAM was not found. Set blockMesh under Solver programs in the main menu.")

    def issues(self, study: Study) -> list[str]:
        """What is missing or wrong, as far as it shows without building the geometry."""
        found = [*_geometry_issues(study)]
        for block, title in ((self._check_fluid, "Fluid"), (self._check_region, "Flow region"),
                             (self._check_mesh, "Mesh"), (self._check_solution, "Solver")):
            try:
                block()
            except StudyError as exc:
                found.append(f"{title}: {exc}")
        found += self._boundary_issues(study)
        return found

    def _check_fluid(self) -> None:
        self.fluid()

    def _check_region(self) -> None:
        if not self.is_external:
            return
        self.stream()
        for name, label in (("room_ahead", "Upstream distance"), ("room_behind", "Downstream distance"),
                            ("room_beside", "Distance to the sides"), ("ground_clearance", "Ground clearance"),
                            ("stream_intensity", "Turbulence intensity")):
            require_number(self.get_property(name), label, minimum=0.0)
        if self.get_property("reference_area_by") == "Custom":
            require_number(self.get_property("reference_area"), "Reference area", positive=True)

    def _check_mesh(self) -> None:
        self.sizes(1.0, 0)
        require_number(self.get_property("first_layer"), "First layer", minimum=0.0)
        if not 1.0 < require_number(self.get_property("layer_growth"), "Growth rate of the wall layers") <= 2.0:
            raise StudyError("The growth rate of the wall layers must be above 1 and at most 2.")

    def _check_solution(self) -> None:
        names = (("iterations", "Iterations"),) if self.is_steady else (
            ("end_time", "End time"), ("courant", "Courant number"), ("saved_times", "Saved times"))
        for name, label in (*names, ("time_limit_h", "Time limit")):
            require_number(self.get_property(name), label, positive=True)

    def _boundary_issues(self, study: Study) -> list[str]:
        found = []
        items = [item for item in study.boundaries if item.is_enabled()]
        for item in items:
            try:
                item.solver_values(heat=self.has_heat)
            except StudyError as exc:
                found.append(f"{item.name()}: {str(exc).removeprefix(f'{item.name()}: ')}")
            if item.selection.lacks_picks():
                found.append(f"{item.name()}: select at least one face.")
            if self.is_turbulent and _is_rough(item):
                # Spalart-Allmaras has no k. The wall function for the velocity gives up to 44 % too much friction.
                if self.get_property("turbulence") == physics.SPALART:
                    found.append(f"{item.name()}: a rough wall needs the turbulence model k-omega SST or Realizable k-epsilon.")
                elif self.get_property("wall_treatment") == "Resolved":
                    found.append(f"{item.name()}: a rough wall needs wall functions.")
        if self.is_external:
            found += [f"{item.name()}: a body in a stream only has walls. Turn it off or make it a wall."
                      for item in items if item.type_name() != "Wall"]
            return found
        openings = [item for item in items if item.is_open]
        if openings and not any(item.sets_pressure for item in openings):
            found.append("Boundary conditions: add an outlet with a static pressure, so that the fluid can leave.")
        moving = any(item.type_name() == "Wall" and item.get_property("motion") in {"Moving", "Rotating"} for item in items)
        warm = self.has_heat and self.get_property("buoyancy") and any(
            item.type_name() == "Wall" and item.get_property("heat") != "Insulated" for item in items)
        if not openings and not moving and not warm:
            found.append("Boundary conditions: add an inlet and an outlet.")
        elif len(openings) == 1 and not moving and not warm:
            found.append("Boundary conditions: the fluid needs a second opening.")
        return found


def _is_rough(item: Any) -> bool:
    return (item.type_name() == "Wall" and item.get_property("motion") != "Frictionless"
            and float(item.get_property("roughness") or 0.0) > 0.0)


def _geometry_issues(study: Study) -> list[str]:
    from .geometry import sources_for

    if not study.parts:
        return ["Geometry: add a part."]
    geometry = study.part().geometry
    if geometry.source not in sources_for(study):
        return [f"Geometry: a CFD study cannot use {geometry.source}."]
    if geometry.source in {"CAD File", "FreeCAD Part", "Mesh File"} and not geometry.resolved_path():
        return ["Geometry: choose a file."]
    if geometry.is_mesh_source():
        if not study.solver.is_external:
            return ["Geometry: a flow inside a region needs a CAD solid. An STL file only works for a flow around it."]
        if geometry.resolved_path().suffix.lower() != ".stl":
            return ["Geometry: choose an STL file or a CAD solid."]
    return []


def apply_region(study: Study) -> None:
    """Let the geometry of the part be the part itself or the space inside it, as the study asks for."""
    for part in study.parts:
        part.geometry.set_property("inner_space", study.solver.get_property("region") == INSIDE)


# -- run -----------------------------------------------------------------------------------
def run_cfd(study: Study, cache: Any, progress: Any, cancel: Any, finish: Any = None, *,
            mesh_only: bool = False) -> StudyResult:
    """Mesh and solve a study. *finish* ends the run early and keeps what is there."""
    solver = study.solver
    check_cancel(cancel)
    apply_region(study)
    stage(progress, "Preparing the flow region")
    setup = flow_setup(study, cache)
    folder = _case_folder(study)

    def report(text: str, state: dict[str, Any] | None) -> None:
        if progress is not None:
            meshing = state is not None and "cells" in state
            progress({"status_only": True, "stage": text, "cells": state["cells"] if meshing else None,
                      "flow": None if meshing else state}, None, 0, 0)

    simulation = Simulation(
        folder, processes=solver.processes(setup.cells), timeout=3600.0 * float(solver.get_property("time_limit_h")),
        cancel=cancel, finish=finish, progress=report)
    try:
        simulation.build_mesh(setup.surface, setup.plan)
        check_cancel(cancel)
        if mesh_only:
            return StudyResult("cfd", {"CFD": _mesh_payload(setup, simulation.outcome, folder)})
        case = _flow_case(study, setup, simulation.outcome.mesh, folder)
        if solver.input_file_dir:
            physics.write_case(folder, case)
            return StudyResult("cfd", {"CFD": {
                "type": "cfd", "input_file": str(folder / "system/controlDict"), "work_dir": str(folder)}})
        tolerance = 0.01 * float(solver.get_property("steady_tolerance")) if solver.get_property("stop_when_steady") else 0.0
        simulation.solve(case, lambda reader: quantities(reader, case, setup.reference), tolerance=tolerance)
        check_cancel(cancel)
        stage(progress, "Reading the results")
        payload = _payload(study, setup, case, simulation.outcome, folder)
    except (OSError, SolverBackendError, ValueError) as exc:
        check_cancel(cancel)
        raise StudyError(f"{exc}\n{folder}") from exc
    return StudyResult("cfd", {"CFD": payload})


def _case_folder(study: Study) -> Path:
    """A new folder for the run, below the folder of the study's settings or among the solver runs."""
    given = study.solver.input_file_dir or study.solver.get_property("external_work_dir")
    if not given:
        return make_work_dir("cfd-", None)
    parent = Path(study.project_dir or ".") / Path(str(given)).expanduser()
    name = "".join(char if char.isalnum() or char in "-_" else "_" for char in study.name).strip("_") or "cfd"
    name = f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    for number in count(1):  # two runs can start within the same second
        folder = parent.resolve() / (name if number == 1 else f"{name}-{number}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder


def _flow_case(study: Study, setup: FlowSetup, mesh: dict[str, Any], folder: Path) -> physics.FlowCase:
    solver, plan = study.solver, setup.plan
    end = float(solver.get_property("end_time"))
    case = physics.FlowCase(
        fluid=setup.fluid, boundaries=setup.boundaries, steady=solver.is_steady,
        model=str(solver.get_property("turbulence")),
        resolved_walls=solver.resolves_walls(setup.friction_velocity, setup.fluid, plan.wall_cell),
        heat=solver.has_heat, gravity=solver.gravity(), kelvin=solver.kelvin(), speed=setup.speed,
        start_velocity=tuple(solver.stream()) if solver.is_external else (0.0, 0.0, 0.0),
        eddy_length=next((item.eddy_length for item in setup.boundaries if item.eddy_length > 0.0), 0.07 * setup.length),
        careful=solver.get_property("relaxation") == "Conservative", first_order=solver.get_property("accuracy") == "First order",
        iterations=int(solver.get_property("iterations")), tolerance=float(solver.get_property("residual_tolerance")),
        end_time=end, courant=float(solver.get_property("courant")), write_every=end / int(solver.get_property("saved_times")),
        time_step=min(0.2 * plan.wall_cell / max(setup.speed, 1e-9), 0.01 * end),
        non_orthogonality=float(mesh.get("max_non_orthogonality") or 0.0),
        force_centre=tuple(setup.reference.get("centre") or 0.5 * (setup.low + setup.high)),
        reference_point=tuple(_pressure_point(setup)))
    for item, condition in ((item, study_item) for item in case.boundaries for study_item in study.boundaries
                            if study_item.name() == item.name and item.kind == "inlet"):
        if condition.get_property("developed") and item.by in {"velocity", "volume", "mass"}:
            from .flow_profile import developed_profile

            item.profile = developed_profile(setup, item, *patch_faces(folder, item.patch), turbulent=case.turbulent)
    if depths := setup.reference.get("depths"):  # the mesh carries its share of the flow through the part
        case.boundaries = [
            replace(item, flow=item.flow / depths,
                    heat_value=item.heat_value / (depths if item.heat == "power" else 1.0)) for item in case.boundaries]
    return case


def _pressure_point(setup: FlowSetup) -> np.ndarray:
    """Where the given pressures hold when the weight of the fluid counts: the middle of the first opening."""
    for item in setup.boundaries:
        if item.sets_pressure and not item.outer:
            return setup.surface.centre(item.patch)
    return 0.5 * (setup.low + setup.high)


# -- result --------------------------------------------------------------------------------
def _payload(study: Study, setup: FlowSetup, case: physics.FlowCase, outcome: Outcome, folder: Path) -> dict[str, Any]:
    walls = [item.patch for item in case.boundaries if item.kind == "wall" and item.motion != "slip"]
    solution = read_solution(folder, rho=case.fluid.rho, heat=case.heat, walls=walls)
    payload: dict[str, Any] = {
        "type": "cfd", "work_dir": str(folder), "input_file": str(folder / "system/controlDict"),
        "steady": case.steady, "heat": case.heat, "external": study.solver.is_external,
        "flat_axis": setup.plan.flat_axis, "solver": case.solver, "turbulence": case.model,
        "resolved_walls": case.resolved_walls, "rho": case.fluid.rho, "nu": case.fluid.nu, "cp": case.fluid.cp,
        "speed": setup.speed, "length_mm": 1000.0 * setup.length, "reynolds": setup.reynolds, "natural": setup.natural,
        "rayleigh": setup.reynolds ** 2 * case.fluid.prandtl if setup.natural else None,
        "mach": setup.mach(float(study.solver.get_property("temperature"))), "reference": setup.reference,
        "times": stored_times(folder), "solution": solution, "mesh": outcome.mesh, "layers": _named(outcome.layers, case),
        "residuals": outcome.residuals, "residual_tolerance": case.tolerance, "steps": outcome.steps,
        "ended_by": outcome.ended_by, "mesh_seconds": outcome.mesh_seconds, "solve_seconds": outcome.solve_seconds,
        "patches": _patch_names(case.boundaries),
        "quantities": [item.record() for item in outcome.quantities],
        "solver_log": outcome.log, "warnings": list(setup.notes),
    }
    payload["summary"] = _summary(outcome)
    payload["walls"] = _walls(case, solution)
    payload["checks"], payload["converged"] = flow_checks(payload), has_converged(payload)
    payload["warnings"] += [check["advice"] for check in payload["checks"] if check["status"] == "warning"]
    return payload


def _mesh_payload(setup: FlowSetup, outcome: Outcome, folder: Path) -> dict[str, Any]:
    """The mesh alone, to look at before the run."""
    return {"type": "cfd_mesh", "work_dir": str(folder), "solution": read_mesh(folder), "mesh": outcome.mesh,
            "layers": {item.name: outcome.layers[item.patch] for item in setup.boundaries if item.patch in outcome.layers},
            "patches": _patch_names(setup.boundaries), "flat_axis": setup.plan.flat_axis,
            "external": bool(setup.reference.get("stream")), "reference": setup.reference, "elapsed": outcome.mesh_seconds}


def _patch_names(boundaries: list[physics.Boundary]) -> dict[str, dict[str, Any]]:
    return {item.patch: {"name": item.name, "kind": item.kind, "motion": item.motion, "outer": item.outer}
            for item in boundaries if item.kind != "empty"}


def _named(layers: dict[str, Any], case: physics.FlowCase) -> dict[str, Any]:
    names = {item.patch: item.name for item in case.boundaries}
    return {names.get(patch, patch): dict(values) for patch, values in layers.items()}


def _summary(outcome: Outcome) -> list[dict[str, Any]]:
    """The final value of every quantity, and how far it still swings."""
    rows = []
    for item in outcome.quantities:
        value, swing = item.settled()
        size = max(abs(value), item.scale)
        rows.append({"key": item.key, "title": item.title, "subject": item.subject, "unit": item.unit,
                     "value": value, "swing": swing if size and swing > 5e-3 * size else 0.0})
    return rows


def _walls(case: physics.FlowCase, solution: dict[str, Any]) -> list[dict[str, Any]]:
    """Area and y+ of every wall with friction."""
    spans = {name: patch.get("y_plus") for name, patch in solution["patches"].items()} if case.turbulent else {}
    return [{"name": item.name, "area_mm2": 1e6 * item.area, "outer": item.outer, "y_plus": spans.get(item.patch)}
            for item in case.boundaries if item.kind == "wall" and item.motion != "slip"]


def solution_at(payload: dict[str, Any], time: float) -> dict[str, Any]:
    """The fields at another stored time; they are read from the case folder, which must still exist."""
    folder = Path(payload["work_dir"])
    if not stored_times(folder):
        raise StudyError("The case folder of this run is gone. Run the study again to see other times.")
    walls = [patch for patch, item in payload["patches"].items() if item["kind"] == "wall" and item["motion"] != "slip"]
    return read_solution(folder, rho=payload["rho"], heat=payload["heat"], walls=walls, time=time)


def discard_case(payload: dict[str, Any]) -> None:
    """Delete the case folder of a result."""
    shutil.rmtree(payload["work_dir"], ignore_errors=True)
