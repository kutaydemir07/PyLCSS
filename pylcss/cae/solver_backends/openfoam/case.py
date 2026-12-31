# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The physics of a flow as OpenFOAM files: fluid, turbulence, boundary conditions and numerics (SI units).

Without heat transfer the fluid is incompressible and OpenFOAM works with pressure divided by density.
With heat transfer ``buoyantSimpleFoam`` and ``buoyantPimpleFoam`` solve for a density that depends on
temperature and for absolute pressure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .dictionary import dimensions, uniform, write_dictionary, write_field
from .fluids import ATMOSPHERE, Fluid

__all__ = ["Boundary", "FlowCase", "K_EPSILON", "LAMINAR", "SPALART", "SST", "TURBULENCE_MODELS", "write_case"]

LAMINAR, SST, K_EPSILON, SPALART = "Laminar", "k-omega SST", "Realizable k-epsilon", "Spalart-Allmaras"
TURBULENCE_MODELS = (SST, K_EPSILON, SPALART, LAMINAR)
_C_MU = 0.09
_PRANDTL_TURBULENT = 0.85


@dataclass
class Boundary:
    """One patch. ``kind`` is inlet, outlet, opening, wall, symmetry or empty; each uses its own values below."""

    name: str
    patch: str
    kind: str
    # inlet: velocity (normal), vector, volume, mass or total pressure; outlet: pressure, volume or mass
    by: str = ""
    speed: float = 0.0  # m/s, into the region
    vector: tuple[float, float, float] | None = None  # m/s
    flow: float = 0.0  # m³/s or kg/s
    pressure: float = 0.0  # Pa above the reference
    kelvin: float = 293.15
    intensity: float = 0.05
    eddy_length: float = 0.0  # mixing length in m
    profile: np.ndarray | None = None  # velocity on every face of the patch
    # wall
    motion: str = "fixed"  # fixed, moving, rotating or slip
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    omega: float = 0.0  # rad/s
    roughness: float = 0.0  # m, sand grain
    heat: str = "adiabatic"  # adiabatic, temperature, flux, power or convection
    heat_value: float = 0.0  # W/m², W or W/(m²·K)
    # what the surface is like, for estimates and reports
    area: float = 0.0
    outer: bool = False  # a side of the box around a body, not a part of it

    @property
    def is_open(self) -> bool:
        return self.kind in {"inlet", "outlet", "opening"}

    @property
    def sets_pressure(self) -> bool:
        return self.kind == "opening" or (self.kind == "outlet" and self.by == "pressure") or (
            self.kind == "inlet" and self.by == "total pressure")


@dataclass
class FlowCase:
    fluid: Fluid
    boundaries: list[Boundary]
    steady: bool = True
    model: str = SST
    resolved_walls: bool = False  # the mesh resolves the viscous sublayer, so no wall functions
    heat: bool = False
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    kelvin: float = 293.15  # reference and start temperature
    speed: float = 1.0  # typical one, for start values
    start_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    eddy_length: float = 0.01  # typical mixing length, for start values
    careful: bool = False  # stronger damping for flows that do not settle
    first_order: bool = False
    iterations: int = 1000
    tolerance: float = 1e-5  # of the residuals
    end_time: float = 1.0
    time_step: float = 1e-3
    courant: float = 1.0
    write_every: float = 0.1
    non_orthogonality: float = 0.0  # of the mesh, degrees
    force_centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    probes: list[tuple[float, float, float]] = field(default_factory=list)
    reference_point: tuple[float, float, float] = (0.0, 0.0, 0.0)  # height that pressures refer to

    @property
    def solver(self) -> str:
        if self.heat:
            return "buoyantSimpleFoam" if self.steady else "buoyantPimpleFoam"
        return "simpleFoam" if self.steady else "pimpleFoam"

    @property
    def turbulent(self) -> bool:
        return self.model != LAMINAR

    @property
    def closed(self) -> bool:
        """Whether nothing sets the level of the pressure."""
        return not any(boundary.sets_pressure for boundary in self.boundaries)

    @property
    def state_equation(self) -> str:
        """A gas in a closed space keeps its mass; elsewhere its pressure changes little and only heat matters."""
        if not self.fluid.is_gas:
            return "Boussinesq"
        return "perfectGas" if self.closed else "incompressiblePerfectGas"

    @property
    def potential_start(self) -> bool:
        """Whether the solution starts from the flow without friction."""
        return not self.heat and any(boundary.is_open for boundary in self.boundaries)


def write_case(folder: Path, case: FlowCase) -> None:
    """Everything apart from the mesh. The patches of the mesh must exist already."""
    _write_control(folder, case)
    _write_numerics(folder, case)
    _write_fluid(folder, case)
    _write_fields(folder, case)


# -- fluid ---------------------------------------------------------------------------------
def _write_fluid(folder: Path, case: FlowCase) -> None:
    constant, fluid = folder / "constant", case.fluid
    names = {SST: "kOmegaSST", K_EPSILON: "realizableKE", SPALART: "SpalartAllmaras"}
    write_dictionary(constant / "turbulenceProperties", {
        "simulationType": "RAS", "RAS": {"RASModel": names[case.model], "turbulence": True, "printCoeffs": False},
    } if case.turbulent else {"simulationType": "laminar"})
    if not case.heat:
        write_dictionary(constant / "transportProperties", {"transportModel": "Newtonian", "nu": fluid.nu})
        return
    state = {"Boussinesq": {"rho0": fluid.rho, "T0": case.kelvin, "beta": fluid.expansion},
             "incompressiblePerfectGas": {"pRef": ATMOSPHERE}, "perfectGas": {}}[case.state_equation]
    mixture = {"specie": {"molWeight": fluid.molar_mass or 18.0},
               "thermodynamics": {"Cp": fluid.cp, "Hf": 0}, "transport": {"mu": fluid.mu, "Pr": fluid.prandtl}}
    if state:
        mixture["equationOfState"] = state
    write_dictionary(constant / "thermophysicalProperties", {
        "thermoType": {"type": "heRhoThermo", "mixture": "pureMixture", "transport": "const", "thermo": "hConst",
                       "equationOfState": case.state_equation, "specie": "specie", "energy": "sensibleEnthalpy"},
        "mixture": mixture, "pRef": ATMOSPHERE})
    write_dictionary(constant / "radiationProperties", {"radiation": False, "radiationModel": "none"})
    write_dictionary(constant / "g", {
        "dimensions": dimensions(0, 1, -2), "value": list(case.gravity)}, kind="uniformDimensionedVectorField")
    write_dictionary(constant / "hRef", {
        "dimensions": dimensions(0, 1), "value": _reference_height(case)}, kind="uniformDimensionedScalarField")


def _reference_height(case: FlowCase) -> float:
    """The hRef that makes the hydrostatic pressure zero at the reference point."""
    gravity = np.asarray(case.gravity, float)
    size = float(np.linalg.norm(gravity))
    along = float(gravity @ np.abs(gravity)) / size if size else 0.0
    return float(gravity @ np.asarray(case.reference_point)) / along if along else 0.0


# -- fields at the start -------------------------------------------------------------------
def _eddies(speed: float, intensity: float, length: float, nu: float) -> dict[str, float]:
    k = max(1.5 * (intensity * speed) ** 2, 1e-12)
    length = max(length, 1e-9)
    return {"k": k, "omega": math.sqrt(k) / (_C_MU ** 0.25 * length), "epsilon": _C_MU ** 0.75 * k ** 1.5 / length,
            "nuTilda": max(math.sqrt(1.5) * speed * intensity * length, 3.0 * nu)}


def _velocity(boundary: Boundary, case: FlowCase) -> dict[str, Any]:
    kind = boundary.kind
    if kind == "wall":
        if boundary.motion == "slip":
            return {"type": "slip"}
        if boundary.motion == "moving":
            return {"type": "fixedValue", "value": uniform(boundary.vector)}
        if boundary.motion == "rotating":
            return {"type": "rotatingWallVelocity", "origin": list(boundary.origin), "axis": list(boundary.axis),
                    "omega": boundary.omega, "value": uniform((0.0, 0.0, 0.0))}
        return {"type": "noSlip"}
    if kind == "opening" or (kind == "inlet" and boundary.by == "total pressure"):
        return {"type": "pressureInletOutletVelocity", "value": uniform((0.0, 0.0, 0.0))}
    if kind == "outlet":
        if boundary.by == "pressure":
            return {"type": "inletOutlet", "inletValue": uniform((0.0, 0.0, 0.0)),
                    "value": uniform(case.start_velocity)}
        return {"type": "flowRateOutletVelocity", **_rate(boundary, case), "value": uniform((0.0, 0.0, 0.0))}
    if boundary.profile is not None:
        rows = "\n".join(f"({x:.10g} {y:.10g} {z:.10g})" for x, y, z in boundary.profile)
        return {"type": "fixedValue", "value": f"nonuniform List<vector> {len(boundary.profile)}\n(\n{rows}\n)"}
    if boundary.by == "vector":
        return {"type": "fixedValue", "value": uniform(boundary.vector)}
    if boundary.by == "velocity":
        return {"type": "surfaceNormalFixedValue", "refValue": uniform(-boundary.speed),
                "value": uniform((0.0, 0.0, 0.0))}
    return {"type": "flowRateInletVelocity", **_rate(boundary, case), "value": uniform((0.0, 0.0, 0.0))}


def _rate(boundary: Boundary, case: FlowCase) -> dict[str, Any]:
    if boundary.by == "volume":
        return {"volumetricFlowRate": boundary.flow}
    if not case.heat:
        return {"volumetricFlowRate": boundary.flow / case.fluid.rho}
    return {"massFlowRate": boundary.flow, "rho": "rho", "rhoInlet": case.fluid.rho}


def _pressure(boundary: Boundary, case: FlowCase) -> dict[str, Any]:
    """Of p without heat transfer, and of p_rgh (without the weight of the fluid) with it."""
    if not case.heat:
        value = boundary.pressure / case.fluid.rho
        if boundary.kind == "outlet" and boundary.by == "pressure":
            return {"type": "fixedValue", "value": uniform(value)}
        if boundary.sets_pressure:
            return {"type": "totalPressure", "p0": uniform(value), "value": uniform(value)}
        return {"type": "zeroGradient"}
    value = ATMOSPHERE + boundary.pressure
    if not boundary.sets_pressure:
        return {"type": "fixedFluxPressure", "value": uniform(ATMOSPHERE)}
    # Outside, the pressure falls with height as in resting fluid at the reference temperature. Taking off the
    # weight of the lighter or heavier fluid at the patch leaves the pressure difference of a chimney.
    outside = f"({value:.10g} + ({case.fluid.rho:.10g} - rho)*({_height_term(case)}))"
    if boundary.kind == "outlet":
        expression = outside
    else:
        expression = f"({outside} - 0.5*rho*magSqr(U)*neg(phi))"
    return {"type": "exprFixedValue", "valueExpr": f'"{expression}"', "value": uniform(value)}


def _height_term(case: FlowCase) -> str:
    """g·(x - reference), as OpenFOAM forms its hydrostatic pressure."""
    terms = [f"({part:.10g})*(pos().{axis}() - ({start:.10g}))"
             for axis, part, start in zip("xyz", case.gravity, case.reference_point) if part]
    return " + ".join(terms) or "0"


def _temperature(boundary: Boundary) -> dict[str, Any]:
    if boundary.kind == "inlet" and boundary.by != "total pressure":
        return {"type": "fixedValue", "value": uniform(boundary.kelvin)}
    if boundary.is_open:
        return {"type": "inletOutlet", "inletValue": uniform(boundary.kelvin), "value": uniform(boundary.kelvin)}
    if boundary.heat == "temperature":
        return {"type": "fixedValue", "value": uniform(boundary.kelvin)}
    if boundary.heat == "adiabatic" or boundary.motion == "slip":
        return {"type": "zeroGradient"}
    given = {"flux": {"mode": "flux", "q": uniform(boundary.heat_value)},
             "power": {"mode": "power", "Q": boundary.heat_value},
             "convection": {"mode": "coefficient", "h": uniform(boundary.heat_value),
                            "Ta": boundary.kelvin}}[boundary.heat]
    return {"type": "externalWallHeatFluxTemperature", **given, "kappaMethod": "fluidThermo",
            "value": uniform(boundary.kelvin)}


def _turbulence(name: str, boundary: Boundary, case: FlowCase, start: float) -> dict[str, Any]:
    if boundary.kind == "wall":
        if boundary.motion == "slip":
            return {"type": "zeroGradient"}
        if name == "k":
            return ({"type": "fixedValue", "value": uniform(1e-12)} if case.resolved_walls else
                    {"type": "kqRWallFunction", "value": uniform(start)})
        if name == "nuTilda":
            return {"type": "fixedValue", "value": uniform(0)}
        kind = {"omega": "omegaWallFunction", "epsilon": "epsilonWallFunction"}[name]
        extra = {"blending": "binomial"} if name == "omega" else {"lowReCorrection": True}
        return {"type": kind, **extra, "value": uniform(start)}
    if boundary.kind == "inlet" and boundary.by != "total pressure":
        if name == "k":
            return {"type": "turbulentIntensityKineticEnergyInlet", "intensity": boundary.intensity,
                    "value": uniform(start)}
        if name in {"omega", "epsilon"}:
            kind = {"omega": "turbulentMixingLengthFrequencyInlet",
                    "epsilon": "turbulentMixingLengthDissipationRateInlet"}[name]
            return {"type": kind, "mixingLength": max(boundary.eddy_length, 1e-9), "value": uniform(start)}
        entering = _eddies(boundary.speed or case.speed, boundary.intensity, boundary.eddy_length, case.fluid.nu)
        return {"type": "fixedValue", "value": uniform(entering[name])}
    entering = _eddies(case.speed, boundary.intensity, boundary.eddy_length or case.eddy_length, case.fluid.nu)
    return {"type": "inletOutlet", "inletValue": uniform(entering[name]), "value": uniform(entering[name])}


def _eddy_viscosity(boundary: Boundary, case: FlowCase) -> dict[str, Any]:
    if boundary.kind != "wall" or boundary.motion == "slip":
        return {"type": "calculated", "value": uniform(0)}
    if boundary.roughness > 0.0:
        return {"type": "nutkRoughWallFunction", "Ks": uniform(boundary.roughness), "Cs": uniform(0.5),
                "value": uniform(0)}
    if case.resolved_walls:
        return {"type": "nutLowReWallFunction", "value": uniform(0)}
    kind = "nutUSpaldingWallFunction" if case.model == SPALART else "nutkWallFunction"
    return {"type": kind, "value": uniform(0)}


def _write_fields(folder: Path, case: FlowCase) -> None:
    start_dir = folder / "0"
    fixed = {"symmetry": {"type": "symmetry"}, "empty": {"type": "empty"}}

    def write(name: str, unit: str, start: Any, condition) -> None:
        write_field(start_dir / name, unit, start, {
            boundary.patch: fixed.get(boundary.kind) or condition(boundary) for boundary in case.boundaries})

    write("U", dimensions(0, 1, -1), case.start_velocity, lambda b: _velocity(b, case))
    if case.heat:
        absolute = dimensions(1, -1, -2)
        write("p_rgh", absolute, ATMOSPHERE, lambda b: _pressure(b, case))
        write("p", absolute, ATMOSPHERE, lambda _b: {"type": "calculated", "value": uniform(ATMOSPHERE)})
        write("T", dimensions(0, 0, 0, 1), case.kelvin, _temperature)
    else:
        write("p", dimensions(0, 2, -2), 0.0, lambda b: _pressure(b, case))
    if not case.turbulent:
        if case.heat:
            write("alphat", dimensions(1, -1, -1), 0.0, lambda _b: {"type": "calculated", "value": uniform(0)})
        return
    start = _eddies(case.speed, 0.05, case.eddy_length, case.fluid.nu)
    units = {"k": dimensions(0, 2, -2), "omega": dimensions(0, 0, -1), "epsilon": dimensions(0, 2, -3),
             "nuTilda": dimensions(0, 2, -1)}
    for name in {SST: ("k", "omega"), K_EPSILON: ("k", "epsilon"), SPALART: ("nuTilda",)}[case.model]:
        write(name, units[name], start[name], lambda b, name=name: _turbulence(name, b, case, start[name]))
    write("nut", dimensions(0, 2, -1), 0.0, lambda b: _eddy_viscosity(b, case))
    if case.heat:
        write("alphat", dimensions(1, -1, -1), 0.0, lambda b: (
            {"type": "compressible::alphatJayatillekeWallFunction", "Prt": _PRANDTL_TURBULENT, "value": uniform(0)}
            if b.kind == "wall" and b.motion != "slip" else {"type": "calculated", "value": uniform(0)}))


# -- numerics ------------------------------------------------------------------------------
def _write_numerics(folder: Path, case: FlowCase) -> None:
    bounded = "bounded " if case.steady else ""
    upwind = f"{bounded}Gauss upwind"
    # The limiter keeps skewed cells stable, but it flattens the suction peak at the nose of a wing.
    gradient = "limited" if case.careful or case.non_orthogonality > 65.0 else "grad(U)"
    second = f"{bounded}Gauss linearUpwindV {gradient}"
    if case.model == LAMINAR and not case.steady and not case.careful:
        second = "Gauss limitedLinearV 1"  # upwind schemes damp vortices, which a laminar flow shows cell by cell
    # A scheme with a flux limiter (limitedLinear) switches forever where a value is almost constant. The equations
    # then never settle, and the heat balance of a cold plate stayed 2 % open.
    scalar = upwind if case.first_order else f"{bounded}Gauss linearUpwind limited"
    skewed = case.non_orthogonality > 70.0
    normal = "limited corrected 0.33" if skewed else (
        "limited corrected 0.5" if case.non_orthogonality > 50.0 else "corrected")
    stress = "((rho*nuEff)*dev2(T(grad(U))))" if case.heat else "(nuEff*dev2(T(grad(U))))"
    write_dictionary(folder / "system/fvSchemes", {
        "ddtSchemes": {"default": "steadyState" if case.steady else "backward"},
        "gradSchemes": {"default": "Gauss linear", "limited": "cellLimited Gauss linear 1",
                        '"grad\\((k|omega|epsilon|nuTilda)\\)"': "cellLimited Gauss linear 1"},
        "divSchemes": {
            "default": "none", "div(phi,U)": upwind if case.first_order else second,
            '"div\\(phi,(k|omega|epsilon|nuTilda)\\)"': scalar,
            '"div\\(phi,(h|e|K|Ekp)\\)"': scalar, "div(phid,p)": scalar, f"div({stress})": "Gauss linear"},
        "laplacianSchemes": {"default": f"Gauss linear {normal}"},
        "interpolationSchemes": {"default": "linear"},
        "snGradSchemes": {"default": normal},
        "wallDist": {"method": "meshWave"}})
    pressure = "p_rgh" if case.heat else "p"
    corrections = 0 if case.non_orthogonality < 60.0 else 1 if case.non_orthogonality < 75.0 else 2
    others = '"(U|h|k|omega|epsilon|nuTilda)"'
    solvers: dict[str, Any] = {
        # DIC keeps the number of cycles low on the flat cells of the wall layers. In a slow flow with heat the
        # digits of the absolute pressure run out before the tolerance is met, so the cycles are limited.
        pressure: {"solver": "GAMG", "smoother": "DICGaussSeidel", "tolerance": 1e-9,
                   "relTol": 0.02 if case.heat else 0.1 if case.steady else 0.05, "maxIter": 50 if case.steady else 200},
        others: {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-10, "relTol": 0.05},
    }
    if case.potential_start:
        # Without DIC, thin wall layers need a thousand cycles here instead of ten.
        solvers["Phi"] = {"solver": "GAMG", "smoother": "DICGaussSeidel", "tolerance": 1e-8, "relTol": 0.01,
                          "maxIter": 100}
    if not case.steady:
        solvers[f'"{pressure}Final"'] = {"$" + pressure: "", "tolerance": 1e-7, "relTol": 0}
        solvers['"(U|h|k|omega|epsilon|nuTilda)Final"'] = {
            "solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-9, "relTol": 0}
        solvers['"rho.*"'] = {"solver": "diagonal"}
    reference = {"pRefCell": 0, "pRefValue": ATMOSPHERE if case.heat else 0.0}
    settings: dict[str, Any] = {"solvers": solvers}
    if case.potential_start:
        settings["potentialFlow"] = {"nNonOrthogonalCorrectors": max(corrections, 3)}
    if case.steady:
        settings["SIMPLE"] = {"consistent": not case.heat and not case.careful,
                              "nNonOrthogonalCorrectors": corrections, **reference}
        settings["relaxationFactors"] = _relaxation(case)
    else:
        # Time steps in which the flow crosses several cells need the equations to be solved twice.
        settings["PIMPLE"] = {"momentumPredictor": True, "nOuterCorrectors": 1 if case.courant <= 2.0 else 2,
                              "nCorrectors": 2, "nNonOrthogonalCorrectors": corrections, **reference}
        settings["relaxationFactors"] = {"equations": {'".*"': 1}}
    write_dictionary(folder / "system/fvSolution", settings)


def _relaxation(case: FlowCase) -> dict[str, Any]:
    if case.heat:
        if any(case.gravity):  # warm fluid rises: velocity and temperature drive each other
            speed, heat, pressure = (0.2, 0.5, 0.4) if case.careful else (0.4, 0.8, 0.7)
        else:
            speed, heat, pressure = (0.5, 0.7, 0.2) if case.careful else (0.7, 0.9, 0.3)
        return {"fields": {"rho": 1.0, "p_rgh": pressure},
                "equations": {"U": speed, "h": heat, '"(k|omega|epsilon|nuTilda)"': 0.5 if case.careful else 0.7}}
    if case.careful:
        return {"fields": {"p": 0.3}, "equations": {"U": 0.6, '"(k|omega|epsilon|nuTilda)"': 0.4}}
    return {"equations": {"U": 0.9, '"(k|omega|epsilon|nuTilda)"': 0.8}}


# -- run control and monitors --------------------------------------------------------------
def _write_control(folder: Path, case: FlowCase) -> None:
    control: dict[str, Any] = {
        "application": case.solver, "startFrom": "latestTime", "startTime": 0, "stopAt": "endTime",
        "endTime": case.iterations if case.steady else case.end_time,
        "deltaT": 1 if case.steady else case.time_step,
        "writeControl": "timeStep" if case.steady else "adjustableRunTime",
        "writeInterval": case.iterations if case.steady else case.write_every,
        "purgeWrite": 1 if case.steady else 0, "writeFormat": "binary", "writePrecision": 10,
        "OptimisationSwitches": {"fileModificationSkew": 0},  # notice at once when the run is told to end
        "writeCompression": False, "timeFormat": "general", "timePrecision": 8, "runTimeModifiable": True,
    }
    if not case.steady:
        control.update(adjustTimeStep=True, maxCo=case.courant, maxDeltaT=case.write_every)
    control["functions"] = _monitors(case)
    write_dictionary(folder / "system/controlDict", control)


def _monitors(case: FlowCase) -> dict[str, Any]:
    every = {"executeControl": "timeStep", "executeInterval": 1, "writeControl": "timeStep", "writeInterval": 1}
    on_write = {"executeControl": "writeTime", "writeControl": "writeTime"}
    fields = ["U", "p_rgh", "h"] if case.heat else ["U", "p"]
    fields += {SST: ["k", "omega"], K_EPSILON: ["k", "epsilon"], SPALART: ["nuTilda"], LAMINAR: []}[case.model]
    monitors: dict[str, Any] = {"residuals": {
        "type": "solverInfo", "libs": "(utilityFunctionObjects)", "fields": fields, **every}}
    pressure = "p_rgh" if case.heat else "p"  # without the weight of the fluid
    density = {"rho": "rho"} if case.heat else {"rho": "rhoInf", "rhoInf": case.fluid.rho}
    openings = [boundary for boundary in case.boundaries if boundary.is_open]
    if openings:
        monitors["totalPressure"] = {
            "type": "pressure", "libs": "(fieldFunctionObjects)", "mode": "total", "p": pressure, "U": "U", **density,
            "pRef": 0, "result": "pTotal", "executeControl": "timeStep", "executeInterval": 1, "writeControl": "none"}
    for boundary in openings:
        common = {"type": "surfaceFieldValue", "libs": "(fieldFunctionObjects)", "writeFields": False,
                  "regionType": "patch", "name": boundary.patch, "log": False, **every}
        monitors[f"flow_{boundary.patch}"] = {**common, "operation": "sum", "fields": ["phi"]}
        monitors[f"mean_{boundary.patch}"] = {**common, "operation": "areaAverage", "fields": [pressure]}
        monitors[f"carried_{boundary.patch}"] = {
            **common, "operation": "weightedAverage", "weightField": "phi",
            "fields": ["pTotal", "T"] if case.heat else ["pTotal"]}
    walls = [boundary for boundary in case.boundaries if boundary.kind == "wall" and boundary.motion != "slip"]
    for boundary in walls:
        if not boundary.outer:
            monitors[f"force_{boundary.patch}"] = {
                "type": "forces", "libs": "(forces)", "patches": [boundary.patch], **density,
                "pRef": ATMOSPHERE if case.heat else 0,
                "CofR": list(boundary.origin if boundary.motion == "rotating" else case.force_centre), "log": False, **every}
    if walls:
        names = [boundary.patch for boundary in walls]
        monitors["wallShearStress"] = {
            "type": "wallShearStress", "libs": "(fieldFunctionObjects)", "patches": names, "log": False, **on_write}
        if case.turbulent:
            monitors["yPlus"] = {"type": "yPlus", "libs": "(fieldFunctionObjects)", "log": False, **on_write}
        if case.heat:
            monitors["wallHeatFlux"] = {
                "type": "wallHeatFlux", "libs": "(fieldFunctionObjects)", "patches": names, "log": False,
                "executeControl": "timeStep", "executeInterval": 1 if case.steady else 5, "writeControl": "writeTime"}
            for boundary in walls:
                if boundary.heat != "adiabatic":
                    monitors[f"heat_{boundary.patch}"] = {
                        "type": "surfaceFieldValue", "libs": "(fieldFunctionObjects)", "writeFields": False,
                        "regionType": "patch", "name": boundary.patch, "log": False, **every,
                        "operation": "areaIntegrate", "fields": ["wallHeatFlux"]}
                    monitors[f"wall_{boundary.patch}"] = {
                        "type": "surfaceFieldValue", "libs": "(fieldFunctionObjects)", "writeFields": False,
                        "regionType": "patch", "name": boundary.patch, "log": False, **every,
                        "operation": "areaAverage", "fields": ["T"]}
    if case.probes:
        monitors["points"] = {"type": "probes", "libs": "(sampling)", "probeLocations": case.probes,
                              "fields": ["p", "U", "T"] if case.heat else ["p", "U"], **every}
    return monitors
