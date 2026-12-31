# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Which loads CalculiX takes into account in which step.

CalculiX ignores some of the others without a word, such as a heat flux in a static step, and
stops at the rest, such as a temperature in a buckling step.
"""

from __future__ import annotations

from pylcss.cae.solver_backends.calculix_nodal_loads import FIELD_PRESSURES, SURFACE_FORCES

HEAT_LOADS = frozenset({"heat_flux", "concentrated_heat_flux", "heat_generation", "convection", "radiation"})
_FORCES = frozenset({*SURFACE_FORCES, *FIELD_PRESSURES, "pressure", "gravity", "body_force"})
_SPIN = frozenset({"rotational_velocity"})
_TEMPERATURE = frozenset({"body_temperature"})
_BOLT = frozenset({"bolt_pretension"})

_STATIC = _FORCES | _SPIN | _TEMPERATURE | _BOLT
STEP_LOADS = {
    "Static": _STATIC,
    "Dynamic": _STATIC,
    # The loads act in the static step before the modes.
    "Modal": _STATIC,
    "Submodel": _STATIC - _BOLT,
    "Slip Wear": _STATIC - _BOLT,
    "Buckling": _FORCES | _SPIN,
    "Modal Dynamic": _FORCES | _SPIN,
    "Steady-State Dynamics": _FORCES,
    "Complex Frequency": _STATIC - _BOLT,
    "Heat Transfer": HEAT_LOADS,
    # These steps calculate the temperature themselves.
    "Coupled Thermo-Mechanical": _FORCES | _SPIN | _BOLT | HEAT_LOADS,
    "Uncoupled Thermo-Mechanical": _FORCES | _SPIN | _BOLT | HEAT_LOADS,
}
# Shells, beams, trusses and 2D models take a part of them.
_ON_ALL_SECTIONS = frozenset({"force", "moment", "gravity", "body_force"}) | _SPIN | _TEMPERATURE
SECTION_LOADS = {
    "Shell": _ON_ALL_SECTIONS | {"pressure", "shell_edge_load"},
    "Beam": _ON_ALL_SECTIONS,
    "Truss": _ON_ALL_SECTIONS - {"moment"},
    "2D": _ON_ALL_SECTIONS - {"moment"} | {"pressure", "hydrostatic_pressure", "variable_pressure"} | HEAT_LOADS,
}
# Step type of the analyses with another name than their step.
_STEP_TYPES = {"Static Structural": "Static", "Linear Buckling": "Buckling"}


def step_type_of(analysis: str) -> str:
    return _STEP_TYPES.get(analysis, analysis)


def acts_in(kind: str, step_type: str) -> bool:
    """Whether a load of the type *kind* has an effect in a step of *step_type*."""
    return kind in STEP_LOADS.get(step_type, ())


def support_acts_in(name: str, step_type: str) -> bool:
    """Whether a support of the type *name* has an effect in a step of *step_type*."""
    if name == "Fixed Temperature":
        return step_type in ("Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical")
    if name == "Submodel":
        return step_type == "Submodel"
    return step_type != "Heat Transfer"
