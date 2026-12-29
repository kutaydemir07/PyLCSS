# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""How the parts of an assembly are joined."""

from __future__ import annotations

from pylcss.cae.solver_backends.calculix_connections import THERMAL_PROCEDURES
from pylcss.cae.studies.model import Study
from pylcss.translation import tr

from ..contact_pairs import ContactPairTable
from ..forms import Field, Section
from .rules import Rule, both, one_of


def connections_layout(study: Study) -> list:
    """How the parts of an assembly are joined: automatic interfaces and pair overrides."""

    def pair_types(block) -> set[str]:
        return {str(pair.get("type")) for pair in block.get_property("contact_pairs") or []}

    def contact(block) -> bool:
        return (block.get_property("assembly_connection") in {"Frictionless Contact", "Frictional Contact"}
                or bool(pair_types(block) & {"Frictionless", "Frictional"}))

    def connected(block) -> bool:
        return (block.get_property("assembly_connection") != "None (Disconnected)"
                or bool(pair_types(block) - {"None"}))

    def law(*names: str) -> Rule:
        return both(contact, one_of("contact_surface_behavior", *names))

    def thermal(block) -> bool:
        return contact(block) and bool(study.fea_solver.procedures() & THERMAL_PROCEDURES)

    return [
        Field("assembly_connection", tr("Connection type")),
        Field("connection_tolerance_mm", tr("Search tolerance (mm)"), connected,
              minimum=0.0, tooltip=tr("Largest gap at which two parts are still connected.")),
        Field("contact_friction", tr("Friction coefficient"),
              one_of("assembly_connection", "Frictional Contact"), minimum=0.0),
        Field("contact_stiffness", tr("Contact stiffness (N/mm³)"), law("Linear", "Tied"), minimum=0.0,
              special_zero=tr("Automatic"), tooltip=tr("Contact pressure per mm of penetration.")),
        Section(tr("Advanced contact settings"), [
            Field("contact_formulation", tr("Formulation"), contact,
                  tooltip=tr("Mortar needs fewer but slower iterations and works in static analyses only.")),
            Field("contact_surface_behavior", tr("Pressure-overclosure relationship"), contact,
                  tooltip=tr("Exponential: the pressure builds up before the surfaces touch. Tied: the contact also "
                             "holds in tension.")),
            Field("contact_exponential_c0", tr("Clearance c0 (mm)"), law("Exponential"), minimum=0.0,
                  tooltip=tr("Clearance at which the pressure has dropped to 1% of p0.")),
            Field("contact_exponential_p0", tr("Contact pressure p0 (MPa)"), law("Exponential"), minimum=0.0),
            Field("contact_pressure_table", tr("Pressure, overclosure table (MPa, mm)"), law("Tabular"),
                  numbers="rows",
                  tooltip=tr("For example 0, 0; 100, 0.001. The pressure stays constant outside the table.")),
            Field("contact_small_sliding", tr("Small sliding"),
                  both(contact, one_of("contact_formulation", "Node-to-Surface")),
                  tooltip=tr("Each node keeps its opposite face during an increment, which converges better.")),
            Field("contact_adjust", tr("Close gaps up to (mm)"), contact, minimum=0.0, special_zero=tr("Off"),
                  tooltip=tr("Moves the nodes onto the opposite surface before the first step.")),
            Field("contact_gap_conductance", tr("Thermal gap conductance (W/m²·K)"), thermal, minimum=0.0,
                  special_zero=tr("Off"), scale=1e3),
            Field("self_contact", tr("Self-contact"), contact,
                  tooltip=tr("Between faces of the same part, such as the sides of a slot.")),
        ], visible=contact, collapsed=True),
        Field("contact_pairs", tr("Pair overrides"),
              wide=True, editor=lambda block, commit: ContactPairTable(
                  block, [part.name for part in study.parts], commit,
                  selection_sets=study.selection_sets)),
    ]
