# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The study: one analysis type with its parts, conditions and solver settings.

A study is FEA (static or modal), Crash, Topology Optimization or Lattice
Infill. Each type uses only the items it needs; the project file is JSON::

    {"format": "pylcss-study", "version": 1, "kind": "fea", "name": ...,
     "parts": [{"name": ..., "geometry": {...}, "material": {...}}],
     "mesh": {...}, "supports": [...], "loads": [...], "impact": {...},
     "load_cases": [{"name": ..., "loads": [...]}], "solver": {...}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .conditions import (
    FACE_ONLY_LOAD_TYPES,
    LOCAL_FRAME_SUPPORT_TYPES,
    ImpactSettings,
    LoadSettings,
    SupportSettings,
)
from .geometry import GeometrySettings
from .materials import MaterialSettings
from .meshing import MeshSettings, ShellSectionSettings
from .selection import SelectionSettings
from .settings import SettingsBlock, StudyError
from .solvers import CrashSolverSettings, FEASolverSettings

STUDY_FORMAT = "pylcss-study"
STUDY_VERSION = 1
STUDY_SUFFIX = ".study"
STUDY_FILE_FILTER = "PyLCSS Studies (*.study);;All Files (*)"

STUDY_KINDS = {
    "fea": "FEA",
    "crash": "Crash",
    "topopt": "Topology Optimization",
    "lattice": "Lattice Infill",
}
# Names for lists where the full type name is too long.
STUDY_SHORT_NAMES = {"fea": "FEA", "crash": "Crash", "topopt": "TopOpt", "lattice": "Lattice"}
# Study types that analyse exactly one body.
SINGLE_PART_KINDS = frozenset({"topopt", "lattice"})


def solver_settings_class(kind: str) -> type[SettingsBlock]:
    if kind == "fea":
        return FEASolverSettings
    if kind == "crash":
        return CrashSolverSettings
    if kind == "topopt":
        from pylcss.cae.design_studio.topology_optimization.integration.topology_settings import (
            TopologyOptimizationSettings,
        )

        return TopologyOptimizationSettings
    if kind == "lattice":
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_infill import (
            LatticeInfillSettings,
        )

        return LatticeInfillSettings
    raise StudyError(f"Unknown study type {kind!r}.")


@dataclass
class Part:
    """One body of the study: its geometry, material and shell section."""

    name: str
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    material: MaterialSettings = field(default_factory=MaterialSettings)
    refinement: SelectionSettings = field(default_factory=SelectionSettings)
    section: ShellSectionSettings = field(default_factory=ShellSectionSettings)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "name": self.name,
            "geometry": self.geometry.to_dict()["settings"],
            "material": self.material.to_dict(),
        }
        section = self.section.to_dict()["settings"]
        if section:
            data["shell_section"] = section
        selection = self.refinement.to_dict()["settings"]
        selection.pop("part", None)  # Owned by this part, including after a rename.
        if selection:
            data["refinement_faces"] = selection
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Part":
        name = str(data.get("name") or "Part")
        material = data.get("material") or {}
        return cls(
            name=name,
            geometry=GeometrySettings(name, data.get("geometry") or {}),
            material=MaterialSettings(
                str(material.get("name") or "Material"), material.get("settings") or {}
            ),
            refinement=SelectionSettings("Refinement faces", data.get("refinement_faces") or {}),
            section=ShellSectionSettings("Shell Section", data.get("shell_section") or {}),
        )


@dataclass
class MeshControl:
    """Local CAD face sizing override for a part mesh."""

    name: str
    part: str = ""
    size_mm: float = 2.0
    selection: SelectionSettings = field(
        default_factory=lambda: SelectionSettings("Mesh control")
    )

    def to_dict(self) -> dict[str, Any]:
        sel = self.selection.to_dict()["settings"]
        sel.pop("part", None)
        return {
            "name": self.name,
            "part": self.part,
            "size_mm": float(self.size_mm),
            "selection": sel,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeshControl":
        name = str(data.get("name") or "Face Sizing")
        part = str(data.get("part") or "")
        try:
            size_mm = float(data.get("size_mm", 2.0))
        except (TypeError, ValueError):
            size_mm = 2.0
        sel_data = dict(data.get("selection") or {})
        if part:
            sel_data["part"] = part
        return cls(
            name=name,
            part=part,
            size_mm=size_mm,
            selection=SelectionSettings(name, sel_data),
        )


@dataclass
class LoadCase:
    """Loads solved together with optional linear scale factors; supports apply to every case.

    *weight* scales the case in a weighted-sum topology objective.
    """

    name: str
    loads: list[str] = field(default_factory=list)
    factors: dict[str, float] = field(default_factory=dict)
    weight: float = 1.0

    def factor_for(self, load_name: str) -> float:
        try:
            return float(self.factors.get(load_name, 1.0))
        except (TypeError, ValueError):
            return 1.0


def _condition_from_dict(cls, data: dict[str, Any]):
    name = str(data.get("name") or cls.TITLE)
    return cls(
        name,
        data.get("settings") or {},
        SelectionSettings(name, data.get("selection") or {}),
    )


class Study:
    """Definition of one FEA, crash, topology or lattice-infill study."""

    def __init__(self, kind: str, name: str = "") -> None:
        if kind not in STUDY_KINDS:
            raise StudyError(f"Unknown study type {kind!r}.")
        self.kind = kind
        self.name = str(name or f"New {STUDY_KINDS[kind]} Study")
        self.description = ""
        # Example metadata (purpose, requirements...) shown by the example browser.
        self.info: dict[str, Any] = {}
        self.parts: list[Part] = []
        self.mesh = MeshSettings()
        if kind == "crash":
            self.mesh.set_property("mesh_type", "Shell")
        self.mesh_controls: list[MeshControl] = []
        self.supports: list[SupportSettings] = []
        self.loads: list[LoadSettings] = []
        self.impact: ImpactSettings | None = ImpactSettings() if kind == "crash" else None
        self.load_cases: list[LoadCase] = []
        self.solver: SettingsBlock = solver_settings_class(kind)()
        self.project_dir: str | None = None

    # -- what this study type uses ----------------------------------------
    @property
    def title(self) -> str:
        return STUDY_KINDS[self.kind]

    @property
    def uses_mesh(self) -> bool:
        return self.kind in {"fea", "crash"}

    @property
    def uses_material(self) -> bool:
        return self.kind != "lattice"

    def fea_is_nonlinear(self) -> bool:
        """A static FEA with large deflection or a plastic part material."""
        if self.kind != "fea" or self.solver.is_modal:
            return False
        return bool(self.solver.get_property("large_deflection")) or any(
            part.material.get_property("plasticity") == "Bilinear Isotropic Hardening"
            for part in self.parts
        )

    @property
    def uses_supports(self) -> bool:
        return self.kind in {"fea", "crash", "topopt"}

    @property
    def uses_loads(self) -> bool:
        return self.kind in {"fea", "topopt"}

    @property
    def single_part(self) -> bool:
        return self.kind in SINGLE_PART_KINDS

    # -- parts and conditions -------------------------------------------
    def part(self, name: str | None = None) -> Part:
        if not self.parts:
            raise StudyError("Add a part to the study first.")
        if not name:
            return self.parts[0]
        for part in self.parts:
            if part.name == name:
                return part
        raise StudyError(f"The study has no part named {name!r}.")

    def unique_name(self, base: str, existing: Iterator[str] | list[str]) -> str:
        taken = set(existing)
        if base not in taken:
            return base
        index = 2
        while f"{base} {index}" in taken:
            index += 1
        return f"{base} {index}"

    def add_part(self, name: str = "Part", geometry: GeometrySettings | None = None) -> Part:
        if self.single_part and self.parts:
            raise StudyError(f"A {self.title} study analyses one part.")
        name = self.unique_name(name, (p.name for p in self.parts))
        part = Part(name, geometry or GeometrySettings(name))
        if self.kind == "crash":
            # New crash studies start with an elastoplastic structural steel so
            # a scratch run absorbs energy rather than staying purely elastic.
            part.material.set_property("preset", "Steel (Structural A36)", push_undo=False)
        elif self.kind == "fea":
            # Populate reference ductile yield strength (250 MPa) so Safety Factor
            # works out of the box on newly added FEA parts.
            part.material.set_property("preset", "Steel (Structural)", push_undo=False)
        part.geometry.set_name(name)
        self.parts.append(part)
        self.set_project_dir(self.project_dir)
        return part

    def enabled_supports(self) -> list[SupportSettings]:
        return [support for support in self.supports if support.is_enabled()]

    def enabled_loads(self) -> list[LoadSettings]:
        return [load for load in self.loads if load.is_enabled()]

    def conditions(self) -> list[SettingsBlock]:
        items: list[SettingsBlock] = [*self.supports, *self.loads]
        if self.impact is not None:
            items.append(self.impact)
        return items

    def blocks(self) -> list[SettingsBlock]:
        items: list[SettingsBlock] = [self.mesh, self.solver]
        for part in self.parts:
            items.extend((part.geometry, part.material, part.refinement))
        for control in self.mesh_controls:
            items.append(control.selection)
        for condition in self.conditions():
            items.extend((condition, condition.selection))
        return items

    def set_project_dir(self, project_dir: str | None) -> None:
        self.project_dir = str(project_dir) if project_dir else None
        for block in self.blocks():
            block._project_dir = self.project_dir

    def load_case_list(self) -> list[LoadCase]:
        """Defined load cases, or one case with every active (unsuppressed) load."""
        if self.kind not in {"fea", "topopt"} or not self.load_cases:
            return [LoadCase("Load Case 1", [load.name() for load in self.enabled_loads()])]
        return list(self.load_cases)

    def topology_case_load_names(self) -> set[str] | None:
        """Filter topology inputs when the study has named load cases."""
        if self.kind != "topopt" or not self.load_cases:
            return None
        return {name for case in self.load_cases for name in case.loads
                if abs(case.factor_for(name)) > 1e-15}

    # -- parameters for MDAO ----------------------------------------------
    def geometry_parameters(self) -> list[str]:
        names: list[str] = []
        for part in self.parts:
            for name in part.geometry.parameter_names():
                if name not in names:
                    names.append(name)
        return names

    def set_geometry_parameter(self, name: str, value: float) -> bool:
        applied = False
        for part in self.parts:
            if name in part.geometry.parameter_names():
                applied = part.geometry.set_parameter(name, value) or applied
        return applied

    # -- checks -----------------------------------------------------------
    def _has_nonzero_prescribed_displacement(self) -> bool:
        for support in self.enabled_supports():
            if support.get_property("support_type") != "Displacement":
                continue
            for axis in "xyz":
                if not support.get_property(f"displacement_{axis}_enabled"):
                    continue
                try:
                    if abs(float(support.get_property(f"displacement_{axis}") or 0.0)) > 1e-15:
                        return True
                except (TypeError, ValueError):
                    continue
        return False

    def _contact_pair_types(self, issues: list[str]) -> set[str]:
        """Check the per-pair connections; return the types they use."""
        import math as _math

        from pylcss.cae.solver_backends.calculix_assembly import PAIR_CONNECTION_TYPES

        part_names = {part.name.casefold() for part in self.parts}
        seen: set[frozenset[str]] = set()
        types: set[str] = set()
        for index, pair in enumerate(self.solver.get_property("contact_pairs") or [], start=1):
            names = pair.get("parts") if isinstance(pair, dict) else None
            if not isinstance(names, (list, tuple)) or len(names) != 2:
                issues.append(f"Connections: contact pair {index} must name two parts.")
                continue
            first, second = (str(name).strip() for name in names)
            label = f"Connections: {first} - {second}"
            unknown = [name for name in (first, second) if name.casefold() not in part_names]
            if unknown:
                issues.append(f"{label}: the study has no part named {unknown[0]!r}.")
                continue
            if first.casefold() == second.casefold():
                issues.append(f"{label}: choose two different parts.")
                continue
            key = frozenset((first.casefold(), second.casefold()))
            if key in seen:
                issues.append(f"{label}: the pair is defined more than once.")
                continue
            seen.add(key)
            pair_type = str(pair.get("type") or "")
            if pair_type not in PAIR_CONNECTION_TYPES:
                issues.append(f"{label}: choose Bonded, Frictionless, Frictional or None.")
                continue
            types.add(pair_type)
            if pair_type == "Frictional":
                try:
                    mu = float(pair.get("friction", 0.0))
                except (TypeError, ValueError):
                    issues.append(f"{label}: the friction coefficient must be numeric.")
                    continue
                if not _math.isfinite(mu) or mu < 0.0:
                    issues.append(f"{label}: the friction coefficient cannot be negative.")
        return types

    def _spot_weld_issues(self, issues: list[str]) -> None:
        """Check the spot-weld connections of a crash assembly."""
        import math as _math

        rows = self.solver.get_property("spot_welds") or [] if self.solver.has_property("spot_welds") else []
        if not rows:
            return
        if str(self.mesh.get_property("mesh_type") or "") != "Shell":
            issues.append("Spot welds join sheet parts: set the mesh type to Shell.")
        part_names = {part.name.casefold() for part in self.parts}
        seen: set[frozenset[str]] = set()
        for index, row in enumerate(rows, start=1):
            names = row.get("parts") if isinstance(row, dict) else None
            if not isinstance(names, (list, tuple)) or len(names) != 2:
                issues.append(f"Spot welds: row {index} must name two parts.")
                continue
            first, second = (str(name).strip() for name in names)
            label = f"Spot welds {first} - {second}"
            unknown = [name for name in (first, second) if name.casefold() not in part_names]
            if unknown:
                issues.append(f"{label}: the study has no part named {unknown[0]!r}.")
                continue
            if first.casefold() == second.casefold():
                issues.append(f"{label}: choose two different parts.")
                continue
            key = frozenset((first.casefold(), second.casefold()))
            if key in seen:
                issues.append(f"{label}: the pair is welded more than once.")
                continue
            seen.add(key)
            for name, text, positive in (("pitch_mm", "pitch", True),
                                         ("diameter_mm", "diameter", True),
                                         ("normal_failure_kN", "normal failure force", False),
                                         ("shear_failure_kN", "shear failure force", False)):
                try:
                    value = float(row.get(name, 0.0) or 0.0)
                except (TypeError, ValueError):
                    issues.append(f"{label}: the {text} must be numeric.")
                    continue
                if not _math.isfinite(value) or value < 0.0 or (positive and value <= 0.0):
                    issues.append(f"{label}: the {text} must be "
                                  f"{'greater than zero' if positive else 'zero or more'}.")

    def issues(self) -> list[str]:
        """Missing inputs that keep the study from running."""
        import math as _math

        issues = []
        active_supports = self.enabled_supports()
        active_loads = self.enabled_loads()
        case_load_names = self.topology_case_load_names()
        if case_load_names is not None:
            active_loads = [load for load in active_loads if load.name() in case_load_names]
        if not self.parts:
            issues.append("Add a part.")
        if self.single_part and len(self.parts) > 1:
            if self.kind == "lattice":
                issues.append("Select exactly one source part for lattice infill.")
            else:
                issues.append(f"A {self.title} study analyses exactly one part.")
        modal = self.kind == "fea" and getattr(self.solver, "is_modal", False)
        if self.kind in {"fea", "topopt"}:
            for part in self.parts:
                if part.geometry.is_mesh_source():
                    issues.append(
                        f"{part.name}: {self.title} requires solid CAD geometry (use Box, Cylinder, "
                        "CadQuery Script, CAD File or FreeCAD Part)."
                    )
        if modal and len(self.parts) > 1:
            issues.append("Modal analysis runs on one part.")
        prestressed = modal and bool(self.solver.get_property("prestressed_modal"))
        if prestressed:
            if not active_supports:
                issues.append("Prestressed modal analysis needs a support to carry its loads.")
            if not active_loads:
                issues.append("Prestressed modal analysis needs a load to stress the part.")
        if modal:
            try:
                low = float(self.solver.get_property("min_frequency_hz") or 0.0)
                high = float(self.solver.get_property("max_frequency_hz") or 0.0)
            except (TypeError, ValueError):
                low = high = 0.0
            if low < 0.0 or high < 0.0:
                issues.append("Solver: frequencies of the search range cannot be negative.")
            elif high > 0.0 and high <= low:
                issues.append("Solver: the upper frequency must be above the lower frequency.")
        # Free-free modal analysis is valid with no supports (6 rigid-body modes).
        if self.uses_supports and not active_supports and self.kind != "crash" and not modal:
            issues.append("Add a support.")
        has_nonzero_disp = self._has_nonzero_prescribed_displacement()
        if self.uses_loads and not active_loads and not modal and not has_nonzero_disp:
            if self.kind == "topopt":
                if case_load_names is None:
                    issues.append("Add a load.")
            else:
                issues.append("Add a load or a non-zero prescribed displacement.")
        if self.kind == "fea":
            part_names = {p.name for p in self.parts}
            try:
                base_size = float(self.mesh.get_property("element_size") or 0.0)
            except (TypeError, ValueError):
                base_size = 0.0
            for ctrl in self.mesh_controls:
                target_part = ctrl.part or (self.parts[0].name if self.parts else "")
                if target_part and target_part not in part_names:
                    issues.append(f"Mesh control {ctrl.name}: unknown part {target_part!r}.")
                try:
                    c_size = float(ctrl.size_mm)
                except (TypeError, ValueError):
                    issues.append(f"Mesh control {ctrl.name}: size must be numeric.")
                else:
                    if not _math.isfinite(c_size) or c_size <= 0.0:
                        issues.append(f"Mesh control {ctrl.name}: size must be greater than zero.")
                    elif _math.isfinite(base_size) and base_size > 0.0 and c_size >= base_size:
                        issues.append(
                            f"Mesh control {ctrl.name}: size ({c_size:g} mm) must be smaller than "
                            f"global element size ({base_size:g} mm)."
                        )
                if ctrl.selection.is_condition():
                    issues.append(
                        f"Mesh control {ctrl.name}: face sizing requires CAD faces, not a Mesh Condition."
                    )
                elif str(ctrl.selection.get_property("entity_type") or "Face").title() != "Face":
                    issues.append(f"Mesh control {ctrl.name}: face sizing requires CAD faces.")
                elif (
                    str(ctrl.selection.get_property("selector_type") or "Picked") == "Picked"
                    and not ctrl.selection.picked_indices()
                ):
                    issues.append(f"Mesh control {ctrl.name}: pick the faces in the viewer.")
            for sup in active_supports:
                stype = str(sup.get_property("support_type") or "Fixed")
                if stype in LOCAL_FRAME_SUPPORT_TYPES:
                    if sup.selection.is_condition():
                        issues.append(
                            f"{sup.name()}: {stype} requires CAD faces, not a Mesh Condition."
                        )
                    else:
                        entity = str(sup.selection.get_property("entity_type") or "Face").title()
                        if entity != "Face":
                            issues.append(
                                f"{sup.name()}: {stype} must be applied to CAD faces "
                                f"(currently {entity})."
                            )
            if not modal or prestressed:
                for load in active_loads:
                    if load.load_type in FACE_ONLY_LOAD_TYPES:
                        if load.selection.is_condition():
                            issues.append(
                                f"{load.name()}: {load.load_type} must be applied to CAD faces, "
                                "not a Mesh Condition."
                            )
                        else:
                            entity = str(load.selection.get_property("entity_type") or "Face").title()
                            if entity != "Face":
                                issues.append(
                                    f"{load.name()}: {load.load_type} must be applied to CAD faces "
                                    f"(currently {entity})."
                                )
            if len(self.parts) > 1:
                for part in self.parts:
                    if str(part.material.get_property("failure_criterion") or "").endswith("(Brittle)"):
                        issues.append(f"{part.name}: brittle safety factors work in single-part studies.")
                for sup in active_supports:
                    if sup.get_property("support_type") == "Elastic Support":
                        issues.append(f"{sup.name()}: Elastic Support works in single-part studies.")
                for load in active_loads:
                    if load.load_type == "Moment" and load.get_property("moment_behavior") == "Rigid":
                        issues.append(f"{load.name()}: a rigid moment works in single-part studies.")
            from .solvers import FEA_ANALYSIS_TYPES

            if str(self.solver.get_property("analysis_type") or "") not in FEA_ANALYSIS_TYPES:
                issues.append("Solver: choose Static Structural or Modal as the analysis type.")
            conn_mode = str(self.solver.get_property("assembly_connection") or "Automatic Bonded")
            pair_types = set()
            if len(self.parts) > 1 and not modal:
                pair_types = self._contact_pair_types(issues)
            uses_contact = len(self.parts) > 1 and (
                conn_mode in {"Frictionless Contact", "Frictional Contact"}
                or bool(pair_types & {"Frictionless", "Frictional"})
            )
            manual_steps = str(self.solver.get_property("step_controls") or "") == "Manual"
            if manual_steps and (self.fea_is_nonlinear() or uses_contact):
                try:
                    inc_init = float(self.solver.get_property("initial_increment"))
                    inc_min = float(self.solver.get_property("min_increment"))
                    inc_max = float(self.solver.get_property("max_increment"))
                    max_incs = int(self.solver.get_property("max_increments"))
                except (TypeError, ValueError):
                    issues.append("Solver: step increment controls must be numeric.")
                else:
                    if not all(_math.isfinite(v) for v in (inc_init, inc_min, inc_max)):
                        issues.append("Solver: step increments must be finite numbers.")
                    elif not (0.0 < inc_min <= inc_init <= inc_max <= 1.0):
                        issues.append(
                            "Solver: step increments must satisfy "
                            "0 < minimum <= initial <= maximum <= 1.0."
                        )
                    if max_incs < 1:
                        issues.append("Solver: maximum increments must be at least 1.")
            if uses_contact:
                try:
                    stiff = float(self.solver.get_property("contact_stiffness") or 0.0)
                    if not _math.isfinite(stiff) or stiff < 0.0:
                        issues.append("Connections: contact stiffness cannot be negative.")
                except (TypeError, ValueError):
                    issues.append("Connections: contact stiffness must be numeric.")
                if conn_mode == "Frictional Contact":
                    try:
                        mu = float(self.solver.get_property("contact_friction") or 0.0)
                        if not _math.isfinite(mu) or mu < 0.0:
                            issues.append("Connections: friction coefficient cannot be negative.")
                    except (TypeError, ValueError):
                        issues.append("Connections: friction coefficient must be numeric.")
        if self.kind == "topopt":
            if any(s.get_property("support_type") == "Displacement" for s in active_supports):
                issues.append("Topology optimization supports cannot prescribe a displacement.")
            if any(s.get_property("support_type") in LOCAL_FRAME_SUPPORT_TYPES for s in active_supports):
                issues.append(
                    "Topology optimization does not support Roller / Frictionless, Cylindrical "
                    "or Elastic supports."
                )
            if any(load.load_type == "Gravity" for load in active_loads):
                # Bruyneel & Duysinx (2005): with self-weight alone the empty
                # design is feasible and optimal.
                if all(load.load_type == "Gravity" for load in active_loads):
                    issues.append(
                        "Gravity: under its own weight alone the empty design is optimal. "
                        "Add a force, pressure or moment."
                    )
                if self.solver is not None and str(self.solver.get_property("optimization_type") or "") == "Lattice":
                    issues.append("Lattice optimization does not support gravity loads.")
            for condition in (*active_supports, *active_loads):
                if not getattr(condition, "needs_selection", lambda: True)():
                    continue
                if str(condition.selection.get_property("selector_type") or "") == "Mesh Condition":
                    issues.append(
                        f"{condition.name()}: Topology optimization requires a CAD selection rule "
                        "or picked geometry, not a Mesh Condition."
                    )
            for load in active_loads:
                if load.load_type in FACE_ONLY_LOAD_TYPES:
                    entity = str(load.selection.get_property("entity_type") or "Face").title()
                    if entity != "Face":
                        issues.append(
                            f"{load.name()}: {load.load_type} must be applied to CAD faces "
                            f"(currently {entity})."
                        )
            solver = self.solver
            if solver is not None:
                opt_type = str(solver.get_property("optimization_type") or "Topology")
                goal = str(solver.get_property("design_goal") or "")
                stress_on = bool(solver.get_property("stress_constraint"))
                needs_stress = goal == "Minimum Mass Under Stress" or stress_on
                if opt_type == "Lattice" and needs_stress:
                    issues.append(
                        "Lattice optimization does not support stress constraints. "
                        "Disable the stress constraint or switch Optimization type to Topology."
                    )
                elif opt_type != "Lattice" and needs_stress and self.parts:
                    try:
                        yield_val = float(self.parts[0].material.get_property("yield_strength") or 0.0)
                    except (TypeError, ValueError):
                        yield_val = 0.0
                    if yield_val <= 0.0:
                        issues.append(
                            "Set Yield strength (MPa) under Design Space → Material "
                            "before running a stress-limited optimization."
                        )
                if opt_type == "Lattice":
                    try:
                        min_d = float(solver.get_property("lattice_min_density"))
                        max_d = float(solver.get_property("lattice_max_density"))
                    except (TypeError, ValueError):
                        issues.append("Lattice minimum and maximum densities must be numeric.")
                    else:
                        if not (0.0 < min_d < max_d < 1.0):
                            issues.append(
                                "Lattice densities must satisfy 0 < minimum < maximum < 1."
                            )
                        else:
                            from pylcss.cae.design_studio.topology_optimization.manufacturing.cell_material import (
                                HOMOGENIZED_CELL_FAMILIES,
                                cell_material_law,
                                normalize_cell_family,
                            )

                            raw_family = str(solver.get_property("lattice_type") or "")
                            family = normalize_cell_family(raw_family)
                            if family not in HOMOGENIZED_CELL_FAMILIES:
                                issues.append(
                                    f"Lattice type {raw_family or '(none)'!r} has no homogenized "
                                    "material law."
                                )
                            elif self.parts:
                                try:
                                    nu = float(self.parts[0].material.get_property("poissons_ratio") or 0.3)
                                except (TypeError, ValueError):
                                    nu = 0.3
                                law = cell_material_law(family, poisson=nu, allow_build=False)
                                if law is not None:
                                    lo = float(law.relative_density[0])
                                    hi = float(law.maximum_lattice_density)
                                    if min_d < lo - 1e-9 or max_d > hi + 1e-9:
                                        issues.append(
                                            f"{law.cell_type} cells are characterized from {lo:.0%} to "
                                            f"{hi:.0%} relative density; adjust minimum/maximum density."
                                        )
        if self.kind == "crash":
            scope_raw = str(
                (self.impact.get_property("application_scope") if self.impact else "") or ""
            ).strip().lower()
            moving_body = scope_raw.startswith("moving body")
            prescribed = scope_raw.startswith("prescribed")
            if moving_body and active_supports:
                issues.append(
                    "Remove supports for a Moving body study, "
                    "or switch the scenario to Moving impactor."
                )
            elif not moving_body and not prescribed and not active_supports:
                issues.append(
                    "Add a support for a Moving impactor study."
                )
            for sup in active_supports:
                if sup.get_property("support_type") == "Displacement":
                    issues.append(
                        f"{sup.name()}: prescribed Displacement supports are not "
                        "supported in Crash studies."
                    )
                elif sup.get_property("support_type") in LOCAL_FRAME_SUPPORT_TYPES:
                    issues.append(
                        f"{sup.name()}: {sup.get_property('support_type')} supports are not "
                        "supported in Crash studies."
                    )
            if self.impact is not None:
                try:
                    vx = float(self.impact.get_property("velocity_x") or 0.0)
                    vy = float(self.impact.get_property("velocity_y") or 0.0)
                    vz = float(self.impact.get_property("velocity_z") or 0.0)
                    if not all(_math.isfinite(v) for v in (vx, vy, vz)) or (vx * vx + vy * vy + vz * vz) <= 1e-24:
                        issues.append("Impact: enter a non-zero impact velocity.")
                    elif issue := self.impact.direction_issue((vx, vy, vz)):
                        issues.append(issue)
                except (TypeError, ValueError):
                    issues.append("Impact: velocity components must be numeric.")
                try:
                    gap = float(self.impact.get_property("wall_gap_mm") or 0.0)
                    if not _math.isfinite(gap) or gap < 0.0:
                        issues.append("Impact: wall gap cannot be negative.")
                except (TypeError, ValueError):
                    issues.append("Impact: wall gap must be numeric.")
            try:
                end_time = float(self.solver.get_property("end_time") or 0.0)
                if not _math.isfinite(end_time) or end_time <= 0.0:
                    issues.append("Solver: end time must be greater than zero.")
            except (TypeError, ValueError):
                issues.append("Solver: end time must be numeric.")
            if not self.solver.get_property("enable_mass_scaling"):
                try:
                    courant = float(self.solver.get_property("time_step_scale"))
                    if not _math.isfinite(courant) or courant <= 0.0 or courant > 0.9:
                        issues.append("Solver: time-step safety factor (Courant factor) must be above 0 and at most 0.9.")
                except (TypeError, ValueError):
                    issues.append("Solver: time-step safety factor must be numeric.")
            if str(self.mesh.get_property("mesh_type") or "") == "Shell":
                for part in self.parts:
                    try:
                        thick = float(part.section.get_property("shell_thickness") or 0.0)
                        # Zero takes the measured wall of a midsurface mesh.
                        if not _math.isfinite(thick) or thick < 0.0:
                            issues.append(f"{part.name}: shell thickness must not be negative.")
                    except (TypeError, ValueError):
                        issues.append(f"{part.name}: shell thickness must be numeric.")
            self._spot_weld_issues(issues)
            for part in self.parts:
                try:
                    sy = float(part.material.get_property("yield_strength") or 0.0)
                except (TypeError, ValueError):
                    sy = 0.0
                if sy <= 0.0 and bool(part.material.get_property("enable_fracture")):
                    issues.append(
                        f"{part.name}: plastic-strain element deletion requires a positive yield strength."
                    )
                elif sy > 0.0 and bool(part.material.get_property("strain_rate_sensitive")):
                    try:
                        c_val = float(part.material.get_property("strain_rate_c") or 0.0)
                        p_val = float(part.material.get_property("strain_rate_p") or 0.0)
                        if (c_val == 0.0) != (p_val == 0.0):
                            issues.append(
                                f"{part.name}: Cowper-Symonds C and p must both be positive, or both zero."
                            )
                    except (TypeError, ValueError):
                        issues.append(f"{part.name}: Cowper-Symonds parameters must be numeric.")
        active_conditions: list[SettingsBlock] = (
            list(active_supports)
            if modal
            else [*active_supports, *active_loads, *([self.impact] if self.impact is not None else [])]
        )
        for condition in active_conditions:
            needs = getattr(condition, "needs_selection", lambda: True)()
            selection = condition.selection
            if not needs or selection.is_condition():
                continue
            method = str(selection.get_property("selector_type") or "Picked")
            if method == "Picked" and not selection.picked_indices():
                entity = str(selection.get_property("entity_type") or "Face").lower()
                issues.append(f"{condition.name()}: pick the {entity}s in the viewer.")
        known_loads = {load.name() for load in self.loads}
        enabled_load_names = {load.name() for load in active_loads}
        if self.kind in {"fea", "topopt"} and not modal and self.load_cases:
            case_names = [case.name.strip().casefold() for case in self.load_cases]
            if not all(case_names) or len(case_names) != len(set(case_names)):
                issues.append(
                    "Topology optimization requires distinct, non-empty load case names."
                    if self.kind == "topopt" else "Load cases require distinct, non-empty names."
                )
        for case in ([] if modal else self.load_cases):
            if self.kind == "topopt":
                try:
                    weight_ok = _math.isfinite(float(case.weight)) and float(case.weight) > 0.0
                except (TypeError, ValueError):
                    weight_ok = False
                if not weight_ok:
                    issues.append(f"Load case {case.name}: the objective weight must be greater than zero.")
            missing = [name for name in case.loads if name not in known_loads]
            if missing:
                issues.append(f"Load case {case.name}: unknown loads {', '.join(missing)}.")
            elif not case.loads and not has_nonzero_disp:
                issues.append(f"Load case {case.name}: select at least one load.")
            else:
                bad_factors = []
                for lname in case.loads:
                    if lname in case.factors:
                        try:
                            fv = float(case.factors[lname])
                        except (TypeError, ValueError):
                            bad_factors.append(lname)
                        else:
                            if not _math.isfinite(fv):
                                bad_factors.append(lname)
                if bad_factors:
                    issues.append(
                        f"Load case {case.name}: non-numeric scale factor on {', '.join(bad_factors)}."
                    )
                else:
                    effective = [
                        n
                        for n in case.loads
                        if n in enabled_load_names and abs(case.factor_for(n)) > 1e-15
                    ]
                    if not effective and not has_nonzero_disp:
                        issues.append(
                            f"Load case {case.name}: select at least one active (unsuppressed, non-zero) load."
                        )
        return issues

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "format": STUDY_FORMAT,
            "version": STUDY_VERSION,
            "kind": self.kind,
            "name": self.name,
            "description": self.description,
            "parts": [part.to_dict() for part in self.parts],
            "solver": self.solver.to_dict()["settings"],
        }
        if self.uses_mesh:
            data["mesh"] = self.mesh.to_dict()["settings"]
            if self.mesh_controls:
                data["mesh_controls"] = [ctrl.to_dict() for ctrl in self.mesh_controls]
        if self.uses_supports:
            data["supports"] = [support.to_dict() for support in self.supports]
        if self.uses_loads:
            data["loads"] = [load.to_dict() for load in self.loads]
        if self.impact is not None:
            data["impact"] = self.impact.to_dict()
        if self.info:
            data["info"] = dict(self.info)
        if self.load_cases:
            encoded_cases = []
            for case in self.load_cases:
                entry: dict[str, Any] = {"name": case.name, "loads": list(case.loads)}
                non_unit = {
                    k: float(case.factors[k])
                    for k in case.loads
                    if k in case.factors and abs(float(case.factors[k]) - 1.0) > 1e-12
                }
                if non_unit:
                    entry["factors"] = non_unit
                if abs(float(case.weight) - 1.0) > 1e-12:
                    entry["weight"] = float(case.weight)
                encoded_cases.append(entry)
            data["load_cases"] = encoded_cases
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_dir: str | None = None) -> "Study":
        if not isinstance(data, dict) or data.get("format") != STUDY_FORMAT:
            raise StudyError("This file is not a PyLCSS study.")
        version = int(data.get("version") or 0)
        if version > STUDY_VERSION:
            raise StudyError(
                f"The study was saved by a newer PyLCSS (format {version}); update PyLCSS."
            )
        study = cls(str(data.get("kind") or ""), str(data.get("name") or ""))
        study.description = str(data.get("description") or "")
        study.info = dict(data.get("info") or {})
        study.parts = [Part.from_dict(item) for item in data.get("parts") or []]
        study.mesh.update(data.get("mesh") or {})
        study.mesh_controls = [
            MeshControl.from_dict(item) for item in data.get("mesh_controls") or []
        ]
        study.supports = [_condition_from_dict(SupportSettings, item) for item in data.get("supports") or []]
        study.loads = [_condition_from_dict(LoadSettings, item) for item in data.get("loads") or []]
        if study.kind == "crash":
            study.impact = _condition_from_dict(ImpactSettings, data.get("impact") or {})
        loaded_cases: list[LoadCase] = []
        for index, item in enumerate(data.get("load_cases") or [], start=1):
            raw_factors = item.get("factors") or {}
            factors: dict[str, float] = {}
            for k, v in raw_factors.items():
                try:
                    factors[str(k)] = float(v)
                except (TypeError, ValueError):
                    continue
            try:
                weight = float(item.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = float("nan")
            loaded_cases.append(
                LoadCase(
                    str(item.get("name") or f"Load Case {index}"),
                    [str(n) for n in item.get("loads") or []],
                    factors,
                    weight,
                )
            )
        study.load_cases = loaded_cases
        study.solver.update(data.get("solver") or {})
        study.set_project_dir(project_dir)
        return study

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix.lower() != STUDY_SUFFIX:
            target = target.with_suffix(STUDY_SUFFIX)
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(target)
        self.set_project_dir(str(target.resolve().parent))
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Study":
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise StudyError(f"{source.name} is not valid JSON: {exc}") from exc
        return cls.from_dict(data, str(source.resolve().parent))


def read_study_file(path: str | Path) -> dict[str, Any]:
    """Return the raw JSON of a study file (no geometry is built)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != STUDY_FORMAT:
        raise StudyError(f"{Path(path).name} is not a PyLCSS study.")
    return data
