# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The study: one analysis type with its parts, conditions and solver settings.

Each type uses only the items it needs. ``study_items`` has the parts and load cases, ``study_checks``
finds what is missing, and ``study_file`` reads and writes the JSON file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from .acting_conditions import acts
from .conditions import INLET, FlowBoundarySettings, LoadSettings, SupportSettings
from .crash_impact import ImpactSettings
from .crash_solver import CrashSolverSettings
from .geometry import GeometrySettings
from .meshing import PLANE_MODELS, SECTION_MESH_TYPES, MeshSettings
from .selection import SelectionSettings
from .settings import SettingsBlock, StudyError
from .solvers import THERMAL_ANALYSES, TIMED_STEP_TYPES, FEASolverSettings
from .study_checks import StudyCheck, missing_solver
from .study_file import (
    check_study_data,
    fill_study,
    read_study_file,
    study_to_dict,
    write_study_file,
)
from .study_items import ONLY_LOAD_CASE, PRESERVED, LoadCase, MeshControl, Part

if TYPE_CHECKING:
    from .study_result import StudyResult

STUDY_FILE_FILTER = "PyLCSS studies (*.study);;All files (*)"

STUDY_KINDS = {
    "fea": "FEA",
    "crash": "Crash",
    "cfd": "CFD",
    "topopt": "Topology optimization",
    "generative": "Generative design",
    "shape_opt": "Shape optimization",
    "size_opt": "Size optimization",
    "lattice": "Lattice infill",
}
# Names for lists where the full type name is too long.
STUDY_SHORT_NAMES = {
    "fea": "FEA",
    "crash": "Crash",
    "cfd": "CFD",
    "topopt": "TopOpt",
    "generative": "Generative",
    "shape_opt": "Shape",
    "size_opt": "Size",
    "lattice": "Lattice",
}
# Study types that analyze exactly one body.
SINGLE_PART_KINDS = frozenset({"topopt", "lattice", "cfd"})
# Study types that change the dimensions or the mesh of the part.
SHAPE_SIZE_KINDS = frozenset({"shape_opt", "size_opt"})


def solver_settings_class(kind: str) -> type[SettingsBlock]:
    if kind == "cfd":
        from .cfd import CFDSettings

        return CFDSettings
    if kind == "fea":
        return FEASolverSettings
    if kind == "crash":
        return CrashSolverSettings
    if kind == "generative":
        from .generative_design import GenerativeSettings

        return GenerativeSettings
    if kind == "topopt":
        from pylcss.cae.design_studio.topology_optimization.integration.topology_settings import (
            TopologyOptimizationSettings,
        )

        return TopologyOptimizationSettings
    if kind in SHAPE_SIZE_KINDS:
        from .shape_optimization import ShapeOptSolverSettings

        return ShapeOptSolverSettings
    if kind == "lattice":
        from pylcss.cae.design_studio.topology_optimization.integration.lattice_infill import (
            LatticeInfillSettings,
        )

        return LatticeInfillSettings
    raise StudyError(f"Unknown study type {kind!r}.")


class Study:
    """Definition of one FEA, crash, topology or lattice-infill study."""

    def __init__(self, kind: str, name: str = "") -> None:
        if kind not in STUDY_KINDS:
            raise StudyError(f"Unknown study type {kind!r}.")
        self.kind = kind
        title = STUDY_KINDS[kind]
        if not title.isupper():
            title = title.lower()
        self.name = str(name or f"New {title} study")
        self.description = ""
        # Data for the example browser (purpose, requirements, ...)
        self.info: dict[str, Any] = {}
        self.parts: list[Part] = []
        self.mesh = MeshSettings()
        if kind == "crash":
            self.mesh.set_property("mesh_type", "Shell")
            self.mesh.set_property("section_order", 1)
        self.mesh_controls: list[MeshControl] = []
        self.selection_sets: dict[str, SelectionSettings] = {}
        self.supports: list[SupportSettings] = []
        self.loads: list[LoadSettings] = []
        self.boundaries: list[FlowBoundarySettings] = []  # of a CFD study
        self.impact: ImpactSettings | None = ImpactSettings() if kind == "crash" else None
        self.load_cases: list[LoadCase] = []
        self.solver: SettingsBlock = solver_settings_class(kind)()
        self.project_dir: str | None = None
        # What loading an older file changed, for the user; never saved.
        self.load_notes: list[str] = []
        # Further items of an FEA study; older files do not have them
        self.coordinate_systems: list[dict[str, Any]] = []
        self._steps: list[dict[str, Any]] = []
        self.keyword_edits: list[dict[str, Any]] = []

    def add_coordinate_system(
        self,
        name: str,
        *,
        kind: str = "Cartesian",
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        p1: tuple[float, float, float] | None = None,
        p2: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        """Add a system by its origin, a point *p1* on its X axis and *p2* in its XY plane.

        Without points it is parallel to the global axes. The axis of a
        cylindrical system is the Z axis of these points.
        """
        x, y, z = (float(v) for v in origin)
        p1 = (x + 1.0, y, z) if p1 is None else p1
        p2 = (x, y + 1.0, z) if p2 is None else p2
        unique = self.unique_name(name, (c["name"] for c in self.coordinate_systems))
        entry = {
            "name": unique,
            "kind": str(kind),
            "origin": [float(v) for v in origin],
            "p1": [float(v) for v in p1],
            "p2": [float(v) for v in p2],
        }
        self.coordinate_systems.append(entry)
        return entry

    def _steps_backed_by_solver(self) -> bool:
        solver = getattr(self, "solver", None)
        return solver is not None and solver.has_property("analysis_steps")

    @property
    def steps(self) -> list[dict[str, Any]]:
        """Steps of a Multi-Step analysis, in solve order.

        An FEA study keeps them in the solver's ``analysis_steps`` setting,
        which the Steps table of the solver page edits, so a script and the
        page see one list.
        """
        if self._steps_backed_by_solver():
            value = self.solver.get_property("analysis_steps")
            if not isinstance(value, list):
                value = []
                self.solver.set_property("analysis_steps", value, push_undo=False)
            return value
        return self._steps

    @steps.setter
    def steps(self, value: list[dict[str, Any]] | None) -> None:
        entries = [dict(item) for item in (value or []) if isinstance(item, dict)]
        if self._steps_backed_by_solver():
            self.solver.set_property("analysis_steps", entries, push_undo=False)
            # Steps exist only in a Multi-Step analysis.
            if entries and self.solver.has_property("analysis_type"):
                self.solver.set_property("analysis_type", "Multi-Step", push_undo=False)
        else:
            self._steps = entries

    def add_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Append a step and make the analysis a Multi-Step one."""
        base = str(step.get("name") or step.get("step_type") or "Step")
        unique = self.unique_name(base, (s.get("name", "") for s in self.steps))
        entry = {**step, "name": unique}
        self.steps = [*self.steps, entry]
        return entry

    def _default_condition_part(self) -> str:
        """The body a new support or load defaults to; in generative design, never an obstacle."""
        if self.kind == "generative":
            for role in (PRESERVED, "Design space"):
                for part in self.parts:
                    if part.role == role:
                        return part.name
        return self.parts[0].name

    def add_support(self, name: str = "", support_type: str = "Fixed") -> SupportSettings:
        """Create, append, and return a ``SupportSettings`` of *support_type*."""
        sup = SupportSettings(name or support_type, {"support_type": support_type})
        if not name:
            sup.set_name(self.unique_name(sup.default_name(support_type), (s.name() for s in self.supports)))
        else:
            sup.set_name(self.unique_name(name, (s.name() for s in self.supports)))
        if self.parts:
            sup.selection.set_property("part", self._default_condition_part())
        self.supports.append(sup)
        return sup

    def add_load(self, name: str = "", load_type: str = "Force") -> LoadSettings:
        """Create, append, and return a ``LoadSettings`` of *load_type*."""
        ld = LoadSettings(name or load_type, {"load_type": load_type})
        if not name:
            ld.set_name(self.unique_name(ld.default_name(load_type), (load.name() for load in self.loads)))
        else:
            ld.set_name(self.unique_name(name, (load.name() for load in self.loads)))
        if self.parts and ld.needs_selection():
            ld.selection.set_property("part", self._default_condition_part())
        self.loads.append(ld)
        return ld

    def add_boundary(self, name: str = "", boundary_type: str = INLET) -> FlowBoundarySettings:
        """Create, append and return a boundary condition of a CFD study."""
        item = FlowBoundarySettings(name or boundary_type, {"boundary_type": boundary_type})
        item.set_name(self.unique_name(name or item.default_name(), (other.name() for other in self.boundaries)))
        if self.parts:
            item.selection.set_property("part", self.parts[0].name)
        self.boundaries.append(item)
        return item

    # -- what this study type uses ----------------------------------------
    @property
    def title(self) -> str:
        return STUDY_KINDS[self.kind]

    @property
    def uses_mesh(self) -> bool:
        return self.kind in {"fea", "crash", "shape_opt", "size_opt"}

    @property
    def uses_material(self) -> bool:
        return self.kind not in {"lattice", "cfd"}

    def fea_is_nonlinear(self) -> bool:
        """A static FEA with large deflection, hyperelasticity, or plastic material."""
        if not self.uses_calculix or self.solver.is_modal:
            return False
        return bool(self.solver.get_property("large_deflection")) or any(
            part.material.get_property("plasticity") in {"Bilinear Isotropic Hardening", "Tabular Plasticity"}
            or part.material.get_property("elasticity_model") == "Hyperelastic"
            for part in self.parts
        )

    def uses_contact(self) -> bool:
        """Whether parts of the assembly touch through contact instead of a bond."""
        pairs = self.solver.get_property("contact_pairs") or []
        return len(self.parts) > 1 and (
            self.solver.get_property("assembly_connection") in {"Frictionless Contact", "Frictional Contact"}
            or any(isinstance(pair, dict) and pair.get("type") in {"Frictionless", "Frictional"} for pair in pairs)
        )

    def solves_in_increments(self) -> bool:
        """Whether the FEA advances through a time period instead of solving once."""
        analysis = str(self.solver.get_property("analysis_type"))
        if analysis in {"Dynamic", "Modal Dynamic", "Multi-Step"}:
            return True
        if analysis in THERMAL_ANALYSES and not self.solver.get_property("steady_state"):
            return True
        return analysis in TIMED_STEP_TYPES - {"Heat Transfer"} and (self.fea_is_nonlinear() or self.uses_contact())

    @property
    def uses_calculix(self) -> bool:
        """Whether CalculiX solves the study, alone or in every trial of an optimization."""
        return self.kind == "fea" or self.kind in SHAPE_SIZE_KINDS

    @property
    def fea_solver(self) -> FEASolverSettings:
        """The settings of the analysis, also of the ones inside a shape or size optimization."""
        return self.solver.fea_solver_proxy() if self.kind in SHAPE_SIZE_KINDS else self.solver

    @property
    def has_sections(self) -> bool:
        """Whether the parts are shells, beams or trusses instead of solids."""
        return self.uses_calculix and self.mesh.get_property("mesh_type") in SECTION_MESH_TYPES

    @property
    def is_plane(self) -> bool:
        """Whether the study solves a 2D model: plane stress, plane strain or axisymmetric."""
        return self.uses_calculix and self.mesh.get_property("mesh_type") in PLANE_MODELS

    @property
    def axes(self) -> str:
        """The axes along which something can move or push."""
        return "xy" if self.is_plane else "xyz"

    @property
    def loads_act(self) -> bool:
        """Whether the analysis has loads. Those of a modal analysis act only if they prestress the parts."""
        return self.uses_loads and not (
            self.kind == "fea" and self.solver.is_modal and not self.solver.get_property("prestressed_modal"))

    @property
    def uses_supports(self) -> bool:
        return self.kind in {"fea", "crash", "topopt", "generative", "shape_opt", "size_opt"}

    @property
    def uses_loads(self) -> bool:
        return self.kind in {"fea", "topopt", "generative", "shape_opt", "size_opt"}

    @property
    def uses_boundaries(self) -> bool:
        """Whether its conditions are the inlets, outlets and walls of a flow."""
        return self.kind == "cfd"

    @property
    def single_part(self) -> bool:
        return self.kind in SINGLE_PART_KINDS or self.is_plane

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
            raise StudyError("A 2D model has one part." if self.is_plane else f"A {self.title} study has one part.")
        name = self.unique_name(name, (p.name for p in self.parts))
        part = Part(name, geometry or GeometrySettings(name))
        if self.kind == "generative" and self.parts:
            part.role = PRESERVED
        if self.kind == "crash":
            if geometry is None:  # thin walls that fold, hit along their axis
                part.geometry.update({"source": "Tube", "length": 200.0})
            # A new crash study starts with an elastic-plastic steel, because an elastic part would
            # only bounce back.
            part.material.set_property("preset", "Steel (Structural A36)", push_undo=False)
        elif self.uses_calculix:
            # Yield strength of structural steel (250 MPa), so that a new part already has a safety factor.
            part.material.set_property("preset", "Steel (Structural)", push_undo=False)
        part.section.set_property("shell_thickness", 0.0)  # shells take the wall of a thin solid
        part.geometry.set_name(name)
        self.parts.append(part)
        self.set_project_dir(self.project_dir)
        return part

    def part_mesh_controls(self, part: Part) -> list[MeshControl]:
        """The face sizes of *part*. One without a part belongs to the first."""
        return [control for control in self.mesh_controls if (control.part or self.parts[0].name) == part.name]

    def acting_supports(self) -> list[SupportSettings]:
        """The supports that the analysis uses: turned on, and of a type that has an effect in it."""
        return [support for support in self.supports if support.is_enabled() and acts(self, support)]

    def acting_loads(self) -> list[LoadSettings]:
        """The loads that the analysis uses."""
        return [load for load in self.loads if load.is_enabled() and acts(self, load)]

    def conditions(self) -> list[SettingsBlock]:
        items: list[SettingsBlock] = [*self.supports, *self.loads, *self.boundaries]
        if self.impact is not None:
            items.append(self.impact)
        return items

    def selections(self) -> list[SelectionSettings]:
        return [
            *(condition.selection for condition in self.conditions()),
            *(control.selection for control in self.mesh_controls),
            *self.selection_sets.values(),
        ]

    def blocks(self) -> list[SettingsBlock]:
        items: list[SettingsBlock] = [self.mesh, self.solver]
        for part in self.parts:
            items.extend((part.geometry, part.material))
        for control in self.mesh_controls:
            items.append(control.selection)
        for condition in self.conditions():
            items.extend((condition, condition.selection))
        items.extend(self.selection_sets.values())
        return items

    def set_project_dir(self, project_dir: str | None) -> None:
        self.project_dir = str(project_dir) if project_dir else None
        for block in self.blocks():
            block._project_dir = self.project_dir

    def file_settings(self) -> list[tuple[SettingsBlock, str]]:
        """The settings that can name a file the study reads."""
        settings = [(part.geometry, "filepath") for part in self.parts if part.geometry.has_property("filepath")]
        if self.kind == "lattice":
            settings += [(self.solver, name) for name in self.solver.FILE_SETTINGS]
        return settings

    def load_case_list(self) -> list[LoadCase]:
        """Defined load cases, or one case with every load that acts."""
        if self.kind not in {"fea", "topopt", "generative", "shape_opt", "size_opt"} or not self.load_cases:
            return [LoadCase(ONLY_LOAD_CASE, [load.name() for load in self.acting_loads()])]
        return list(self.load_cases)

    def topology_case_load_names(self) -> set[str] | None:
        """Filter topology inputs when the study has named load cases."""
        if self.kind not in {"topopt", "generative"} or not self.load_cases:
            return None
        return {name for case in self.load_cases for name in case.loads if case.applies(name)}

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
    def has_prescribed_motion(self) -> bool:
        """Whether a support moves the part, which loads it as a force would."""
        return any(
            support.type_name() == "Displacement" and support.get_property(f"displacement_{axis}_enabled")
            and support.get_property(f"displacement_{axis}")
            for support in self.acting_supports() for axis in "xyz")

    def issues(self) -> list[str]:
        """Missing inputs that keep the study from running."""
        if self.kind == "cfd":
            return self.solver.issues(self)
        return StudyCheck(self).issues()

    def solver_issue(self) -> str | None:
        """Say which solver program the run would miss.

        Not part of :meth:`issues`: a study is complete, and its input file can
        be written, on a computer without the solver.
        """
        if self.kind == "cfd":
            return self.solver.installation_issue()
        return missing_solver(self.kind)

    # -- study file ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return study_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_dir: str | None = None) -> Study:
        check_study_data(data)
        study = cls(str(data.get("kind") or ""), str(data.get("name") or ""))
        fill_study(study, data)
        study.set_project_dir(project_dir)
        return study

    def save(self, path: str | Path, *, result: StudyResult | None = None, active_case: str | None = None) -> Path:
        return write_study_file(self, path, result=result, active_case=active_case)

    @classmethod
    def load(cls, path: str | Path) -> Study:
        return cls.from_dict(read_study_file(path), str(Path(path).resolve().parent))
