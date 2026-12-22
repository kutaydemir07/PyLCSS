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
from typing import TYPE_CHECKING, Any, Iterator

from .conditions import (
    FACE_ONLY_LOAD_TYPES,
    LOCAL_FRAME_SUPPORT_TYPES,
    ImpactSettings,
    LoadSettings,
    SupportSettings,
)
from .geometry import GeometrySettings, cad_solid_names, cad_solids
from .materials import MaterialSettings
from .meshing import BeamSectionSettings, MeshSettings, SECTION_MESH_TYPES, ShellSectionSettings
from .selection import SelectionSettings
from .settings import SettingsBlock, StudyError
from .solvers import CrashSolverSettings, FEASolverSettings

if TYPE_CHECKING:
    from .runner import StudyResult

STUDY_FORMAT = "pylcss-study"
STUDY_VERSION = 1
STUDY_SUFFIX = ".study"
STUDY_FILE_FILTER = "PyLCSS Studies (*.study);;All Files (*)"

STUDY_KINDS = {
    "fea": "FEA",
    "crash": "Crash",
    "topopt": "Topology Optimization",
    "shape_opt": "Shape Optimization",
    "size_opt": "Size Optimization",
    "lattice": "Lattice Infill",
}
# Names for lists where the full type name is too long.
STUDY_SHORT_NAMES = {
    "fea": "FEA",
    "crash": "Crash",
    "topopt": "TopOpt",
    "shape_opt": "Shape",
    "size_opt": "Size",
    "lattice": "Lattice",
}
# Study types that analyse exactly one body.
SINGLE_PART_KINDS = frozenset({"topopt", "lattice"})
# Parametric / mesh-morphing structural optimization study types.
SHAPE_SIZE_KINDS = frozenset({"shape_opt", "size_opt"})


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
    if kind in SHAPE_SIZE_KINDS:
        from .shape_optimization import ShapeOptSolverSettings

        return ShapeOptSolverSettings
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
    beam_section: BeamSectionSettings = field(default_factory=BeamSectionSettings)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "name": self.name,
            "geometry": self.geometry.to_dict()["settings"],
            "material": self.material.to_dict(),
        }
        section = self.section.to_dict()["settings"]
        if section:
            data["shell_section"] = section
        beam_section = self.beam_section.to_dict()["settings"]
        if beam_section:
            data["beam_section"] = beam_section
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
            beam_section=BeamSectionSettings("Beam Section", data.get("beam_section") or {}),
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


def compute_multibody_remap(
    shape: Any,
    specs: list[dict[str, Any]],
) -> dict[tuple[str, int], dict[int, list[int]]]:
    """Map entity selections on a combined multi-solid CAD *shape* onto each solid.

    Designed to run inside an isolated worker process so the GUI thread never
    invokes OpenCASCADE topology queries. Returns ``{(kind, index): {solid_i: [new_idx, ...]}}``.
    """
    solids = cad_solids(shape)
    if len(solids) <= 1 or not specs:
        return {}

    import cadquery as cq

    whole_wp = shape if isinstance(shape, cq.Workplane) else cq.Workplane("XY").newObject([shape])
    solid_wps = [cq.Workplane("XY").newObject([solid]) for solid in solids]
    entity_cache: dict[str, tuple[list[Any], list[list[Any]]]] = {}

    def _entity_lists(entity_type: str) -> tuple[list[Any], list[list[Any]]]:
        key = str(entity_type or "Face").title()
        if key not in entity_cache:
            getter = {"Face": "faces", "Edge": "edges", "Vertex": "vertices"}.get(key, "faces")
            whole_entities = list(getattr(whole_wp, getter)().vals())
            sub_entities = [list(getattr(wp, getter)().vals()) for wp in solid_wps]
            entity_cache[key] = (whole_entities, sub_entities)
        return entity_cache[key]

    def _locate(entities: list[Any], entity_type: str) -> dict[int, list[int]]:
        _, sub_lists = _entity_lists(entity_type)
        grouped: dict[int, list[int]] = {}
        for ent in entities:
            for solid_i, sub_ents in enumerate(sub_lists):
                for new_i, candidate in enumerate(sub_ents):
                    if ent.isSame(candidate):
                        grouped.setdefault(solid_i, []).append(new_i)
                        break
                else:
                    continue
                break
        return grouped

    remapped: dict[tuple[str, int], dict[int, list[int]]] = {}
    for spec in specs:
        key = (str(spec["kind"]), int(spec["index"]))
        sel_values = spec.get("selection") or {}
        method = str(sel_values.get("selector_type") or "Picked")
        entity_type = str(sel_values.get("entity_type") or "Face").title()
        if method == "Picked":
            raw = str(sel_values.get("picked_entity_indices") or "")
            indices = [int(tok) for tok in raw.split(",") if tok.strip().isdigit()]
            if not indices:
                continue
            whole_ents, _ = _entity_lists(entity_type)
            picked = [whole_ents[i] for i in indices if 0 <= i < len(whole_ents)]
            grouped = _locate(picked, entity_type)
        else:
            sel = SelectionSettings("remap", sel_values)
            try:
                resolved_sel = sel.resolve(shape)
                ents = list((resolved_sel or {}).get("entities") or [])
                grouped = _locate(ents, entity_type)
            except StudyError:
                grouped = {}
        if grouped:
            remapped[key] = grouped
    return remapped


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
        self.selection_sets: dict[str, SelectionSettings] = {}
        self.supports: list[SupportSettings] = []
        self.loads: list[LoadSettings] = []
        self.impact: ImpactSettings | None = ImpactSettings() if kind == "crash" else None
        self.load_cases: list[LoadCase] = []
        self.solver: SettingsBlock = solver_settings_class(kind)()
        self.project_dir: str | None = None
        # What loading an older file changed, for the user; never saved.
        self.load_notes: list[str] = []
        # Advanced FEA model collections (fully serializable, optional for backward compat)
        self.model_space: str = "3D"
        self.unit_system: str = "mm-t-s-MPa-N"
        self.coordinate_systems: list[dict[str, Any]] = []
        self.reference_points: list[dict[str, Any]] = []
        self.amplitudes: list[dict[str, Any]] = []
        self.constraints: list[dict[str, Any]] = []
        self._steps: list[dict[str, Any]] = []
        self._initial_temperature: float | None = None
        self.initial_velocities: list[dict[str, Any]] = []
        self.keyword_edits: list[dict[str, Any]] = []
        self.section_prints: list[dict[str, Any]] = []
        self.history_outputs: list[dict[str, Any]] = []
        self.derived_fields: list[dict[str, Any]] = []
        self.derived_histories: list[dict[str, Any]] = []

    def add_coordinate_system(
        self,
        name: str,
        *,
        kind: str = "Cartesian",
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        p1: tuple[float, float, float] = (1.0, 0.0, 0.0),
        p2: tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> dict[str, Any]:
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

    def add_reference_point(
        self,
        name: str,
        coords: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        unique = self.unique_name(name, (r["name"] for r in self.reference_points))
        entry = {"name": unique, "coords": [float(v) for v in coords]}
        self.reference_points.append(entry)
        return entry

    def add_amplitude(
        self,
        name: str,
        points: list[tuple[float, float]],
        *,
        time_type: str = "STEP TIME",
    ) -> dict[str, Any]:
        unique = self.unique_name(name, (a["name"] for a in self.amplitudes))
        entry = {
            "name": unique,
            "time_type": str(time_type),
            "points": [[float(t), float(v)] for t, v in points],
        }
        self.amplitudes.append(entry)
        return entry

    def add_constraint(self, constraint: dict[str, Any]) -> dict[str, Any]:
        base = str(constraint.get("name") or constraint.get("type") or "Constraint")
        unique = self.unique_name(base, (c.get("name", "") for c in self.constraints))
        entry = {**constraint, "name": unique}
        self.constraints.append(entry)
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

    def _initial_temperature_in_solver(self) -> bool:
        solver = getattr(self, "solver", None)
        return solver is not None and solver.has_property("initial_temperature_enabled")

    @property
    def initial_temperature(self) -> float | None:
        """Temperature of the whole model before the first step (°C), or None.

        An FEA study keeps it in the solver settings, which the solver page
        edits.
        """
        if self._initial_temperature_in_solver():
            if not bool(self.solver.get_property("initial_temperature_enabled")):
                return None
            try:
                return float(self.solver.get_property("initial_temperature_c"))
            except (TypeError, ValueError):
                return None
        return self._initial_temperature

    @initial_temperature.setter
    def initial_temperature(self, value: float | None) -> None:
        if self._initial_temperature_in_solver():
            self.solver.set_property("initial_temperature_enabled", value is not None, push_undo=False)
            if value is not None:
                self.solver.set_property("initial_temperature_c", float(value), push_undo=False)
        else:
            self._initial_temperature = None if value is None else float(value)

    def add_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Append a step and make the analysis a Multi-Step one."""
        base = str(step.get("name") or step.get("step_type") or "Step")
        unique = self.unique_name(base, (s.get("name", "") for s in self.steps))
        entry = {**step, "name": unique}
        self.steps = [*self.steps, entry]
        return entry

    def add_support(self, name: str = "", support_type: str = "Fixed") -> SupportSettings:
        """Create, append, and return a ``SupportSettings`` of *support_type*."""
        sup = SupportSettings(name or support_type, {"support_type": support_type})
        if not name:
            sup.set_name(self.unique_name(sup.default_name(support_type), (s.name() for s in self.supports)))
        else:
            sup.set_name(self.unique_name(name, (s.name() for s in self.supports)))
        if self.parts:
            sup.selection.set_property("part", self.parts[0].name)
        self.supports.append(sup)
        return sup

    def add_load(self, name: str = "", load_type: str = "Force") -> LoadSettings:
        """Create, append, and return a ``LoadSettings`` of *load_type*."""
        ld = LoadSettings(name or load_type, {"load_type": load_type})
        if not name:
            ld.set_name(self.unique_name(ld.default_name(load_type), (l.name() for l in self.loads)))
        else:
            ld.set_name(self.unique_name(name, (l.name() for l in self.loads)))
        if self.parts:
            ld.selection.set_property("part", self.parts[0].name)
        self.loads.append(ld)
        return ld

    # -- what this study type uses ----------------------------------------
    @property
    def title(self) -> str:
        return STUDY_KINDS[self.kind]

    @property
    def uses_mesh(self) -> bool:
        return self.kind in {"fea", "crash", "shape_opt", "size_opt"}

    @property
    def uses_material(self) -> bool:
        return self.kind != "lattice"

    def fea_is_nonlinear(self) -> bool:
        """A static FEA with large deflection, hyperelasticity, or plastic material."""
        if self.kind not in {"fea", "shape_opt", "size_opt"} or getattr(self.solver, "is_modal", False):
            return False
        return bool(self.solver.get_property("large_deflection")) or any(
            part.material.get_property("plasticity") in {"Bilinear Isotropic Hardening", "Tabular Plasticity"}
            or part.material.get_property("elasticity_model") == "Hyperelastic"
            for part in self.parts
        )

    @property
    def uses_supports(self) -> bool:
        return self.kind in {"fea", "crash", "topopt", "shape_opt", "size_opt"}

    @property
    def uses_loads(self) -> bool:
        return self.kind in {"fea", "topopt", "shape_opt", "size_opt"}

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
        elif self.kind in {"fea", "shape_opt", "size_opt"}:
            # Populate reference ductile yield strength (250 MPa) so Safety Factor
            # works out of the box on newly added FEA and shape/size parts.
            part.material.set_property("preset", "Steel (Structural)", push_undo=False)
        part.geometry.set_name(name)
        self.parts.append(part)
        self.set_project_dir(self.project_dir)
        return part

    def multibody_remap_specs(self, part: Part) -> list[dict[str, Any]]:
        """Return pure-Python selection descriptors targeting *part* for worker remapping."""
        if part not in self.parts:
            return []
        old_name = part.name
        insert_at = self.parts.index(part)
        specs: list[dict[str, Any]] = []
        if part.refinement.picked_indices() and str(part.refinement.get_property("selector_type") or "Picked") == "Picked":
            specs.append({"kind": "refinement", "index": 0, "selection": part.refinement.values()})
        for idx, ctrl in enumerate(self.mesh_controls):
            if (ctrl.part or old_name) == old_name and str(ctrl.selection.get_property("selector_type") or "Picked") == "Picked":
                specs.append({"kind": "control", "index": idx, "selection": ctrl.selection.values()})
        for idx, scope in enumerate(self.selection_sets.values()):
            if scope.get_property("part") == old_name and not scope.is_condition():
                specs.append({"kind": "selection_set", "index": idx, "selection": scope.values()})
        for kind, items in (("support", self.supports), ("load", self.loads)):
            for idx, item in enumerate(items):
                sel = item.selection
                target = str(sel.get_property("part") or "")
                if target != old_name and not (target == "" and insert_at == 0):
                    continue
                if not getattr(item, "needs_selection", lambda: True)() or sel.is_condition():
                    continue
                specs.append({"kind": kind, "index": idx, "selection": sel.values()})
        return specs

    def apply_multibody_split(
        self,
        part: Part,
        solid_count: int,
        *,
        body_names: list[str] | None = None,
        remapped: dict[tuple[str, int], dict[int, list[int]]] | None = None,
    ) -> list[Part]:
        """Apply a multi-solid split using precomputed names and remapped indices (no OCCT)."""
        if self.single_part or part not in self.parts or solid_count <= 1:
            return []
        if part.geometry.source != "CAD File":
            return []
        raw_idx = part.geometry.get_property("solid_index")
        if int(-1 if raw_idx is None else raw_idx) >= 0:
            return []

        resolved = part.geometry.resolved_path()
        names = (
            list(body_names)
            if body_names and len(body_names) == solid_count
            else (
                cad_solid_names(resolved, solid_count)
                if resolved is not None
                else [f"{part.name} - Body {idx + 1}" for idx in range(solid_count)]
            )
        )
        remap_map = remapped or {}
        old_name = part.name
        insert_at = self.parts.index(part)
        geom_values = part.geometry.values()
        mat_values = part.material.values()
        sec_values = part.section.values()

        first_name = self.unique_name(names[0], (p.name for p in self.parts if p is not part))
        part.name = first_name
        part.geometry.set_name(first_name)
        part.geometry.set_property("solid_index", 0, push_undo=False)

        created: list[Part] = [part]
        for index in range(1, solid_count):
            new_part = self.add_part(names[index])
            self.parts.remove(new_part)
            self.parts.insert(insert_at + index, new_part)
            new_geom = dict(geom_values)
            new_geom["solid_index"] = index
            new_part.geometry.update(new_geom)
            new_part.material.update(mat_values)
            new_part.section.update(sec_values)
            new_part.geometry.set_name(new_part.name)
            new_part.refinement.set_property("part", new_part.name)
            created.append(new_part)

        part.refinement.set_property("part", created[0].name)
        if part.refinement.picked_indices() and str(part.refinement.get_property("selector_type") or "Picked") == "Picked":
            ref_groups = remap_map.get(("refinement", 0), {})
            part.refinement.set_picked_entities(ref_groups.get(0, []))
            for solid_i, new_indices in ref_groups.items():
                if 0 < solid_i < len(created):
                    created[solid_i].refinement.set_picked_entities(new_indices)

        new_controls: list[MeshControl] = []
        for idx, ctrl in enumerate(self.mesh_controls):
            if (ctrl.part or old_name) != old_name:
                new_controls.append(ctrl)
                continue
            groups = remap_map.get(("control", idx), {})
            if groups and str(ctrl.selection.get_property("selector_type") or "Picked") == "Picked":
                for pos, (solid_i, new_indices) in enumerate(sorted(groups.items())):
                    target_name = created[solid_i].name
                    clone_sel = ctrl.selection.copy()
                    clone_sel.set_property("part", target_name)
                    clone_sel.set_picked_entities(new_indices)
                    cname = ctrl.name if pos == 0 else self.unique_name(
                        ctrl.name, (c.name for c in new_controls)
                    )
                    new_controls.append(MeshControl(cname, target_name, ctrl.size_mm, clone_sel))
                continue
            ctrl.part = created[0].name
            ctrl.selection.set_property("part", created[0].name)
            new_controls.append(ctrl)
        self.mesh_controls = new_controls
        for idx, scope in enumerate(self.selection_sets.values()):
            if scope.get_property("part") != old_name:
                continue
            groups = remap_map.get(("selection_set", idx), {})
            if len(groups) == 1:
                solid_idx, indices = next(iter(groups.items()))
                scope.set_property("part", created[solid_idx].name)
                if scope.get_property("selector_type") in {"Picked", "Index"}:
                    scope.set_property("selector_type", "Picked")
                    scope.set_picked_entities(indices)
            else:
                scope.set_property("part", created[0].name)
                scope.set_property("selector_type", "Picked")
                scope.set_picked_entities([])

        def _remap_list(items: list[Any], kind: str) -> list[Any]:
            is_load = kind == "load"
            remapped_items: list[Any] = []
            existing_names = {item.name() for item in items}
            for idx, item in enumerate(items):
                sel = item.selection
                target_part = str(sel.get_property("part") or "")
                if target_part != old_name and not (target_part == "" and insert_at == 0):
                    remapped_items.append(item)
                    continue
                if not getattr(item, "needs_selection", lambda: True)() or sel.is_condition():
                    sel.set_property("part", created[0].name)
                    remapped_items.append(item)
                    continue
                method = str(sel.get_property("selector_type") or "Picked")
                groups = remap_map.get((kind, idx), {})
                if not groups:
                    sel.set_property("part", created[0].name)
                    if method == "Picked":
                        sel.set_picked_entities([])
                    remapped_items.append(item)
                    continue
                for pos, (solid_i, new_indices) in enumerate(sorted(groups.items())):
                    target_name = created[solid_i].name
                    if pos == 0:
                        target_item = item
                    else:
                        target_item = item.copy()
                        new_name = self.unique_name(item.name(), existing_names)
                        existing_names.add(new_name)
                        target_item.set_name(new_name)
                        if is_load:
                            for case in self.load_cases:
                                if item.name() in case.loads and new_name not in case.loads:
                                    case.loads.append(new_name)
                                    if item.name() in case.factors:
                                        case.factors[new_name] = case.factors[item.name()]
                    target_item.selection.set_property("part", target_name)
                    if method == "Picked":
                        target_item.selection.set_picked_entities(new_indices)
                    elif method == "Index" and new_indices:
                        target_item.selection.set_property("face_index", int(new_indices[0]))
                    remapped_items.append(target_item)
            return remapped_items

        self.supports = _remap_list(self.supports, "support")
        self.loads = _remap_list(self.loads, "load")
        if self.impact is not None:
            imp_part = str(self.impact.selection.get_property("part") or "")
            if imp_part == old_name or (imp_part == "" and insert_at == 0):
                self.impact.selection.set_property("part", created[0].name)
        if callable(getattr(self.solver, "rename_contact_part", None)):
            self.solver.rename_contact_part(old_name, created[0].name)
        self.set_project_dir(self.project_dir)
        return created

    def split_multibody_part(
        self,
        part: Part,
        shape: Any,
        *,
        body_names: list[str] | None = None,
    ) -> list[Part]:
        """Split a multi-solid CAD *part* into one Part per solid body."""
        solids = cad_solids(shape)
        if len(solids) <= 1:
            return []
        specs = self.multibody_remap_specs(part)
        remapped = compute_multibody_remap(shape, specs) if specs else {}
        return self.apply_multibody_split(
            part,
            len(solids),
            body_names=body_names,
            remapped=remapped,
        )

    def enabled_supports(self) -> list[SupportSettings]:
        return [support for support in self.supports if support.is_enabled()]

    def enabled_loads(self) -> list[LoadSettings]:
        return [load for load in self.loads if load.is_enabled()]

    def conditions(self) -> list[SettingsBlock]:
        items: list[SettingsBlock] = [*self.supports, *self.loads]
        if self.impact is not None:
            items.append(self.impact)
        return items

    def selections(self) -> list[SelectionSettings]:
        return [
            *(condition.selection for condition in self.conditions()),
            *(control.selection for control in self.mesh_controls),
            *(part.refinement for part in self.parts),
            *self.selection_sets.values(),
        ]

    def blocks(self) -> list[SettingsBlock]:
        items: list[SettingsBlock] = [self.mesh, self.solver]
        for part in self.parts:
            items.extend((part.geometry, part.material, part.refinement))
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

    def load_case_list(self) -> list[LoadCase]:
        """Defined load cases, or one case with every active (unsuppressed) load."""
        if self.kind not in {"fea", "topopt", "shape_opt", "size_opt"} or not self.load_cases:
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
            for part_name, scope_name in zip(names, pair.get("selection_sets") or []):
                if not scope_name or pair_type == "None":
                    continue
                scope = self.selection_sets.get(scope_name)
                if (scope is None or scope.get_property("part") != part_name
                        or scope.get_property("entity_type") != "Face" or scope.is_condition()
                        or (scope.get_property("selector_type") == "Picked" and not scope.picked_indices())):
                    issues.append(f"{label}: review face selection set {scope_name!r} for {part_name}.")
            if pair_type == "Frictional":
                try:
                    mu = float(pair.get("friction", 0.0))
                except (TypeError, ValueError):
                    issues.append(f"{label}: the friction coefficient must be numeric.")
                    continue
                if not _math.isfinite(mu) or mu < 0.0:
                    issues.append(f"{label}: the friction coefficient cannot be negative.")
        return types

    @staticmethod
    def _positive(value) -> bool:
        """Whether a setting is a number above zero; text that is no number is reported elsewhere."""
        try:
            return 0.0 < float(value or 0.0) < float("inf")
        except (TypeError, ValueError):
            return False

    def _has_frictional_contact(self, solver, conn_mode: str) -> bool:
        return (conn_mode == "Frictional Contact" and self._positive(solver.get_property("contact_friction"))) or any(
            pair.get("type") == "Frictional" and self._positive(pair.get("friction"))
            for pair in solver.get_property("contact_pairs") or [] if isinstance(pair, dict)
        )

    def _slip_wear_issues(self, conn_mode: str) -> list[str]:
        """What the Archard wear of a Slip Wear analysis cannot do without."""
        issues = [
            f"Solver: {label} must be above zero."
            for name, label in (
                ("slip_wear_cycles", "the number of wear cycles"),
                ("slip_wear_coeff", "the Archard wear coefficient"),
                ("slip_wear_hardness", "the surface hardness"),
                ("slip_wear_scale", "the wear depth scale"),
            )
            if not self._positive(self.solver.get_property(name))
        ]
        if not self._has_frictional_contact(self.solver, conn_mode):
            issues.append(
                "Connections: Slip Wear needs frictional contact with a coefficient above zero. "
                "Without friction CalculiX reports no slip."
            )
        return issues

    def _contact_option_issues(self, conn_mode: str) -> list[str]:
        """Contact settings CalculiX rejects or cannot solve together."""
        from pylcss.cae.solver_backends.base import SolverBackendError

        solver = self.solver.fea_solver_proxy() if self.kind in SHAPE_SIZE_KINDS else self.solver

        friction = self._has_frictional_contact(solver, conn_mode)
        try:
            return [f"Connections: {text}" for text in solver.contact_options().problems(friction=friction)]
        except StudyError as exc:
            return [str(exc)]
        except SolverBackendError as exc:
            return [f"Connections: {exc}"]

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

    def _multi_step_issues(self, supports: list[Any], loads: list[Any]) -> list[str]:
        """Steps of a Multi-Step analysis and the Target steps that name them."""
        from math import isfinite as _math_isfinite

        from pylcss.cae.solver_backends.calculix_study_compiler import parse_step_targets

        steps = self.steps
        if not steps:
            return ["Solver: a Multi-Step analysis needs at least one step (Solver > Steps)."]
        issues: list[str] = []
        names: list[str] = []
        for index, step in enumerate(steps, start=1):
            name = str(step.get("name") or "").strip()
            if not name:
                issues.append(f"Solver: step {index} has no name.")
            elif name.casefold() in {n.casefold() for n in names}:
                issues.append(f"Solver: two steps are named {name!r}.")
            names.append(name)
            try:
                period = float(step.get("time_period", 1.0))
            except (TypeError, ValueError):
                period = float("nan")
            if not _math_isfinite(period) or period <= 0.0:
                issues.append(f"Solver: the time period of step {name or index} must be greater than zero.")
        known = {n.casefold() for n in names}
        for item in [*supports, *loads]:
            if not item.has_property("step_name"):
                continue
            unknown = [t for t in parse_step_targets(item.get_property("step_name")) if t.casefold() not in known]
            if unknown:
                issues.append(
                    f"{item.name()}: Target step {', '.join(repr(t) for t in unknown)} is not a step "
                    f"of the analysis ({', '.join(names)})."
                )
        return issues

    def issues(self) -> list[str]:
        """Missing inputs that keep the study from running."""
        import math as _math

        issues = []
        if str(self.unit_system or "mm-t-s-MPa-N") != "mm-t-s-MPa-N":
            # No input is converted: a value entered in another system would
            # be solved as if it were in mm, t, s, MPa and N.
            issues.append(
                f"Unit system {self.unit_system!r} is not supported: every value is read in "
                "mm, t, s, MPa and N. Enter the values in these units and set the unit system "
                "to 'mm-t-s-MPa-N'."
            )
        initial_temperature = getattr(self.solver, "initial_temperature", None)
        if callable(initial_temperature):
            try:
                initial_temperature()
            except StudyError as exc:
                issues.append(str(exc))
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
        mesh_type = self.mesh.get_property("mesh_type")
        sectional = self.kind == "fea" and mesh_type in SECTION_MESH_TYPES
        if mesh_type in SECTION_MESH_TYPES and self.kind in SHAPE_SIZE_KINDS:
            issues.append("Mesh: Shape and Size Optimization require tetrahedral elements.")
        if sectional:
            from .settings import require_number

            is_beam_like = mesh_type in {"Beam", "Beam2", "Truss"}
            is_shell_like = mesh_type in {"Shell", "Shell2"}
            if len(self.parts) > 1:
                issues.append("Mesh: shell and beam FEA use one part per study.")
            for part in self.parts:
                try:
                    if is_beam_like:
                        part.beam_section.section_payload(truss=(mesh_type == "Truss"))
                    else:
                        require_number(part.section.get_property("shell_thickness"), "Shell thickness", minimum=0.0)
                except StudyError as exc:
                    issues.append(f"{part.name}: {exc}")
            if is_beam_like and self.mesh_controls:
                issues.append("Mesh: remove local face sizing controls for a beam/truss mesh.")
            for support in active_supports:
                if (support.type_name() not in {"Fixed", "Pinned", "Displacement", "Symmetry X", "Symmetry Y", "Symmetry Z"}
                        or support.get_property("vector_frame") == "Rotated Cartesian"):
                    issues.append(f"{support.name()}: use Fixed, Pinned, Symmetry or global Displacement for shells and beams.")
            allowed = {"Force", "Gravity", "Moment"}
            if is_shell_like:
                allowed.update({"Pressure", "Shell Edge Load"})
            for load in active_loads:
                if load.load_type not in allowed:
                    issues.append(f"{load.name()}: this load is unavailable for {mesh_type.lower()} elements.")
                if load.load_type == "Moment" and load.get_property("moment_behavior") == "Rigid":
                    issues.append(f"{load.name()}: use a deformable moment for shells and beams.")
        if self.kind in {"fea", "topopt", "shape_opt", "size_opt"}:
            for part in self.parts:
                if part.geometry.is_mesh_source() and not (
                    (sectional and mesh_type == "Shell" and part.geometry.source == "Shell Mesh (NPZ)")
                    or (self.kind == "fea" and part.geometry.source == "FEA Mesh File")
                ):
                    issues.append(
                        f"{part.name}: {self.title} requires solid CAD geometry (use Box, Cylinder, "
                        "CadQuery Script, CAD File or FreeCAD Part)."
                    )
        analysis_type = str(self.solver.get_property("analysis_type") or "Static Structural") if self.kind == "fea" else ""
        modal_like = modal or analysis_type == "Complex Frequency"
        thermal_only = analysis_type == "Heat Transfer"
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
        multi_step = analysis_type == "Multi-Step" and bool(self.steps)
        if analysis_type == "Multi-Step":
            issues.extend(self._multi_step_issues(active_supports, active_loads))
        # Free-free modal / complex frequency / pure heat transfer with convection/radiation can run without mechanical supports.
        if self.uses_supports and not active_supports and self.kind != "crash" and not modal_like and not thermal_only and not multi_step:
            issues.append("Add a support.")
        has_nonzero_disp = self._has_nonzero_prescribed_displacement()
        has_thermal_bc = any(s.type_name() == "Fixed Temperature" for s in active_supports)
        has_submodel_bc = any(s.type_name() == "Submodel" for s in active_supports)
        has_init_vel = bool(getattr(self, "initial_velocities", None))
        if (
            self.uses_loads
            and not active_loads
            and not modal_like
            and not has_nonzero_disp
            and not (
                has_thermal_bc
                and analysis_type in {"Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical"}
            )
            and not has_submodel_bc
            and not (analysis_type == "Dynamic" and has_init_vel)
            and not multi_step
        ):
            if self.kind == "topopt":
                if case_load_names is None:
                    issues.append("Add a load.")
            else:
                issues.append("Add a load or a non-zero prescribed displacement.")
        if self.kind in {"fea", "shape_opt", "size_opt"}:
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
                    if load.load_type in FACE_ONLY_LOAD_TYPES and not (sectional and load.load_type == "Moment"):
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
                for load in active_loads:
                    if load.load_type == "Moment" and load.get_property("moment_behavior") == "Rigid":
                        issues.append(f"{load.name()}: a rigid moment works in single-part studies.")
            if self.kind == "fea":
                from .solvers import FEA_ANALYSIS_TYPES

                if str(self.solver.get_property("analysis_type") or "") not in FEA_ANALYSIS_TYPES:
                    issues.append("Solver: choose Static Structural or Modal as the analysis type.")
            conn_mode = str(self.solver.get_property("assembly_connection") or "Automatic Bonded")
            if self.kind == "fea" and self.solver.get_property("analysis_type") == "Slip Wear":
                issues.extend(self._slip_wear_issues(conn_mode))
            pair_types = set()
            if len(self.parts) > 1 and not modal:
                pair_types = self._contact_pair_types(issues)
            uses_contact = len(self.parts) > 1 and (
                conn_mode in {"Frictionless Contact", "Frictional Contact"}
                or bool(pair_types & {"Frictionless", "Frictional"})
            )
            if (self.kind in SHAPE_SIZE_KINDS and self.solver.get_property("objective") == "Minimize Compliance"
                    and (self.fea_is_nonlinear() or uses_contact)):
                issues.append("Optimization: Minimize Compliance requires a linear analysis.")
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
                issues.extend(self._contact_option_issues(conn_mode))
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
            if not needs:
                continue
            owner = selection.get_property("part")
            if (owner or len(self.parts) > 1) and not any(part.name == owner for part in self.parts):
                issues.append(f"{condition.name()}: choose a part for this selection.")
                continue
            if selection.is_condition():
                continue
            method = str(selection.get_property("selector_type") or "Picked")
            if method == "Picked" and not selection.picked_indices():
                entity = str(selection.get_property("entity_type") or "Face").lower()
                issues.append(f"{condition.name()}: pick the {entity}s in the viewer.")
        known_loads = {load.name() for load in self.loads}
        enabled_load_names = {load.name() for load in active_loads}
        if self.kind in {"fea", "topopt", "shape_opt", "size_opt"} and not modal and self.load_cases:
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
        if self.kind in SHAPE_SIZE_KINDS and self.solver is not None:
            from .shape_responses import validate_response_limits

            try:
                validate_response_limits(self, self.solver.get_property("response_limits") or [])
            except StudyError as exc:
                issues.append(f"Optimization: {exc}")
            enabled_vars = self.solver.enabled_variables()
            if not enabled_vars:
                issues.append(
                    "Optimization: add and enable at least one design variable (or click Suggest)."
                )
            else:
                part_names = {p.name for p in self.parts}
                for var in enabled_vars:
                    lo = var.get("min", 0.0)
                    hi = var.get("max", 0.0)
                    if not (_math.isfinite(lo) and _math.isfinite(hi)) or lo >= hi:
                        issues.append(
                            f"Optimization: variable {var['name']!r} requires Min < Max."
                        )
                    vpart = str(var.get("part") or "")
                    if vpart and vpart not in part_names:
                        issues.append(
                            f"Optimization: variable {var['name']!r} references unknown part {vpart!r}."
                        )
                    if var.get("kind") == "cad_param" and not str(var.get("parameter") or "").strip():
                        issues.append(
                            f"Optimization: CAD variable {var['name']!r} needs a parameter name."
                        )
            try:
                budget_val = int(self.solver.get_property("budget") or 0)
            except (TypeError, ValueError):
                budget_val = 0
            if budget_val < 2:
                issues.append("Optimization: Evaluation budget must be at least 2.")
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
        if self.selection_sets:
            data["selection_sets"] = {
                name: selection.to_dict()["settings"] for name, selection in self.selection_sets.items()
            }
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
        if self.model_space and self.model_space != "3D":
            data["model_space"] = self.model_space
        if self.unit_system and self.unit_system != "mm-t-s-MPa-N":
            data["unit_system"] = self.unit_system
        for attr in (
            "coordinate_systems",
            "reference_points",
            "amplitudes",
            "constraints",
            "steps",
            "initial_velocities",
            "keyword_edits",
            "section_prints",
            "history_outputs",
            "derived_fields",
            "derived_histories",
        ):
            if attr == "steps" and self._steps_backed_by_solver():
                continue  # saved with the solver settings as analysis_steps
            val = getattr(self, attr, None)
            if val:
                data[attr] = list(val)
        if self.initial_temperature is not None and not self._initial_temperature_in_solver():
            data["initial_temperature"] = float(self.initial_temperature)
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
        for name, settings in (data.get("selection_sets") or {}).items():
            selection = SelectionSettings(str(name))
            selection.update(settings)
            study.selection_sets[str(name)] = selection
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
        migrate = getattr(study.solver, "migrate_saved_settings", None)
        if callable(migrate):
            study.load_notes.extend(migrate(dict(data.get("solver") or {})) or [])
        study.model_space = str(data.get("model_space") or "3D")
        study.unit_system = str(data.get("unit_system") or "mm-t-s-MPa-N")
        for attr in (
            "coordinate_systems",
            "reference_points",
            "amplitudes",
            "constraints",
            "steps",
            "initial_velocities",
            "keyword_edits",
            "section_prints",
            "history_outputs",
            "derived_fields",
            "derived_histories",
        ):
            raw = data.get(attr)
            if isinstance(raw, list):
                setattr(study, attr, [dict(item) if isinstance(item, dict) else item for item in raw])
        if data.get("initial_temperature") is not None:
            study.initial_temperature = float(data["initial_temperature"])
        study.set_project_dir(project_dir)
        return study

    def save(self, path: str | Path, *, result: StudyResult | None = None, active_case: str | None = None) -> Path:
        target = Path(path)
        if target.suffix.lower() != STUDY_SUFFIX:
            target = target.with_suffix(STUDY_SUFFIX)
        data = self.to_dict()
        if result is not None:
            from .result_storage import encode_result

            if result.kind != self.kind:
                raise StudyError("The result belongs to a different study type.")
            data["result"] = encode_result(result, active_case)
        temporary = target.with_name(target.name + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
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
