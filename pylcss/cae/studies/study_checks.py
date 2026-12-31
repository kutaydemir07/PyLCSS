# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What keeps a study from running, as sentences that name what to change."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from typing import Any

from .acting_conditions import entities_for, misfit_issues
from .cad_selection import plural
from .coordinate_systems import coordinate_system_issues
from .elasticity import isotropic_constants
from .crash_checks import crash_issues
from .fea_checks import (
    contact_analysis_issues,
    contact_option_issues,
    contact_pair_issues,
    is_positive,
    section_issues,
    solver_issues,
)
from .geometry import sources_for
from .plane_model import plane_issues
from .settings import StudyError
from .solvers import THERMAL_ANALYSES
from .study_items import DESIGN_SPACE
from .time_curves import time_curve_issues
from .topology_checks import topology_issues

_SHAPE_SIZE_KINDS = frozenset({"shape_opt", "size_opt"})
_FEA_KINDS = frozenset({"fea", *_SHAPE_SIZE_KINDS})


class StudyCheck:
    """Goes through a study. Only the supports and loads that act count."""

    def __init__(self, study: Any) -> None:
        self.study = study
        self.kind = study.kind
        self.solver = study.solver
        self.supports = study.acting_supports()
        self.loads = study.acting_loads()
        in_cases = study.topology_case_load_names()
        if in_cases is not None:
            self.loads = [load for load in self.loads if load.name() in in_cases]
        self.analysis = str(self.solver.get_property("analysis_type") or "") if self.kind == "fea" else ""
        self.modal = self.kind == "fea" and bool(self.solver.is_modal)

    def issues(self) -> list[str]:
        checks = [self._parts(), self._geometry(), self._materials()]
        if self.kind in {*_FEA_KINDS, "topopt", "generative"}:
            checks += [misfit_issues(self.study)]
        if self.kind == "fea":
            checks += [solver_issues(self.study, self.supports, self.loads)]
        checks += [self._missing_supports_and_loads()]
        if self.kind in _FEA_KINDS:
            checks += [self._mesh_controls(), self._face_conditions(), self._contacts()]
        if self.kind in {"topopt", "generative"}:
            checks += [topology_issues(self.study, self.supports, self.loads)]
        if self.kind == "generative" and self.study.parts:
            from .generative_design.plan import plan_issues

            checks += [plan_issues(self.study)]
        if self.kind == "crash":
            checks += [crash_issues(self.study, self.supports)]
        checks += [self._selections()]
        checks += [filter(None, (condition.value_issue() for condition in (*self.supports, *self.loads)))]
        if self.study.loads_act:
            checks += [self._load_cases()]
        if self.kind in _SHAPE_SIZE_KINDS:
            from .shape_optimization import setup_issues

            checks += [setup_issues(self.study)]
        return [issue for check in checks for issue in check]

    # -- parts -------------------------------------------------------------------------
    def _parts(self) -> Iterator[str]:
        if not self.study.parts:
            yield "Add a part."
        if self.study.single_part and len(self.study.parts) > 1:
            yield ("Select exactly one source part for lattice infill." if self.kind == "lattice"
                   else "Mesh: a 2D model has one part." if self.study.is_plane
                   else f"A {self.study.title} study has exactly one part.")

    def _geometry(self) -> Iterator[str]:
        if self.study.has_sections:
            yield from section_issues(self.study, self.supports, self.loads)
        if self.study.is_plane:
            yield from plane_issues(self.study, self.supports, self.loads)
        yield from coordinate_system_issues(self.study, self.supports, self.loads)
        yield from time_curve_issues(self.study, [*self.supports, *self.loads])
        usable = sources_for(self.study)
        for part in self.study.parts:
            if part.geometry.source not in usable:
                elements = self.study.mesh.get_property("mesh_type")
                need = ("a 2D model needs a flat face in the XY plane" if self.study.is_plane
                        else "shells need a face or a thin body" if self.study.has_sections and elements == "Shell"
                        else "beam and truss elements need a centerline" if self.study.has_sections
                        else "this study needs a solid body")
                yield f"{part.name}: {need}. Change the source of its geometry."

    def _materials(self) -> Iterator[str]:
        """The rules that the run would apply only after the first part is meshed."""
        # An obstacle has no material, and a preserved body gets that of the design space.
        for part in (part for part in self.study.parts if self.study.uses_material and part.role == DESIGN_SPACE):
            try:
                if self.kind == "crash":
                    isotropic_constants(part.material), part.material.density()
                else:
                    part.material.structural_payload()
            except (StudyError, TypeError, ValueError) as exc:
                yield f"{part.name}: {exc}"

    # -- supports and loads ------------------------------------------------------------
    def _missing_supports_and_loads(self) -> Iterator[str]:
        study = self.study
        if self.analysis == "Multi-Step" and study.steps:
            return  # every step names its own
        # A free body can vibrate, and convection or radiation can hold a temperature.
        is_free = self.modal or self.analysis in {"Complex Frequency", "Heat Transfer"}
        if study.uses_supports and not self.supports and self.kind != "crash" and not is_free:
            yield "Add a support."
        kinds = {support.type_name() for support in self.supports}
        needs_load = not (
            self.modal or self.analysis == "Complex Frequency" or study.has_prescribed_motion() or "Submodel" in kinds
            or ("Fixed Temperature" in kinds and self.analysis in THERMAL_ANALYSES))
        if study.uses_loads and not self.loads and needs_load:
            if self.kind not in {"topopt", "generative"}:
                yield "Add a load or a non-zero prescribed displacement."
            elif not study.load_cases:
                yield "Add a load."

    def _face_conditions(self) -> Iterator[str]:
        """Supports and loads that act on faces only."""
        conditions = [condition for condition in (*self.supports, *self.loads)
                      if entities_for(self.study, condition) == ("Face",)]
        for condition in conditions:
            kind, entity = condition.type_name(), condition.selection.entity()
            if condition.selection.is_condition():
                yield f"{condition.name()}: {kind} must be applied to CAD faces, not a Mesh Condition."
            elif entity != "Face":
                yield f"{condition.name()}: {kind} must be applied to CAD faces (currently {entity})."
        if len(self.study.parts) > 1:
            for load in self.loads:
                if load.load_type == "Moment" and load.get_property("moment_behavior") == "Rigid":
                    yield f"{load.name()}: a rigid moment works in single-part studies."

    def _contacts(self) -> Iterator[str]:
        if len(self.study.parts) > 1:
            yield from contact_pair_issues(self.study)
        if self.study.uses_contact():
            yield from contact_option_issues(self.study.fea_solver)
            yield from contact_analysis_issues(self.study.fea_solver)

    def _selections(self) -> Iterator[str]:
        conditions = [*self.supports, *self.loads]
        if self.study.impact is not None:
            conditions.append(self.study.impact)
        names = {part.name for part in self.study.parts}
        for condition in conditions:
            if not condition.needs_selection():
                continue
            selection = condition.selection
            owner = selection.get_property("part")
            if owner not in names and (owner or len(names) > 1):
                yield (f"{condition.name()}: choose a body for this selection." if self.kind == "generative"
                       else f"{condition.name()}: choose a part for this selection.")
            elif selection.lacks_picks():
                yield f"{condition.name()}: pick the {plural(selection.entity())} in the viewer."

    # -- mesh --------------------------------------------------------------------------
    def _mesh_controls(self) -> Iterator[str]:
        study = self.study
        names = {part.name for part in study.parts}
        size = study.mesh.get_property("element_size")
        for control in study.mesh_controls:
            if control.part and control.part not in names:
                yield f"Mesh, {control.name}: unknown part {control.part!r}."
            if not is_positive(control.size_mm):
                yield f"Mesh, {control.name}: enter a size greater than zero."
            elif is_positive(size) and control.size_mm >= float(size):
                yield (f"Mesh, {control.name}: size ({control.size_mm:g} mm) must be smaller than "
                       f"global element size ({float(size):g} mm).")
            if control.selection.is_condition():
                yield f"Mesh, {control.name}: a face size needs CAD faces, not a mesh condition."
            elif control.selection.entity() != "Face":
                yield f"Mesh, {control.name}: a face size needs CAD faces."
            elif control.selection.lacks_picks():
                yield f"Mesh, {control.name}: pick the faces in the viewer."

    # -- load cases --------------------------------------------------------------------
    def _load_cases(self) -> Iterator[str]:
        cases = self.study.load_cases
        names = Counter(case.name.strip().casefold() for case in cases)
        if "" in names or any(count > 1 for count in names.values()):
            yield ("Every load case of the topology optimization needs its own name." if self.kind == "topopt"
                   else "Every load case needs its own name.")
        defined = {load.name() for load in self.study.loads}
        active = {load.name() for load in self.loads}
        moves = self.study.has_prescribed_motion()
        for case in cases:
            if self.kind in {"topopt", "generative"} and not is_positive(case.weight):
                yield f"Load case {case.name}: enter an objective weight greater than zero."
            unknown = [name for name in case.loads if name not in defined]
            unreadable = [name for name in case.loads if not math.isfinite(case.factors.get(name, 1.0))]
            if unknown:
                yield f"Load case {case.name}: unknown loads {', '.join(unknown)}."
            elif not case.loads and not moves:
                yield f"Load case {case.name}: select at least one load."
            elif unreadable:
                yield f"Load case {case.name}: enter a number as the scale factor of {', '.join(unreadable)}."
            elif not moves and not any(name in active and case.applies(name) for name in case.loads):
                yield f"Load case {case.name}: select at least one active (unsuppressed, non-zero) load."


def missing_solver(kind: str) -> str | None:
    """Say which solver program a study of this *kind* would miss."""
    where = "Set it under Solver programs in the main menu."
    if kind in _FEA_KINDS or kind == "generative":
        from pylcss.cae.solver_backends.calculix import resolve_calculix_executable

        return None if resolve_calculix_executable(None) else f"CalculiX executable not found. {where}"
    if kind == "crash":
        from pylcss.cae.solver_backends.opencourant_runtime import resolve_opencourant_executables

        programs = zip(("Starter", "Engine"), resolve_opencourant_executables(None, None))
        names = [name for name, path in programs if path is None]
        return f"OpenCourant {' and '.join(names)} not found. {where}" if names else None
    return None
