# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The list of designs that a study calculates: every material with every method and every allowed mass."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..fem_helpers import MATERIAL_DATABASE
from ..materials import MaterialSettings
from ..settings import StudyError, require_number
from .bodies import body_issues, design_part
from .cost import cost_issues
from .methods import MethodChoice, method_choices
from .settings import GOALS, MASS_UNITS, MOST_PARALLEL_DESIGNS, SHARE_OF_SPACE

if TYPE_CHECKING:
    from ..model import Study
    from .settings import GenerativeSettings

ADDITIONAL_MATERIALS = tuple(name for name in MATERIAL_DATABASE if name != "Custom")
MOST_DESIGNS = 200
# Settings that change the list of designs or the way to run it, and not the design itself
_NOT_IN_FINGERPRINT = frozenset({
    "goal", "mass_targets", "mass_unit", "additional_materials", "methods", "build_directions", "overhang_angle",
    "tool_directions", "tool_diameter", "tool_length", "head_diameter", "cutting_axes", "draw_directions",
    "parallel_designs", "estimate_cost", "currency", "material_prices", "method_costs", "visualization",
    "description", "notes"})
# The stiffest design of a given mass does not depend on them; they only judge it.
_LIMITS = frozenset({"validation_yield_safety_factor", "validation_displacement_limit_mm"})


@dataclass(frozen=True)
class Design:
    """One design of the list."""

    material: dict[str, Any]
    choice: MethodChoice
    # The allowed mass in *unit*; None searches the lightest design
    target: float | None = None
    unit: str = SHARE_OF_SPACE

    def share_of(self, volume: float) -> float:
        """The allowed mass as a share of a design space with this *volume* in mm³."""
        if self.unit == SHARE_OF_SPACE:
            return self.target / 100.0
        grams = self.target * (1000.0 if self.unit == "kg" else 1.0)
        return grams / (volume * self.material["rho"] * 1e6)

    def fingerprint(self, study: Study) -> str:
        """Equal for two designs with the same result."""
        data = study.to_dict()
        unused = _NOT_IN_FINGERPRINT if self.target is None else _NOT_IN_FINGERPRINT | _LIMITS
        solver = {name: value for name, value in data["solver"].items() if name not in unused}
        files = [(path.stat().st_mtime_ns, path.stat().st_size) for part in study.parts
                 if part.geometry.get_property("filepath") and (path := part.geometry.resolved_path()) and path.is_file()]
        content = ["cad-fea-v3", solver, files,
                   [data.get(name) for name in ("parts", "supports", "loads", "load_cases", "selection_sets")],
                   self.material, self.choice.method, self.choice.directions, repr(self.choice.manufacturing),
                   self.target, self.unit]
        return hashlib.sha1(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()


def mass_targets(settings: GenerativeSettings) -> list[float]:
    """The allowed masses, in the unit of the study."""
    unit = settings.get_property("mass_unit")
    if unit not in MASS_UNITS:
        raise StudyError("Choose the unit of the allowed mass.")
    text = str(settings.get_property("mass_targets") or "")
    try:
        values = [float(one) for one in re.split(r"[;,\s]+", text.strip()) if one]
    except ValueError:
        values = []
    if not values or not all(math.isfinite(value) and value > 0.0 for value in values):
        raise StudyError("Enter the allowed mass, or several separated by commas.")
    if unit == SHARE_OF_SPACE and max(values) >= 100.0:
        raise StudyError("The allowed share of the design space must be below 100 %.")
    return list(dict.fromkeys(values))


def study_materials(study: Study) -> list[dict[str, Any]]:
    """The material of the design space and the additional presets."""
    main = design_part(study).material.structural_payload()
    if main["elasticity_model"] != "Isotropic":
        raise StudyError("The optimization needs an isotropic material.")
    materials = {main["name"]: main}
    extra = study.solver.get_property("additional_materials") or []
    if not isinstance(extra, (list, tuple)):
        raise StudyError("Select additional materials from the material library.")
    for name in extra:
        if name not in ADDITIONAL_MATERIALS:
            raise StudyError(f"Unknown material {name}.")
        materials.setdefault(name, MaterialSettings(values={"preset": name}).structural_payload())
    return list(materials.values())


def design_list(study: Study) -> list[Design]:
    """All designs of the study, in the order in which they are numbered."""
    settings = study.solver
    if settings.get_property("goal") not in GOALS:
        raise StudyError("Choose Minimize mass or Maximize stiffness.")
    targets = [None] if settings.minimizes_mass else mass_targets(settings)
    unit = settings.get_property("mass_unit")
    choices = list(method_choices(settings))
    materials = study_materials(study)
    count = len(materials) * len(choices) * len(targets)
    if count > MOST_DESIGNS:
        raise StudyError(f"The study has {count} designs. Reduce the number of combinations to {MOST_DESIGNS} or less.")
    return [Design(material, choice, target, unit)
            for material in materials for choice in choices for target in targets]


def plan_issues(study: Study) -> Iterator[str]:
    """What keeps the designs from being calculated."""
    yield from body_issues(study)
    settings = study.solver
    try:
        designs = design_list(study)
        require_number(settings.get_property("validation_yield_safety_factor"), "Yield safety factor", minimum=1.0)
        require_number(settings.get_property("validation_displacement_limit_mm"), "Displacement limit", minimum=0.0)
        workers = require_number(settings.get_property("parallel_designs"), "Parallel designs", minimum=0)
        if not workers.is_integer() or workers > MOST_PARALLEL_DESIGNS:
            raise StudyError(f"Parallel designs must be an integer from 0 to {MOST_PARALLEL_DESIGNS}.")
    except StudyError as exc:
        yield f"Optimization: {exc}"
        return
    symmetry = str(settings.get_property("symmetry_axes") or "None")
    for choice in dict.fromkeys(design.choice.method for design in designs):
        wrong = {axis for design in designs if design.choice.method == choice
                 for axis in design.choice.unsymmetric_axes() if symmetry != "None" and axis in symmetry}
        if wrong:
            axis = sorted(wrong)[0]
            yield (f"Optimization: {choice} along {axis} from one side cannot make a part that is symmetric along {axis}. "
                   "Change the direction or the symmetry.")
    materials = {design.material["name"]: design.material for design in designs}
    if settings.minimizes_mass:
        weak = [name for name, material in materials.items() if not float(material.get("yield_strength") or 0.0) > 0.0]
        if weak:
            yield (f"Optimization: the lightest design needs the yield strength of {', '.join(weak)}. "
                   "Enter it in the material, or maximize the stiffness.")
    for issue in cost_issues(settings, list(materials), list(dict.fromkeys(design.choice.method for design in designs))):
        yield f"Optimization: {issue}"
