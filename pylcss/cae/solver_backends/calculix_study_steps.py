# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The CalculiX steps of each analysis type."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pylcss.cae.solver_backends.acting_loads import acts_in, step_type_of
from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_reactions import BOLT_FORCE_STEP_TYPES, REACTION_STEP_TYPES
from pylcss.cae.solver_backends.calculix_step_cards import (
    StepFragment,
    assemble_step_fragments,
    thermal_reset_keywords,
)
from pylcss.cae.solver_backends.calculix_steps import LARGE_DEFLECTION_STEPS, Step, with_supports_at_rest
from pylcss.cae.solver_backends.calculix_study_loads import LoadCards, load_type
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, shell_plies
from pylcss.cae.solver_backends.calculix_study_supports import SupportCards, is_compression_only

_LOAD_STAGE = "Loads"


class StudySteps:
    """Builds the steps from the solver settings and the cards of the supports and loads."""

    def __init__(
        self, model: DeckModel, supports: SupportCards, loads: LoadCards, settings: Any, *,
        contact: bool = False,
    ) -> None:
        """*contact* is whether parts touch through contact."""
        self._settings, self._supports, self._loads = settings, supports, loads
        self._warnings = model.warnings
        self._analysis = str(settings.get_property("analysis_type") or "Static Structural")
        self._large_deflection = bool(settings.get_property("large_deflection"))
        materials = [part.material for part in model.parts]
        plastic = any(material.get("plastic") for material in materials)
        hyperelastic = any(material.get("elasticity_model") == "Hyperelastic" for material in materials)
        self._iterates = contact or plastic or hyperelastic
        self._shifting = [part.name for part in model.parts if _yield_surface_shifts(part.material)]
        # A GAPUNI gap opens and closes only with NLGEOM. In a linear step CalculiX keeps it closed, so it
        # also pulls. CalculiX turns NLGEOM on for a hyperelastic material by itself.
        self._needs_large_deflection = hyperelastic or bool(self._shifting) or any(
            is_compression_only(fragment.condition) for fragment in supports.fragments)
        self._common = {
            "equation_solver": str(settings.get_property("equation_solver") or "Default"),
            "plastic": plastic,
            "contact": contact,
            "expanded": model.has_sections,
            "ply_stresses": any(part.kind == "shell" and shell_plies(part.mesh) for part in model.parts),
        }

    @property
    def _fragments(self) -> list[StepFragment]:
        return [*self._supports.fragments, *self._loads.fragments]

    def build(self) -> list[Step]:
        """The steps in the order they are solved."""
        if self._analysis == "Multi-Step":
            return self._sequence(list(self._settings.get_property("analysis_steps") or []))
        self._clear_targets()
        if self._analysis == "Modal":
            return self._modal()
        if self._analysis == "Complex Frequency":
            # The spin stiffens the part before the Coriolis forces couple its modes (CalculiX manual, 6.9.3).
            # Each pair of modes splits, so twice as many go in.
            modes = int(self._setting("num_modes"))
            return [
                self._step("Spin", "Static"),
                Step("Modes", "Modal", perturbation=True, num_modes=2 * modes, **self._common),
                Step("Coriolis", "Complex Frequency", perturbation=True, num_modes=modes, **self._common),
            ]
        if self._loads.pretensions:
            return self._bolted()
        if self._analysis == "Slip Wear" and self._loads.fragments:
            return self._pressed_and_moved()
        step = self._step(self._analysis, step_type_of(self._analysis))
        if step.step_type == "Buckling":
            # The stresses and reactions under the whole load come with the buckling factors.
            return [replace(step, name="Load", step_type="Static"), replace(step, reset_loads=True)]
        return [step]

    def _setting(self, name: str) -> Any:
        return self._settings.get_property(name)

    def _clear_targets(self) -> None:
        targeted = [fragment.label for fragment in self._fragments if fragment.targets]
        if targeted:
            self._warnings.append(
                f"Target step ignored for {', '.join(targeted)}: a {self._analysis} analysis has one step, and "
                "every support and load acts in it. Choose Multi-Step to apply them in different steps.")
        for fragment in self._fragments:
            fragment.targets = ()

    # Analyses of several steps ---------------------------------------------------------------

    def _sequence(self, definitions: list[dict[str, Any]]) -> list[Step]:
        if not definitions:
            raise SolverBackendError("The multi-step analysis has no steps. Add them under Solver > Steps.")
        names = [str(row.get("name") or f"Step-{number}") for number, row in enumerate(definitions, start=1)]
        known = [name.casefold() for name in names]
        for name in names:
            if known.count(name.casefold()) > 1:
                raise SolverBackendError(f"Two steps are named {name!r}; give every step its own name.")
        for fragment in self._fragments:
            unknown = [target for target in fragment.targets if target.casefold() not in known]
            if unknown:
                raise SolverBackendError(
                    f"{fragment.label}: Target step {', '.join(map(repr, unknown))} is not a step of this "
                    f"analysis. The steps are {', '.join(names)}.")
        return [
            self._step(
                name, str(row.get("step_type") or "Static"), number=number,
                period=float(row.get("time_period", 1.0)),
                large_deflection=bool(row.get("nlgeom", self._large_deflection)),
                steady_state=bool(row.get("steady_state", self._setting("steady_state"))),
            )
            for number, (name, row) in enumerate(zip(names, definitions), start=1)
        ]

    def _bolted(self) -> list[Step]:
        """Tighten the bolts, then lock them at their length and apply the other loads.

        The force of a locked bolt follows the loads, as in the assembly.
        """
        kind = step_type_of(self._analysis)
        others = [fragment for fragment in self._loads.fragments if load_type(fragment.condition) != "bolt_pretension"]
        if not others and kind == "Static":
            return [self._step("Bolt pretension", "Static", number=1)]
        for fragment in others:
            fragment.targets = (_LOAD_STAGE,)
        for pretension in self._loads.pretensions:
            pretension["lock_step"] = 2
        tightening = replace(self._step("Bolt pretension", "Static", number=1), preparation=True)
        return [tightening, self._step(_LOAD_STAGE, kind, number=2)]

    def _pressed_and_moved(self) -> list[Step]:
        """Press the parts together before a support moves them.

        In one step the pressure would only grow along the way, and half of the wear would be missing.
        """
        motion = self._step("Motion", "Slip Wear", number=2)
        if with_supports_at_rest(motion) == motion:
            return [self._step("Slip Wear", "Slip Wear")]
        pressing = with_supports_at_rest(self._step("Pressing", "Slip Wear", number=1))
        return [replace(pressing, supports_at_rest=True), motion]

    def _modal(self) -> list[Step]:
        low, high = self._band()
        modal = Step(
            "Modes", "Modal", num_modes=int(self._setting("num_modes")), min_freq_hz=low, max_freq_hz=high,
            pretension_actions=[_pretension(row, 1, "Modal") for row in self._loads.pretensions], **self._common)
        if self._setting("prestressed_modal"):
            if not self._loads.fragments:
                raise SolverBackendError("Prestressed modal analysis needs a load to stress the part.")
            if not self._supports.fragments:
                raise SolverBackendError("A prestressed modal analysis needs supports to carry its loads.")
            # NLGEOM: the modes are those of the deformed part.
            return [self._step("Preload", "Static", large_deflection=True), replace(modal, perturbation=True)]
        cards = assemble_step_fragments(self._supports.fragments, self._supports.node_transforms)
        return [replace(modal, boundary_lines=cards["boundary_lines"], boundary_blocks=cards["boundary_blocks"])]

    def _band(self) -> tuple[float, float]:
        low, high = (max(0.0, float(self._setting(name) or 0.0)) for name in ("min_frequency_hz", "max_frequency_hz"))
        if 0.0 < high <= low:
            raise SolverBackendError("The upper frequency must be above the lower frequency.")
        return low, high

    # One step --------------------------------------------------------------------------------

    def _step(
        self, name: str, kind: str, *, number: int = 1, period: float | None = None,
        large_deflection: bool | None = None, steady_state: bool | None = None,
    ) -> Step:
        """A step with the supports and loads that act in it. *number* counts the steps from 1."""
        if period is None:
            period = float(self._setting("time_period"))
        if steady_state is None:
            steady_state = bool(self._setting("steady_state"))
        nlgeom = self._large_deflection if large_deflection is None else large_deflection
        if not nlgeom and self._needs_large_deflection and kind in LARGE_DEFLECTION_STEPS:
            nlgeom = True
            self._warn_of_hardening()
        nonlinear = nlgeom or self._iterates
        # A load that this step cannot take stays as the step before left it: a temperature during buckling.
        fragments = [*self._supports.fragments, *(
            fragment for fragment in self._loads.fragments if acts_in(load_type(fragment.condition), kind))]
        cards = assemble_step_fragments(
            [fragment for fragment in fragments if fragment.active_in(name)], self._supports.node_transforms)
        low, high = self._band() if kind == "Modal" else (0.0, 0.0)
        step = Step(
            name, kind,
            nlgeom=nlgeom,
            nonlinear=nonlinear,
            # A frequency or buckling step after the first one is about the state that the steps before it left.
            perturbation=number > 1 and kind in ("Modal", "Buckling"),
            steady_state=steady_state,
            time_period=period,
            num_modes=int(self._setting("num_modes")),
            min_freq_hz=low,
            max_freq_hz=high,
            alpha=float(self._setting("dynamic_alpha")),
            # Every step writes the supports and loads that act in it again, as PrePoMax does.
            reset_loads=number > 1,
            reset_keywords=thermal_reset_keywords(fragments) if number > 1 else [],
            pretension_actions=[_pretension(row, number, kind) for row in self._loads.pretensions],
            reaction_sets=[
                *(self._supports.reaction_sets if kind in REACTION_STEP_TYPES else ()),
                *(row["set"] for row in self._loads.pretensions if kind in BOLT_FORCE_STEP_TYPES),
            ],
            **cards,
            **self._common,
            **self._settings.time_increments(
                kind, period, steady_state=steady_state,
                history=any(fragment.amplitude for fragment in self._fragments)),
        )
        if kind in ("Modal Dynamic", "Steady-State Dynamics"):
            step = self._damped(step)
        if kind == "Dynamic":
            step = replace(step, rayleigh_alpha=float(self._setting("rayleigh_alpha")),
                           rayleigh_beta=float(self._setting("rayleigh_beta")))
        return step

    def _warn_of_hardening(self) -> None:
        if self._shifting:
            warning = (
                f"{', '.join(self._shifting)}: solved with large deflection, because CalculiX gives wrong stresses "
                "for kinematic and combined hardening without it.")
            if warning not in self._warnings:
                self._warnings.append(warning)

    def _damped(self, step: Step) -> Step:
        rayleigh = self._setting("damping_model") == "Rayleigh"
        return replace(
            step,
            damping_ratio=0.0 if rayleigh else float(self._setting("modal_damping_ratio")),
            rayleigh_alpha=float(self._setting("rayleigh_alpha")) if rayleigh else 0.0,
            rayleigh_beta=float(self._setting("rayleigh_beta")) if rayleigh else 0.0,
            min_freq_hz=float(self._setting("ssd_min_freq_hz")),
            max_freq_hz=float(self._setting("ssd_max_freq_hz")),
            harmonic_points=int(self._setting("ssd_data_points")),
        )


def _yield_surface_shifts(material: dict[str, Any]) -> bool:
    """Whether the material hardens kinematically, in full or in part.

    CalculiX 2.23 solves that only with NLGEOM. Without it a bar with a yield strength of 250 MPa carries
    242 MPa at a strain at which it should carry 258 MPa, and reversed in one increment it hardens isotropically.
    """
    rule = str(material.get("plastic_hardening") or "Isotropic").strip().upper()
    return bool(material.get("plastic")) and rule != "ISOTROPIC"


def _pretension(row: dict[str, Any], number: int, kind: str) -> dict[str, Any]:
    """A bolt pulls with its force until its lock step and keeps its length from then on, and while it vibrates."""
    if number >= row["lock_step"] or kind == "Modal":
        return {"node_id": row["node_id"], "lock_fixed": True}
    return {"node_id": row["node_id"], "force": row["force"], "amplitude": row["amplitude"]}
