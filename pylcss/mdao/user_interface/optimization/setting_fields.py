# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The solvers and their settings, as the page and the report name them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from pylcss.cae.user_interface.number_input import format_number
from pylcss.mdao.optimization.methods import L_SHADE, MULTI_START, NSGA2, SLSQP
from pylcss.translation import tr

__all__ = [
    "MAIN_FIELDS",
    "METHOD_HINTS",
    "MORE_FIELDS",
    "SCALE_NAMES",
    "SettingField",
    "fields_for",
    "method_name",
    "setting_text",
]

_NAMES: Final = {MULTI_START: tr("Multi-start")}
METHOD_HINTS: Final = {
    SLSQP: tr("Fast local search for smooth models"),
    MULTI_START: tr("SLSQP from several starting points"),
    L_SHADE: tr("Global search, also for noisy models"),
    NSGA2: tr("Pareto front of two or more objectives"),
}
SCALE_NAMES: Final = {
    "auto": tr("Automatic"),
    "linear": tr("Linear"),
    "log": tr("Logarithmic"),
}

_NEVERGRAD: Final = "Nevergrad"  # results of older versions
_WITH_GRADIENTS: Final = (SLSQP, MULTI_START, L_SHADE)
_ALL: Final = (*_WITH_GRADIENTS, NSGA2, _NEVERGRAD)


@dataclass(frozen=True)
class SettingField:
    """``empty`` says what an empty entry means, if it is allowed."""

    key: str
    label: str
    methods: tuple[str, ...]
    tip: str = ""
    empty: str = ""


# The amount of work, which every run needs to be thought about.
MAIN_FIELDS: Final = (
    SettingField("ms_n_starts", tr("Number of starts"), (MULTI_START,)),
    SettingField(
        "max_evaluations", tr("Maximum evaluations"), (*_WITH_GRADIENTS, _NEVERGRAD)
    ),
    SettingField("nsga_popsize", tr("Population size"), (NSGA2,)),
    SettingField("nsga_generations", tr("Generations"), (NSGA2,)),
)
MORE_FIELDS: Final = (
    SettingField(
        "feasibility_tol",
        tr("Constraint tolerance"),
        _ALL,
        tr("How far a limit may be exceeded, as a fraction of the limit"),
    ),
    SettingField(
        "constraint_margin",
        tr("Safety margin"),
        _ALL,
        tr("Distance kept to every limit, as a fraction of the limit.\n"
           "With 0.05, a limit of 250 MPa becomes 237.5 MPa."),
    ),
    SettingField(
        "tol",
        tr("Termination tolerance"),
        _WITH_GRADIENTS,
        tr("The search ends when the objective changes by less than this fraction."),
    ),
    SettingField(
        "eps",
        tr("Finite difference step"),
        _WITH_GRADIENTS,
        tr("Step of the gradients, as a fraction of the range of a variable.\n"
           "Automatic measures how noisy the model is."),
        empty=tr("Automatic"),
    ),
    SettingField(
        "scaling_mode",
        tr("Variable scale"),
        (*_WITH_GRADIENTS, NSGA2),
        tr("Automatic is logarithmic for positive ranges over three or more decades."),
    ),
    SettingField("seed", tr("Seed"), (MULTI_START, L_SHADE, NSGA2, _NEVERGRAD)),
    SettingField("nsga_crossover_prob", tr("Crossover probability"), (NSGA2,)),
    SettingField("nsga_eta_c", tr("Crossover distribution index"), (NSGA2,)),
    SettingField(
        "nsga_mutation_prob",
        tr("Mutation probability"),
        (NSGA2,),
        empty=tr("1 / number of variables"),
    ),
    SettingField("nsga_eta_m", tr("Mutation distribution index"), (NSGA2,)),
)


def method_name(method: str) -> str:
    return _NAMES.get(method, method)


def fields_for(method: str, fields: Iterable[SettingField]) -> list[SettingField]:
    return [field for field in fields if method in field.methods]


def setting_text(field: SettingField, settings: Mapping[str, Any]) -> str:
    """The value of a setting in words."""
    value = settings[field.key]
    if value is None:
        return field.empty
    if field.key == "scaling_mode":
        return SCALE_NAMES[value]
    return f"{value:,}" if isinstance(value, int) else format_number(value)
