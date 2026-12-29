# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Connect compiled systems: variables with the same name are one variable."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math

from .types import CompiledModel, InputSpec, OutputSpec
from .units import UnitError, conversion_parameters, convert_value


class ModelMergeError(ValueError):
    """Raised when the systems cannot be merged in one clear way."""


@dataclass(frozen=True)
class SharedVariable:
    """A variable of more than one system, each with the unit that it uses there."""

    name: str
    provider: tuple[str, str] | None  # system and unit, or None for an input of the model
    users: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SharedRange:
    """The range left for one input that several systems declare differently."""

    name: str
    unit: str
    lower: float
    upper: float
    declared: tuple[tuple[str, float, float], ...]


@dataclass(frozen=True)
class Connections:
    """Which system calculates and which ones use every variable."""

    declared: Mapping[str, Mapping[int, InputSpec]]  # input -> system -> what it says there
    calculated: Mapping[str, OutputSpec]
    providers: Mapping[str, int]  # output -> system
    inputs: tuple[InputSpec, ...]  # of the merged model
    outputs: tuple[OutputSpec, ...]
    shared: tuple[SharedVariable, ...]
    ranges: tuple[SharedRange, ...]


def connect_systems(models: Sequence[CompiledModel]) -> Connections:
    """Find the variables that the systems share, and the inputs and outputs that are left."""

    _check_models(models)
    declared: dict[str, dict[int, InputSpec]] = defaultdict(dict)
    calculated: dict[str, OutputSpec] = {}
    providers: dict[str, int] = {}
    for index, model in enumerate(models):
        for item in model["inputs"]:
            declared[item["name"]][index] = item
        for output in model["outputs"]:
            name = output["name"]
            if name in providers:
                raise ModelMergeError(
                    f"More than one system calculates {name!r}: "
                    f"{models[providers[name]]['name']}, {model['name']}."
                )
            calculated[name], providers[name] = output, index

    names = [str(model["name"]) for model in models]
    ranges, inputs = [], []
    for name, items in declared.items():
        _check_units(name, items.values())
        if name in calculated:
            continue
        shared = _shared_range(name, items, names)
        spec = first_of(items).copy()
        spec["label"] = next((item["label"] for item in items.values() if item.get("label")), "")
        if shared is not None:
            ranges.append(shared)
            spec["min"], spec["max"] = shared.lower, shared.upper
        _share_step(spec, items.values())
        inputs.append(spec)
    # An output that only feeds another system is internal, but a limit or an
    # objective on it is still a requirement on the product.
    outputs = [spec for name, spec in calculated.items() if name not in declared or _has_requirement(spec)]
    return Connections(
        dict(declared), calculated, providers, tuple(inputs), tuple(outputs),
        tuple(_shared_variables(declared, calculated, providers, names)), tuple(ranges),
    )


def first_of(items: Mapping[int, InputSpec]) -> InputSpec:
    """The first declaration of an input; its unit is the unit of the merged model."""

    return next(iter(items.values()))


def _check_units(name: str, items: Iterable[InputSpec]) -> None:
    first, *others = items
    for item in others:
        try:
            conversion_parameters(_unit(first), _unit(item))
        except UnitError as exc:
            raise ModelMergeError(f"Shared design variable {name!r}: {exc}") from exc


def _unit(spec: InputSpec | OutputSpec) -> str:
    return str(spec.get("unit", "-"))


def _shared_variables(
    declared: Mapping[str, Mapping[int, InputSpec]],
    calculated: Mapping[str, OutputSpec],
    providers: Mapping[str, int],
    names: Sequence[str],
) -> Iterable[SharedVariable]:
    for name in sorted(declared):
        users = tuple((names[index], _unit(spec)) for index, spec in declared[name].items())
        if name in providers:
            yield SharedVariable(name, (names[providers[name]], _unit(calculated[name])), users)
        elif len(users) > 1:
            yield SharedVariable(name, None, users)


def _has_requirement(spec: OutputSpec) -> bool:
    """Return whether an output carries a finite limit or an objective role."""

    lower, upper = numeric_range(spec, "req_min", "req_max")
    return (
        math.isfinite(lower)
        or math.isfinite(upper)
        or bool(spec.get("minimize"))
        or bool(spec.get("maximize"))
    )


def _shared_range(name: str, items: Mapping[int, InputSpec], names: Sequence[str]) -> SharedRange | None:
    """Intersect the ranges of one input, in the unit of its first declaration.

    Returns ``None`` when every system that uses the input allows the same range.
    """

    unit = _unit(first_of(items))
    declared: list[tuple[str, float, float]] = []
    for index, item in items.items():
        lower, upper = (
            # Twelve digits hide the rounding of a conversion such as 0.3 m to mm.
            float(f"{convert_value(bound, _unit(item), unit):.12g}")
            for bound in numeric_range(item, "min", "max")
        )
        declared.append((names[index], lower, upper))
    if len({(lower, upper) for _owner, lower, upper in declared}) == 1:
        return None

    lower = max(item[1] for item in declared)
    upper = min(item[2] for item in declared)
    if lower > upper:
        ranges = "; ".join(f"{low:g} to {high:g} {unit} in {owner}" for owner, low, high in declared)
        raise ModelMergeError(f"The ranges of {name!r} do not overlap: {ranges}.")
    return SharedRange(name, unit, lower, upper, tuple(declared))


def _share_step(spec: InputSpec, items: Iterable[InputSpec]) -> None:
    """Keep to the values that the system with a step allows."""

    grids = []  # step and first value, in the unit of the first declaration
    for item in items:
        if item.get("step"):
            factor, offset = conversion_parameters(_unit(item), _unit(spec))
            first = numeric_range(item, "min", "max")[0] * factor + offset
            grids.append((float(item["step"]) * factor, first))
    if not grids:
        return
    step, first = grids[0]
    for other, begin in grids[1:]:
        apart = (begin - first) / step
        if not math.isclose(other, step, rel_tol=1e-9) or abs(apart - round(apart)) > 1e-6:
            raise ModelMergeError(
                f"The systems allow different values of the shared design variable {spec['name']!r}. "
                "Give it the same lower bound and step in all of them."
            )
    lower, upper = numeric_range(spec, "min", "max")
    lower = first + math.ceil((lower - first) / step - 1e-6) * step
    if lower > upper + 1e-6 * step:
        raise ModelMergeError(
            f"The systems have no value of the shared design variable {spec['name']!r} in common."
        )
    spec["min"], spec["step"] = float(f"{lower:.12g}"), float(f"{step:.12g}")


def numeric_range(
    spec: Mapping[str, object], lower_key: str, upper_key: str
) -> tuple[float, float]:
    try:
        lower = float(spec.get(lower_key, -math.inf))
        upper = float(spec.get(upper_key, math.inf))
    except (TypeError, ValueError) as exc:
        raise ModelMergeError(
            f"The limits of {spec['name']!r} must be numbers, got "
            f"{spec.get(lower_key)!r} and {spec.get(upper_key)!r}."
        ) from exc
    return lower, upper


def _check_models(models: Sequence[CompiledModel]) -> None:
    if not models:
        raise ModelMergeError("There is no model to merge.")
    model_names: set[str] = set()
    for index, model in enumerate(models):
        if not isinstance(model, Mapping):
            raise TypeError(f"Model {index} must be a mapping.")
        missing = {"name", "code", "inputs", "outputs"} - model.keys()
        if missing:
            raise ModelMergeError(
                f"Model {index} is missing: {', '.join(sorted(missing))}."
            )
        name = model["name"]
        if not isinstance(name, str) or not name:
            raise ModelMergeError(f"Model {index} has no valid name.")
        if name in model_names:
            raise ModelMergeError(f"Duplicate model name: {name!r}.")
        model_names.add(name)
        for direction in ("inputs", "outputs"):
            variable_names: set[str] = set()
            for item in model[direction]:
                variable_name = item.get("name")
                if not isinstance(variable_name, str) or not variable_name:
                    raise ModelMergeError(
                        f"Model {name!r} has an unnamed {direction[:-1]}."
                    )
                if variable_name in variable_names:
                    raise ModelMergeError(
                        f"Model {name!r} has duplicate {direction} {variable_name!r}."
                    )
                variable_names.add(variable_name)


__all__ = [
    "Connections",
    "ModelMergeError",
    "SharedRange",
    "SharedVariable",
    "connect_systems",
    "first_of",
    "numeric_range",
]
