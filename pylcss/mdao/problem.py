# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The design problem that all MDAO analyses work on."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
import hashlib
import json
import logging
import math
import keyword
from typing import Any

import numpy as np

from .batch import batch_evaluator_for
from .steps import nearest_step
from .system_modeling.model import SystemModel
from .system_modeling.units import check_unit

logger = logging.getLogger(__name__)


class ModelEvaluationError(RuntimeError):
    """Raised when no design of a matrix can be calculated."""


class DesignProblem:
    """Design variables, fixed inputs, requirements and the model that connects them."""

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Problem name must be a non-empty string.")

        self.name = name.strip()
        self.design_variables: list[dict[str, Any]] = []
        self.parameters: list[dict[str, Any]] = []  # inputs with a fixed value
        self.quantities_of_interest: list[dict[str, Any]] = []
        self.system_model: Callable[..., Mapping[str, Any]] | None = None
        self.system_code: str | None = None
        self.requirement_sets: dict[str, dict[str, dict[str, float]]] = {}

    @classmethod
    def from_model(cls, model: SystemModel) -> DesignProblem:
        """The problem that the blocks describe. An input without a range has a fixed value."""
        problem = cls(model.name)
        problem.set_system_model(model.system_function)
        if model.source_code:
            problem.set_system_code(model.source_code)
        for item in model.inputs:
            name, unit = item["name"], item.get("unit", "-")
            if float(item["min"]) == float(item["max"]):
                problem.add_parameter(name, unit, item["min"])
            else:
                problem.add_design_variable(name, unit, item["min"], item["max"], item.get("step"),
                                            label=item.get("label", ""))
        for item in model.outputs:
            problem.add_quantity_of_interest(
                item["name"],
                item.get("unit", "-"),
                item["req_min"],
                item["req_max"],
                minimize=item.get("minimize", False),
                maximize=item.get("maximize", False),
                weight=item.get("weight", 1.0),
                display_name=item.get("display_name"),
                label=item.get("label", ""),
                show_in_legend=item.get("show_in_legend", True),
            )
        return problem

    def add_design_variable(
        self,
        name: str,
        unit: str,
        min_val: int | float | str,
        max_val: int | float | str,
        step: float | None = None,
        label: str = "",
    ) -> None:
        """Add an input that the analyses may change; ``step`` see :mod:`pylcss.mdao.steps`.

        ``label`` is what the block of the input is called, if that says more than its name.
        """
        self._ensure_unique_input(name)
        lower, upper = _bounds(min_val, max_val, f"design variable {name!r}")
        _validate_unit(unit)
        if step is not None and _finite_float(step, f"step of {name!r}") <= 0:
            raise ValueError(f"The step of {name!r} must be positive, got {step!r}.")
        variable = {"name": name, "unit": unit, "min": lower, "max": upper}
        if step is not None:
            variable["step"] = float(step)
        if label:
            variable["label"] = label
        self.design_variables.append(variable)

    def add_parameter(
        self,
        name: str,
        unit: str,
        value: int | float | str,
    ) -> None:
        self._ensure_unique_input(name)
        _validate_unit(unit)
        self.parameters.append(
            {"name": name, "unit": unit, "value": _finite_float(value, name)}
        )

    def add_quantity_of_interest(
        self,
        name: str,
        unit: str,
        min_val: int | float | str,
        max_val: int | float | str,
        minimize: bool = False,
        maximize: bool = False,
        weight: float = 1.0,
        display_name: str | None = None,
        show_in_legend: bool = True,
        label: str = "",
    ) -> None:
        _validate_name(name, "quantity of interest")
        if name in {item["name"] for item in self.quantities_of_interest}:
            raise ValueError(f"Two quantities of interest have the same name: {name!r}.")
        if minimize and maximize:
            raise ValueError(f"{name!r} cannot be minimized and maximized.")
        # Infinite requirement limits express one-sided or unconstrained
        # quantities. They are valid here, unlike design-variable bounds used
        # by finite-domain samplers.
        lower, upper = _bounds(
            min_val,
            max_val,
            f"quantity {name!r}",
            allow_infinite=True,
        )
        numeric_weight = _finite_float(weight, f"weight for {name}")
        if numeric_weight < 0:
            raise ValueError("Objective weight cannot be negative.")
        _validate_unit(unit)
        self.quantities_of_interest.append(
            {
                "name": name,
                "display_name": display_name or name,
                **({"label": label} if label else {}),
                "unit": unit,
                "min": lower,
                "max": upper,
                "minimize": bool(minimize),
                "maximize": bool(maximize),
                "weight": numeric_weight,
                "show_in_legend": bool(show_in_legend),
            }
        )

    def add_requirement_set(
        self,
        name: str,
        overrides: Mapping[str, Mapping[str, int | float]],
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Requirement-set name must be non-empty.")
        known_outputs = {item["name"] for item in self.quantities_of_interest}
        unknown = set(overrides) - known_outputs
        if unknown:
            raise ValueError(
                f"Requirement set {name!r} uses unknown quantities of interest: "
                f"{', '.join(sorted(unknown))}."
            )
        self.requirement_sets[name.strip()] = {
            output: {
                key: _number(
                    value,
                    f"{output}.{key}",
                    allow_infinite=True,
                )
                for key, value in values.items()
            }
            for output, values in overrides.items()
        }

    def set_system_model(
        self,
        model: Callable[..., Mapping[str, Any]],
    ) -> None:
        if not callable(model):
            raise TypeError("The system model must be callable.")
        self.system_model = model

    def set_system_code(self, code: str) -> None:
        if not isinstance(code, str):
            raise TypeError("System code must be a string.")
        self.system_code = code

    def allowed_values(self, x_matrix: np.ndarray) -> np.ndarray:
        """Move the design variables that have a step to their nearest allowed values.

        ``x_matrix`` has one row for each design variable, as in :meth:`evaluate_matrix`.
        """
        if not any(item.get("step") for item in self.design_variables):
            return x_matrix
        allowed = np.array(x_matrix, dtype=float)
        for row, item in zip(allowed, self.design_variables, strict=True):
            if item.get("step"):
                row[...] = nearest_step(row, item["min"], item["max"], item["step"])
        return allowed

    def evaluate_matrix(self, x_matrix: np.ndarray) -> np.ndarray:
        """Evaluate a ``(design_variables, samples)`` input matrix."""

        model = self._require_model()
        matrix = np.asarray(x_matrix)
        if matrix.ndim != 2:
            raise ValueError(
                f"x_matrix must be two-dimensional, got shape {matrix.shape}."
            )
        expected_rows = len(self.design_variables)
        if matrix.shape[0] != expected_rows:
            raise ValueError(
                f"x_matrix has {matrix.shape[0]} rows; expected {expected_rows}."
            )
        sample_count = matrix.shape[1]
        if sample_count == 0:
            raise ValueError("x_matrix must contain at least one sample.")
        output_names = [output["name"] for output in self.quantities_of_interest]
        inputs = {
            variable["name"]: matrix[index, :]
            for index, variable in enumerate(self.design_variables)
        }
        for parameter in self.parameters:
            inputs[parameter["name"]] = np.full(
                sample_count,
                parameter["value"],
            )

        result = batch_evaluator_for(model).evaluate(
            inputs, output_names, sample_count
        )
        if len(result.errors) == sample_count:
            raise ModelEvaluationError(
                f"All {sample_count} model evaluations failed; "
                f"first design: {result.errors[0]}"
            )
        if result.errors:
            first = min(result.errors)
            logger.warning(
                "%d of %d model evaluations failed; design %d: %s",
                len(result.errors),
                sample_count,
                first,
                result.errors[first],
            )
        return result.values

    def fingerprint(self) -> str:
        """Identify the model, bounds, and requirements a result was made from.

        Two equal fingerprints mean that a stored result still belongs to this
        problem. Plot settings and names shown to the user do not count.
        """
        state = {
            "model": self.system_code or f"callable-{id(self.system_model)}",
            "variables": [
                [item["name"], item["unit"], repr(float(item["min"])), repr(float(item["max"]))]
                + ([repr(item["step"])] if item.get("step") else [])
                for item in self.design_variables
            ],
            "parameters": [
                [item["name"], repr(item["value"])] for item in self.parameters
            ],
            "outputs": [
                [
                    item["name"],
                    item["unit"],
                    repr(float(item["min"])),
                    repr(float(item["max"])),
                    bool(item.get("minimize")),
                    bool(item.get("maximize")),
                ]
                for item in self.quantities_of_interest
            ],
        }
        return hashlib.sha256(
            json.dumps(state, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def model_fingerprint(self) -> str:
        """Identify only the model and its inputs, ignoring requirement limits."""
        clone = copy.copy(self)
        clone.quantities_of_interest = []
        return clone.fingerprint()

    def _ensure_unique_input(self, name: str) -> None:
        _validate_name(name, "design variable")
        existing = {item["name"] for item in self.design_variables + self.parameters}
        if name in existing:
            raise ValueError(f"Two design variables have the same name: {name!r}.")

    def _require_model(self) -> Callable[..., Mapping[str, Any]]:
        if self.system_model is None:
            raise ValueError("The problem has no system model.")
        return self.system_model


def _validate_name(name: str, kind: str) -> None:
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"{kind.capitalize()} name {name!r} is not valid Python.")


def _number(
    value: int | float | str,
    context: str,
    *,
    allow_infinite: bool = False,
) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be numeric, got {value!r}.") from exc
    if math.isnan(number) or (not allow_infinite and not math.isfinite(number)):
        raise ValueError(f"{context} must be finite, got {value!r}.")
    return number


def _finite_float(value: int | float | str, context: str) -> float:
    return _number(value, context)


def _bounds(
    lower: int | float | str,
    upper: int | float | str,
    context: str,
    *,
    allow_infinite: bool = False,
) -> tuple[float, float]:
    minimum = _number(
        lower,
        f"minimum for {context}",
        allow_infinite=allow_infinite,
    )
    maximum = _number(
        upper,
        f"maximum for {context}",
        allow_infinite=allow_infinite,
    )
    if minimum > maximum:
        raise ValueError(f"Minimum {minimum} exceeds maximum {maximum} for {context}.")
    return minimum, maximum


def _validate_unit(unit: str) -> None:
    if not isinstance(unit, str):
        raise TypeError("Unit must be a string.")
    check_unit(unit)


__all__ = ["DesignProblem", "ModelEvaluationError"]
