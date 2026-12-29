# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Expressions that the user writes for loads and result fields, such as ``1 + 0.5 * sin(pi * z / 40)``."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Mapping
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError

__all__ = ["evaluate_expression", "evaluate_spatial_expression", "expression_names"]

_FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "atan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "exp": np.exp, "log": np.log,
    "log10": np.log10, "sqrt": np.sqrt, "abs": np.abs, "min": np.minimum, "max": np.maximum, "where": np.where,
    "clip": np.clip,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: np.divide, ast.Pow: np.power,
    ast.Mod: np.mod, ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}


def _parsed(expression: str) -> ast.AST:
    text = str(expression).strip()
    if not text:
        raise SolverBackendError("Enter an expression.")
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as exc:
        raise SolverBackendError(f"The expression {text!r} is not complete or has a typing error.") from exc


def expression_names(expression: str) -> set[str]:
    """The names in an expression that are neither functions nor constants."""
    return {node.id for node in ast.walk(_parsed(expression)) if isinstance(node, ast.Name)} - {*_FUNCTIONS, *_CONSTANTS}


def evaluate_expression(expression: str, variables: Mapping[str, Any]) -> Any:
    """The value of an expression. Only the operators and functions above are possible, never other code."""
    def value(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            raise SolverBackendError(f"The expression has the unknown name {node.id!r}.")
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _OPERATORS:
            return _OPERATORS[type(node.ops[0])](value(node.left), value(node.comparators[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            function = _FUNCTIONS.get(node.func.id)
            if function is None:
                raise SolverBackendError(f"The expression has the unknown function {node.func.id!r}.")
            try:
                return function(*(value(argument) for argument in node.args))
            except TypeError as exc:
                raise SolverBackendError(f"The function {node.func.id!r} needs another number of values.") from exc
        raise SolverBackendError("An expression can have numbers, names, functions and the signs + - * / ** % < > =.")

    return value(_parsed(expression))


def evaluate_spatial_expression(expression: str, places: np.ndarray) -> np.ndarray:
    """The value at *places* (N, 3) of an expression in ``x, y, z`` and ``r, theta`` about the Z axis."""
    x, y, z = np.asarray(places, dtype=float).reshape(-1, 3).T
    variables = {"x": x, "y": y, "z": z, "r": np.hypot(x, y), "theta": np.arctan2(y, x)}
    variables |= {"X": x, "Y": y, "Z": z, "R": variables["r"]}
    with np.errstate(all="ignore"):
        values = np.array(np.broadcast_to(np.asarray(evaluate_expression(expression, variables), dtype=float), x.shape))
    if not np.isfinite(values).all():
        raise SolverBackendError(f"The expression {expression!r} has no value at some places, such as 1 / 0.")
    return values
