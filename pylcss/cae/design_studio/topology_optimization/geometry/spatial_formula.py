# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Formulas in x, y and z that a user types for a density or a cell size."""

from __future__ import annotations

import ast
import math
import operator

import numpy as np

_FUNCTIONS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
              "abs": np.abs, "min": np.minimum, "max": np.maximum, "clip": np.clip}
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: np.power, ast.UAdd: operator.pos, ast.USub: operator.neg}


def position_variables(x, y, z, lower, upper) -> dict[str, np.ndarray]:
    """``x, y, z`` in mm, ``xn, yn, zn`` from 0 to 1 across the box, and ``r`` from its center in mm."""
    lower, upper = [float(value) for value in lower], [float(value) for value in upper]
    center = [0.5 * (low + high) for low, high in zip(lower, upper)]
    shares = [(value - low) / (high - low) for value, low, high in zip((x, y, z), lower, upper)]
    radius = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    return {"x": x, "y": y, "z": z, "xn": shares[0], "yn": shares[1], "zn": shares[2], "r": radius}


def evaluate_formula(formula: str, variables: dict[str, np.ndarray]):
    """Evaluate a formula of numbers, the variables, ``pi``, operators and simple functions."""
    names = {**variables, "pi": math.pi}

    def value_of(node):
        match node:
            case ast.Constant(value=int() | float() as number):
                return float(number)
            case ast.Name(id=name):
                if name in names:
                    return names[name]
                raise ValueError(f"The formula has the unknown name {name!r}. Use {', '.join(names)}.")
            case ast.UnaryOp(op=sign, operand=operand) if type(sign) in _OPERATORS:
                return _OPERATORS[type(sign)](value_of(operand))
            case ast.BinOp(left=left, op=sign, right=right) if type(sign) in _OPERATORS:
                return _OPERATORS[type(sign)](value_of(left), value_of(right))
            case ast.Call(func=ast.Name(id=name), args=arguments, keywords=[]) if name in _FUNCTIONS:
                try:
                    return _FUNCTIONS[name](*map(value_of, arguments))
                except TypeError as exc:
                    raise ValueError(f"The function {name!r} has the wrong number of values.") from exc
        raise ValueError(f"The formula cannot contain {ast.unparse(node)!r}. Use numbers, + - * / **, "
                         f"{', '.join(_FUNCTIONS)}.")

    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"The formula {formula!r} is not complete or has a typing error.") from exc
    with np.errstate(all="ignore"):
        return value_of(tree.body)


__all__ = ["evaluate_formula", "position_variables"]
