# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Read the properties and ports of a block, and refuse those that make no model."""

from __future__ import annotations

import keyword
import math
import re
from typing import Any

__all__ = [
    "BLOCK_NODE",
    "INPUT_NODE",
    "INTERMEDIATE_NODE",
    "OUTPUT_NODE",
    "RESERVED_NAMES",
    "GraphCompilationError",
    "as_bool",
    "block_code",
    "block_label",
    "is_node",
    "only_port",
    "plot_color",
    "property_value",
    "require_identifier",
    "single_source",
    "surrogate_path",
    "typed_limits",
    "typed_start",
    "typed_step",
]

INPUT_NODE = "com.pfd.input"
OUTPUT_NODE = "com.pfd.output"
INTERMEDIATE_NODE = "com.pfd.intermediate"
BLOCK_NODE = "com.pfd.custom_block"
RESERVED_NAMES = {
    "BASE_DIR",
    "_FunctionBlock",
    "_solve_loop",
    "cad",
    "joblib",
    "math",
    "np",
    "os",
}


class GraphCompilationError(ValueError):
    """Raised when a graph cannot be represented as a valid Python model."""


def is_node(node: Any, prefix: str) -> bool:
    return str(getattr(node, "type_", "")).startswith(prefix)


def property_value(node: Any, name: str, default: Any = None) -> Any:
    try:
        if hasattr(node, "has_property") and not node.has_property(name):
            return default
        value = node.get_property(name)
    except (AttributeError, KeyError, RuntimeError):
        return default
    return default if value is None else value


def as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "on", "true", "yes"}
    return bool(value)


def block_label(node: Any, name: str) -> str:
    """The title of the block of the variable *name*, or nothing if it only repeats the name."""
    title = str(node.name())
    return "" if re.fullmatch(rf"{re.escape(name)}( \d+)?", title) else title


def block_code(block: Any) -> str:
    widget = block.get_widget("code_content")
    code = (
        widget.get_value()
        if widget is not None
        else property_value(block, "code_content", "")
    )
    if not code:
        code = property_value(block, "code", "")
    # Leading blank lines stay, so that reported line numbers match the editor.
    return str(code or "").rstrip("\n")


def surrogate_path(block: Any) -> str | None:
    if not as_bool(property_value(block, "use_surrogate", False)):
        return None
    path = property_value(block, "surrogate_model_path")
    if not isinstance(path, str) or not path.strip():
        raise GraphCompilationError(
            f"{block.name()!r} is set to use a surrogate, but none has been trained."
        )
    return path


def plot_color(node: Any) -> str | None:
    color = property_value(node, "plot_color")
    if not color:
        return None
    try:
        red, green, blue = (int(channel) for channel in tuple(color)[:3])
    except (TypeError, ValueError):
        return None
    if (red, green, blue) == (0, 0, 255):
        return None
    if any(channel < 0 or channel > 255 for channel in (red, green, blue)):
        return None
    return f"#{red:02x}{green:02x}{blue:02x}"


def require_identifier(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise GraphCompilationError(f"Type a name for {context}.")
    if not value.isidentifier():
        raise GraphCompilationError(
            f"{value!r} cannot be the name of {context}. Use letters, digits and _, and start with a letter."
        )
    if keyword.iskeyword(value) or value in RESERVED_NAMES:
        raise GraphCompilationError(
            f"{value!r} cannot be the name of {context}, because it has a meaning in the code."
        )
    return value


def typed_limits(node: Any) -> tuple[Any, Any]:
    """Return the lower and upper limit of a design variable or quantity of interest as typed.

    Blank text means no limit on that side.
    """

    names = ("min", "max") if is_node(node, INPUT_NODE) else ("req_min", "req_max")
    lower, upper = (str(property_value(node, name, "")).strip() for name in names)
    lower, upper = lower or "-inf", upper or "inf"
    label = _variable_label(node)
    limit = "bound" if is_node(node, INPUT_NODE) else "limit"
    low, high = f"lower {limit}", f"upper {limit}"
    for limit_name, value in ((low, lower), (high, upper)):
        if not _is_number(value):
            raise GraphCompilationError(
                f"The {limit_name} {value!r} of {label} is not a number.{_number_hint(value)}"
            )
    if float(lower) > float(upper):
        raise GraphCompilationError(f"The {low} {lower} of {label} is above the {high} {upper}.")
    if math.inf in (float(lower), -float(upper)):
        raise GraphCompilationError(f"No value can keep the limits of {label}, {lower} to {upper}.")
    return lower, upper


def typed_step(node: Any) -> float | None:
    """Return the distance of the allowed values of a design variable, or ``None`` if it is continuous."""

    text = str(property_value(node, "step", "")).strip()
    if not text:
        return None
    if not _is_number(text) or not 0 < float(text) < math.inf:
        raise GraphCompilationError(
            f"The step {text!r} of {_variable_label(node)} is not a positive number.{_number_hint(text)}"
        )
    lower, upper = map(float, typed_limits(node))
    if float(text) > upper - lower > 0:
        raise GraphCompilationError(
            f"The step {text} of {_variable_label(node)} is larger than its range."
        )
    return float(text)


def typed_start(node: Any) -> float | None:
    """Return the start value of an intermediate for a loop, or ``None`` if it has none."""

    text = str(property_value(node, "start", "")).strip()
    if not text:
        return None
    if not _is_number(text) or math.isinf(float(text)):
        raise GraphCompilationError(
            f"The start value {text!r} of {_variable_label(node)} is not a number.{_number_hint(text)}"
        )
    return float(text)


def _is_number(value: Any) -> bool:
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def _number_hint(text: Any) -> str:
    return " Use a decimal point." if "," in str(text) else ""


def _variable_label(node: Any) -> str:
    """Name the variable, and its label too if it has one."""

    variable = property_value(node, "var_name", node.name())
    if variable == node.name():
        return repr(variable)
    return f"{variable!r} ({node.name()})"


def only_port(ports: list[Any], node: Any, direction: str) -> Any:
    ports = list(ports)
    if len(ports) != 1:
        raise GraphCompilationError(
            f"Block {node.name()!r} must have exactly one {direction} port."
        )
    return ports[0]


def single_source(port: Any, node: Any) -> Any:
    """The port at the other end of the one wire that an input needs."""
    connected = list(port.connected_ports())
    if len(connected) == 1:
        return connected[0]
    if not is_node(node, BLOCK_NODE):  # a variable has only this port
        raise GraphCompilationError(
            f"{node.name()!r} has more than one connection." if connected else f"{node.name()!r} is not connected."
        )
    if connected:
        raise GraphCompilationError(f"Input {port.name()!r} of {node.name()!r} has more than one connection.")
    raise GraphCompilationError(f"Input {port.name()!r} of {node.name()!r} is not connected.")
