# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""NodeGraphQt node types for the system-modeling editor."""

from __future__ import annotations

import math

from NodeGraphQt import BaseNode

from pylcss.mdao.system_modeling.block_properties import block_label
from pylcss.translation import N_, stored, tr
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import listed

from .block_card import BlockCard
from .ports import one_step, rename_variable
from .value_text import number_text, read_number, unit_text

__all__ = [
    "CustomBlockNode",
    "InputNode",
    "IntermediateNode",
    "OutputNode",
]

# The first one is stored for an output that is no objective.
OBJECTIVE_MODES = ("Constraint only", N_("Minimize"), N_("Maximize"))

# Properties of older files: those of the large blocks that had fields inside, and others.
LARGE_BLOCK_PROPERTIES = (
    "edit_function",
    "execution_summary",
    "func_name",
    "interface_summary",
    "manage_ports",
    "train_surrogate",
)
OBSOLETE_PROPERTIES = (
    *LARGE_BLOCK_PROPERTIES,
    "num_inputs",
    "num_outputs",
    "surrogate_controls",
    "surrogate_train_trigger",
)


class _Block(BaseNode):
    """A block of the model; its card shows the kind, the name and one fact."""

    KIND = ""

    def __init__(self) -> None:
        super().__init__(qgraphics_item=BlockCard)
        self.set_port_deletion_allowed(True)

    def fact(self) -> str:
        """What the card says below the name."""
        return ""

    def refresh_card(self) -> None:
        self.view.set_texts(self.KIND, self.fact())

    def show_value(self, text: str = "", *, is_kept: bool = True) -> None:
        """Print the value of the evaluated design on the card."""
        self.view.set_value(text, is_kept)

    def after_loading(self) -> None:
        """Bring the block in line with the properties that a file set."""
        self.refresh_card()

    def set_property(self, name, value, push_undo=True):
        super().set_property(name, value, push_undo)
        self.refresh_card()

    def set_name(self, name=""):
        super().set_name(name)
        self.refresh_card()

    def add_input(self, *args, **kwargs):
        port = super().add_input(*args, **kwargs)
        self.refresh_card()
        return port

    def add_output(self, *args, **kwargs):
        port = super().add_output(*args, **kwargs)
        self.refresh_card()
        return port

    def variable_name(self) -> str:
        """The name of the variable that this block is, or nothing for a function."""
        return self._text("var_name")

    def _text(self, name: str) -> str:
        return str(self.get_property(name) or "").strip() if self.has_property(name) else ""


class _Variable(_Block):
    """A named value; its ports and the ports of the functions at its wires share the name."""

    def refresh_card(self) -> None:
        name = self.variable_name()
        self.view.set_texts(f"{self.KIND}  {name}" if self.label() else self.KIND, self.fact())

    def label(self) -> str:
        """A title that says more than the name, or nothing."""
        return block_label(self, self.variable_name())

    def set_label(self, label: str) -> None:
        self.set_name(label.strip() or self.variable_name())

    def set_property(self, name, value, push_undo=True):
        """Set a property; a new name also renames the ports."""
        if name != "var_name" or not push_undo or self.graph is None:
            super().set_property(name, value, push_undo)
            return
        label = self.label()
        with one_step(self.graph, tr("Rename {name}", name=self.variable_name())):
            rename_variable(self, value)
            super().set_property(name, value)
            self.set_label(label)


class CustomBlockNode(_Block):
    """
    A function: Python code that turns inputs into outputs.

    Node Properties:
        - code_content: Python code defining the function
        - use_surrogate, surrogate_model_path, surrogate_status: a trained stand-in
    """

    __identifier__ = "com.pfd.custom_block"
    NODE_NAME = stored("Function")
    KIND = tr("Function")

    def __init__(self) -> None:
        super().__init__()
        self.create_property("surrogate_model_path", "")
        self.create_property("surrogate_status", "Not Trained")
        self.create_property("use_surrogate", False)
        self.create_property("code_content", "")
        self.add_input("in_1")
        self.add_output("out_1")

    def runs(self) -> str:
        """What evaluates this block."""
        if self.get_property("use_surrogate"):
            return tr("Surrogate")
        code = self._text("code_content")
        if "cad.impact(" in code or "cad.crash(" in code:
            return tr("Crash study")
        if "cad.fea(" in code:
            return tr("FEA study")
        if "cad.topopt(" in code:
            return tr("Topology study")
        if "cad.lattice(" in code:
            return tr("Lattice study")
        if "cad.cfd(" in code:
            return tr("CFD study")
        return tr("Python")

    def fact(self) -> str:
        return tr("{count} in, {count_2} out, {runs}",
                  count=len(self.input_ports()), count_2=len(self.output_ports()), runs=self.runs())


class InputNode(_Variable):
    """
    A design variable: an input of the system with a range.

    Node Properties:
        - var_name: Variable name used in generated code
        - unit: Physical unit of the variable
        - min / max: Range that the analyses may use; equal ones fix the value
        - step: Distance of the allowed values, counted from min; empty for any value
    """

    __identifier__ = "com.pfd.input"
    NODE_NAME = stored("Design Variable")
    KIND = tr("Design variable")

    def __init__(self) -> None:
        super().__init__()
        self.create_property("var_name", "x")
        self.create_property("unit", "-")
        self.create_property("min", "0.0")
        self.create_property("max", "10.0")
        self.create_property("step", "")
        self.add_output("x")
        self.set_name("x")

    def fact(self) -> str:
        lower, upper, unit = (self._text(name) for name in ("min", "max", "unit"))
        if lower == upper:
            return _with_unit(_number(lower), unit)
        values = tr("{number} to {number_2}", number=_number(lower), number_2=_with_unit(_number(upper), unit))
        step = self._text("step")
        return tr("{values}, step {step}", values=values, step=_number(step)) if step else values


class OutputNode(_Variable):
    """
    A quantity of interest: a result that is limited, minimized or maximized.

    Node Properties:
        - var_name: Variable name used in generated code
        - unit: Physical unit of the variable
        - req_min / req_max: Limits a good design must keep
        - objective_mode, minimize, maximize: its role in the optimization
    """

    __identifier__ = "com.pfd.output"
    NODE_NAME = stored("Quantity of Interest")
    KIND = tr("Quantity of interest")

    def __init__(self) -> None:
        super().__init__()
        self.create_property("var_name", "y")
        self.create_property("unit", "-")
        self.create_property("req_min", "-inf")
        self.create_property("req_max", "inf")
        self.create_property("minimize", False)
        self.create_property("maximize", False)
        self.create_property("show_in_legend", True)
        self.create_property("objective_mode", OBJECTIVE_MODES[0])
        self.add_input("y")
        self.set_name("y")

    def fact(self) -> str:
        low, high = (_limit(self._text(name)) for name in ("req_min", "req_max"))
        last = _with_unit(high or low, self._text("unit"))
        if low and high:
            limit = tr("{low} to {high}", low=low, high=last)
        elif low or high:
            limit = f"\u2265 {last}" if low else f"\u2264 {last}"
        else:
            limit = ""
        role = self._text("objective_mode")
        if role in OBJECTIVE_MODES[1:]:
            return listed((shown_value(role), limit)) if limit else shown_value(role)
        return limit or tr("No limit")

    def set_property(self, name, value, push_undo=True):
        """Set a property; files hold the role as a choice and as two flags."""
        super().set_property(name, value, push_undo)
        if name == "objective_mode":
            super().set_property("minimize", value == "Minimize", push_undo)
            super().set_property("maximize", value == "Maximize", push_undo)
        elif name in ("minimize", "maximize"):
            if value:
                super().set_property("maximize" if name == "minimize" else "minimize", False, push_undo)
            super().set_property("objective_mode", self._stored_role(), push_undo)

    def after_loading(self) -> None:
        """Older files have the role only as flags."""
        self.model.set_property("objective_mode", self._stored_role())
        super().after_loading()

    def _stored_role(self) -> str:
        if self.get_property("minimize"):
            return "Minimize"
        return "Maximize" if self.get_property("maximize") else OBJECTIVE_MODES[0]


class IntermediateNode(_Variable):
    """
    An intermediate variable: passes a value on, under a name of its own.

    Node Properties:
        - var_name: Variable name for this intermediate value
        - unit: Physical unit of the intermediate variable
        - start: Initial guess if the variable is part of a loop; empty for 1
    """

    __identifier__ = "com.pfd.intermediate"
    NODE_NAME = stored("Intermediate Variable")
    KIND = tr("Intermediate variable")

    def __init__(self) -> None:
        super().__init__()
        self.create_property("var_name", "z")
        self.create_property("unit", "-")
        self.create_property("start", "")
        self.add_input("z")
        self.add_output("z")
        self.set_name("z")

    def fact(self) -> str:
        return unit_text(self._text("unit"))


def _number(text: str) -> str:
    """The number as a card prints it, or the text if it is none."""
    value = read_number(text)
    return number_text(value) if value is not None else text or "?"


def _limit(text: str) -> str:
    try:
        return _number(text) if text and math.isfinite(float(text)) else ""
    except ValueError:
        return text


def _with_unit(text: str, unit: str) -> str:
    return f"{text} {unit_text(unit)}".rstrip()
