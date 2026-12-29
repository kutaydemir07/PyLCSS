# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Change the ports of a block in place, so that their wires stay, with undo.

NodeGraphQt can only delete a port and add another one, which loses the wires and the
order of the ports and cannot be undone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from NodeGraphQt import Port
from PySide6 import QtGui

from pylcss.mdao.system_modeling.function_code import rename_in_code
from pylcss.translation import tr

__all__ = ["name_after_variable", "name_ports_of_variable", "one_step", "rename_variable", "set_ports"]

_Ports = list[tuple[Port, str]]  # each port with its name


@contextmanager
def one_step(graph: Any, text: str) -> Iterator[None]:
    """Everything that is changed inside is one step to undo."""
    graph.undo_stack().beginMacro(text)
    try:
        yield
    finally:
        graph.undo_stack().endMacro()


class _SetPorts(QtGui.QUndoCommand):
    """Give a block these ports, with these names, in this order."""

    def __init__(self, node: Any, before: tuple[_Ports, _Ports], after: tuple[_Ports, _Ports]) -> None:
        super().__init__(tr("Change ports"))
        self._node, self._before, self._after = node, before, after
        view = node.view
        self._labels = {**view._input_items, **view._output_items}

    def undo(self) -> None:
        self._apply(self._before)

    def redo(self) -> None:
        self._apply(self._after)

    def _apply(self, ports: tuple[_Ports, _Ports]) -> None:
        node, view = self._node, self._node.view
        for wanted, listed, models, items in (
            (ports[0], node._inputs, node.model.inputs, view._input_items),
            (ports[1], node._outputs, node.model.outputs, view._output_items),
        ):
            _tell_other_ends(node, listed, dict(wanted))
            self._show([port for port, _name in wanted], items)
            listed[:] = [port for port, _name in wanted]
            models.clear()
            for port, name in wanted:
                port.model.name = port.view.name = name
                self._labels[port.view].setPlainText(name)
                models[name] = port.model
        node.refresh_card()

    def _show(self, ports: Sequence[Port], items: dict[Any, Any]) -> None:
        """Let the card draw exactly these ports."""
        views = [port.view for port in ports]
        for view in items:
            if view not in views:
                for item in (view, self._labels[view]):
                    item.setParentItem(None)
                    if item.scene() is not None:
                        item.scene().removeItem(item)
        for view in views:
            if view not in items:
                view.setParentItem(self._node.view)
                self._labels[view].setParentItem(self._node.view)
        items.clear()
        items.update((view, self._labels[view]) for view in views)


def _tell_other_ends(node: Any, ports: Sequence[Port], names: dict[Port, str]) -> None:
    """The port at the other end of a wire knows this one by its name."""
    new_names = {port.name(): names[port] for port in ports if port in names}
    known = {id(names): names for port in ports for other in port.connected_ports()
             for names in [other.model.connected_ports[node.id]]}
    for names_there in known.values():
        names_there[:] = [new_names.get(name, name) for name in names_there]


def set_ports(node: Any, inputs: Sequence[tuple[Port | None, str]],
              outputs: Sequence[tuple[Port | None, str]], *, undo: bool = True) -> None:
    """Give a block these ports, in this order; None stands for a new port.

    A port that is not listed is removed together with its wires. The names must
    differ within the inputs and within the outputs.
    """
    before = _ports_of(node)
    wanted = (list(inputs), list(outputs))
    if wanted == before:
        return
    for listed, kept in zip(before, wanted):
        for port, _name in listed:
            if all(port is not other for other, _new_name in kept):
                port.clear_connections(push_undo=undo)
    after = _with_new_ports(wanted[0], node.add_input), _with_new_ports(wanted[1], node.add_output)
    change = _SetPorts(node, before, after)
    if undo:
        node.graph.undo_stack().push(change)
    else:
        change.redo()


def _ports_of(node: Any) -> tuple[_Ports, _Ports]:
    return ([(port, port.name()) for port in node.input_ports()],
            [(port, port.name()) for port in node.output_ports()])


def _with_new_ports(ports: Sequence[tuple[Port | None, str]], add: Callable[[str], Port]) -> _Ports:
    # A port that goes may still have the name of a new one.
    return [(port or add(f"new port {place}"), name) for place, (port, name) in enumerate(ports)]


def rename_variable(node: Any, name: str) -> None:
    """Rename a variable together with the ports that are wired to it, as one step."""
    old = node.variable_name()
    wired = [other for port in (*node.input_ports(), *node.output_ports())
             for other in port.connected_ports() if other.name() == old]
    for port in wired:
        _rename_port(port, name)
    name_ports_of_variable(node, name)


def name_ports_of_variable(node: Any, name: str, *, undo: bool = True) -> None:
    """The ports of a variable have its name; also corrects them in older files."""
    set_ports(node, [(port, name) for port in node.input_ports()],
              [(port, name) for port in node.output_ports()], undo=undo)


def name_after_variable(source: Port, target: Port) -> None:
    """Give the port of a function the name of the variable that was wired to it.

    The first wire of an output names it; the other ones only read the same value.
    """
    for port, variable in ((source, target.node()), (target, source.node())):
        if len(port.connected_ports()) == 1 and variable.variable_name():
            _rename_port(port, variable.variable_name())


def _rename_port(port: Port, name: str) -> None:
    """Rename a port of a function and its variable in the code, if the code allows it."""
    node, old = port.node(), port.name()
    if not node.has_property("code_content") or name == old:
        return
    inputs, outputs = _ports_of(node)
    names = [other for _port, other in (*inputs, *outputs)]
    code = rename_in_code(str(node.get_property("code_content")), old, name)
    if name in names or names.count(old) > 1 or code is None:
        return  # the wire connects them all the same
    new = [[(other, name if other is port else kept) for other, kept in side] for side in (inputs, outputs)]
    set_ports(node, *new)
    node.set_property("code_content", code)
