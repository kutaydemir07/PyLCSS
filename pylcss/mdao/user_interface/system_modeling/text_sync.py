# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Change the blocks of a canvas to what the text of the system says."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from NodeGraphQt.base.commands import PropertyChangedCmd
from PySide6 import QtCore, QtGui

from pylcss.mdao.system_modeling.system_description import (
    INPUT,
    INTERMEDIATE,
    OUTPUT,
    ROLES,
    Function,
    Item,
    SystemDescription,
    Variable,
    describe,
    described_nodes,
    match_items,
)
from pylcss.translation import tr

from .canvas import ModelGraph, put_in_order
from .nodes import OBJECTIVE_MODES, CustomBlockNode, InputNode, IntermediateNode, OutputNode
from .ports import name_ports_of_variable, set_ports

__all__ = ["BlockWriter"]

_CLASSES = {INPUT: InputNode, INTERMEDIATE: IntermediateNode, OUTPUT: OutputNode}
_GAP = 24.0


class _TextEdit(QtGui.QUndoCommand):
    """Every change that one visit to the text makes to the blocks: one step to undo.

    The changes have a history of their own, which grows while the person types.
    """

    def __init__(self, graph: Any) -> None:
        super().__init__(tr("Edit as text"))
        self._graph = graph
        self._steps = QtGui.QUndoStack()
        # Blocks that come back would stand last, which is another order for the analyses.
        self._order_before = self._order_after = list(graph.model.nodes)

    @contextmanager
    def recording(self) -> Iterator[None]:
        """Let the graph write its changes into this step."""
        with _silent(self._graph):
            history = self._graph._undo_stack
            self._graph._undo_stack = self._steps
            try:
                yield
            finally:
                self._graph._undo_stack = history

    def note_order(self) -> None:
        self._order_after = list(self._graph.model.nodes)

    def undo(self) -> None:
        with _silent(self._graph):
            while self._steps.canUndo():
                self._steps.undo()
        put_in_order(self._graph, self._order_before)

    def redo(self) -> None:
        with _silent(self._graph):
            while self._steps.canRedo():
                self._steps.redo()
        put_in_order(self._graph, self._order_after)


@contextmanager
def _silent(graph: Any) -> Iterator[None]:
    """Keep the page from renaming ports, which it does when a person wires blocks."""
    blocker = QtCore.QSignalBlocker(graph)
    try:
        yield
    finally:
        blocker.unblock()


class BlockWriter:
    """Writes a described system into one graph.

    Blocks keep their place, their surrogate and everything else that the text does not show.
    """

    def __init__(self, graph: ModelGraph) -> None:
        self.graph = graph
        self._step: _TextEdit | None = None
        self._placed: dict[str, tuple[float, float]] = {}  # where the text put a block
        self._removed: dict[tuple[str, str], Any] = {}  # may come back, as when lines are moved

    def finish_step(self) -> None:
        """Make the next change a new step to undo."""
        self._step = None

    def write(self, system: SystemDescription) -> None:
        """Make the blocks and wires equal to a description."""
        now = describe(self.graph)
        changed = {item.key: item for item in now.items} != {item.key: item for item in system.items}
        changed |= len(now.items) != len(system.items) or now.wires != system.wires
        if changed:
            stack = self.graph.undo_stack()
            is_last = self._step is not None and stack.count() == stack.index() > 0
            if not is_last or stack.command(stack.count() - 1) is not self._step:
                self._step = _TextEdit(self.graph)
                with self._step.recording():
                    self._change(system)
                stack.push(self._step)
            else:
                with self._step.recording():
                    self._change(system)
            self.sort(system)

    def _change(self, system: SystemDescription) -> None:
        described = described_nodes(self.graph)
        matched = match_items([item for item, _node in described], system.items)
        for place, (item, node) in enumerate(described):
            if place not in matched.values():
                self._removed[item.key] = node
                self.graph.delete_node(node)
        nodes: dict[tuple[str, str], Any] = {}
        created: list[Any] = []
        for place, item in enumerate(system.items):
            if place in matched:
                before, node = described[matched[place]]
                self._update(node, before, item)
            else:
                old = self._removed.pop(item.key, None)
                node = self._create(item, old)
                if old is None:
                    created.append(node)
                elif self._placed.get(old.id) == tuple(old.pos()):
                    self._placed[node.id] = self._placed.pop(old.id)
            node.refresh_card()
            nodes[item.key] = node
        self._connect(system, nodes)
        if created:
            self._place(created)

    # -- blocks ----------------------------------------------------------------
    def _create(self, item: Item, old: Any | None) -> Any:
        """A new block for an item, with whatever the text does not say from ``old``."""
        node_class = CustomBlockNode if isinstance(item, Function) else _CLASSES[item.kind]
        kept = dict(old.model.custom_properties) if old is not None else {}
        lowest = max((node.y_pos() for node in self.graph.all_nodes()), default=0.0)
        place = old.pos() if old is not None else (0.0, lowest + 1.0)
        node_type = next(known for known in self.graph.registered_nodes()
                         if known.startswith(node_class.__identifier__))
        node = self.graph.create_node(node_type, selected=False, pos=place)
        for name, value in {**kept, **_properties(item)}.items():
            node.model.set_property(name, value)
        # The canvas would number a title that another block has too.
        node.model.name = node.view.name = _title(item)
        _set_port_names(node, item)
        return node

    def _update(self, node: Any, before: Item, item: Item) -> None:
        """Set only what the text changed, one undoable change for each property."""
        old, new = _properties(before), _properties(item)
        changes = {name: value for name, value in new.items() if value != old[name]}
        if _title(before) != _title(item):
            changes["name"] = _title(item)
        for name, value in changes.items():
            if node.get_property(name) != value:
                self.graph.undo_stack().push(PropertyChangedCmd(node, name, value))
        _set_port_names(node, item)

    def _connect(self, system: SystemDescription, nodes: dict[tuple[str, str], Any]) -> None:
        for item in system.items:
            for port in nodes[item.key].input_ports():
                source = system.wires.get((item.key, port.name() if isinstance(item, Function) else ""))
                wanted = None
                if source is not None:
                    key, name = source
                    provider = nodes[key]
                    wanted = provider.outputs()[name] if name else provider.output_ports()[0]
                connected = port.connected_ports()
                if connected == ([wanted] if wanted is not None else []):
                    continue
                for other in connected:
                    port.disconnect_from(other, emit_signal=False)
                if wanted is not None:
                    wanted.connect_to(port, emit_signal=False)

    # -- places ----------------------------------------------------------------
    def _place(self, created: list[Any]) -> None:
        """Find room for new blocks; blocks that the person placed stay where they are."""
        others = [node for node in self.graph.all_nodes() if node not in created]
        if all(self._placed.get(node.id) == tuple(node.pos()) for node in others):
            self.graph.tidy_up()
            self._placed = {node.id: tuple(node.pos()) for node in self.graph.all_nodes()}
            return
        tidy = self.graph.tidy_places()
        for node in created:
            x, y = tidy[node.id]
            # Beside the block that is nearest in a tidy picture, first in the same column.
            near = min(others, key=lambda other: (abs(tidy[other.id][0] - x), abs(tidy[other.id][1] - y)))
            spot = QtCore.QRectF(near.x_pos() + x - tidy[near.id][0], near.y_pos() + y - tidy[near.id][1],
                                 node.view.width, node.view.height)
            taken = [QtCore.QRectF(other.x_pos(), other.y_pos(), other.view.width, other.view.height)
                     for other in others]
            while hit := next((rect for rect in taken if rect.adjusted(-8, -8, 8, 8).intersects(spot)), None):
                spot.moveTop(hit.bottom() + _GAP)
            node.set_pos(spot.x(), spot.y())
            self._placed[node.id] = tuple(node.pos())
            others.append(node)

    def sort(self, system: SystemDescription) -> None:
        """Let the analyses list the variables in the order of the text."""
        by_key = {item.key: node.id for item, node in described_nodes(self.graph)}
        put_in_order(self.graph, [by_key[item.key] for item in system.items if item.key in by_key])
        if self._step is not None:
            self._step.note_order()


def _set_port_names(node: Any, item: Item) -> None:
    """Give a block the ports of an item; those that keep their name keep their wires."""
    if isinstance(item, Function):
        inputs, outputs = node.inputs(), node.outputs()
        set_ports(node, [(inputs.get(name), name) for name in item.inputs],
                  [(outputs.get(name), name) for name in item.outputs])
    else:
        name_ports_of_variable(node, item.name)


def _title(item: Item) -> str:
    return item.name if isinstance(item, Function) else item.label or item.name


def _properties(item: Item) -> dict[str, Any]:
    if isinstance(item, Function):
        return {
            "code_content": item.code,
            "use_surrogate": item.surrogate,
        }
    values: dict[str, Any] = {"var_name": item.name, "unit": item.unit}
    if item.kind == INPUT:
        values |= {"min": item.lower, "max": item.upper, "step": item.step}
    elif item.kind == OUTPUT:
        values |= {"req_min": item.lower, "req_max": item.upper, "objective_mode": _objective_mode(item)}
        values |= {role: item.role == role for role in ROLES}
    else:
        values["start"] = item.start
    return values


def _objective_mode(item: Variable) -> str:
    return OBJECTIVE_MODES[ROLES.index(item.role) + 1 if item.role else 0]
