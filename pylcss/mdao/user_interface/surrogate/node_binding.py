# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Tie data sets and trained models to the function block they belong to."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pylcss.mdao.surrogate_modeling import AUTOMATIC, OWN_ARCHITECTURE
from pylcss.mdao.surrogate_modeling.storage import save_surrogate
from pylcss.mdao.system_modeling.block_properties import block_code
from pylcss.translation import N_, stored, tr, tr_name

__all__ = [
    "METHOD_LABELS",
    "NodeBinding",
    "attach_surrogate",
    "exchange_surrogates",
    "port_names",
]

METHOD_LABELS = {
    AUTOMATIC: N_("Automatic"),
    OWN_ARCHITECTURE: N_("Neural network with your own layers"),
}


def port_names(node: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the input and output port names of a block."""
    return (
        tuple(port.name() for port in node.input_ports()),
        tuple(port.name() for port in node.output_ports()),
    )


@dataclass(frozen=True)
class NodeBinding:
    """The block a data set, and every model trained on it, was made for.

    ``code`` is None for a file, whose data do not depend on the block's function.
    """

    node: Any
    system: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    code: str | None = None

    @classmethod
    def to_node(cls, node: Any, system: str, *, generated: bool) -> NodeBinding:
        """Bind data that ``node`` gave, or that were loaded for it."""
        code = block_code(node) if generated else None
        return cls(node, system, *port_names(node), code)

    @property
    def label(self) -> str:
        """Name the block for messages."""
        return tr("'{name}' in system '{system}'", name=tr_name(self.node.name()), system=self.system)

    def mismatch(self, node: Any) -> str | None:
        """Return why data and model must not be used for ``node``, if so."""
        if node is not self.node:
            return tr(
                "The samples and the result belong to {label}. Choose that function, or train again.",
                label=self.label,
            )
        inputs, outputs = port_names(node)
        if (inputs, outputs) != (self.input_names, self.output_names):
            return tr(
                "The samples have {flow}, but '{name}' has {flow_2}. Train again, or load "
                "another file.",
                flow=_flow(self.input_names, self.output_names),
                name=tr_name(node.name()),
                flow_2=_flow(inputs, outputs),
            )
        if self.code is not None and block_code(node) != self.code:
            return tr(
                "'{name}' changed after the surrogate was trained. Train again.",
                name=tr_name(node.name()),
            )
        return None


def attach_surrogate(node: Any, model: Any, method: str) -> None:
    """Save a trained model and make its block use it."""
    model.domain.require_ports(*port_names(node))
    _use(node, save_surrogate(model, node.name()), model, method)
    node.set_property("use_surrogate", True)


def exchange_surrogates(
    nodes: Iterable[Any], models: Mapping[str, Any]
) -> list[tuple[Any, Any]]:
    """Give blocks a better version of the surrogate they use.

    The keys of ``models`` are the files that the blocks hold now. Returns every
    changed block with its new surrogate.
    """
    paths: dict[str, str] = {}
    changed = []
    for node in nodes:
        old = str(node.get_property("surrogate_model_path") or "")
        if old in models and node.get_property("use_surrogate"):
            if old not in paths:
                paths[old] = save_surrogate(models[old], node.name())
            _use(node, paths[old], models[old], AUTOMATIC)  # networks do not learn more
            changed.append((node, models[old]))
    return changed


def _use(node: Any, path: str, model: Any, method: str) -> None:
    node.set_property("surrogate_model_path", path)
    node.set_property(
        "surrogate_status",
        stored("Trained ({algorithm}, R²={fit})", algorithm=METHOD_LABELS[method], fit=f"{model.r2:.2f}"),
    )


def _flow(inputs: tuple[str, ...], outputs: tuple[str, ...]) -> str:
    return f"{', '.join(inputs)} → {', '.join(outputs)}"
