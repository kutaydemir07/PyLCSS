# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Compile the systems of a model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging

from .block_properties import GraphCompilationError
from .compiler import GraphBuilder
from .text_parser import text_errors
from .types import CompiledModel, SystemRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompilationFailure:
    system_name: str
    reason: str


class ModelCompilationError(RuntimeError):
    """Raised after one or more graphs fail to compile."""

    def __init__(self, failures: Sequence[CompilationFailure]) -> None:
        self.failures = tuple(failures)
        super().__init__("\n".join(f"{failure.system_name}: {failure.reason}" for failure in self.failures))


def compile_systems(
    systems: Sequence[SystemRecord], *, inner_values: bool = False
) -> list[CompiledModel]:
    """Compile the systems; one error lists the problems of all of them.

    With ``inner_values``, the models also return what they calculate on the way.
    """

    models: list[CompiledModel] = []
    failures: list[CompilationFailure] = []

    for index, system in enumerate(systems):
        system_name = str(system.get("name") or f"System {index + 1}")
        try:
            for problem in text_errors(system.get("text")):
                raise GraphCompilationError(f"Line {problem.line} of the text: {problem.message}")
            builder = GraphBuilder(system["graph"])
            code, inputs, outputs = builder.build_system_model(
                function_name=f"system_function_{index}",
                inner_values=(f"{system_name}: " if len(systems) > 1 else "") if inner_values else None,
            )
            models.append(
                {
                    "name": system_name,
                    "code": code,
                    "inputs": inputs,
                    "outputs": outputs,
                }
            )
        except GraphCompilationError as exc:  # something in the model
            failures.append(CompilationFailure(system_name, str(exc)))
        except Exception as exc:
            logger.exception("Failed to compile system %r", system_name)
            failures.append(CompilationFailure(system_name, str(exc)))

    if failures:
        raise ModelCompilationError(failures)
    return models


__all__ = [
    "CompilationFailure",
    "ModelCompilationError",
    "compile_systems",
]
