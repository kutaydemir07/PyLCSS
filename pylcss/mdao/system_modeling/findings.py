# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What the checks of a model report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Finding:
    """One point, the system that it is in and the block that it is about."""

    text: str
    system: str = ""  # empty if there is only one, or if it concerns several
    block: str = ""  # its id in the graph

    def __str__(self) -> str:
        return f"{self.system}: {self.text}" if self.system else self.text


@dataclass(frozen=True)
class ValidationReport:
    """What the checks found.

    ``errors`` stop a build. ``warnings`` point to a probable mistake. ``notes``
    state what the model does by itself, such as a unit conversion.
    """

    errors: tuple[Finding, ...] = ()
    warnings: tuple[Finding, ...] = ()
    notes: tuple[Finding, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors


@dataclass
class Findings:
    """Collects the points while the checks run."""

    system: str = ""  # of the points that follow
    _errors: list[Finding] = field(default_factory=list)
    _warnings: list[Finding] = field(default_factory=list)
    _notes: list[Finding] = field(default_factory=list)

    def error(self, text: object, node: Any = None) -> None:
        self._errors.append(self._finding(text, node))

    def warning(self, text: object, node: Any = None) -> None:
        self._warnings.append(self._finding(text, node))

    def note(self, text: object, node: Any = None) -> None:
        self._notes.append(self._finding(text, node))

    def _finding(self, text: object, node: Any) -> Finding:
        return Finding(str(text), self.system, "" if node is None else node.id)

    def report(self) -> ValidationReport:
        return ValidationReport(*(tuple(dict.fromkeys(points)) for points in (
            self._errors, self._warnings, self._notes)))


__all__ = ["Finding", "Findings", "ValidationReport"]
