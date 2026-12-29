# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The plies of a laminate and their short code, such as [0/45/-45/90]s (ASTM D6507)."""

from __future__ import annotations

import re
from typing import Any

from .settings import StudyError

MAXIMUM_PLIES = 500
_TOKEN = re.compile(r"\s*(?:(?P<turn>±|\+/-|\+-|∓|-/\+|-\+)?(?P<angle>[+-]?\d+(?:\.\d+)?)(?:_(?P<times>\d+))?|(?P<sign>[\[\](),/]))")
_ENDING = re.compile(r"\s*(?:_?(?P<before>\d+))?\s*(?P<kind>[sStT])?(?P<after>\d+)?")


class _Reader:
    def __init__(self, text: str) -> None:
        self.text, self.at = text, 0

    def problem(self) -> StudyError:
        return StudyError(f"The layup {self.text.strip()!r} cannot be read. Write it like [0/45/-45/90]s or [0/90]2s.")

    def sign(self, choices: str) -> str | None:
        """The next character when it is one of *choices*, which is then read."""
        rest = self.text[self.at:]
        stripped = rest.lstrip()
        if not stripped or stripped[0] not in choices:
            return None
        self.at += len(rest) - len(stripped) + 1
        return stripped[0]

    def plies(self) -> list[float]:
        angles = self.item()
        while self.sign("/,"):
            angles += self.item()
        return angles

    def item(self) -> list[float]:
        opened = self.sign("([")
        if opened:
            angles = self.plies()
            if not self.sign(")" if opened == "(" else "]"):
                raise self.problem()
            return self.ending(angles)
        token = _TOKEN.match(self.text, self.at)
        if token is None or token["angle"] is None:
            raise self.problem()
        self.at = token.end()
        angle = float(token["angle"])
        angles = [angle]
        if token["turn"]:
            angles = [-angle, angle] if token["turn"].startswith(("∓", "-")) else [angle, -angle]
        return self.repeated(angles, token["times"])

    def ending(self, angles: list[float]) -> list[float]:
        """The number of repetitions and the s for symmetric after a bracket."""
        ending = _ENDING.match(self.text, self.at)
        self.at = ending.end()
        angles = self.repeated(angles, ending["before"])
        if (ending["kind"] or "").lower() == "s":
            angles = angles + angles[::-1]
        return self.repeated(angles, ending["after"])

    def repeated(self, angles: list[float], times: str | None) -> list[float]:
        count = int(times or 1)
        if not 1 <= count * len(angles) <= MAXIMUM_PLIES:
            raise StudyError(f"A layup can have 1 to {MAXIMUM_PLIES} plies.")
        return angles * count


def read_layup(text: str) -> list[float]:
    """The ply angles of a layup code in degrees, from the bottom to the top."""
    if not text.strip():
        return []
    reader = _Reader(text)
    angles = reader.plies()
    if reader.text[reader.at:].strip():
        raise reader.problem()
    return angles


def layup_code(angles: list[float]) -> str:
    """The shortest code of the kinds [...], [...]s, [...]2 and [...]2s."""
    if not angles:
        return ""
    half = len(angles) // 2
    symmetric = len(angles) % 2 == 0 and angles[:half] == angles[half:][::-1]
    group = angles[:half] if symmetric else angles
    length = next(size for size in range(1, len(group) + 1)
                  if len(group) % size == 0 and group[:size] * (len(group) // size) == group)
    times = len(group) // length
    return f"[{'/'.join(f'{angle:g}' for angle in group[:length])}]{times if times > 1 else ''}{'s' if symmetric else ''}"


def ply_values(plies: Any) -> list[tuple[float, float]]:
    """``(angle, thickness)`` of each ply of a stored stack."""
    return [(float(ply.get("angle") or 0.0), float(ply.get("thickness") or 0.0)) for ply in plies or []]


__all__ = ["MAXIMUM_PLIES", "layup_code", "ply_values", "read_layup"]
