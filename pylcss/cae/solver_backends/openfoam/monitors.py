# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The numbers that a run writes at every step: residuals, flow rates, pressures, forces and heat."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

__all__ = ["TURBULENCE_RESIDUALS", "Table", "TableReader"]

Table = tuple[list[str], np.ndarray]  # column names and rows; the first column is the step or time
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)")


# Their residuals often stay at 1e-3 in a flow that no longer changes, because the limiter of the scheme
# keeps switching. They have no part in the decision whether a flow is solved.
TURBULENCE_RESIDUALS = frozenset({"k", "omega", "epsilon", "nuTilda"})


class TableReader:
    """Follows the tables of the function objects in ``postProcessing`` while they grow."""

    def __init__(self, folder: Path) -> None:
        self._root = Path(folder) / "postProcessing"
        self._places: dict[Path, int] = {}
        self._names: dict[str, list[str]] = {}
        self._rows: dict[str, list[list[float]]] = {}

    def update(self) -> bool:
        """Read what was added; whether there was anything."""
        added = False
        for path in sorted(self._root.glob("*/*/*.dat")) if self._root.is_dir() else ():
            name = path.parts[-3]
            if path.stem in {"yPlus", "wallShearStress"} or name == "points":
                continue
            if path.stem in {"force", "moment"}:
                name = f"{name}.{path.stem}"
            added |= self._follow(path, name)
        return added

    def _follow(self, path: Path, name: str) -> bool:
        place = self._places.get(path, 0)
        try:
            if path.stat().st_size <= place:
                return False
            with path.open("rb") as stream:
                stream.seek(place)
                data = stream.read()
        except OSError:
            return False
        end = data.rfind(b"\n") + 1  # a line may be half written
        self._places[path] = place + end
        rows = self._rows.setdefault(name, [])
        before = len(rows)
        for line in data[:end].decode("ascii", errors="replace").splitlines():
            if line.startswith("#"):
                titles = line[1:].split()
                if titles and titles[0] == "Time":
                    self._names[name] = titles
                continue
            values = [float(item) for item in _NUMBER.findall(re.sub(r"\b(?:true|false)\b", "", line.replace("(", " ").replace(")", " ")))]
            if values and (not rows or len(values) == len(rows[0])):
                rows.append(values)
        return len(rows) > before

    def table(self, name: str) -> np.ndarray:
        """All rows of a monitor, with the step or time in the first column."""
        rows = self._rows.get(name)
        return np.asarray(rows, float) if rows else np.empty((0, 2))

    def names(self) -> list[str]:
        return sorted(self._rows)

    def residuals(self) -> dict[str, np.ndarray]:
        """``(step, first residual)`` of every solved quantity."""
        titles = [title for title in self._names.get("residuals", ())
                  if not title.endswith(("_solver", "_converged"))]
        table = self._numeric_residuals(titles)
        found = {}
        for column, title in enumerate(titles):
            if title.endswith("_initial"):
                found[title.removesuffix("_initial")] = table[:, [0, column]]
        return found

    def _numeric_residuals(self, titles: list[str]) -> np.ndarray:
        table = self.table("residuals")
        return table[:, :len(titles)] if table.shape[1] >= len(titles) else np.empty((0, max(len(titles), 1)))
