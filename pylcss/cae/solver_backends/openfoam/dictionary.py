# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Write OpenFOAM files from Python values.

A dict becomes a block, a list or tuple a list in round brackets, True and False become ``yes`` and
``no``. A string is written as it stands, so ``"uniform (1 0 0)"`` stays one entry. A keyword that is
a pattern brings its own quotes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["dimensions", "entry", "uniform", "word", "write_dictionary", "write_field"]

_HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {kind};
    object      {name};
}}
"""


def word(text: str, fallback: str = "patch") -> str:
    """A name that OpenFOAM accepts for a patch."""
    plain = re.sub(r"\W+", "_", text, flags=re.ASCII).strip("_")
    if not plain:
        return fallback
    return plain if plain[0].isalpha() else f"{fallback}_{plain}"


def _value(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.10g}"
    if isinstance(value, (list, tuple, np.ndarray)):
        return "(" + " ".join(_value(item) for item in value) + ")"
    return str(value)


def entry(name: str, value: Any, indent: int = 0) -> str:
    """One keyword with its value, or a block."""
    pad = "    " * indent
    if isinstance(value, Mapping):
        inside = "".join(entry(key, item, indent + 1) for key, item in value.items())
        return f"{pad}{name}\n{pad}{{\n{inside}{pad}}}\n"
    if isinstance(value, (list, tuple)) and value and all(isinstance(item, Mapping) for item in value):
        blocks = "".join(
            f"{pad}    {{\n" + "".join(entry(key, part, indent + 2) for key, part in item.items()) + f"{pad}    }}\n"
            for item in value)
        return f"{pad}{name}\n{pad}(\n{blocks}{pad});\n"
    return f"{pad}{name:<15} {_value(value)};\n"


def write_dictionary(path: Path, data: Mapping[str, Any], *, kind: str = "dictionary") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _HEADER.format(kind=kind, name=path.name) + "\n" + "\n".join(
        entry(key, value) for key, value in data.items())
    path.write_text(text, encoding="utf-8", newline="\n")


def dimensions(*powers: int) -> str:
    """Powers of kg, m, s and K."""
    padded = [*powers, 0, 0, 0, 0][:4]
    return "[" + " ".join(str(power) for power in (*padded, 0, 0, 0)) + "]"


def uniform(value: Any) -> str:
    return "uniform " + _value(value)


def write_field(path: Path, unit: str, initial: Any, patches: Mapping[str, Mapping[str, Any]]) -> None:
    """A field at the start time, with its value inside and its condition on every patch."""
    kind = "volVectorField" if isinstance(initial, (list, tuple, np.ndarray)) else "volScalarField"
    write_dictionary(path, {
        "dimensions": unit, "internalField": uniform(initial), "boundaryField": patches}, kind=kind)
