# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Read tables with samples and pick the columns of a function from them."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .contracts import FloatArray

# A comma comes last because it can also be a decimal sign.
_SEPARATORS = ("\t", ";", "|", ",")
_UNIT = re.compile(r"[\[(][^\])]*[\])]\s*$")
_DECIMAL_COMMA = re.compile(r"[+-]?\d+,\d+(?:[eE][+-]?\d+)?")


def _separator(text: str) -> str:
    """Return the character that splits every line into the same number of columns."""
    lines = [line for line in text.splitlines() if line.strip()][:200]
    for separator in _SEPARATORS:
        counts = {len(row) for row in csv.reader(lines, delimiter=separator)}
        if len(counts) == 1 and counts.pop() > 1:
            return separator
    counts = {len(line.split()) for line in lines}
    if len(counts) == 1 and counts.pop() > 1:
        return r"\s+"
    raise ValueError(
        "The columns of this file could not be told apart. Separate them with the "
        "same character in every line: tab, semicolon, vertical bar, comma, or spaces."
    )


def _uses_decimal_comma(frame: pd.DataFrame) -> bool:
    return any(
        frame[column].dropna().astype(str).str.fullmatch(_DECIMAL_COMMA).any()
        for column in frame.select_dtypes(exclude="number")
    )


def _uses_header(names: Sequence[object]) -> bool:
    """Tell a line of column names from the first sample."""
    try:
        [float(str(name).replace(",", ".")) for name in names]
    except ValueError:
        return True
    return False


def load_table(filepath: str | Path) -> pd.DataFrame:
    """Load a table; the file extension decides the format."""
    path = Path(filepath)
    readers = {
        ".csv": _read_text,
        ".tsv": _read_text,
        ".txt": _read_text,
        ".xlsx": _read_excel,
        ".json": _read_json,
        ".npy": _read_array,
        ".npz": _read_arrays,
    }
    if path.suffix.lower() not in readers:
        raise ValueError(
            f"Files of type '{path.suffix}' cannot be read. Use one of: {', '.join(readers)}"
        )
    table = readers[path.suffix.lower()](path)
    table.columns = [str(name).strip() for name in table.columns]
    twice = table.columns[table.columns.duplicated()]
    if len(twice):
        raise ValueError(f"The file has two columns with the name {twice[0]}.")
    return table


def _read_text(path: Path) -> pd.DataFrame:
    """Read a text table; one rule finds its separator and decimal sign."""
    content = path.read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")  # what Excel writes on Windows
    separator = _separator(text)

    def read(**options: str) -> pd.DataFrame:
        table = pd.read_csv(
            io.StringIO(text), sep=separator, skipinitialspace=True, header=None, nrows=1, dtype=str
        )
        header = _uses_header(table.iloc[0])
        table = pd.read_csv(
            io.StringIO(text),
            sep=separator,
            skipinitialspace=True,
            header=0 if header else None,
            **options,
        )
        return table if header else _with_numbered_columns(table)

    frame = read()
    if separator != "," and _uses_decimal_comma(frame):
        frame = read(decimal=",")
    return frame


def _read_excel(path: Path) -> pd.DataFrame:
    table = pd.read_excel(path)
    if _uses_header(table.columns):
        return table
    return _with_numbered_columns(pd.read_excel(path, header=None))


def _read_json(path: Path) -> pd.DataFrame:
    """Read records, columns, or an object with ``inputs`` and ``outputs``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, (list, dict)):
        raise ValueError("The JSON file has no table.")
    if isinstance(raw, dict) and {"inputs", "outputs"} <= raw.keys():
        return pd.concat([pd.DataFrame(raw["inputs"]), pd.DataFrame(raw["outputs"])], axis=1)
    return pd.DataFrame(raw)


def _read_array(path: Path) -> pd.DataFrame:
    array = np.load(path)
    if array.ndim != 2:
        raise ValueError(f"The NumPy array has the wrong number of dimensions: {array.ndim}")
    return _with_numbered_columns(pd.DataFrame(array))


def _read_arrays(path: Path) -> pd.DataFrame:
    columns: dict[str, np.ndarray] = {}
    with np.load(path) as arrays:
        for name, array in arrays.items():
            if array.ndim == 1:
                columns[name] = array
            elif array.ndim == 2:
                columns.update({f"{name}_{i + 1}": part for i, part in enumerate(array.T)})
    if not columns:
        raise ValueError("The file has no arrays with one or two dimensions.")
    return pd.DataFrame(columns)


def _with_numbered_columns(table: pd.DataFrame) -> pd.DataFrame:
    return table.set_axis([f"Column {i + 1}" for i in range(table.shape[1])], axis=1)


def numeric_columns(table: pd.DataFrame) -> list[str]:
    """Return the columns that hold numbers in most rows."""
    return [
        name
        for name, column in table.items()
        if pd.to_numeric(column, errors="coerce").notna().mean() > 0.5
    ]


def assign_columns(
    table: pd.DataFrame, inputs: Sequence[str], outputs: Sequence[str]
) -> dict[str, str]:
    """Return a column for every port of a function, as far as there are enough.

    Columns with the name of a port come first. The other ports take the columns that
    are left: the inputs from the first one on, and the outputs the last ones.
    """
    left = numeric_columns(table)
    columns: dict[str, str] = {}
    for port in (*outputs, *inputs):
        fits = (
            [name for name in left if name == port]
            or [name for name in left if same_name(name, port)]
            or [name for name in left if _plain(name).startswith(_plain(port))]
        )
        if fits:
            columns[port] = fits[0]
            left.remove(fits[0])
    open_outputs = [port for port in outputs if port not in columns]
    last = left[max(len(left) - len(open_outputs), 0) :]
    columns.update(zip(open_outputs, last))
    first = left[: len(left) - len(last)]
    columns.update(zip([port for port in inputs if port not in columns], first))
    return columns


def same_name(column: str, port: str) -> bool:
    """Compare without upper and lower case and without a unit in brackets."""
    return _plain(column) == _plain(port)


def _plain(name: str) -> str:
    return _UNIT.sub("", name).strip().casefold()


@dataclass(frozen=True)
class TableSamples:
    X: FloatArray
    y: FloatArray
    X_test: FloatArray
    y_test: FloatArray
    left_out: int  # rows without a number in every chosen column


def take_samples(
    table: pd.DataFrame,
    input_columns: Sequence[str],
    output_columns: Sequence[str],
    test_share: float = 0.0,
) -> TableSamples:
    """Return the complete rows; ``test_share`` of them, chosen at random, to test."""
    if not 0 <= test_share < 1:
        raise ValueError("The share of rows for testing must be at least 0 and below 1.")
    chosen = table[[*input_columns, *output_columns]]
    rows = chosen.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    complete = rows[np.isfinite(rows).all(axis=1)]
    test = round(test_share * len(complete))
    if len(complete) - test < 2:
        raise ValueError(
            f"Only {len(complete)} rows have a number in every chosen column. At least 2 "
            "are needed for training."
        )
    order = np.random.default_rng(0).permutation(len(complete))
    X, y = np.hsplit(complete, [len(input_columns)])
    tested, trained = np.sort(order[:test]), np.sort(order[test:])
    return TableSamples(
        X[trained], y[trained], X[tested], y[tested], len(rows) - len(complete)
    )


__all__ = [
    "TableSamples",
    "assign_columns",
    "load_table",
    "numeric_columns",
    "same_name",
    "take_samples",
]
