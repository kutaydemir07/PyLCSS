# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Run one function block inside its system to get samples.

A block is sampled through its system: the design variables of the system vary,
and the values that reach the block's ports become the training inputs. Both
sets of numbers can differ in count, order, unit, and range.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
import hashlib
import itertools
import logging
import math
import time
from typing import Any, NamedTuple

import networkx as nx
import numpy as np
from scipy.stats import qmc

from pylcss.cae.studies import runtime as cad
from pylcss.mdao.batch import BatchEvaluator
from pylcss.mdao.steps import nearest_step, step_count
from pylcss.mdao.system_modeling.block_order import calculation_order, connection_graph
from pylcss.mdao.system_modeling.model import load_source_function
from pylcss.mdao.system_modeling.spy_compiler import build_spy_model

from .contracts import FloatArray, StopFlag
from .parallel_runs import fitting_runs, run_at_once

logger = logging.getLogger(__name__)

# Optimizing the design takes longer than it is worth for functions this fast.
_OPTIMIZED_ROWS = 1000
# Up to this many allowed designs are listed one by one.
_LISTED_DESIGNS = 100_000
# Starting the processes for parallel runs takes a few seconds.
_SLOW_RUN = 1.0


class InputRange(NamedTuple):
    """The values that sampling may give to one design variable."""

    lower: float
    upper: float
    step: float | None = None

    @property
    def count(self) -> float:
        """How many values there are; infinite without a step."""
        if self.lower == self.upper:
            return 1
        return step_count(*self) if self.step else math.inf

    def at(self, shares: FloatArray) -> FloatArray:
        """Return the values at these shares of the range, from 0 to below 1."""
        if self.step and self.count > 1:
            values = self.lower + self.step * np.floor(shares * self.count)
            return nearest_step(values, *self)
        return self.lower + shares * (self.upper - self.lower)


@dataclass(frozen=True)
class RunOptions:
    """How to run the designs."""

    at_once: int | None = None  # designs at the same time; None: several if the function is slow
    most_failures: int | None = None  # in a row


@dataclass(frozen=True)
class BlockRuns:
    """The runs that gave a result, one row each, and why the others did not."""

    designs: FloatArray  # with and without a result
    X: FloatArray
    y: FloatArray
    failures: dict[int, str]  # by row of the designs that were asked for
    error: str = ""  # why the runs ended early, if they did

    @property
    def count(self) -> int:
        """Number of runs, with and without a result."""
        return len(self.designs)

    @property
    def failed(self) -> list[int]:
        return list(self.failures)


@dataclass(frozen=True)
class BlockSampling:
    """Generated code, port names, and the design variables that reach one block."""

    source: str
    upstream_source: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    ranges: tuple[InputRange, ...]
    loop_block: str = ""  # its name, if what reaches the block depends on its own results

    @classmethod
    def from_graph(cls, graph: Any, node: Any) -> BlockSampling:
        """Prepare sampling of ``node`` from the design variables of ``graph``."""
        nodes = list(graph.all_nodes())
        before = nx.ancestors(connection_graph(nodes), node.id)
        input_nodes = [
            n for n in nodes if n.type_.startswith("com.pfd.input") and n.id in before
        ]
        source, inputs, outputs = build_spy_model(nodes, input_nodes, node.id)
        ranges = tuple(_range(input_node) for input_node in input_nodes)
        if all(values.count == 1 for values in ranges):
            raise ValueError(
                "All inputs of this function are fixed. A surrogate needs at least one "
                "input with a range."
            )
        without_target = [_EmptyBlock(n) if n.id == node.id else n for n in nodes]
        upstream_source, _, _ = build_spy_model(without_target, input_nodes, node.id)
        return cls(
            source,
            upstream_source,
            tuple(port["name"] for port in inputs),
            tuple(port["name"] for port in outputs),
            ranges,
            node.name() if any(step.cuts and node in step.nodes for step in calculation_order(nodes)) else "",
        )

    @property
    def varying_inputs(self) -> int:
        return sum(values.count > 1 for values in self.ranges)

    @property
    def origin(self) -> str:
        """Changes when the ranges or the blocks in front of the target change."""
        content = f"{self.upstream_source}{self.ranges}"
        return hashlib.sha256(content.encode()).hexdigest()

    def spread_designs(
        self, count: int, seed: int, known: FloatArray | None = None
    ) -> FloatArray:
        """Return designs that cover the ranges evenly and are not among the known ones.

        An optimized Latin hypercube, see Jin, Chen and Sudjianto, "An efficient
        algorithm for constructing optimal design of computer experiments" (2005).
        Steps can leave fewer than ``count`` designs.
        """
        optimization = "random-cd" if 1 < count <= _OPTIMIZED_ROWS else None
        cube = qmc.LatinHypercube(self.varying_inputs, seed=seed, optimization=optimization)
        designs = self._new_designs(cube.random(count), known)
        missing = count - len(designs)
        if missing:
            known = designs if known is None else np.vstack([known, designs])
            others = self.random_designs(max(4 * count, 1024), seed, known)
            designs = np.vstack([designs, others[:missing]])
        return designs

    def random_designs(
        self, count: int, seed: int, known: FloatArray | None = None
    ) -> FloatArray:
        """Return up to ``count`` designs that are not among the known ones."""
        varying = [values.count for values in self.ranges if values.count > 1]
        if math.prod(varying) <= _LISTED_DESIGNS:
            shares = np.array(
                list(itertools.product(*((np.arange(n) + 0.5) / n for n in varying)))
            )
            np.random.default_rng(seed).shuffle(shares)
        else:
            power = math.ceil(math.log2(count))  # Sobol points are balanced in powers of 2
            shares = qmc.Sobol(len(varying), seed=seed).random_base2(power)
        return self._new_designs(shares, known)[:count]

    def _new_designs(self, shares: FloatArray, known: FloatArray | None) -> FloatArray:
        """Return the designs at these shares of the ranges, each of them only once."""
        columns = iter(shares.T)
        designs = np.column_stack(
            [
                values.at(next(columns) if values.count > 1 else np.zeros(len(shares)))
                for values in self.ranges
            ]
        )
        if not any(values.step for values in self.ranges):
            return designs
        taken = set() if known is None else set(map(tuple, known.tolist()))
        new = []
        for index, design in enumerate(map(tuple, designs.tolist())):
            if design not in taken:
                taken.add(design)
                new.append(index)
        return designs[new]

    def run(
        self,
        designs: FloatArray,
        report: Callable[[int, int], None] = lambda _done, _failed: None,
        stopped: StopFlag = lambda: False,
        options: RunOptions = RunOptions(),
    ) -> BlockRuns:
        """Run the system for each design and record what the block gets and gives.

        Ends early on a stop, or after too many failed runs in a row, which do not count:
        they are worth another try once the cause, such as a missing program, is gone. A
        failed run gives no sample: a zero in its place would look like a jump of the function.
        """
        rows: dict[int, FloatArray] = {}
        failures: dict[int, str] = {}
        in_a_row, error = [], ""
        with closing(self._outcomes(designs, options.at_once, stopped)) as outcomes:
            for number, outcome in outcomes:
                if isinstance(outcome, str):
                    logger.warning("A sample failed: %s", outcome)
                    failures[number] = outcome
                    in_a_row.append(number)
                else:
                    rows[number] = outcome
                    in_a_row.clear()
                report(len(rows) + len(failures), len(failures))
                if options.most_failures and len(in_a_row) >= options.most_failures:
                    error = (
                        f"{len(in_a_row)} samples in a row failed. The last error was: {outcome}"
                    )
                    for number in in_a_row:
                        del failures[number]
                    break
        # Runs at the same time finish in any order; the samples keep that of the designs.
        ports = len(self.input_names) + len(self.output_names)
        samples = np.reshape([rows[number] for number in sorted(rows)], (len(rows), ports))
        X, y = np.split(samples, [len(self.input_names)], axis=1)
        done = sorted([*rows, *failures])
        return BlockRuns(designs[done], X, y, dict(sorted(failures.items())), error)

    def _outcomes(
        self, designs: FloatArray, at_once: int | None, stopped: StopFlag
    ) -> Iterator[tuple[int, FloatArray | str]]:
        """Run the designs; without a number, two runs tell whether the function is slow."""
        first = 0
        if at_once is None:
            seconds = 0.0
            for first in range(1, min(3, len(designs) + 1)):
                started = time.perf_counter()
                for _number, outcome in self._one_by_one(designs[first - 1 : first], stopped):
                    seconds = time.perf_counter() - started  # the first run also loads the solver
                    yield first - 1, outcome
            at_once = fitting_runs() if seconds > _SLOW_RUN else 1
        left = designs[first:]
        at_once = min(at_once, len(left))
        runs = run_at_once(self.prepare, left, at_once, stopped) if at_once > 1 else self._one_by_one(left, stopped)
        with closing(runs):
            for number, outcome in runs:
                yield first + number, outcome

    def _one_by_one(
        self, designs: FloatArray, stopped: StopFlag
    ) -> Iterator[tuple[int, FloatArray | str]]:
        attempt = self.prepare(stopped)
        for number, design in enumerate(designs):
            if stopped():
                return
            outcome = attempt(design)
            if isinstance(outcome, str) and stopped():
                return  # the stop ended this run
            yield number, outcome

    def prepare(self, stopped: StopFlag) -> Callable[[FloatArray], FloatArray | str]:
        """Return what runs one design and gives the values at the ports, or the error."""
        spy_model = load_source_function(self.source, "spy_model")

        def attempt(design: FloatArray) -> FloatArray | str:
            try:
                with cad.stoppable(stopped):
                    return self._run_once(spy_model, design)
            except Exception as exc:
                logger.debug("Design %s", design, exc_info=True)
                return f"{type(exc).__name__}: {exc}"

        return attempt

    def _run_once(self, spy_model: Callable[..., Any], design: FloatArray) -> FloatArray:
        inputs, outputs = spy_model(*design)
        values = np.array(
            [
                *(inputs[f"input_{index}"] for index in range(len(self.input_names))),
                *(outputs[f"output_{index}"] for index in range(len(self.output_names))),
            ],
            dtype=float,
        )
        if values.ndim != 1:
            raise ValueError("Every port of the function must give one number.")
        if not np.isfinite(values).all():
            raise ValueError("The function gave NaN or infinite values.")
        return values

    def block_inputs(
        self, points: FloatArray, stop_flag: StopFlag | None = None
    ) -> FloatArray:
        """Return what reaches the block for each row of design variables.

        Only the blocks in front of the target run. Rows they fail for are NaN.
        """
        if self.loop_block:
            raise ValueError(
                f"The function {self.loop_block} is part of a loop, so its inputs depend "
                "on its own results. Turn off \"Add samples until it is accurate\" to train it."
            )
        probe = load_source_function(self.upstream_source, "spy_model")
        columns = {f"system_{index}": column for index, column in enumerate(points.T)}

        def upstream(**system_inputs: Any) -> dict[str, Any]:
            return dict(probe(*(system_inputs[name] for name in columns))[0])

        captured = [f"input_{index}" for index in range(len(self.input_names))]
        return (
            BatchEvaluator(upstream)
            .evaluate(columns, captured, len(points), should_stop=stop_flag)
            .values.T
        )


class _EmptyBlock:
    """A function block whose code only fills its outputs with zeros."""

    def __init__(self, node: Any) -> None:
        self._node = node

    def __getattr__(self, name: str) -> Any:
        return getattr(self._node, name)

    def get_widget(self, _name: str) -> None:
        """Hide the editor, whose text would win over the property below."""

    def get_property(self, name: str) -> Any:
        if name == "code_content":
            return "\n".join(f"{p.name()} = 0.0" for p in self._node.output_ports())
        return self._node.get_property(name)


def _range(node: Any) -> InputRange:
    limits = node.get_property("min"), node.get_property("max")
    step = str(node.get_property("step") or "").strip()
    try:
        lower, upper = (float(limit) for limit in limits)
        values = InputRange(lower, upper, float(step) if step else None)
    except (TypeError, ValueError):
        values = InputRange(np.nan, np.nan)
    if not (np.isfinite(values[:2]).all() and values.lower <= values.upper):
        raise ValueError(
            f"Design variable {node.name()!r} needs a finite lower and upper bound "
            f"for sampling; it has {limits[0]!r} and {limits[1]!r}."
        )
    if values.step is not None and not 0 < values.step < np.inf:
        raise ValueError(f"The step of {node.name()!r} must be positive, got {step!r}.")
    return values


__all__ = ["BlockRuns", "BlockSampling", "InputRange"]
