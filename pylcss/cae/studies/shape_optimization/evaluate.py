# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Analysis of one design of an optimization."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from pylcss.cae.solver_backends.calculix_runtime import calculix_thread_limit

from ..meshing import SECTION_MESH_TYPES
from ..settings import StudyError
from .dimensions import PickedFaceCheck, apply_dimensions, dimension_value
from .mesh_check import MorphRejected
from .morph_fields import StressField
from .morph_model import MorphModel
from .responses import Assessment, Requirements
from .surface import mesh_points_nx3
from .trial_model import (
    CancelCallback,
    DesignModel,
    ProgressCallback,
    Solution,
    build_design_model,
    solve_design,
)
from .variables import DIMENSION_KINDS, MORPH_VARIABLE_KINDS, neutral_value

logger = logging.getLogger(__name__)

# More designs at a time need more analyses for the same result.
_MOST_PARALLEL_TRIALS = 4


@dataclass
class Design:
    """An analyzed design."""

    model: DesignModel
    solution: Solution
    assessment: Assessment
    movement: list[np.ndarray] | None = None  # of every node by the morphing, per body
    base_points: list[np.ndarray] | None = None  # nodes before the morphing, per body


class DesignEvaluator:
    """Builds, meshes and solves designs for given values of the variables."""

    def __init__(
        self, study: Any, cache: Any, variables: Sequence[Mapping[str, Any]],
        progress_callback: ProgressCallback | None = None, cancel_callback: CancelCallback | None = None,
    ):
        self.study, self.cache = study, cache
        self.variables = list(variables)
        self.solver = study.solver.fea_solver_proxy()
        self._cancel = cancel_callback
        self._morphing = [i for i, v in enumerate(self.variables) if v["kind"] in MORPH_VARIABLE_KINDS]
        self._dimensions = [i for i, v in enumerate(self.variables) if v["kind"] in DIMENSION_KINDS]
        self.baseline_values = np.array([
            neutral_value(variable) if index in self._morphing else dimension_value(study, variable)
            for index, variable in enumerate(self.variables)
        ])
        model = build_design_model(study, cache, progress_callback, cancel_callback)
        solution = solve_design(model, study, self.solver, cancel_callback=cancel_callback)
        self.requirements = Requirements(study, solution.cases, len(model.components))
        self._study_data = study.to_dict()
        self._picks = PickedFaceCheck(study, cache, self.variables) if self._dimensions else None
        self._stress = self._stress_field(model, solution)
        self.morph = self._morph_model(study, model) if self._morphing else None
        self.baseline = Design(
            model, solution, self.requirements.assess(solution.metrics, solution.cases),
            movement=None if self._dimensions else [np.zeros(len(points)) for points in self._points(model)],
            base_points=self._points(model) if self._morphing else None,
        )

    @property
    def rebuilds_cad(self) -> bool:
        return bool(self._dimensions)

    @property
    def has_sections(self) -> bool:
        """Whether the parts are shells or beams, which have no solid to export."""
        return self.study.mesh.get_property("mesh_type") in SECTION_MESH_TYPES

    @property
    def morphs(self) -> bool:
        return bool(self._morphing)

    def fits_mesh(self, values: Sequence[float]) -> bool:
        """Whether the mesh of the baseline can take the morphing."""
        return self.morph is None or self.rebuilds_cad or self.morph.meshes(np.asarray(values)[self._morphing])

    def mesh_limits(self) -> dict[int, tuple[float, float]]:
        """Variables whose range is larger than the mesh can take, with the range that it can."""
        limits = {}
        if self.morph is None or self.rebuilds_cad:
            return limits
        for position, index in enumerate(self._morphing):
            variable, neutral = self.variables[index], self.baseline_values[index]
            low, high = variable["min"], variable["max"]
            reached = (self.morph.reach(position, low) if low < neutral else low,
                       self.morph.reach(position, high) if high > neutral else high)
            if reached != (low, high) and reached[1] - reached[0] > 1e-6:
                limits[index] = reached
        return limits

    def check_dragging(self) -> None:
        """Refuse variables that move supports, loads or held neighbours."""
        problems = []
        for position, index in enumerate(self._morphing):
            variable = self.variables[index]
            found = self.morph.dragged(position, (variable["min"], variable["max"]))
            if found:
                problems.append(f"{variable['name']} " + ", ".join(found) + ".")
        if problems:
            raise StudyError(
                "These variables move geometry that has to stay in place:\n" + "\n".join(problems)
                + "\nLimit each of them to a region without those faces, turn off Coupled, or disable it.")

    def evaluate(self, number: int, values: Sequence[float], threads: int | None = None) -> Design:
        """Analyze a design. Raises MorphRejected or StudyError when it cannot be analyzed."""
        from ..model import Study

        values = np.asarray(values, dtype=float)
        study, model, morph = self.study, self.baseline.model, self.morph
        if self._dimensions:
            study = Study.from_dict(self._study_data, self.study.project_dir)
            apply_dimensions(study, [self.variables[i] for i in self._dimensions], values[self._dimensions])
            cache = self.cache.fork()
            self._picks.check(study, cache)
            model = build_design_model(study, cache, None, self._cancel)
            morph = self._morph_model(study, model) if self._morphing else None
        movement = base_points = None
        if morph is not None:
            base_points = [body.points for body in morph.bodies]
            model, movement, _quality = morph.design(values[self._morphing])
        with calculix_thread_limit(threads or os.cpu_count() or 1):
            solution = solve_design(model, study, self.solver, trial=number, cancel_callback=self._cancel)
        assessment = self.requirements.assess(solution.metrics, solution.cases)
        return Design(model, solution, assessment, None if self._dimensions and not morph else movement, base_points)

    def _morph_model(self, study: Any, model: DesignModel) -> MorphModel:
        """Displacement fields on the mesh of *model*."""
        stress = None
        if any(v["kind"] == "free_shape" and v["mode_index"] == 0 for v in self.variables):
            values, points = self._stress
            # A rebuilt part has a new mesh: it takes the stress of the nearest node.
            fields = [own[cKDTree(before).query(now)[1]] if len(before) != len(now) or np.any(before != now) else own
                      for own, before, now in zip(values, points, self._points(model))]
            stress = StressField(fields, self.requirements.stress_design_limit)
        return MorphModel(study, model, [self.variables[i] for i in self._morphing], stress)

    def _stress_field(self, model: DesignModel, solution: Solution) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Stress of the baseline in its governing load case, per body."""
        points = self._points(model)
        stress = np.asarray(solution.cases[solution.governing_case]["stress"], dtype=float).reshape(-1)
        return np.split(stress, np.cumsum([len(own) for own in points])[:-1]), points

    @staticmethod
    def _points(model: DesignModel) -> list[np.ndarray]:
        return [mesh_points_nx3(component["mesh"]) for component in model.components]


def parallel_trials(node_count: int) -> tuple[int, int]:
    """Number of designs to analyze at the same time and the CalculiX threads for each.

    One thread solves a small model almost as fast as four do, so several designs at a time use
    the processor better. Large models are limited by the memory of the equation solver, which
    needs 1 GB for a cube with 24,000 nodes and grows with the 1.4th power of their number.
    """
    import psutil

    try:
        processors = int(os.environ.get("OMP_NUM_THREADS") or 0)
    except ValueError:
        processors = 0
    processors = processors if processors > 0 else os.cpu_count() or 1
    needed = 1e9 * (max(node_count, 1) / 24e3) ** 1.4
    fitting = int(0.7 * psutil.virtual_memory().available / needed)
    trials = max(1, min(_MOST_PARALLEL_TRIALS, processors, fitting))
    return trials, max(1, processors // trials)


__all__ = ["Design", "DesignEvaluator", "MorphRejected", "parallel_trials"]
