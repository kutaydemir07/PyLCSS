# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The error of the results of an FEA study that comes from its mesh, found with coarser and finer meshes.

One coarser and one finer mesh are solved first, which is enough for most meshes, and further
ones only while the error of the finest mesh is above the target.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .discretization_error import MeshError, mesh_error
from .model import Study
from .meshing import SURFACE_MESH_TYPES
from .run_control import CancelCallback, ProgressCallback, check_cancel, stage
from .runner import run_study
from .settings import StudyError
from .shell_mesh import element_count

if TYPE_CHECKING:
    from .geometry_cache import GeometryCache
    from .study_result import StudyResult

logger = logging.getLogger(__name__)

# Each mesh has elements this much smaller than the one before. The ratio 1.4 between two meshes
# is above the 1.3 that Celik et al. ask for.
RATIO = 0.7
_SIZES = ("element_size", "min_element_size")
_COUNTS = {"curvature_elements": 3, "sweep_layers": 1}  # with the fewest that make sense
_LEAST_RATIO = 1.1  # Meshes that differ less, by their number of elements, only show scatter.
_MOST_EQUAL_MESHES = 3
_MOST_MODES = 10
_MAXIMUM_STRESS = "Maximum von Mises stress"
_PEAKS = (
    (_MAXIMUM_STRESS, "peak_stress_nodal", "MPa"),
    ("Maximum displacement", "peak_displacement", "mm"),
    ("Maximum equivalent plastic strain", "peak_plastic_strain", ""),
    ("Maximum temperature", "max_temperature", "°C"),
    ("Minimum temperature", "min_temperature", "°C"),
    ("Maximum heat flux", "peak_heat_flux", "kW/m²"),
    ("Maximum wear depth", "max_wear_depth", "mm"),
)
_FIELDS = (("Von Mises stress", "stress", "MPa"), ("Displacement", "displacement_xyz", "mm"),
           ("Temperature", "temperature", "°C"))
_FREQUENCY, _COMPLEX_FREQUENCY, _BUCKLING_FACTOR = "Natural frequency", "Frequency", "Buckling load factor"
FOLLOWED_NAMES = (*(name for name, _key, _unit in (*_PEAKS, *_FIELDS)), _FREQUENCY, _COMPLEX_FREQUENCY, _BUCKLING_FACTOR)


# -- the results that can be followed ---------------------------------------------------------
def followed_results(payload: dict[str, Any], points: Sequence[Sequence[float]] = ()) -> list[dict[str, Any]]:
    """The results of a load case that depend on the mesh, each with its ``value``.

    Each entry has a ``name`` and a ``unit``; a natural frequency also has its ``mode``, a value at
    one of *points* its ``point``. Shares of a temperature refer to the ``scale``, the spread in the model.
    """
    found = [{"name": name, "unit": unit, "value": payload[key]} for name, key, unit in _PEAKS
             if payload.get(key) and payload.get("type") != "modal"]  # a mode shape has no size of its own
    found += [{"name": _FREQUENCY, "unit": "Hz", "mode": int(mode["mode"]), "value": mode["frequency_hz"]}
              for mode in (payload.get("modes") or [])[:_MOST_MODES] if mode.get("frequency_hz")]
    found += [{"name": _COMPLEX_FREQUENCY, "unit": "Hz", "mode": number, "value": mode["freq_hz_real"]}
              for number, mode in enumerate((payload.get("complex_eigenvalues") or [])[:_MOST_MODES], start=1)
              if mode.get("freq_hz_real")]
    found += [{"name": _BUCKLING_FACTOR, "unit": "", "value": mode["factor"]}
              for mode in (payload.get("buckling_factors") or [])[:1] if mode.get("factor")]
    if len(points) and payload.get("mesh") is not None:
        found += _values_at(payload, points)
    spread = float(payload.get("max_temperature") or 0.0) - float(payload.get("min_temperature") or 0.0)
    for entry in found:
        entry["value"] = float(entry["value"])
        if entry["unit"] == "°C" and spread > 0.0:
            entry["scale"] = spread
    return found


def is_prescribed(entry: dict[str, Any], study: Study) -> bool:
    """Whether a support prescribes this highest or lowest temperature, so that no mesh changes it."""
    return entry["unit"] == "°C" and not entry.get("point") and any(
        math.isclose(entry["value"], float(support.get_property("temperature_c")), abs_tol=1e-6)
        for support in study.supports if support.type_name() == "Fixed Temperature")


def _values_at(payload: dict[str, Any], points: Sequence[Sequence[float]]) -> list[dict[str, Any]]:
    from pylcss.cae.solver_backends.vtk_grid import MeshSampler

    sampler, found = MeshSampler(payload["mesh"]), []
    for point in points:
        shares = sampler.shares(point)
        for name, key, unit in _FIELDS:
            values = payload.get(key)
            if shares is None or values is None or len(values) <= shares[0].max():
                continue
            value = np.tensordot(shares[1], np.asarray(values, dtype=float)[shares[0]], axes=1)
            value = np.linalg.norm(value) if value.ndim else value  # of a vector its size
            if np.isfinite(value) and np.any(values):
                found.append({"name": name, "unit": unit, "point": [float(x) for x in point], "value": value})
    return found


def _key(entry: dict[str, Any]) -> tuple:
    return entry["name"], entry.get("mode"), tuple(entry.get("point") or ())


# -- the meshes and their effort --------------------------------------------------------------
@dataclass(frozen=True)
class PlannedMesh:
    """A mesh of the check with its estimated effort."""

    size_mm: float
    elements: int
    seconds: float
    memory_bytes: float


def planned_meshes(study: Study, elements: int, nodes: int, seconds: float, refinements: int) -> list[PlannedMesh]:
    """One coarser mesh, that of the study and the finer ones, scaled from a run of the study.

    The time of a solid grew with the 1.2nd to the 1.5th power of its elements in runs from 4,000
    to 95,000 elements. The memory is that of ``parallel_trials``, an upper bound for flat parts.
    """
    size = float(study.mesh.get_property("element_size"))
    dimension = _dimension(study)
    planned = []
    for level in range(-1, refinements + 1):
        growth = RATIO ** (-dimension * level)
        planned.append(PlannedMesh(
            size * RATIO**level, round(elements * growth), seconds * growth ** (1.4 if dimension == 3 else 1.2),
            1e9 * (nodes * growth / 24e3) ** 1.4 if dimension == 3 else 0.0))
    return planned


def _dimension(study: Study) -> int:
    elements = study.mesh.get_property("mesh_type")
    return 2 if elements in SURFACE_MESH_TYPES else 1 if elements in {"Beam", "Truss"} else 3


def refinement_problem(study: Study) -> str:
    """Why the mesh of the study cannot be changed, or an empty text."""
    fixed = [part.name for part in study.parts if part.geometry.is_mesh_source()]
    return f"The mesh of {', '.join(fixed)} comes from a file, so its element size is fixed." if fixed else ""


def resized(study: Study, ratio: float) -> Study:
    """A copy of the study with all element sizes times *ratio*."""
    model = Study.from_dict(study.to_dict(), study.project_dir)
    resize_mesh(model, ratio)
    return model


def take_mesh(study: Study, source: Study) -> None:
    """Give *study* the element sizes of *source*, a resized copy of it."""
    study.mesh.update({key: source.mesh.get_property(key) for key in (*_SIZES, *_COUNTS)})
    study.mesh_controls = source.mesh_controls


def resize_mesh(study: Study, ratio: float) -> None:
    mesh = study.mesh
    for key in _SIZES:
        mesh.set_property(key, float(f"{float(mesh.get_property(key) or 0.0) * ratio:.3g}"))
    for key, least in _COUNTS.items():
        count = int(mesh.get_property(key) or 0)
        if count:
            mesh.set_property(key, max(least, round(count / ratio) if ratio > 1.0 else math.ceil(count / ratio)))
    for control in study.mesh_controls:
        control.size_mm *= ratio


# -- the check --------------------------------------------------------------------------------
@dataclass
class FinerRun:
    """A finer mesh that was solved: the study can continue with it."""

    study: Study
    result: StudyResult
    cache: GeometryCache


def check_mesh_convergence(
    study: Study, baseline: StudyResult, case_name: str, followed: dict[str, Any], *,
    points: Sequence[Sequence[float]] = (), target_pct: float = 5.0, refinements: int = 2,
    cache: GeometryCache, progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> tuple[dict[str, dict[str, Any]], list[FinerRun]]:
    """Solve other meshes until the error of the finest one in the result *followed* is within *target_pct*.

    Returns a record for each load case of *baseline*, the result of *study*, and the finer runs.
    A record has all ``results`` of its load case and their ``values`` on each of the ``levels``.
    """
    problem = refinement_problem(study)
    if problem:
        raise StudyError(problem)
    dimension = _dimension(study)
    records = {
        name: {"results": [{key: value for key, value in entry.items() if key != "value"}
                           for entry in followed_results(payload, points)],
               "followed": 0, "target_pct": float(target_pct), "dimension": dimension, "own": 0, "levels": [],
               "singular": None, "stopped": ""}
        for name, payload in baseline.results.items() if not payload.get("is_envelope")}
    record = records[case_name]
    record["followed"] = [_key(entry) for entry in record["results"]].index(_key(followed))
    for other in records.values():
        keys = [_key(entry) for entry in other["results"]]
        other["followed"] = keys.index(_key(followed)) if _key(followed) in keys else 0

    def add(model: Study, result: StudyResult, meshes: GeometryCache, *, first: bool = False) -> None:
        for name, own in records.items():
            payload = result.results.get(name) or {}
            values = {_key(entry): entry["value"] for entry in followed_results(payload, points)}
            level = {
                "size_mm": float(model.mesh.get_property("element_size")), "elements": _elements(model, payload, meshes),
                "seconds": float(result.elapsed_s), "valid": _is_valid(payload),
                "values": [values.get(_key(entry)) for entry in own["results"]]}
            own["levels"].insert(0 if first else len(own["levels"]), level)
            if not first:
                own["singular"] = payload.get("singular_peak")

    def differs(coarse: int, fine: int) -> bool:
        return dimension == 1 or fine > coarse * _LEAST_RATIO**dimension

    def solve(ratio: float) -> tuple[Study, StudyResult, GeometryCache]:
        check_cancel(cancel_callback)
        model, meshes = resized(study, ratio), cache.fork()
        stage(progress_callback, f"Mesh convergence, {model.mesh.get_property('element_size'):g} mm")
        return model, run_study(model, cache=meshes, cancel_callback=cancel_callback), meshes

    add(study, baseline, cache)
    count = record["levels"][0]["elements"]
    try:
        model, result, meshes = solve(1.0 / RATIO)
    except StudyError as exc:  # The coarser mesh can be impossible. Then the finer ones have to do.
        logger.info("No coarser mesh: %s", exc)
    else:
        if differs(_elements(model, result.results.get(case_name) or {}, meshes), count):
            add(model, result, meshes, first=True)
            for own in records.values():
                own["own"] = 1
    finer: list[FinerRun] = []
    for number in range(1, refinements + _MOST_EQUAL_MESHES + 1):
        try:
            model, result, meshes = solve(RATIO**number)
        except StudyError as exc:
            for own in records.values():
                own["stopped"] = str(exc)
            break
        elements = _elements(model, result.results.get(case_name) or {}, meshes)
        if not differs(count, elements):  # The size of the part and not that of the elements decides here.
            continue
        count = elements
        add(model, result, meshes)
        finer.append(FinerRun(model, result, meshes))
        found = result_error(record, record["followed"])
        if found.state == "singular" or len(finer) == refinements or (
                found.errors and found.errors[-1] <= 0.01 * target_pct):
            break
    return records, finer


def _elements(study: Study, payload: dict[str, Any], cache: GeometryCache) -> int:
    meshes = [cache.peek_mesh(part, study.mesh, controls=study.part_mesh_controls(part)) for part in study.parts]
    if any(mesh is None for mesh in meshes):  # a result from a file
        meshes = [payload["mesh"]] if payload.get("mesh") is not None else []
    return sum(element_count(mesh) for mesh in meshes)


def _is_valid(payload: dict[str, Any]) -> bool:
    return bool(payload) and (
        payload.get("converged") is not False
        and payload.get("equilibrium_balanced") is not False
        and not (payload.get("tie_diagnostics") or {}).get("missed_node_count")
    )


# -- what it says -----------------------------------------------------------------------------
def result_error(record: dict[str, Any], index: int) -> MeshError:
    """The error of result *index* on each level.

    States besides those of ``MeshError``: "singular" and "invalid".
    """
    entry, levels = record["results"][index], record["levels"]
    values = [level["values"][index] for level in levels]
    if not all(level["valid"] for level in levels) or any(value is None for value in values):
        return MeshError("invalid")
    if record["singular"] and entry["name"] == _MAXIMUM_STRESS:
        return MeshError("singular")
    counts, dimension = [level["elements"] for level in levels], record["dimension"]
    if all(coarse < fine for coarse, fine in zip(counts, counts[1:])):
        # The number of elements says more about their size than the setting (Celik et al.).
        sizes = [count ** (-1.0 / dimension) for count in counts]
    else:  # A straight truss member is one element of any size.
        sizes = [level["size_mm"] for level in levels]
    return mesh_error(sizes, values, entry.get("scale"))


def sufficient_level(record: dict[str, Any], index: int) -> int | None:
    """The coarsest mesh from that of the study on whose error is within the target."""
    errors = result_error(record, index).errors or ()
    return next((level for level in range(record["own"], len(errors))
                 if errors[level] <= 0.01 * record["target_pct"]), None)


def convergence_note(record: dict[str, Any], index: int) -> str:
    """What stands behind the error of a result, or why there is none."""
    found, entry, levels = result_error(record, index), record["results"][index], record["levels"]
    if found.state == "invalid":
        return "A run did not converge, is out of balance or has untied nodes, so its value does not count."
    if found.state == "singular":
        return _singular_note(record["singular"], levels, index)
    if found.state == "open":
        reason = record["stopped"]
        return f"The error needs the results of three meshes. A run stopped: {reason}" if reason else (
            "The error needs the results of three meshes. Allow another refinement.")
    if found.state == "growing" and entry["name"] in {_MAXIMUM_STRESS, "Von Mises stress"}:
        growth = _growth(levels, index)
        return (
            f"The stress keeps growing with refinement ({growth:+.0f}% over {len(levels) - 1} refinements) and "
            "the steps do not get smaller, as at a sharp edge, a rigid support or a concentrated load. "
            "Remove the cause, or judge the stress a short distance away."
        )
    if found.state == "growing":
        return "The changes do not get smaller with refinement. Refine further."
    if found.state == "slow":
        return f"The changes shrink slowly (observed order {found.order:.1f}), so a finer mesh can still move the value."
    if found.state == "oscillating":
        return "The value goes up and down with refinement. Its error is the spread of the last three meshes."
    if found.state == "converging":
        unit = f" {entry['unit']}" if entry["unit"] else ""
        return (f"Extrapolated to zero element size: {found.limit:.4g}{unit}. "
                f"Observed order of convergence: {found.order:.1f}, safety factor {found.safety:g}.")
    return ""


def _growth(levels: list[dict[str, Any]], index: int) -> float:
    first, last = levels[0]["values"][index], levels[-1]["values"][index]
    return 100.0 * (last / first - 1.0) if first else 0.0


def _singular_note(singular: dict[str, Any], levels: list[dict[str, Any]], index: int) -> str:
    if singular["site"] == "support":
        place, advice = "the edge of a support", "Judge the stress a short distance away."
    else:
        place = f"a sharp inner edge ({singular['angle_deg']:.0f}° of material)"
        advice = "Model the real fillet, or judge the stress a short distance away."
    growth = _growth(levels, index)
    return (
        f"The maximum stress is at {place}, where the elastic stress has no limit; it changed by "
        f"{growth:+.0f}% over {len(levels) - 1} refinements. {advice}"
    )
