# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Run studies from the functions of an MDAO model, where this module is called ``cad``::

    r = cad.fea("front_panel.study", thickness=t, fillet_r=ro)
    return r.max_stress, r.mass

================  ==========================  ==========================
function          study type                  backend
================  ==========================  ==========================
``cad.fea``       FEA                         CalculiX (static or modal)
``cad.impact``    Crash                       OpenCourant (explicit)
``cad.topopt``    Topology optimization       Density (SIMP)
``cad.lattice``   Lattice infill              Level fields of the cells
``cad.cfd``       CFD                         OpenFOAM (finite volumes)
================  ==========================  ==========================

Keyword inputs set named geometry parameters (CadQuery script or FreeCAD
spreadsheet aliases). ``_settings`` sets numeric study settings by the keys
:func:`discover_override_controls` lists, such as ``"material:Frame::density"``.
``_case`` picks an FEA load case (default: the first). Results are wrapped in
:class:`CadResult`, with a fixed-name standard subset (``max_stress``,
``compliance``, ``mass``, ``volume``, ``peak_disp``...) next to the raw result.

The last 32 results (at most 256 MiB) are kept in memory. A result is used again only if the study
file, the files it refers to, the load case, the inputs and the settings are the same.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np

from .evaluation_cache import EvaluationCache, result_size_bytes
from .materials import PRESET_OWNED_PROPERTIES

logger = logging.getLogger(__name__)

__all__ = [
    "fea", "impact", "crash", "topopt", "lattice", "cfd", "CadResult", "clear_cache",
    "discover_override_controls",
    "stoppable",
]

# Study types each entry point accepts.
_KINDS = {
    "fea": ("fea", "shape_opt", "size_opt"),
    "impact": ("crash",),
    "crash": ("crash",),
    # Models made before ``cad.lattice`` run their lattice studies with ``cad.topopt``.
    "topopt": ("topopt", "lattice"),
    "lattice": ("lattice",),
    "cfd": ("cfd",),
}

# Numeric settings an optimizer may drive, per study item kind.
NUMERIC_CONTROLS: dict[str, dict[str, str]] = {
    "geometry": {
        "length_x": "Length X", "width_y": "Width Y", "height_z": "Height Z",
        "diameter": "Diameter", "length": "Length",
        "tube_width": "Width", "tube_height": "Height",
        "wall_thickness": "Wall thickness", "corner_radius": "Corner radius",
    },
    "material": {
        "youngs_modulus": "Young's modulus", "poissons_ratio": "Poisson's ratio",
        "density": "Density", "yield_strength": "Yield strength",
        "tangent_modulus": "Tangent modulus", "tensile_strength": "Tensile strength",
        "uniform_elongation": "Uniform elongation", "failure_strain": "Failure strain",
        "strain_rate_c": "Cowper-Symonds C", "strain_rate_p": "Cowper-Symonds p",
    },
    "mesh": {
        "element_size": "Element size",
    },
    "shell_section": {
        "shell_thickness": "Shell thickness", "shell_nip": "Shell integration points",
    },
    "support": {
        "displacement_x": "Displacement X", "displacement_y": "Displacement Y",
        "displacement_z": "Displacement Z",
    },
    "load": {
        "force_x": "Force X", "force_y": "Force Y", "force_z": "Force Z",
        "pressure": "Pressure", "gravity_accel": "Gravity acceleration",
    },
    "impact": {
        "velocity_x": "Velocity X", "velocity_y": "Velocity Y", "velocity_z": "Velocity Z",
        "impactor_mass_kg": "Impactor mass", "wall_friction": "Wall friction",
        "self_contact_friction": "Self-contact friction",
    },
    "crash_solver": {
        "end_time": "End time", "n_frames": "Result frames",
        "mass_scaling_target_dt": "Time step of mass scaling", "time_step_scale": "Time-step safety factor",
    },
    "topopt": {
        "volfrac": "Maximum volume fraction", "voxel_size": "Element size",
        "topology_minimum_solid_size_mm": "Minimum member size",
        "penal": "SIMP penalty",
        "density_cutoff": "Retained threshold", "max_iter": "Maximum iterations",
        "tol": "Convergence tolerance",
        "validation_yield_safety_factor": "Required yield safety factor",
    },
    "lattice": {
        "lattice_target_relative_density": "Relative density",
        "infill_grading_min_density": "Lowest density", "infill_grading_max_density": "Highest density",
        "infill_cell_size_mm": "Cell size", "infill_skin_thickness_mm": "Skin thickness",
    },
    "cfd": {
        "stream_speed": "Velocity",
        "stream_x": "Velocity X", "stream_y": "Velocity Y", "stream_z": "Velocity Z",
        "ground_clearance": "Gap to the part", "temperature": "Temperature",
        "density": "Density", "viscosity": "Viscosity", "heat_capacity": "Heat capacity",
        "conductivity": "Thermal conductivity", "expansion": "Thermal expansion",
        "cell_size": "Cell size in the flow", "wall_cell_size": "Cell size at the walls", "end_time": "End time",
    },
    "flow boundary": {
        "velocity": "Velocity",
        "velocity_x": "Velocity X", "velocity_y": "Velocity Y", "velocity_z": "Velocity Z",
        "volume_flow": "Volume flow", "mass_flow": "Mass flow", "pressure": "Pressure",
        "fluid_temperature": "Fluid temperature",
        "wall_velocity_x": "Velocity X", "wall_velocity_y": "Velocity Y", "wall_velocity_z": "Velocity Z",
        "rotation_speed": "Rotation speed", "roughness": "Roughness",
        "wall_temperature": "Temperature", "heat_flux": "Heat flux", "heat_power": "Heat power",
        "heat_transfer": "Heat transfer coefficient", "outside_temperature": "Outside temperature",
    },
}

#: The choice that a number of the settings belongs to, and the value with which it counts.
_CHOICE_OF_NUMBER = {
    "infill_cell_size_mm": ("infill_cell_size_mode", "Manual"),
    "infill_skin_thickness_mm": ("infill_skin_mode", "Manual"),
}

_GROUPS = {
    "geometry": "Geometry", "material": "Material", "shell_section": "Shell section", "mesh": "Mesh",
    "support": "Support", "load": "Load", "impact": "Impact",
    "crash_solver": "Solver", "topopt": "Topology optimization", "lattice": "Lattice infill",
    "cfd": "CFD", "flow boundary": "Boundary conditions",
}


def _study_items(study) -> list[tuple[str, str, Any]]:
    """Return ``(key prefix, display name, settings)`` for every study item."""
    items = []
    for part in study.parts:
        items.append((f"geometry:{part.name}", part.name, part.geometry))
        if study.uses_material:
            items.append((f"material:{part.name}", f"{part.name} material", part.material))
        if study.kind == "crash" and str(study.mesh.get_property("mesh_type")) == "Shell":
            items.append((f"shell_section:{part.name}", f"{part.name} shell section", part.section))
    if study.uses_mesh:
        items.append(("mesh", "Mesh", study.mesh))
    for support in study.supports:
        items.append((f"support:{support.name()}", support.name(), support))
    for load in study.loads:
        items.append((f"load:{load.name()}", load.name(), load))
    for boundary in study.boundaries:
        if boundary.is_enabled():
            items.append((f"boundary:{boundary.name()}", boundary.name(), boundary))
    if study.impact is not None:
        items.append(("impact", "Impact", study.impact))
    items.append(("solver", "Flow" if study.kind == "cfd" else "Solver", study.solver))
    return items


def _counts(study, settings, prop: str) -> bool:
    """Whether a number has an effect with the choices that were made."""
    if study.kind == "crash" and settings.KIND == "material":
        return settings.reads_in_crash(prop)
    if settings.KIND in {"lattice", "cfd"}:
        return settings.uses_number(prop)
    if settings.KIND == "flow boundary":
        return settings.uses_number(prop, heat=study.solver.has_heat)
    return True


def _load_study(data: Mapping[str, Any], project_dir: str | None = None):
    from .model import Study

    return Study.from_dict(dict(data), project_dir)


def discover_override_controls(study_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """List the numeric study settings ``_settings`` accepts, with current values."""
    from .shape_optimization.variables import PRIMITIVE_DIMENSIONS

    study = _load_study(study_data)
    controls: list[dict[str, Any]] = []
    for prefix, display, settings in _study_items(study):
        allowed = NUMERIC_CONTROLS.get(settings.KIND, {})
        if settings.KIND == "geometry":
            allowed = {name: allowed[name] for name in PRIMITIVE_DIMENSIONS.get(settings.source, ())}
        for prop, label in allowed.items():
            if not _counts(study, settings, prop):
                continue
            value = settings.get_property(prop)
            if not isinstance(value, (bool, int, float)):
                continue
            controls.append({
                "key": f"{prefix}::{prop}",
                "item": display,
                "group": _GROUPS.get(settings.KIND, settings.TITLE),
                "property": prop,
                "label": label,
                "value": value,
            })
    return controls


def study_analysis(study_data: Mapping[str, Any]) -> str:
    """Return the ``cad`` entry point for a study file: fea, impact, topopt, lattice or cfd."""
    kind = str(study_data.get("kind") or "")
    return {
        "fea": "fea",
        "crash": "impact",
        "topopt": "topopt",
        "shape_opt": "fea",
        "size_opt": "fea",
        "lattice": "lattice",
        "cfd": "cfd",
    }.get(kind, "")


class CadResult:
    """Result of a study, with fixed field names for each study type. Reading a field that the
    solver did not calculate raises an error, because a zero would look like a perfect design to an
    optimizer. Everything else in the raw result, such as the mesh or the energies, can be read by
    its own name.
    """

    __slots__ = ("_kind", "_raw", "_standard")

    def __init__(self, kind: str, raw: Mapping[str, Any]):
        self._kind = str(kind)
        self._raw = dict(raw) if raw is not None else {}
        self._standard = _standardize(self._kind, self._raw)

    # -- access -------------------------------------------------------
    def __getattr__(self, name: str):
        std = object.__getattribute__(self, "_standard")
        raw = object.__getattribute__(self, "_raw")
        if name in std:
            return std[name]
        if name in raw:
            return raw[name]
        analysis = str(raw.get("analysis_type") or raw.get("type") or self._kind)
        raise AttributeError(
            f"This study ({analysis}) has no result '{name}'. "
            f"Available: {', '.join(sorted(std)) or 'none'}. "
            f"Raw solver results: {', '.join(sorted(raw))}"
        )

    def __getitem__(self, key: str):
        return self.__getattr__(key)

    def __contains__(self, key: str) -> bool:
        return key in self._standard or key in self._raw

    def pick(self, *names: str) -> tuple:
        """Return the fields in this order.

        Example::

            s, m = cad.fea("p.study", t=2.5).pick("max_stress", "mass")
        """
        return tuple(self[n] for n in names)

    def standard(self) -> Dict[str, Any]:
        """Return a dict of the fixed fields."""
        return dict(self._standard)

    def raw(self) -> Dict[str, Any]:
        """Return a copy of the raw result; arrays and the mesh are not copied."""
        return dict(self._raw)

    @property
    def kind(self) -> str:
        return self._kind

    def __repr__(self) -> str:
        scalars = {k: v for k, v in self._standard.items()
                   if isinstance(v, (int, float, str, type(None)))}
        return f"CadResult(kind={self._kind!r}, {scalars})"


def _finite(value: Any) -> float | None:
    """Return *value* as a finite float, or None when there is no such number."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _standardize(kind: str, raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Fill the fixed fields from the raw result."""
    std: Dict[str, Any] = {}

    def copy(name: str, *keys: str) -> None:
        """Store the first finite raw value under *name*; leave it out otherwise."""
        for key in keys or (name,):
            number = _finite(raw.get(key))
            if number is not None:
                std[name] = number
                return

    if kind == "fea":
        frequencies = raw.get("frequencies_hz") or raw.get("modal_frequencies_hz")
        # A buckling run repeats its factors under the frequency key.
        if frequencies and not raw.get("buckling_factors"):
            std["frequencies"] = tuple(float(value) for value in frequencies)
        if raw.get("buckling_factors"):
            std["buckling_factors"] = tuple(
                float(value["factor"] if isinstance(value, Mapping) else value)
                for value in raw["buckling_factors"]
            )
        # A mode shape has an arbitrary scale, so its displacement and stress
        # are not results of the design.
        if not frequencies and not raw.get("buckling_factors"):
            stress = raw.get("stress")
            if stress is None or np.size(stress):
                copy("max_stress", "peak_stress_nodal", "max_stress_gauss")
            copy("peak_disp", "peak_displacement")
            copy("compliance")
            copy("strain_energy")
            if raw.get("reaction_force") is not None:
                reaction = np.asarray(raw["reaction_force"], dtype=float).reshape(-1)
                if reaction.size >= 3 and np.all(np.isfinite(reaction[:3])):
                    std["reaction_force"] = tuple(float(v) for v in reaction[:3])
                    std["reaction_magnitude"] = float(np.linalg.norm(reaction[:3]))
            copy("reaction_magnitude")
            copy("min_safety_factor", "minimum_yield_safety_factor", "min_safety_factor")
        copy("min_temperature")
        copy("max_temperature")
        copy("volume")
        copy("mass")

    elif kind in {"impact", "crash"}:
        copy("max_stress", "peak_stress")
        copy("peak_disp", "peak_displacement")
        copy("absorbed_energy")
        copy("absorbed_energy_kj")
        if "absorbed_energy_kj" not in std and "absorbed_energy" in std:
            std["absorbed_energy_kj"] = std["absorbed_energy"] / 1.0e6
        if raw.get("n_failed") is not None:
            std["n_failed"] = int(raw["n_failed"])
        for field in (
            "peak_force",
            "mean_force",
            "crush_force_efficiency",
            "specific_energy_absorption",
            "crush_distance",
            "peak_acceleration_g",
            "delta_v",
            "energy_balance_max_error",
            "mass_balance_max_error",
        ):
            copy(field)
        std["quality_status"] = str(raw.get("quality_status") or "")

    elif kind == "cfd":
        from .flow_results import flow_numbers

        std.update(flow_numbers(dict(raw)))

    elif raw.get("study_kind") == "lattice_infill":
        _standardize_lattice(std, raw)

    elif kind == "topopt":
        copy("final_vol_frac")
        density = raw.get("density")
        if "final_vol_frac" not in std and density is not None and len(density):
            density_arr = np.asarray(density, dtype=float)
            elem_vol = raw.get("element_volumes")
            weights = None
            if elem_vol is not None and len(elem_vol) == len(density):
                weights = np.asarray(elem_vol, dtype=float)
                if not float(np.sum(weights)) > 0.0:
                    weights = None
            std["final_vol_frac"] = float(np.average(density_arr, weights=weights))
        copy("target_vol_frac")
        copy("compliance")
        copy("mass", "recovered_design_mass", "mass")
        copy("volume", "recovered_design_volume", "volume")
        copy("density_equivalent_mass", "density_equivalent_mass", "mass")
        copy("density_equivalent_volume", "density_equivalent_volume", "volume")
        copy("total_volume")

    return std


def _standardize_lattice(std: Dict[str, Any], raw: Mapping[str, Any]) -> None:
    surface, infill = raw["recovered_shape"], raw["lattice_infill"]
    measured, stiffness = surface["lattice_diagnostics"], infill.get("effective_stiffness") or {}
    values = {
        "volume": raw["volume"],
        "relative_density": surface["lattice_sizing"]["cell_relative_density"],
        "final_vol_frac": raw["final_vol_frac"],
        "member_thickness": infill["built_member"].get("value"),
        "min_member_thickness": measured.get("min_wall_thickness_mm"),
        "surface_area": measured.get("surface_area_mm2"),
        "pore_diameter": measured.get("median_pore_diameter_mm"),
        "hydraulic_diameter": measured.get("hydraulic_diameter_mm"),
        "overhang_fraction": measured.get("overhang_fraction"),
        "relative_modulus": stiffness.get("young_isotropic_relative"),
    }
    std.update((name, number) for name, value in values.items() if (number := _finite(value)) is not None)


# -- cache -------------------------------------------------------------
_cache = EvaluationCache()


def clear_cache() -> None:
    """Empty the cache."""
    _cache.clear()


def fea(study_path: str, _settings: Mapping[str, Any] | None = None, *,
        _case: str | None = None, **inputs) -> CadResult:
    """Run an FEA study (static load case or modal)."""
    return _evaluate(study_path, inputs, "fea", _settings, _case)


def impact(study_path: str, _settings: Mapping[str, Any] | None = None, *,
           _case: str | None = None, **inputs) -> CadResult:
    """Run a crash study."""
    return _evaluate(study_path, inputs, "impact", _settings, _case)


def crash(study_path: str, _settings: Mapping[str, Any] | None = None, *,
          _case: str | None = None, **inputs) -> CadResult:
    """Alias of :func:`impact`."""
    return _evaluate(study_path, inputs, "crash", _settings, _case)


def topopt(study_path: str, _settings: Mapping[str, Any] | None = None, *,
           _case: str | None = None, **inputs) -> CadResult:
    """Run a topology optimization."""
    return _evaluate(study_path, inputs, "topopt", _settings, _case)


def lattice(study_path: str, _settings: Mapping[str, Any] | None = None, **inputs) -> CadResult:
    """Fill the part of a lattice infill study."""
    return _evaluate(study_path, inputs, "lattice", _settings)


def cfd(study_path: str, _settings: Mapping[str, Any] | None = None, **inputs) -> CadResult:
    """Run a CFD study. ``values`` of the result holds the numbers of each boundary condition."""
    return _evaluate(study_path, inputs, "cfd", _settings)


def _resolve_path(study_path: str) -> str:
    from pylcss.project.links import find_study

    in_project = find_study(str(study_path))
    if in_project is not None:
        return str(in_project)
    path = os.path.abspath(str(study_path))
    if not os.path.isfile(path):
        try:
            from pylcss.config import BASE_DIR

            candidate = os.path.join(os.path.dirname(BASE_DIR), str(study_path))
            if os.path.isfile(candidate):
                path = os.path.abspath(candidate)
        except Exception:
            logger.debug("The PyLCSS folder was not found.", exc_info=True)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Study file not found: {path}")
    return path


def _file_fingerprint(path: Path | None) -> tuple:
    if path is None:
        return ()
    try:
        stat = path.stat()
    except OSError:
        return (str(path), 0, 0)
    return (str(path), int(stat.st_mtime_ns), int(stat.st_size))


def _dependency_fingerprint(study) -> tuple:
    """Return a hash of the files that the study reads."""
    entries = []
    for part in study.parts:
        if part.geometry.source in {"CAD File", "Mesh File", "FEA Mesh File", "Shell Mesh (NPZ)"}:
            entries.append(_file_fingerprint(part.geometry.resolved_path()))
        elif part.geometry.source == "FreeCAD Part":
            from .geometry import freecad_document_path

            entries.append(_file_fingerprint(freecad_document_path(part.geometry, part.name)))
    if study.kind == "lattice":
        entries += [_file_fingerprint(study.solver.file_path(name)) for name in study.solver.FILE_SETTINGS]
    return tuple(entries)


def _apply_settings(study, settings: Mapping[str, float]) -> None:
    items = {prefix: block for prefix, _display, block in _study_items(study)}
    for key, number in settings.items():
        if "::" not in key:
            raise KeyError(f"Invalid study setting key {key!r}; expected 'item::setting'.")
        prefix, prop = key.rsplit("::", 1)
        block = items.get(prefix)
        if block is None:
            raise KeyError(f"The study has no item {prefix!r}.")
        if prop not in NUMERIC_CONTROLS.get(block.KIND, {}):
            raise KeyError(f"{prop!r} of {prefix!r} is not a numeric study setting.")
        current = block.get_property(prop)
        if isinstance(current, bool):
            value: Any = bool(round(float(number)))
        elif isinstance(current, int):
            value = int(round(float(number)))
        else:
            value = float(number)
        if study.kind == "crash" and block.KIND == "material" and not block.reads_in_crash(prop):
            law = block.get_property("hardening_law")
            raise ValueError(f"{prefix}: {NUMERIC_CONTROLS['material'][prop]} has no effect, "
                             f"because the hardening law is {law!r}.")
        if block.KIND == "lattice" and not block.uses_number(prop):
            raise ValueError(f"{NUMERIC_CONTROLS['lattice'][prop]} has no effect with the settings of the lattice.")
        if study.kind == "cfd" and not _counts(study, block, prop):
            raise ValueError(f"{prefix}: {NUMERIC_CONTROLS[block.KIND][prop]} has no effect with the settings of the study.")
        if prop in _CHOICE_OF_NUMBER:
            block.set_property(*_CHOICE_OF_NUMBER[prop])
        # A material preset owns its values; overriding one makes it custom.
        if block.KIND == "material" and prop in PRESET_OWNED_PROPERTIES:
            block.set_property("preset", "Custom")
        block.set_property(prop, value)


_stopped: ContextVar[Callable[[], bool] | None] = ContextVar("stopped", default=None)


@contextmanager
def stoppable(stopped: Callable[[], bool]) -> Iterator[None]:
    """End a study that runs inside this block, in this thread, once ``stopped`` is true.

    The study raises ``run_control.StudyCancelled`` then.
    """
    token = _stopped.set(stopped)
    try:
        yield
    finally:
        _stopped.reset(token)


def _evaluate(study_path, inputs, kind, settings=None, case=None) -> CadResult:
    from .model import Study, StudyError
    from .runner import run_study

    path = _resolve_path(study_path)
    study = Study.load(path)
    if study.kind not in _KINDS[kind]:
        raise ValueError(
            f"{Path(path).name} is a {study.title} study; call "
            f"cad.{study_analysis({'kind': study.kind})}() for it."
        )
    canonical_inputs = tuple(sorted((str(k), _to_float(v)) for k, v in inputs.items()))
    canonical_settings = tuple(sorted((str(k), _to_float(v)) for k, v in (settings or {}).items()))
    stat = os.stat(path)
    design_key = (
        path, int(stat.st_mtime_ns), int(stat.st_size), _dependency_fingerprint(study),
        kind, canonical_inputs, canonical_settings,
    )
    cached = _cache.get((*design_key, case))
    if cached is not None:
        return cached

    available = set(study.geometry_parameters())
    missing = sorted({name for name, _ in canonical_inputs} - available)
    if missing:
        raise KeyError(
            f"Study {Path(path).name!r} has no geometry parameters named {missing}. "
            f"Available: {sorted(available)}"
        )
    for name, value in canonical_inputs:
        study.set_geometry_parameter(name, value)
    _apply_settings(study, dict(canonical_settings))
    if study.solver.has_property("external_work_dir"):
        # Designs evaluated at the same time would overwrite each other's files
        # in one folder. Every run gets a folder of its own instead.
        study.solver.set_property("external_work_dir", "")

    logger.info("cad runtime: evaluating %s on %s", kind, path)
    result = run_study(study, cancel_callback=_stopped.get())
    payload = result.case(case)
    if payload is None:
        raise KeyError(f"Study {Path(path).name!r} has no load case {case!r}; "
                       f"available: {sorted(result.results)}")
    for warning in payload.get("warnings") or []:
        logger.warning("%s: %s", Path(path).name, warning)

    def usable(data: Mapping[str, Any]) -> bool:
        return study.kind not in {"fea", "cfd"} or data.get("converged") is not False

    if not usable(payload):
        raise StudyError(
            f"The solution of {Path(path).name!r} did not converge, so its results "
            "are not used."
        )
    # The run solved every load case, so keep them all for the calls that
    # follow. The requested one goes in last and is therefore evicted last.
    for name, data in result.results.items():
        if data is not payload and usable(data):
            _remember((*design_key, name), CadResult(kind, data))
    wrapped = CadResult(kind, payload)
    _remember((*design_key, case), wrapped)
    return wrapped


def _remember(key: tuple, result: CadResult) -> None:
    _cache.put(key, result, result_size_bytes((result.raw(), result.standard())))


def _to_float(value: Any) -> float:
    """Convert the inputs to a key for the cache."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Study inputs and settings must be numeric, got {value!r}.") from exc
    if not np.isfinite(numeric):
        raise ValueError(f"Study inputs and settings must be finite, got {value!r}.")
    return numeric
