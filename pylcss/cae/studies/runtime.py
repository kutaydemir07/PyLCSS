# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Headless study evaluation for system-modeling function blocks.

Compiled function blocks see this module as ``cad``::

    r = cad.fea("front_panel.study", thickness=t, fillet_r=ro)
    return r.max_stress, r.mass

================  ==========================  ==========================
function          study type                  backend
================  ==========================  ==========================
``cad.fea``       FEA                         CalculiX (static or modal)
``cad.impact``    Crash                       OpenCourant (explicit)
``cad.topopt``    Topology / Lattice Infill   Density (SIMP) / lattice
================  ==========================  ==========================

Keyword inputs set named geometry parameters (CadQuery script or FreeCAD
spreadsheet aliases). ``_settings`` sets numeric study settings by the keys
:func:`discover_override_controls` lists, such as ``"material:Frame::density"``.
``_case`` picks an FEA load case (default: the first). Results are wrapped in
:class:`CadResult`, with a fixed-name standard subset (``max_stress``,
``compliance``, ``mass``, ``volume``, ``peak_disp``...) next to the raw result.

Completed evaluations use a process-local LRU cache (32 entries, 256 MiB).
Keys include the study file and the files it references, the analysis kind,
load case, inputs and settings.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np

from .evaluation_cache import EvaluationCache, result_size_bytes
from .materials import PRESET_OWNED_PROPERTIES

logger = logging.getLogger(__name__)

__all__ = [
    "fea", "impact", "crash", "topopt", "CadResult", "clear_cache",
    "discover_exposed_parameters",
    "discover_override_controls",
]

# Study types each entry point accepts.
_KINDS = {
    "fea": ("fea", "shape_opt", "size_opt"),
    "impact": ("crash",),
    "crash": ("crash",),
    "topopt": ("topopt", "lattice"),
}

# Numeric settings an optimizer may drive, per study item kind.
NUMERIC_CONTROLS: dict[str, dict[str, str]] = {
    "geometry": {
        "length_x": "Length X", "width_y": "Width Y", "height_z": "Height Z",
        "diameter": "Diameter", "length": "Length",
    },
    "material": {
        "youngs_modulus": "Young's modulus", "poissons_ratio": "Poisson's ratio",
        "density": "Density", "yield_strength": "Yield strength",
        "tangent_modulus": "Tangent modulus", "failure_strain": "Failure strain",
        "strain_rate_c": "Strain-rate C", "strain_rate_p": "Strain-rate P",
    },
    "mesh": {
        "element_size": "Element size", "refinement_size": "Refinement size",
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
        "impactor_mass_kg": "Impactor mass", "node_tolerance": "Surface search tolerance",
        "wall_friction": "Wall friction", "wall_gap_mm": "Wall gap",
        "self_contact_friction": "Self-contact friction",
    },
    "crash_solver": {
        "end_time": "End time", "n_frames": "Result frames",
        "history_samples": "History samples",
        "mass_scaling_target_dt": "Mass-scaling target dt", "time_step_scale": "Time-step scale",
    },
    "topopt": {
        "volfrac": "Target material fraction", "voxel_size": "Element size",
        "topology_minimum_solid_size_mm": "Minimum member size",
        "max_voxel_elements": "Maximum elements", "penal": "SIMP penalty",
        "density_cutoff": "Retained threshold", "max_iter": "Maximum iterations",
        "tol": "Convergence tolerance", "convergence_patience": "Convergence patience",
        "load_pnorm_p": "Worst-case p-norm",
    },
    "lattice": {
        "lattice_target_relative_density": "Relative density",
        "infill_cell_size_mm": "Cell size", "infill_skin_thickness_mm": "Skin thickness",
    },
}

_GROUPS = {
    "geometry": "Geometry", "material": "Material", "shell_section": "Shell section", "mesh": "Mesh",
    "support": "Support", "load": "Load", "impact": "Impact",
    "crash_solver": "Solver", "topopt": "Topology optimization", "lattice": "Lattice infill",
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
    if study.impact is not None:
        items.append(("impact", "Impact", study.impact))
    items.append(("solver", "Solver", study.solver))
    return items


def _load_study(data: Mapping[str, Any], project_dir: str | None = None):
    from .model import Study

    return Study.from_dict(dict(data), project_dir)


def discover_override_controls(study_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """List the numeric study settings ``_settings`` accepts, with current values."""
    study = _load_study(study_data)
    controls: list[dict[str, Any]] = []
    for prefix, display, settings in _study_items(study):
        allowed = NUMERIC_CONTROLS.get(settings.KIND, {})
        if settings.KIND == "geometry" and settings.source not in {"Box", "Cylinder"}:
            allowed = {}
        for prop, label in allowed.items():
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


def discover_exposed_parameters(study_data: Mapping[str, Any]) -> list[str]:
    """Return the geometry parameter names the ``cad.*`` keyword inputs accept."""
    return sorted(_load_study(study_data).geometry_parameters())


def study_analysis(study_data: Mapping[str, Any]) -> str:
    """Return the ``cad`` entry point for a study file: fea, impact or topopt."""
    kind = str(study_data.get("kind") or "")
    return {
        "fea": "fea",
        "crash": "impact",
        "topopt": "topopt",
        "shape_opt": "fea",
        "size_opt": "fea",
        "lattice": "topopt",
    }.get(kind, "")


class CadResult:
    """Standardised view of a study evaluation result.

    Fields are standardized per analysis kind, with zero defaults for most
    missing numeric values. Optional diagnostics remain optional. The raw solver result
    remains accessible via attribute / item lookup, so anything
    the solver produces — VTK-renderable mesh, ENER fields, FRD step list — is
    still reachable when a function-block needs it.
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
        raise AttributeError(
            f"CadResult has no field '{name}'. "
            f"Standard fields: {sorted(std)}; raw keys: {sorted(raw)}"
        )

    def __getitem__(self, key: str):
        return self.__getattr__(key)

    def __contains__(self, key: str) -> bool:
        return key in self._standard or key in self._raw

    def pick(self, *names: str) -> tuple:
        """Return the requested fields in order — for tuple unpacking.

        Example::

            s, m = cad.fea("p.study", t=2.5).pick("max_stress", "mass")
        """
        return tuple(self[n] for n in names)

    def standard(self) -> Dict[str, Any]:
        """Return a fresh dict of the standardised fields."""
        return dict(self._standard)

    def raw(self) -> Dict[str, Any]:
        """Return a shallow raw-result copy; arrays and mesh objects are shared."""
        return dict(self._raw)

    @property
    def kind(self) -> str:
        return self._kind

    def __repr__(self) -> str:
        scalars = {k: v for k, v in self._standard.items()
                   if isinstance(v, (int, float, str, type(None)))}
        return f"CadResult(kind={self._kind!r}, {scalars})"


def _standardize(kind: str, raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Map the solver-specific result keys onto the documented standard set."""
    std: Dict[str, Any] = {}

    if kind == "fea":
        peak_stress = raw.get("peak_stress_nodal", raw.get("max_stress_gauss", 0.0))
        std["max_stress"]    = float(peak_stress or 0.0)
        std["compliance"]    = float(raw.get("compliance") or 0.0)
        std["strain_energy"] = float(raw.get("strain_energy", 0.0))
        std["volume"]        = float(raw.get("volume", 0.0))
        std["mass"]          = float(raw.get("mass", 0.0))
        std["peak_disp"]     = float(raw.get("peak_displacement", 0.0))
        reaction = np.asarray(
            raw.get("reaction_force", np.zeros(3)), dtype=float
        ).reshape(-1)
        std["reaction_force"] = tuple(float(v) for v in reaction[:3])
        std["reaction_magnitude"] = float(
            raw.get("reaction_magnitude", np.linalg.norm(reaction))
        )

    elif kind in {"impact", "crash"}:
        std["max_stress"]      = float(raw.get("peak_stress", 0.0))
        std["peak_disp"]       = float(raw.get("peak_displacement", 0.0))
        std["absorbed_energy"] = float(raw.get("absorbed_energy", 0.0))
        std["absorbed_energy_kj"] = float(
            raw.get(
                "absorbed_energy_kj",
                float(raw.get("absorbed_energy", 0.0)) / 1.0e6,
            )
        )
        std["n_failed"]        = int(raw.get("n_failed", 0))
        for field in (
            "peak_force",
            "mean_force",
            "crush_force_efficiency",
            "specific_energy_absorption",
            "crush_distance",
            "peak_acceleration_g",
            "delta_v",
        ):
            std[field] = float(raw.get(field, 0.0) or 0.0)
        std["quality_status"] = str(raw.get("quality_status") or "")
        std["numerical_status"] = str(raw.get("numerical_status") or "")
        std["physical_validation_status"] = str(
            raw.get("physical_validation_status") or ""
        )
        std["ml_eligible"] = bool(raw.get("ml_eligible"))
        if raw.get("energy_balance_max_error") is not None:
            std["energy_balance_max_error"] = float(
                raw["energy_balance_max_error"]
            )
        if raw.get("mass_balance_max_error") is not None:
            std["mass_balance_max_error"] = float(
                raw["mass_balance_max_error"]
            )

    elif kind == "topopt":
        density = raw.get("density", None)
        if "final_vol_frac" in raw:
            final_vol_frac = float(raw.get("final_vol_frac") or 0.0)
        else:
            elem_vol = raw.get("element_volumes", None)
            if density is not None and elem_vol is not None and len(density) == len(elem_vol):
                density_arr = np.asarray(density, dtype=float)
                elem_vol_arr = np.asarray(elem_vol, dtype=float)
                denom = float(np.sum(elem_vol_arr))
                final_vol_frac = (
                    float(np.sum(density_arr * elem_vol_arr) / denom)
                    if denom > 0.0 else 0.0
                )
            else:
                final_vol_frac = float(np.mean(density)) if density is not None and len(density) else 0.0
        std["final_vol_frac"] = final_vol_frac
        std["target_vol_frac"] = float(raw.get("target_vol_frac") or 0.0)
        std["compliance"] = float(raw.get("compliance") or 0.0)
        std["mass"] = float(
            raw.get("recovered_design_mass", raw.get("mass")) or 0.0
        )
        std["volume"] = float(
            raw.get("recovered_design_volume", raw.get("volume")) or 0.0
        )
        std["density_equivalent_mass"] = float(
            raw.get("density_equivalent_mass", raw.get("mass")) or 0.0
        )
        std["density_equivalent_volume"] = float(
            raw.get("density_equivalent_volume", raw.get("volume")) or 0.0
        )
        std["total_volume"] = float(raw.get("total_volume") or 0.0)

    return std


# ──────────────────────────────────────────────────────────────────────
# Cache
# ──────────────────────────────────────────────────────────────────────
_cache = EvaluationCache()


def clear_cache() -> None:
    """Release every cached evaluation and its retained arrays."""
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
    """Run a topology optimization or lattice infill study."""
    return _evaluate(study_path, inputs, "topopt", _settings, _case)


def _resolve_path(study_path: str) -> str:
    path = os.path.abspath(str(study_path))
    if not os.path.isfile(path):
        try:
            from pylcss.config import BASE_DIR

            candidate = os.path.join(os.path.dirname(BASE_DIR), str(study_path))
            if os.path.isfile(candidate):
                path = os.path.abspath(candidate)
        except Exception:
            logger.debug("Repository root is unavailable.", exc_info=True)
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
    """Fingerprint the CAD, mesh and FreeCAD files the study reads."""
    entries = []
    for part in study.parts:
        if part.geometry.source in {"CAD File", "Mesh File", "Shell Mesh (NPZ)"}:
            entries.append(_file_fingerprint(part.geometry.resolved_path()))
        elif part.geometry.source == "FreeCAD Part":
            from .geometry import freecad_document_path

            entries.append(_file_fingerprint(freecad_document_path(part.geometry, part.name)))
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
        # A material preset owns its values; overriding one makes it custom.
        if block.KIND == "material" and prop in PRESET_OWNED_PROPERTIES:
            block.set_property("preset", "Custom")
        block.set_property(prop, value)


def _evaluate(study_path, inputs, kind, settings=None, case=None) -> CadResult:
    from .model import Study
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
    cache_key = (
        path, int(stat.st_mtime_ns), int(stat.st_size), _dependency_fingerprint(study),
        kind, case, canonical_inputs, canonical_settings,
    )
    cached = _cache.get(cache_key)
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

    logger.info("cad runtime: evaluating %s on %s", kind, path)
    result = run_study(study)
    payload = result.case(case)
    if payload is None:
        raise KeyError(f"Study {Path(path).name!r} has no load case {case!r}; "
                       f"available: {sorted(result.results)}")
    wrapped = CadResult(kind, payload)
    _cache.put(cache_key, wrapped, result_size_bytes((wrapped.raw(), wrapped.standard())))
    return wrapped


def _to_float(value: Any) -> float:
    """Coerce inputs so cache keys are hashable and stable."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Study inputs and settings must be numeric, got {value!r}.") from exc
    if not np.isfinite(numeric):
        raise ValueError(f"Study inputs and settings must be finite, got {value!r}.")
    return numeric
