# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Run a study: build parts, mesh, apply conditions, solve.

Every study type follows a fixed pipeline, so the user only fills in what the
type needs:

* FEA: parts -> meshes -> supports/loads -> CalculiX (each load case, or modal)
* Crash: part -> shell/solid mesh -> supports + impact -> OpenCourant
* Topology optimization: design space -> supports/loads -> SIMP solve -> surface
* Lattice infill: body -> lattice geometry
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Sequence

import numpy as np

from .geometry import build_part_geometry, cad_solid_names, cad_solids
from .meshing import generate_mesh
from .model import MeshControl, Part, Study
from .settings import SettingsBlock, StudyError

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[dict[str, Any], Any, int, int], None]
CancelCallback = Callable[[], bool]


@dataclass
class StudyResult:
    """Solver results of one study, keyed by load case (or one entry)."""

    kind: str
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def primary(self) -> dict[str, Any] | None:
        return next(iter(self.results.values()), None)

    def case(self, name: str | None = None) -> dict[str, Any] | None:
        if name is None:
            return self.primary
        return self.results.get(name)


def _key(block: SettingsBlock, *extra: Any) -> str:
    return json.dumps([block.execution_properties(), *extra], sort_keys=True, default=str)


class GeometryCache:
    """Reuse built part geometry and meshes while their settings are unchanged."""

    def __init__(self) -> None:
        self._shapes: dict[str, Any] = {}
        self._meshes: dict[str, Any] = {}
        self._contact_meshes: dict[tuple[str, ...], list[Any]] = {}

    def clear(self) -> None:
        self._shapes.clear()
        self._meshes.clear()
        self._contact_meshes.clear()

    def fork(self) -> "GeometryCache":
        """Reuse matching entries without retaining trial geometries in the parent."""
        branch = GeometryCache()
        branch._shapes.update(self._shapes)
        branch._meshes.update(self._meshes)
        branch._contact_meshes.update(self._contact_meshes)
        return branch

    def for_contact(self, study, progress_callback, cancel_callback, notes):
        """Use an assembly-specific mesh for both the solver and its selections."""
        from .meshing import generate_contact_meshes

        mesh = study.mesh
        solver = study.solver
        if (mesh.get_property("mesh_type") not in {"Tet", "Tet10", "Tet10T"}
                or solver.get_property("analysis_type") != "Static Structural"
                or solver.get_property("contact_formulation") != "Surface-to-Surface"
                or not study._has_frictional_contact(solver, solver.get_property("assembly_connection"))
                or any(part.geometry.is_mesh_source() for part in study.parts)):
            return self
        # Never discard a face sizing control to obtain a matching mesh.
        if study.mesh_controls or mesh.get_property("refinement_size"):
            return self
        solids = []
        keys = []
        for part in study.parts:
            _check_cancel(cancel_callback)
            bodies = cad_solids(self.shape(part))
            if not bodies:
                return self
            key = self._mesh_key(part, mesh)
            for idx, body in enumerate(bodies):
                solids.append(body)
                keys.append(key if len(bodies) == 1 else f"{key}::solid:{idx}")
        if len(solids) < 2 or len(set(keys)) != len(keys):
            return self
        if not mesh.get_property("compound_parts") and all(
            face.geomType() == "PLANE" for solid in solids for face in solid.Faces()
        ):
            return self
        assembly = tuple(keys)
        if assembly not in self._contact_meshes:
            _stage(progress_callback, "Matching frictional contact meshes")
            try:
                meshes = generate_contact_meshes(solids, mesh, cancel_callback)
            except StudyError as exc:
                _check_cancel(cancel_callback)
                notes.append(f"Using independent meshes. Check initial contact gaps. {exc}")
                return self
            self._contact_meshes[assembly] = meshes
        # Keep independent preview meshes and other assemblies out of this run.
        branch = self.fork()
        branch._meshes.update(zip(keys, self._contact_meshes[assembly]))
        return branch

    @staticmethod
    def _file_stamp(part: Part) -> tuple[str, int, int] | None:
        if part.geometry.source not in {"CAD File", "Mesh File", "FEA Mesh File", "Shell Mesh (NPZ)", "FreeCAD Part"}:
            return None
        resolved = part.geometry.resolved_path()
        if resolved is None:
            return None
        try:
            stat = resolved.stat()
        except OSError:
            return (str(resolved), 0, 0)
        return (str(resolved), int(stat.st_mtime_ns), int(stat.st_size))

    @classmethod
    def _shape_key(cls, part: Part, mesh_settings: SettingsBlock | None) -> str:
        return _key(
            part.geometry,
            part.geometry._project_dir,
            cls._file_stamp(part),
            mesh_settings.execution_properties() if part.geometry.is_mesh_source() and mesh_settings else None,
        )

    @staticmethod
    def _controls_key(controls: Sequence[MeshControl] | None) -> list[Any] | None:
        if not controls:
            return None
        entries = []
        for ctrl in controls:
            sel = ctrl.selection.to_dict()["settings"]
            sel.pop("part", None)
            entries.append([ctrl.name, float(ctrl.size_mm), sel])
        return entries

    @classmethod
    def _mesh_key(
        cls,
        part: Part,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
    ) -> str:
        selection = part.refinement.to_dict()["settings"]
        selection.pop("part", None)
        ctrl_key = cls._controls_key(controls)
        if ctrl_key is not None:
            return _key(
                part.geometry,
                part.geometry._project_dir,
                cls._file_stamp(part),
                _key(mesh_settings),
                selection,
                ctrl_key,
            )
        return _key(
            part.geometry,
            part.geometry._project_dir,
            cls._file_stamp(part),
            _key(mesh_settings),
            selection,
        )

    def shape(self, part: Part, mesh_settings: SettingsBlock | None = None) -> Any:
        key = self._shape_key(part, mesh_settings)
        if key not in self._shapes:
            self._shapes[key] = build_part_geometry(part.geometry)
        return self._shapes[key]

    def peek_shape(self, part: Part, mesh_settings: SettingsBlock | None = None) -> Any:
        """The cached geometry of *part*, or None; never builds."""
        return self._shapes.get(self._shape_key(part, mesh_settings))

    def put_shape(self, part: Part, shape: Any, mesh_settings: SettingsBlock | None = None) -> None:
        """Store an externally built shape (e.g. from an isolated CAD worker process)."""
        self._shapes[self._shape_key(part, mesh_settings)] = shape

    @staticmethod
    def _resolve_refinements(
        part: Part,
        shape: Any,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None,
    ) -> tuple[list[Any] | None, list[tuple[list[Any], float]]]:
        selection = part.refinement
        faces = None
        has_faces = selection.get_property("selector_type") != "Picked" or selection.picked_indices()
        if mesh_settings.get_property("refinement_size") and has_faces:
            if selection.is_condition() or selection.get_property("entity_type") != "Face":
                raise StudyError(f"{part.name}: local mesh refinement requires CAD faces.")
            payload = selection.resolve(shape)
            faces = list(payload["entities"])
            if (selection.get_property("selector_type") == "Picked"
                    and len(faces) != len(set(selection.picked_indices()))):
                raise StudyError(f"{part.name}: reselect the missing refinement faces.")
        extra_refinements: list[tuple[list[Any], float]] = []
        for ctrl in controls or ():
            csel = ctrl.selection
            if csel.is_condition() or str(csel.get_property("entity_type") or "Face").title() != "Face":
                raise StudyError(f"Mesh control {ctrl.name}: face sizing requires CAD faces.")
            cpayload = csel.resolve(shape)
            cfaces = list(cpayload.get("entities") or [])
            if not cfaces:
                raise StudyError(f"Mesh control {ctrl.name}: selection matched no faces.")
            if (
                str(csel.get_property("selector_type") or "Picked") == "Picked"
                and len(cfaces) != len(set(csel.picked_indices()))
            ):
                raise StudyError(f"Mesh control {ctrl.name}: reselect the missing faces.")
            extra_refinements.append((cfaces, float(ctrl.size_mm)))
        return faces, extra_refinements

    def mesh(
        self,
        part: Part,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
        cancel_callback: CancelCallback | None = None,
    ) -> Any:
        shape = self.shape(part, mesh_settings)
        if part.geometry.is_mesh_source():
            if not hasattr(shape, "p") and isinstance(shape, dict):
                raise StudyError(
                    f"{part.name}: an imported triangle mesh cannot be analyzed with FEA. "
                    "Import a CAD file (STEP/IGES/BREP) instead."
                )
            return shape
        key = self._mesh_key(part, mesh_settings, controls=controls)
        if key not in self._meshes:
            faces, extra_refinements = self._resolve_refinements(part, shape, mesh_settings, controls)
            self._meshes[key] = generate_mesh(
                shape,
                mesh_settings,
                refinement_faces=faces,
                extra_refinements=extra_refinements or None,
                cancel_callback=cancel_callback,
            )
        return self._meshes[key]

    def solid_mesh(
        self,
        part: Part,
        solid_index: int,
        solid_shape: Any,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
        *,
        refinement_faces: list[Any] | None = None,
        extra_refinements: list[tuple[list[Any], float]] | None = None,
        cancel_callback: CancelCallback | None = None,
    ) -> Any:
        """Mesh one solid extracted from a multi-solid CAD part, cached per solid."""
        base_key = self._mesh_key(part, mesh_settings, controls=controls)
        key = f"{base_key}::solid:{int(solid_index)}"
        if key not in self._meshes:
            self._meshes[key] = generate_mesh(
                solid_shape,
                mesh_settings,
                refinement_faces=refinement_faces or None,
                extra_refinements=extra_refinements or None,
                cancel_callback=cancel_callback,
            )
        return self._meshes[key]

    def peek_mesh(
        self,
        part: Part,
        mesh_settings: SettingsBlock,
        controls: Sequence[MeshControl] | None = None,
    ) -> Any:
        """The cached mesh of *part*, or None; never meshes."""
        if part.geometry.is_mesh_source():
            return self.peek_shape(part, mesh_settings)
        return self._meshes.get(self._mesh_key(part, mesh_settings, controls=controls))


def _stage(progress_callback: ProgressCallback | None, text: str, value: int = 0, total: int = 0) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback({"status_only": True, "stage": text}, None, value, total)
    except Exception:
        logger.debug("Progress callback failed.", exc_info=True)


def _check_cancel(cancel_callback: CancelCallback | None) -> None:
    if cancel_callback is not None and cancel_callback():
        raise StudyCancelled()


class StudyCancelled(RuntimeError):
    """The user stopped the run."""


def part_mesh_controls(study: Study, part: Part) -> list[MeshControl]:
    """Return local face sizing controls belonging to *part*."""
    default_part = study.parts[0].name if study.parts else ""
    return [
        ctrl
        for ctrl in getattr(study, "mesh_controls", ()) or ()
        if (ctrl.part or default_part) == part.name
    ]


def _selection_target(study: Study, condition: SettingsBlock, cache: GeometryCache,
                      *, use_mesh: bool) -> tuple[Part, Any, Any]:
    """Return the part, the selection target and the part mesh (or None)."""
    part = study.part(str(condition.selection.get_property("part") or "") or None)
    controls = part_mesh_controls(study, part) if use_mesh else None
    mesh = cache.mesh(part, study.mesh, controls=controls) if use_mesh else None
    if part.geometry.is_mesh_source():
        target = cache.shape(part, study.mesh)
    else:
        target = cache.shape(part)
    return part, target, mesh


def _resolve(condition: SettingsBlock, target: Any) -> Any:
    needs = getattr(condition, "needs_selection", lambda: True)()
    selection = condition.selection
    if selection.is_condition():
        return None
    if not needs and str(selection.get_property("selector_type")) == "Picked" and not selection.picked_indices():
        return None
    try:
        return selection.resolve(target)
    except StudyError as exc:
        raise StudyError(f"{condition.name()}: {exc}") from exc


def condition_payloads(
    study: Study,
    cache: GeometryCache,
    *,
    use_mesh: bool,
    include_loads: bool = True,
    load_names: set[str] | None = None,
) -> tuple[list, list]:
    supports, loads = [], []
    for support in study.supports:
        if not getattr(support, "is_enabled", lambda: True)():
            continue
        _part, target, mesh = _selection_target(study, support, cache, use_mesh=use_mesh)
        supports.append(support.payload(_resolve(support, target), mesh))
    if include_loads:
        from .meshing import SECTION_MESH_TYPES

        section_moment = study.kind == "fea" and study.mesh.get_property("mesh_type") in SECTION_MESH_TYPES
        for load in study.loads:
            if not getattr(load, "is_enabled", lambda: True)():
                continue
            if load_names is not None and load.name() not in load_names:
                continue
            _part, target, mesh = _selection_target(study, load, cache, use_mesh=use_mesh)
            selection = _resolve(load, target) if load.needs_selection() else None
            if section_moment:
                loads.append(load.payload(selection, mesh, section_moment=True))
            else:
                loads.append(load.payload(selection, mesh))
    return supports, loads


def _flip_gravity_direction(label: str) -> str:
    text = str(label or "-Z").strip()
    if text.startswith("-"):
        return "+" + text[1:]
    if text.startswith("+"):
        return "-" + text[1:]
    return "-" + text


def _scale_load_payload(record: dict[str, Any], factor: float) -> dict[str, Any]:
    """Return a load payload scaled by *factor* without mutating *record*."""
    f = float(factor)
    if abs(f - 1.0) <= 1e-12:
        return record
    scaled = dict(record)
    kind = str(scaled.get("type") or "")
    if kind in {"force", "bearing_load", "moment"} and "vector" in scaled:
        scaled["vector"] = [float(v) * f for v in scaled["vector"]]
    elif kind == "pressure":
        scaled["pressure"] = float(scaled["pressure"]) * f
    elif kind == "rotational_velocity":
        # The centrifugal load goes with the speed squared; a case factor scales the load.
        if f < 0.0:
            raise StudyError(
                f"{scaled.get('name') or 'Rotational velocity'}: a load case cannot reverse a "
                "centrifugal load; use a positive factor."
            )
        scaled["omega"] = float(scaled["omega"]) * f ** 0.5
        scaled["rpm"] = float(scaled.get("rpm") or 0.0) * f ** 0.5
    elif kind == "gravity":
        accel = float(scaled["accel"]) * f
        if accel < 0.0:
            scaled["direction"] = _flip_gravity_direction(str(scaled.get("direction") or "-Z"))
            scaled["accel"] = abs(accel)
        else:
            scaled["accel"] = accel
    return scaled


def _loads_for_case(case, loads_by_name):
    result = []
    for name in case.loads:
        if name not in loads_by_name or abs(case.factor_for(name)) <= 1e-15:
            continue
        entry = loads_by_name[name]
        factor = case.factor_for(name)
        if isinstance(entry, list):
            result.extend(_scale_load_payload(item, factor) for item in entry)
        else:
            result.append(_scale_load_payload(entry, factor))
    return result


def _case_summary_row(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    rf = payload.get("reaction_force")
    rf_mag = None
    if rf is not None:
        arr = np.asarray(rf, dtype=float)
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            rf_mag = float(np.linalg.norm(arr[:3]))
    return {
        "name": name,
        "peak_stress_mpa": payload.get("peak_stress_nodal", payload.get("peak_stress")),
        "peak_displacement_mm": payload.get("peak_displacement"),
        "min_safety_factor": payload.get("minimum_yield_safety_factor", payload.get("min_safety_factor")),
        "peak_equiv_strain": payload.get("peak_equiv_strain"),
        "reaction_resultant_n": rf_mag,
        "equilibrium_error_pct": payload.get("equilibrium_error_pct"),
        "moment_equilibrium_error_pct": payload.get("moment_equilibrium_error_pct"),
        "converged": bool(payload.get("converged", True)),
    }


def _safe_nanmax_stack(arrays: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(arrays, axis=0)
    all_nan = np.all(np.isnan(stack), axis=0)
    filled = np.where(np.isnan(stack), -np.inf, stack)
    out = np.max(filled, axis=0)
    out[all_nan] = np.nan
    return out


def _safe_nanmin_stack(arrays: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(arrays, axis=0)
    all_nan = np.all(np.isnan(stack), axis=0)
    filled = np.where(np.isnan(stack), np.inf, stack)
    out = np.min(filled, axis=0)
    out[all_nan] = np.nan
    return out


def _build_envelope_result(
    case_items: list[tuple[str, dict[str, Any]]],
    case_comparison: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Build nodewise worst-case envelope across solved FEA load cases."""
    if len(case_items) < 2:
        return None
    ref = case_items[0][1]
    stress_list = [np.asarray(p["stress"], dtype=float) for _, p in case_items if p.get("stress") is not None]
    disp_list = [np.asarray(p["displacement"], dtype=float) for _, p in case_items if p.get("displacement") is not None]
    if len(stress_list) != len(case_items) or len(disp_list) != len(case_items):
        return None
    n_nodes = stress_list[0].size
    if not n_nodes or any(s.shape != (n_nodes,) for s in stress_list):
        return None
    if any(d.shape not in {(3 * n_nodes,), (n_nodes, 3)} for d in disp_list):
        return None

    stress_stack = np.stack(stress_list)
    stress_stack[~np.isfinite(stress_stack)] = -np.inf
    node_indices = np.arange(n_nodes)
    stress_ctrl = stress_stack.argmax(axis=0)
    stress_env = stress_stack[stress_ctrl, node_indices]
    missing_stress = ~np.isfinite(stress_env)
    stress_ctrl[missing_stress] = -1
    stress_env[missing_stress] = np.nan

    disp_stack = np.stack([d.reshape(n_nodes, 3) for d in disp_list])
    mag_stack = np.linalg.norm(disp_stack, axis=2)
    mag_stack[~np.isfinite(mag_stack)] = -np.inf
    disp_ctrl = mag_stack.argmax(axis=0)
    disp_env = disp_stack[disp_ctrl, node_indices, :]
    mag_env = mag_stack[disp_ctrl, node_indices]
    peak_disp_node = int(mag_env.argmax())
    peak_disp = float(mag_env[peak_disp_node]) if np.isfinite(mag_env[peak_disp_node]) else None
    missing_disp = ~np.isfinite(mag_env)
    disp_env[missing_disp] = np.nan
    disp_ctrl[missing_disp] = -1

    peak_stress_node = int(np.nanargmax(stress_env)) if not missing_stress.all() else None
    peak_stress = float(stress_env[peak_stress_node]) if peak_stress_node is not None else None
    names = [name for name, _ in case_items]

    envelope: dict[str, Any] = {
        "type": ref.get("type", "fea"),
        "mesh": ref.get("mesh"),
        "displacement": disp_env.reshape(-1),
        "deformation_scale": 0.0,
        "stress": stress_env,
        "peak_stress": peak_stress,
        "peak_stress_nodal": peak_stress,
        "peak_displacement": peak_disp,
        "controlling_case_index": stress_ctrl,
        "displacement_controlling_case_index": disp_ctrl,
        "peak_stress_case": names[stress_ctrl[peak_stress_node]] if peak_stress_node is not None else None,
        "peak_displacement_case": names[disp_ctrl[peak_disp_node]] if peak_disp is not None else None,
        "envelope_cases": names,
        "is_envelope": True,
        "load_case": "Envelope (Max)",
        "case_comparison": case_comparison,
        "status": "Completed",
        "external_status": "completed",
        "converged": all(bool(p.get("converged", True)) for _, p in case_items),
        "warnings": [],
    }
    for key in (
        "mass",
        "volume",
        "backend",
        "analysis_type",
        "yield_strength",
        "stress_location",
        "part_names",
        "part_node_slices",
        "node_count",
        "element_count",
        "connections",
    ):
        if key in ref:
            envelope[key] = ref[key]

    if all(p.get("safety_factor") is not None for _, p in case_items):
        sf_list = [np.asarray(p["safety_factor"], dtype=float) for _, p in case_items]
        if all(a.shape[0] == n_nodes for a in sf_list):
            sf_env = _safe_nanmin_stack(sf_list)
            envelope["safety_factor"] = sf_env
            case_factors = [row["min_safety_factor"] for row in case_comparison
                            if row.get("min_safety_factor") is not None]
            envelope["min_safety_factor"] = min(case_factors, default=None)

    for arr_key, peak_key in (
        ("equiv_strain", "peak_equiv_strain"),
        ("stress_error_pct", "peak_stress_error_pct"),
        ("plastic_strain", "peak_plastic_strain"),
    ):
        if all(p.get(arr_key) is not None for _, p in case_items):
            arrs = [np.asarray(p[arr_key], dtype=float) for _, p in case_items]
            if all(a.shape[0] == n_nodes for a in arrs):
                env_arr = _safe_nanmax_stack(arrs)
                envelope[arr_key] = env_arr
                fin = env_arr[np.isfinite(env_arr)]
                if fin.size:
                    envelope[peak_key] = float(np.max(fin))

    return envelope


def _input_job_name(case_name: str) -> str:
    """Portable solver job name for the written input file of one load case."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(case_name)).strip("._") or "case"
    return f"pylcss_{slug}"[:128]


def _entities_on_solid(entities: Sequence[Any], solid_shape: Any, entity_type: str) -> list[Any]:
    """Return the subset of *entities* belonging to *solid_shape* by OpenCASCADE identity."""
    kind = str(entity_type or "Face").title()
    getter = {"Face": "Faces", "Edge": "Edges", "Vertex": "Vertices"}.get(kind, "Faces")
    base = solid_shape.val() if hasattr(solid_shape, "val") else solid_shape
    owned = list(getattr(base, getter)()) if hasattr(base, getter) else []
    return [ent for ent in entities if any(ent.isSame(cand) for cand in owned)]


def _entity_measure(entities: Sequence[Any]) -> float:
    total = 0.0
    for ent in entities:
        if callable(getattr(ent, "Area", None)):
            try:
                total += abs(float(ent.Area()))
                continue
            except Exception:
                pass
        if callable(getattr(ent, "Length", None)):
            try:
                total += abs(float(ent.Length()))
                continue
            except Exception:
                pass
        total += 1.0
    return total


def _expanded_condition_payloads(
    study: Study,
    cache: GeometryCache,
    expanded: dict[str, list[tuple[str, Any, Any]]],
    *,
    include_loads: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Map supports and loads onto individually meshed sub-bodies of multi-solid parts."""
    from pylcss.cae.solver_backends.selection import nodes_matching_condition

    def _split_condition(condition, *, is_load: bool) -> list[dict[str, Any]]:
        if is_load and not condition.needs_selection():
            return [condition.payload(None, None)]
        part = study.part(str(condition.selection.get_property("part") or "") or None)
        subs = expanded.get(part.name)
        if subs is None:
            _p, target, mesh = _selection_target(study, condition, cache, use_mesh=True)
            sel = _resolve(condition, target) if condition.needs_selection() else None
            return [condition.payload(sel, mesh)]

        if condition.selection.is_condition():
            expr = str(condition.selection.get_property("condition") or "").strip()
            matched: list[tuple[str, Any]] = []
            for sub_name, _sub_wp, sub_mesh in subs:
                nodes = nodes_matching_condition(sub_mesh, expr, None, label=condition.name())
                if nodes.size > 0:
                    matched.append((sub_name, sub_mesh))
            if not matched:
                raise StudyError(f"{condition.name()}: expression {expr!r} matched no mesh nodes on {part.name}.")
            if len(matched) == 1:
                return [condition.payload(None, matched[0][1])]
            share = 1.0 / len(matched)
            records = []
            for idx, (sub_name, sub_mesh) in enumerate(matched):
                rec = condition.payload(None, sub_mesh)
                if is_load and rec.get("type") in {"force", "bearing_load", "moment"}:
                    rec = _scale_load_payload(rec, share)
                if len(matched) > 1:
                    rec["name"] = f"{condition.name()} ({sub_name})"
                records.append(rec)
            return records

        whole_shape = cache.shape(part)
        sel = _resolve(condition, whole_shape)
        raw_entities = list((sel or {}).get("entities") or [])
        entity_type = str(condition.selection.get_property("entity_type") or "Face").title()
        grouped: list[tuple[str, Any, list[Any]]] = []
        for sub_name, sub_wp, sub_mesh in subs:
            owned = _entities_on_solid(raw_entities, sub_wp, entity_type)
            if owned:
                grouped.append((sub_name, sub_mesh, owned))
        if not grouped:
            raise StudyError(f"{condition.name()}: selected geometry did not match any solid body of {part.name}.")
        if len(grouped) == 1:
            return [condition.payload({"entities": grouped[0][2]}, grouped[0][1])]

        measures = [_entity_measure(ents) for _, _, ents in grouped]
        total_measure = sum(measures) or float(len(grouped))
        records = []
        for (sub_name, sub_mesh, owned), measure in zip(grouped, measures):
            rec = condition.payload({"entities": owned}, sub_mesh)
            if is_load and rec.get("type") in {"force", "bearing_load", "moment"}:
                rec = _scale_load_payload(rec, measure / total_measure)
            rec["name"] = f"{condition.name()} ({sub_name})"
            records.append(rec)
        return records

    supports: list[dict[str, Any]] = []
    for support in study.supports:
        if not getattr(support, "is_enabled", lambda: True)():
            continue
        supports.extend(_split_condition(support, is_load=False))

    loads_by_name: dict[str, list[dict[str, Any]]] = {}
    if include_loads:
        for load in study.loads:
            if not getattr(load, "is_enabled", lambda: True)():
                continue
            loads_by_name[load.name()] = _split_condition(load, is_load=True)
    return supports, loads_by_name


def _run_fea(study, cache, progress_callback, cancel_callback) -> StudyResult:
    from copy import copy

    import cadquery as cq

    from .meshing import SECTION_MESH_TYPES, apply_shell_section, shell_thickness_warning, solid_skin_warning
    from .solvers import _scoped_contact_pairs, run_modal, run_static

    settings = study.solver
    components = []
    expanded: dict[str, list[tuple[str, Any, Any]]] = {}
    used_component_names: set[str] = set()
    expansion_notes: list[str] = []
    mesh_type = study.mesh.get_property("mesh_type")
    cache = cache.for_contact(study, progress_callback, cancel_callback, expansion_notes)

    for part in study.parts:
        _check_cancel(cancel_callback)
        controls = part_mesh_controls(study, part)
        material_payload = part.material.structural_payload()
        if mesh_type in SECTION_MESH_TYPES:
            _stage(progress_callback, f"Meshing {part.name}")
            mesh = copy(cache.mesh(part, study.mesh, controls=controls, cancel_callback=cancel_callback))
            beam_section = None
            if mesh_type in {"Shell", "Shell2"}:
                apply_shell_section(mesh, part.section, for_crash=False)
                for warning in (solid_skin_warning(mesh), shell_thickness_warning(mesh)):
                    if warning:
                        expansion_notes.append(warning)
            else:
                beam_section = part.beam_section.section_payload(truss=(mesh_type == "Truss"))
            components.append({
                "type": "fea_component", "name": part.name, "mesh": mesh,
                "shape": cache.shape(part, study.mesh), "material": material_payload, "beam_section": beam_section,
            })
            continue
        if part.geometry.is_mesh_source():
            _stage(progress_callback, f"Meshing {part.name}")
            used_component_names.add(part.name)
            components.append({
                "type": "fea_component",
                "name": part.name,
                "mesh": cache.mesh(part, study.mesh, controls=controls, cancel_callback=cancel_callback),
                "material": material_payload,
            })
            continue

        shape = cache.shape(part)
        solids = cad_solids(shape)
        if len(solids) <= 1:
            _stage(progress_callback, f"Meshing {part.name}")
            used_component_names.add(part.name)
            components.append({
                "type": "fea_component",
                "name": part.name,
                "shape": shape,
                "mesh": cache.mesh(part, study.mesh, controls=controls, cancel_callback=cancel_callback),
                "material": material_payload,
            })
            continue

        if settings.is_modal:
            raise StudyError(
                f"{part.name} contains {len(solids)} separate solid bodies. "
                "Modal analysis runs on one solid body; split the bodies into parts for static FEA "
                "or fuse them in CAD."
            )

        resolved = part.geometry.resolved_path() if part.geometry.source == "CAD File" else None
        raw_names = (
            cad_solid_names(resolved, len(solids))
            if resolved is not None
            else [f"{part.name} - Body {i + 1}" for i in range(len(solids))]
        )
        part_ref_faces, part_extra_refs = cache._resolve_refinements(part, shape, study.mesh, controls)
        subs: list[tuple[str, Any, Any]] = []
        for idx, solid in enumerate(solids):
            _check_cancel(cancel_callback)
            sub_name = study.unique_name(raw_names[idx], used_component_names)
            used_component_names.add(sub_name)
            _stage(progress_callback, f"Meshing {sub_name}")
            solid_wp = cq.Workplane("XY").newObject([solid])
            sub_ref = _entities_on_solid(part_ref_faces, solid_wp, "Face") if part_ref_faces else None
            sub_extras = [
                (owned, sz)
                for grp_faces, sz in part_extra_refs
                if (owned := _entities_on_solid(grp_faces, solid_wp, "Face"))
            ]
            sub_mesh = cache.solid_mesh(
                part,
                idx,
                solid_wp,
                study.mesh,
                controls=controls,
                refinement_faces=sub_ref,
                extra_refinements=sub_extras or None,
                cancel_callback=cancel_callback,
            )
            components.append({
                "type": "fea_component",
                "name": sub_name,
                "shape": solid_wp,
                "mesh": sub_mesh,
                "material": material_payload,
            })
            subs.append((sub_name, solid_wp, sub_mesh))
        expanded[part.name] = subs
        conn_mode = str(settings.get_property("assembly_connection") or "Automatic Bonded")
        expansion_notes.append(
            f"{part.name} contains {len(solids)} separate solid bodies and was solved as an "
            f"assembly of {len(solids)} components ({conn_mode}). Split Bodies on the part to "
            "assign per-body materials or contact overrides."
        )

    prestressed = settings.is_modal and bool(settings.get_property("prestressed_modal"))
    with_loads = not settings.is_modal or prestressed
    _stage(progress_callback, "Applying supports and loads" if with_loads else "Applying supports")
    if expanded:
        supports, loads_by_name = _expanded_condition_payloads(
            study, cache, expanded, include_loads=with_loads
        )
    else:
        supports, loads = condition_payloads(study, cache, use_mesh=True, include_loads=with_loads)
        active_loads = study.enabled_loads()
        loads_by_name = dict(zip((load.name() for load in active_loads), loads))
    result = StudyResult("fea")
    cases = study.load_case_list()

    from pylcss.cae.solver_backends.calculix_study_compiler import (
        compile_and_run_calculix_study,
        study_requires_multistep_compiler,
    )

    first_case_loads = _loads_for_case(cases[0], loads_by_name) if cases else []
    if study_requires_multistep_compiler(study, components, first_case_loads, supports):
        atype = str(settings.get_property("analysis_type") or "Static Structural")
        _stage(progress_callback, f"Solving {atype} (CalculiX)")
        case_name = atype if atype != "Static Structural" else (cases[0].name if cases else "Load Case 1")
        payload = compile_and_run_calculix_study(
            study,
            components,
            supports,
            first_case_loads,
            settings,
            cancel_callback=cancel_callback,
            job_name=_input_job_name(case_name) if (settings.input_file_dir or str(settings.get_property("external_work_dir") or "").strip()) else "pylcss_calculix",
            contact_pairs=(
                _scoped_contact_pairs(components, settings.get_property("contact_pairs") or [], study.selection_sets)
                if len(components) > 1 else None
            ),
        )
        if expansion_notes:
            payload.setdefault("warnings", []).extend(expansion_notes)
        payload["load_case"] = case_name
        result.results[case_name] = payload
        return result

    if settings.is_modal:
        # A prestressed modal analysis is stressed by the first load case.
        prestress = _loads_for_case(cases[0], loads_by_name) if prestressed and cases else None
        _stage(progress_callback, "Solving natural frequencies (CalculiX)")
        result.results["Modal"] = run_modal(components[0], supports, settings, cancel_callback, prestress)
        return result
    solved_items: list[tuple[str, dict[str, Any]]] = []
    verification = study.info.get("optimization_verification") or {}
    response_limits = verification.get("response_limits") or []
    if response_limits and not settings.input_file_dir:
        from .shape_responses import measure_response_limits, resolve_response_nodes, validate_response_limits

        validate_response_limits(study, response_limits)
        response_nodes = resolve_response_nodes(components, study.selection_sets, response_limits)
    # A shared folder (written input files or a chosen work folder) keeps one set of
    # files per load case instead of each case overwriting the previous one.
    shared_folder = bool(settings.input_file_dir or str(settings.get_property("external_work_dir") or "").strip())
    used_jobs: set[str] = set()
    for index, case in enumerate(cases, start=1):
        _check_cancel(cancel_callback)
        _stage(progress_callback, f"Solving {case.name} ({index}/{len(cases)}, CalculiX)")
        case_loads = _loads_for_case(case, loads_by_name)
        job_name = "pylcss_calculix"
        if shared_folder:
            job_name = _input_job_name(case.name)
            if job_name.lower() in used_jobs:
                job_name = f"{job_name[:120]}_{index}"
            used_jobs.add(job_name.lower())
        options = {"selection_sets": study.selection_sets} if study.selection_sets else {}
        payload = run_static(components, supports, case_loads, settings, cancel_callback, job_name, **options)
        if expansion_notes:
            payload.setdefault("warnings", []).extend(expansion_notes)
        payload["load_case"] = case.name
        if response_limits and not settings.input_file_dir:
            payload["scoped_responses"] = measure_response_limits(
                case.name, payload, response_limits, response_nodes, verification["stress_metric"],
            )
        result.results[case.name] = payload
        solved_items.append((case.name, payload))
    if len(solved_items) > 1 and not settings.input_file_dir:
        comparison = [_case_summary_row(cname, cpayload) for cname, cpayload in solved_items]
        for _cname, cpayload in solved_items:
            cpayload["case_comparison"] = comparison
        envelope = _build_envelope_result(solved_items, comparison)
        if envelope is not None:
            env_name = study.unique_name("Envelope (Max)", result.results)
            envelope["load_case"] = env_name
            result.results[env_name] = envelope
    return result


def _run_crash(study, cache, progress_callback, cancel_callback) -> StudyResult:
    from .solvers import run_crash

    from .meshing import apply_shell_section

    if len(study.parts) > 1:
        mesh, material, supports, impact_payload = _crash_assembly_inputs(
            study, cache, progress_callback, cancel_callback)
    else:
        part = study.part()
        _stage(progress_callback, f"Meshing {part.name}")
        mesh = cache.mesh(part, study.mesh, cancel_callback=cancel_callback)
        apply_shell_section(mesh, part.section)
        material = part.material.impact_payload()
        supports, _loads = condition_payloads(study, cache, use_mesh=True)
        impact = study.impact
        _part, target, _mesh = _selection_target(study, impact, cache, use_mesh=False)
        impact_payload = impact.payload(_resolve(impact, target))
    _check_cancel(cancel_callback)
    end_time = float(study.solver.get_property("end_time"))

    def report(stage: str, time_ms: float | None) -> None:
        if time_ms is None:
            _stage(progress_callback, stage)
        else:
            step = round(1000 * min(max(time_ms / end_time, 0.0), 1.0))
            _stage(progress_callback, f"{stage} · {time_ms:.4g} / {end_time:.4g} ms", step, 1000)

    result = StudyResult("crash")
    result.results["Impact"] = run_crash(mesh, material, supports, impact_payload,
                                         study.solver, cancel_callback,
                                         report if progress_callback is not None else None)
    impact_result = result.results["Impact"]
    if (len(study.parts) > 1 and isinstance(impact_result, dict)
            and not study.impact.get_property("self_contact_enabled")):
        impact_result.setdefault("warnings", []).append(
            "Self-contact is off, so the parts of the assembly pass through each other "
            "where they meet; only spot welds join them.")
    return result


def _crash_assembly_inputs(study, cache, progress_callback, cancel_callback):
    """Mesh, first material, supports and impact of a crash model of several parts.

    Every condition selects nodes on the mesh of its own part, so a face does
    not pick up nodes of a neighbouring part that touches it.
    """
    from .crash_assembly import assemble_crash_meshes, localize_condition, spot_weld_groups
    from .meshing import apply_shell_section

    names = [part.name for part in study.parts]
    meshes = []
    for part in study.parts:
        _stage(progress_callback, f"Meshing {part.name}")
        mesh = cache.mesh(part, study.mesh, controls=part_mesh_controls(study, part),
                          cancel_callback=cancel_callback)
        apply_shell_section(mesh, part.section)
        meshes.append(mesh)
        _check_cancel(cancel_callback)
    materials = [part.material.impact_payload() for part in study.parts]
    assembly = assemble_crash_meshes(names, meshes, materials)
    mesh_of = dict(zip(names, meshes))
    offset_of = {info.name: info.node_start for info in assembly.crash_parts}
    supports = []
    for support in study.supports:
        if not getattr(support, "is_enabled", lambda: True)():
            continue
        part, target, _mesh = _selection_target(study, support, cache, use_mesh=False)
        record = support.payload(_resolve(support, target), mesh_of[part.name])
        supports.append(localize_condition(record, mesh_of[part.name], offset_of[part.name],
                                           label=support.name()))
    impact = study.impact
    part, target, _mesh = _selection_target(study, impact, cache, use_mesh=False)
    impact_payload = impact.payload(_resolve(impact, target))
    impact_payload = localize_condition(
        impact_payload, mesh_of[part.name], offset_of[part.name], key="face_list",
        tolerance=float(impact_payload.get("node_tolerance", 2.0)),
        cap_to_mesh_tolerance=False, label="Impact face",
    )
    _stage(progress_callback, "Placing spot welds")
    assembly.crash_spot_welds = spot_weld_groups(
        study.solver.get_property("spot_welds") or [], names, meshes)
    return assembly, materials[0], supports, impact_payload


def _density_inputs(study: Study, cache: GeometryCache) -> dict[str, Any]:
    part = study.part()
    inputs: dict[str, Any] = {"design_domain": cache.shape(part)}
    if study.kind == "topopt":
        supports, loads = condition_payloads(
            study, cache, use_mesh=False, load_names=study.topology_case_load_names(),
        )
        inputs.update(material=part.material.structural_payload(), supports=supports, loads=loads)
        if study.load_cases:
            loads_by_name = {load["name"]: load for load in loads}
            inputs["load_cases"] = [
                {"name": case.name, "loads": _loads_for_case(case, loads_by_name), "weight": case.weight}
                for case in study.load_case_list()
            ]
    return inputs


def prepare_density_settings(study: Study, cache: GeometryCache) -> SettingsBlock:
    """Hand the design domain, material and conditions to the TopOpt settings."""
    settings = study.solver
    settings.inputs = _density_inputs(study, cache)
    return settings


def _run_density(study, cache, progress_callback, cancel_callback, settings_runner=None) -> StudyResult:
    part = study.part()
    _stage(progress_callback, f"Preparing {part.name}")
    settings = prepare_density_settings(study, cache)
    if settings_runner is not None:
        output = settings_runner(settings, progress_callback, cancel_callback)
    else:
        output = settings.run(progress_callback=progress_callback, cancel_callback=cancel_callback)
    if output is None:
        _check_cancel(cancel_callback)
        raise StudyError(settings.get_error() or f"{study.title} did not produce a result.")
    settings._last_result = output
    result = StudyResult(study.kind)
    result.results[study.title] = output
    return result


def _run_shape_opt(
    study: Study,
    cache: GeometryCache,
    progress_callback: ProgressCallback | None,
    cancel_callback: CancelCallback | None,
    settings_runner: Callable[..., Any] | None = None,
) -> StudyResult:
    from .shape_optimization import run_shape_optimization

    if settings_runner is not None:
        return settings_runner(
            study,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
    return run_shape_optimization(
        study,
        cache,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )


_RUNNERS = {
    "fea": _run_fea,
    "crash": _run_crash,
    "topopt": _run_density,
    "shape_opt": _run_shape_opt,
    "size_opt": _run_shape_opt,
    "lattice": _run_density,
}


def run_study(
    study: Study,
    *,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
    cache: GeometryCache | None = None,
    settings_runner: Callable[..., Any] | None = None,
    input_file_dir: str | None = None,
) -> StudyResult:
    """Run *study* and return its results; raise StudyError with the reason.

    *settings_runner* replaces in-process execution of TopOpt, Lattice Infill,
    and Shape & Size Optimization studies, for example to run them in an
    isolated worker process off the GUI GIL. *input_file_dir* writes the
    CalculiX or OpenCourant input of an FEA or crash study to that folder
    without starting the solver; each result then names its ``input_file``.
    """
    issues = study.issues()
    if issues:
        raise StudyError("\n".join(issues))
    if input_file_dir and study.kind not in {"fea", "crash"}:
        raise StudyError(f"{study.title} studies have no solver input file.")
    study.set_project_dir(study.project_dir)
    started = time.perf_counter()
    runner = _RUNNERS[study.kind]
    if settings_runner is not None and runner in (_run_density, _run_shape_opt):
        runner = partial(runner, settings_runner=settings_runner)
    if input_file_dir:
        study.solver.input_file_dir = str(input_file_dir)
    try:
        result = runner(study, cache or GeometryCache(), progress_callback, cancel_callback)
    finally:
        if input_file_dir:
            study.solver.input_file_dir = None
    result.elapsed_s = time.perf_counter() - started
    verification = study.info.get("optimization_verification")
    if study.kind == "fea" and not input_file_dir and isinstance(verification, dict) and verification.get("cases"):
        from .shape_optimization import (
            evaluate_export_verification,
            export_verification_signature,
        )

        report = evaluate_export_verification(verification, result.results)
        include_scopes = bool(verification.get("signature_includes_scopes"))
        if verification.get("setup_signature") != export_verification_signature(study, include_scopes=include_scopes):
            report["status"] = "Setup changed"
            report["failures"].insert(0, "Geometry, materials, selections, loads, or solver settings changed.")
        if verification.get("manual_scope_review"):
            report["scope_note"] = "Review selections picked again on the imported STEP before accepting this result."
            if report["status"] == "Passed":
                report["status"] = "Review scopes"
        for payload in result.results.values():
            payload["cad_verification"] = report
    for payload in result.results.values():
        payload["study_name"] = study.name
        result.warnings.extend(str(w) for w in payload.get("warnings") or [])
    return result


FEA_CONVERGENCE_RESPONSES = {
    "Peak displacement": ("peak_displacement", "mm"),
    "Peak nodal von Mises stress": ("peak_stress_nodal", "MPa"),
}


def refine_fea_response(study, baseline, case_name, response, tolerance, refinements, *, cache, cancel_callback):
    """Run a bounded mesh refinement sequence for one structural response."""
    def has_valid_response(payload):
        return (
            payload.get("converged") is not False
            and payload.get("equilibrium_balanced") is not False
            and not (payload.get("tie_diagnostics") or {}).get("missed_node_count")
        )

    data_key, unit = FEA_CONVERGENCE_RESPONSES[response]
    original_size = float(study.mesh.get_property("element_size"))
    previous = float(baseline[data_key])
    previous_valid = has_valid_response(baseline)
    levels = [{"size_mm": original_size, "value": previous, "change_pct": None}]
    passed = False
    result = None
    model = None
    for level in range(1, refinements + 1):
        _check_cancel(cancel_callback)
        ratio = 0.7 ** level
        size = original_size * ratio
        model = Study.from_dict(study.to_dict(), study.project_dir)
        model.name = f"{study.name} ({size:g} mm)"
        for key in ("element_size", "min_element_size", "refinement_size"):
            model.mesh.set_property(key, float(study.mesh.get_property(key) or 0.0) * ratio)
        for control in model.mesh_controls:
            control.size_mm *= ratio
        result = run_study(model, cache=cache.fork(), cancel_callback=cancel_callback)
        payload = result.results[case_name]
        value = float(payload[data_key])
        change = 100.0 * abs(value - previous) / max(abs(value), abs(previous), 1e-12)
        levels.append({"size_mm": size, "value": value, "change_pct": change})
        valid = has_valid_response(payload)
        if previous_valid and valid and np.isfinite(change) and change <= tolerance:
            passed = True
            break
        previous = value
        previous_valid = valid
    if model is None or result is None:
        raise StudyError("Run at least one mesh refinement.")
    result.results[case_name]["mesh_convergence"] = {
        "status": "Within tolerance" if passed else "Tolerance not met",
        "response": response, "unit": unit, "target_pct": tolerance, "levels": levels,
    }
    return model, result
