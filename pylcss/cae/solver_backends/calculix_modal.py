# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX modal analysis backend (natural frequencies and mode shapes)."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import (
    ExternalRunConfig,
    SolverBackendError,
)
from pylcss.cae.solver_backends.calculix import (
    _collect_calculix_failure_context,
    resolve_calculix_executable,
)
from pylcss.cae.solver_backends.calculix_deck import (
    _material_block,
    _resolve_constraint_dofs_and_transform,
    elastic_support_deck_lines,
    elastic_support_springs,
    is_elastic_support,
)
from pylcss.cae.solver_backends.calculix_results import _resolve_deformation_scale
from pylcss.cae.solver_backends.calculix_locale_fix import calculix_launch_path
from pylcss.cae.solver_backends.calculix_loads import with_initial_temperature
from pylcss.cae.solver_backends.calculix_runtime import calculix_thread_environment, model_node_count
from pylcss.cae.solver_backends.execution import make_work_dir, run_process, tail
from pylcss.cae.solver_backends.frd_reader import parse_100c_header, read_record_block
from pylcss.cae.solver_backends.mesh import (
    id_lines,
    mesh_to_tet4,
    mesh_to_tet10,
    tet10_connectivity,
)
from pylcss.cae.solver_backends.selection import (
    dict_geometries,
    nodes_matching_condition,
    nodes_matching_geometries,
)
from pylcss.cae.solver_backends.validation import (
    integer,
    record_list,
    validate_isotropic_material,
)

logger = logging.getLogger(__name__)


def _frequency_data_line(num_modes: int, min_hz: float = 0.0, max_hz: float = 0.0) -> str:
    """Second line of *FREQUENCY: mode count, then the optional band in cycles/time.

    CalculiX extracts the ``num_modes`` lowest modes and reports those inside
    the band, keeping their mode numbers.
    """
    count = str(max(1, int(num_modes)))
    if max_hz > 0.0:
        return f"{count}, {max(0.0, min_hz):.12g}, {max_hz:.12g}"
    if min_hz > 0.0:
        return f"{count}, {min_hz:.12g}"
    return count


def _build_prestressed_modal_deck(
    mesh: Any,
    material: dict,
    constraints: list[dict],
    loads: list[dict],
    num_modes: int,
    warnings: list[str],
    *,
    min_hz: float = 0.0,
    max_hz: float = 0.0,
) -> str:
    """Static preload step, then natural frequencies about the loaded state.

    The static step is geometrically nonlinear so its stress stiffness enters
    the perturbation *FREQUENCY step, which CalculiX bases on the last *STATIC
    step.
    """
    from pylcss.cae.solver_backends.calculix_deck import _build_input_deck, _el_file_outputs

    analysis = "Nonlinear (Plastic)" if material.get("plastic") else "Nonlinear (Geometric)"
    deck = _build_input_deck(mesh, material, constraints, loads, warnings, analysis_type=analysis)
    static_output = f"*NODE FILE\nU, RF\n*EL FILE\n{_el_file_outputs(analysis)}\n*END STEP\n"
    if not deck.endswith(static_output):
        raise SolverBackendError("Could not build the preload step of the prestressed modal analysis.")
    # The preload state is not reported; the mode shapes are.
    deck = deck[: -len(static_output)] + "*END STEP\n"
    return deck + "\n".join([
        "*STEP, PERTURBATION",
        "*FREQUENCY, SOLVER=SPOOLES",
        _frequency_data_line(num_modes, min_hz, max_hz),
        "*NODE FILE",
        "U",
        "*END STEP",
    ]) + "\n"


def _build_modal_deck(
    mesh: Any,
    material: dict,
    constraints: list[dict],
    num_modes: int,
    warnings: list[str],
    *,
    min_hz: float = 0.0,
    max_hz: float = 0.0,
) -> str:
    """Generate a CalculiX input deck for natural frequency extraction."""
    validate_isotropic_material(material)
    rho = float(material.get("rho", material.get("density", 0.0)) or 0.0)
    if not math.isfinite(rho) or rho <= 0.0:
        raise SolverBackendError(
            "Modal analysis requires a non-zero material density (Material.density > 0)."
        )

    lines: list[str] = ["*HEADING", "PyLCSS CalculiX Modal Analysis"]

    # Mesh nodes and elements
    is_quadratic = tet10_connectivity(mesh) is not None
    if is_quadratic:
        pts, cells = mesh_to_tet10(mesh, warnings, check_jacobians=True)
        elem_type = "C3D10"
    else:
        pts, cells = mesh_to_tet4(mesh, warnings)
        elem_type = "C3D4"

    lines.append("*NODE, NSET=NALL")
    for idx, xyz in enumerate(pts, start=1):
        lines.append(f"{idx}, {xyz[0]:.12g}, {xyz[1]:.12g}, {xyz[2]:.12g}")

    lines.append(f"*ELEMENT, TYPE={elem_type}, ELSET=EALL")
    for idx, conn in enumerate(cells, start=1):
        node_strs = ", ".join(str(int(node_idx) + 1) for node_idx in conn)
        lines.append(f"{idx}, {node_strs}")

    # The material cards of a static deck: orthotropic and anisotropic
    # elasticity, its orientation, and temperature tables, which the initial
    # temperature selects. Descriptive aliases from external callers map to
    # the compact keys of the study payload.
    card_material = dict(material)
    for key, alias in (("E", "youngs_modulus"), ("nu", "poissons_ratio"), ("rho", "density")):
        if key not in card_material and alias in card_material:
            card_material[key] = card_material[alias]
    lines.extend(line for line in _material_block(card_material, include_plasticity=False) if line)

    # Boundary conditions
    boundary_lines: list[str] = []
    transformed_nodes: set[int] = set()
    next_element = len(cells) + 1
    spring_count = 0
    for idx, constraint in enumerate(constraints, start=1):
        geoms = dict_geometries(constraint)
        condition = str(constraint.get("condition", "") or "").strip()
        if is_elastic_support(constraint):
            if not geoms:
                raise SolverBackendError(f"Constraint {idx}: Elastic Support needs CAD faces.")
            node_ids = nodes_matching_geometries(mesh, geoms) + 1
            if len(node_ids) == 0:
                raise SolverBackendError(f"Constraint {idx} matches no mesh nodes.")
            set_name = f"BC_{idx}"
            springs = elastic_support_springs(mesh, node_ids, geoms, constraint, f"Constraint {idx}")
            lines.extend(elastic_support_deck_lines(springs, set_name, idx, next_element))
            next_element += int(springs["nodes0"].size)
            spring_count += int(springs["nodes0"].size)
            continue
        if geoms:
            node_ids = nodes_matching_geometries(mesh, geoms) + 1
        elif condition:
            node_ids = (
                nodes_matching_condition(
                    mesh, condition, warnings, label=f"Constraint {idx}"
                )
                + 1
            )
        else:
            raise SolverBackendError(
                f"Constraint {idx} has no target geometry or condition."
            )
        if len(node_ids) == 0:
            raise SolverBackendError(f"Constraint {idx} matches no mesh nodes.")

        set_name = f"BC_{idx}"
        lines.append(f"*NSET, NSET={set_name}")
        lines.extend(id_lines(node_ids))

        fixed_dofs, transform_lines, uses_transform = _resolve_constraint_dofs_and_transform(
            constraint, geoms, set_name, f"Constraint {idx}"
        )
        if uses_transform:
            overlap = transformed_nodes.intersection(int(n) for n in node_ids)
            if overlap:
                raise SolverBackendError(
                    f"Constraint {idx} shares {len(overlap)} node(s) with another "
                    "local-coordinate support (*TRANSFORM)."
                )
            transformed_nodes.update(int(n) for n in node_ids)
            lines.extend(transform_lines)
        for dof_idx in fixed_dofs:
            ccx_dof = dof_idx + 1
            boundary_lines.append(f"{set_name}, {ccx_dof}, {ccx_dof}, 0.0")

    # Keep SPOOLES for *FREQUENCY: the bundled default solver (PaStiX mixed
    # precision) can emit spurious negative eigenvalues on singular free-free
    # models.
    lines.extend(["*STEP", "*FREQUENCY, SOLVER=SPOOLES", _frequency_data_line(num_modes, min_hz, max_hz)])
    if boundary_lines:
        lines.append("*BOUNDARY")
        lines.extend(boundary_lines)
    elif not spring_count:
        warnings.append(
            "No boundary constraints specified: running free-free modal analysis "
            "(first 6 modes will be rigid-body modes with ~0 Hz)."
        )

    lines.extend(["*NODE FILE", "U", "*END STEP"])
    return "\n".join(lines) + "\n"


def _parse_modal_dat(dat_path: Path) -> list[dict[str, Any]]:
    """Parse natural frequencies from CalculiX .dat output file."""
    if not dat_path.is_file():
        return []

    content = dat_path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()
    modes: list[dict[str, Any]] = []

    in_eigen_table = False
    for line in lines:
        stripped = line.strip()
        normalized = stripped.replace(" ", "").upper()
        if "EIGENVALUEOUTPUT" in normalized:
            in_eigen_table = True
            continue
        if in_eigen_table:
            if not stripped:
                if modes:
                    # End of eigenvalue table
                    break
                continue
            if (
                "PARTICIPATION" in normalized
                or "EFFECTIVEMODALMASS" in normalized
                or "STEP" in normalized
            ):
                break
            tokens = stripped.split()
            # Expect: MODE_NO, EIGENVALUE, FREQ_RAD_TIME, FREQ_CYCLES_TIME
            if len(tokens) >= 4 and tokens[0].isdigit():
                try:
                    mode_no = int(tokens[0])
                    # A frequency band skips the modes outside it, so the
                    # numbers rise but need not start at 1.
                    if modes and mode_no <= modes[-1]["mode"]:
                        # Reached another section with mode numbers
                        break
                    eigenvalue = float(tokens[1].replace("D", "E").replace("d", "e"))
                    freq_rad = float(tokens[2].replace("D", "E").replace("d", "e"))
                    freq_hz = float(tokens[3].replace("D", "E").replace("d", "e"))
                    period_s = (1.0 / freq_hz) if freq_hz > 1e-9 else float("inf")
                    modes.append(
                        {
                            "mode": mode_no,
                            "eigenvalue": eigenvalue,
                            "frequency_rad_s": freq_rad,
                            "frequency_hz": freq_hz,
                            "period_s": period_s,
                        }
                    )
                except ValueError:
                    pass

    return modes


def _parse_modal_dat_details(
    dat_path: Path,
) -> tuple[list[dict[str, Any]], list[float] | None, list[float] | None]:
    """Parse eigenvalues, participation factors, and effective modal mass from ``.dat``."""
    modes = _parse_modal_dat(dat_path)
    if not modes or not dat_path.is_file():
        return modes, None, None

    def _f(tok: str) -> float:
        return float(tok.replace("D", "E").replace("d", "e"))

    lines = dat_path.read_text(encoding="utf-8", errors="replace").splitlines()
    by_mode = {m["mode"]: m for m in modes}
    section: str | None = None
    total_eff_mass: list[float] | None = None
    total_mass_ref: list[float] | None = None
    fractions: list[float] | None = None
    for line in lines:
        stripped = line.strip()
        norm = stripped.replace(" ", "").upper()
        if "PARTICIPATIONFACTORS" in norm:
            section = "participation"
            continue
        if "EFFECTIVEMODALMASS" in norm:
            section = "eff_mass"
            continue
        if "TOTALEFFECTIVEMASS" in norm:
            section = "total_ref"
            continue
        if "FRACTIONOFTOTALS" in norm:
            section = "fractions"
            continue
        if not stripped or norm.startswith("MODENO") or norm.startswith("X-COMPONENT"):
            continue
        tokens = stripped.split()
        if section == "participation" and len(tokens) >= 7 and tokens[0].isdigit():
            try:
                m_no = int(tokens[0])
                if m_no in by_mode:
                    by_mode[m_no]["participation"] = [_f(t) for t in tokens[1:7]]
            except ValueError:
                pass
        elif section == "eff_mass":
            if tokens[0].upper() == "TOTAL" and len(tokens) >= 7:
                try:
                    total_eff_mass = [_f(t) for t in tokens[1:7]]
                except ValueError:
                    pass
            elif len(tokens) >= 7 and tokens[0].isdigit():
                try:
                    m_no = int(tokens[0])
                    if m_no in by_mode:
                        by_mode[m_no]["effective_mass"] = [_f(t) for t in tokens[1:7]]
                except ValueError:
                    pass
        elif section == "total_ref" and len(tokens) >= 6:
            try:
                total_mass_ref = [_f(t) for t in tokens[:6]]
                section = None
            except ValueError:
                pass
        elif section == "fractions" and len(tokens) >= 6:
            try:
                fractions = [_f(t) for t in tokens[:6]]
                section = None
            except ValueError:
                pass

    ref = total_mass_ref or total_eff_mass
    if ref is not None:
        for mode in modes:
            em = mode.get("effective_mass")
            if em and len(em) >= 6:
                mode["effective_mass_pct"] = [
                    (100.0 * em[k] / ref[k]) if abs(ref[k]) > 1e-30 else 0.0
                    for k in range(6)
                ]
    return modes, total_mass_ref or total_eff_mass, fractions


def _reject_negative_eigenvalues(
    modes: list[dict[str, Any]], work_dir: Path, *, prestressed: bool = False
) -> None:
    """Refuse an extraction that contains a negative eigenvalue beyond round-off.

    For unstressed linear elastic models, K and M are positive semi-definite,
    so a negative eigenvalue beyond round-off indicates a corrupted mesh or
    solver issue. For prestressed models under compressive preload, a negative
    eigenvalue indicates physical buckling instability (K + K_sigma is
    indefinite because the compressive preload exceeds the critical buckling
    load).
    """
    highest_hz = max(math.sqrt(abs(m["eigenvalue"])) for m in modes) / (2.0 * math.pi)
    tolerance_hz = max(0.1, 1e-3 * highest_hz)
    for mode in modes:
        eigenvalue = mode["eigenvalue"]
        imaginary_hz = math.sqrt(-eigenvalue) / (2.0 * math.pi) if eigenvalue < 0.0 else 0.0
        if imaginary_hz > tolerance_hz:
            if prestressed:
                raise SolverBackendError(
                    f"Prestressed modal analysis returned a negative eigenvalue for mode "
                    f"{mode['mode']} ({eigenvalue:.4g} rad^2/s^2, imaginary frequency "
                    f"{imaginary_hz:.4g} Hz). Under compressive preload this indicates "
                    "physical buckling instability (the applied preload exceeds the critical "
                    "buckling load so K + K_sigma is indefinite). Run a Linear Buckling "
                    "analysis or reduce the compressive preload. Solver files: "
                    + str(work_dir)
                )
            raise SolverBackendError(
                f"CalculiX returned a negative eigenvalue for mode {mode['mode']} "
                f"({eigenvalue:.4g} rad^2/s^2, an imaginary frequency of "
                f"{imaginary_hz:.4g} Hz). Stiffness and mass are positive, so the "
                "extraction is invalid and no frequencies are reported. Check the "
                "mesh for inverted or collapsed elements and inspect the solver files in "
                + str(work_dir)
            )


def _parse_modal_frd(frd_path: Path, n_points: int) -> dict[int, np.ndarray]:
    """Parse mode shape eigenvectors from CalculiX .frd output file.

    Returns dict mapping 1-based mode index -> (n_points, 3) displacement array.
    """
    if not frd_path.is_file():
        return {}

    content = frd_path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()

    mode_shapes: dict[int, np.ndarray] = {}
    current_mode: int | None = None
    current_count = 0

    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()

        if stripped.startswith("100C"):
            _val, current_count, _ictype, _numstp, _fmt = parse_100c_header(lines[idx])
            idx += 1
            continue

        if stripped.startswith("1PMODE"):
            tokens = stripped.split()
            if len(tokens) >= 2:
                try:
                    current_mode = int(tokens[1])
                except ValueError:
                    current_mode = len(mode_shapes) + 1
            idx += 1
            continue

        if stripped.startswith("1PSTEP") and current_mode is None:
            tokens = stripped.split()
            if len(tokens) >= 2:
                try:
                    current_mode = int(tokens[1])
                except ValueError:
                    pass

        if stripped.startswith("-4") and "DISP" in stripped.upper():
            idx += 1
            while idx < len(lines) and lines[idx].lstrip().startswith("-5"):
                idx += 1
            block, idx = read_record_block(lines, idx, 3, current_count)
            mode_idx = current_mode if current_mode is not None else (len(mode_shapes) + 1)
            # Scatter by 1-based node id into an (n_points, 3) array.
            shape_arr = np.zeros((n_points, 3), dtype=float)
            keep = (block.lengths >= 3) & (block.ids >= 1) & (block.ids <= n_points)
            shape_arr[block.ids[keep] - 1] = block.values[keep, :3]
            mode_shapes[mode_idx] = shape_arr
            current_mode = None
            continue
        idx += 1

    return mode_shapes


def run_calculix_modal(
    mesh: Any,
    material: dict,
    constraints: list[dict] | None = None,
    num_modes: int = 6,
    active_mode: int = 1,
    config: ExternalRunConfig | None = None,
    deformation_scale: Any = "Auto",
    *,
    loads: list[dict] | None = None,
    min_frequency_hz: float = 0.0,
    max_frequency_hz: float = 0.0,
) -> dict[str, Any]:
    """Execute CalculiX modal analysis (*FREQUENCY) and return frequencies and mode shapes.

    ``loads`` makes the analysis prestressed: the modes are found about the
    state the loads put the part in. ``min/max_frequency_hz`` limit the
    reported modes to a band (zero leaves that end open); CalculiX still
    extracts the ``num_modes`` lowest modes.
    """
    if config is None:
        config = ExternalRunConfig(run_solver=True)
    warnings: list[str] = []
    constraints_list = record_list(constraints or [], label="Constraints")
    loads_list = record_list(loads or [], label="Loads")
    min_hz = max(0.0, float(min_frequency_hz or 0.0))
    max_hz = max(0.0, float(max_frequency_hz or 0.0))
    if max_hz > 0.0 and max_hz <= min_hz:
        raise SolverBackendError("The upper frequency must be above the lower frequency.")

    job_name = config.validated_job_name(default="pylcss_modal")
    timeout_s = config.validated_timeout() if config.run_solver else config.timeout_s
    work_dir = make_work_dir("pylcss_modal_", config.work_dir)
    inp_path = work_dir / f"{job_name}.inp"

    if loads_list:
        if not constraints_list:
            raise SolverBackendError("A prestressed modal analysis needs supports to carry its loads.")
        deck_str = _build_prestressed_modal_deck(
            mesh, material, constraints_list, loads_list, num_modes, warnings,
            min_hz=min_hz, max_hz=max_hz,
        )
    else:
        deck_str = _build_modal_deck(
            mesh, material, constraints_list, num_modes, warnings, min_hz=min_hz, max_hz=max_hz,
        )
    try:
        inp_path.write_text(with_initial_temperature(deck_str, config.initial_temperature), encoding="utf-8")
    except OSError as exc:
        raise SolverBackendError(
            f"Could not write CalculiX modal deck {inp_path}: {exc}"
        ) from exc

    executable = resolve_calculix_executable(config.executable)
    status = "deck_written"
    modes: list[dict[str, Any]] = []
    mode_shapes: dict[int, np.ndarray] = {}
    mode_displacements_flat: dict[int, np.ndarray] = {}
    solver_elapsed_s: float | None = None
    solver_threads: int | None = None
    equation_solver_threads: int | None = None
    solver_log = ""
    modal_mass_totals: list[float] | None = None
    modal_mass_fractions: list[float] | None = None

    if config.run_solver:
        if executable is None:
            raise SolverBackendError(
                "CalculiX executable not found. Set it in Tools > Solver Programs, "
                "add ccx to PATH, or run scripts/install_solvers.py."
            )
        exe_dir = str(Path(executable).resolve().parent)
        thread_env = calculix_thread_environment(
            warnings, serial_equation_solver=True, node_count=model_node_count(mesh)
        )
        solver_threads = int(thread_env["OMP_NUM_THREADS"])
        equation_solver_threads = int(thread_env["CCX_NPROC_EQUATION_SOLVER"])
        started = time.perf_counter()
        proc = run_process(
            [calculix_launch_path(executable), job_name],
            cwd=work_dir,
            timeout_s=timeout_s,
            extra_path_dirs=(exe_dir,),
            extra_env=thread_env,
            cancel_callback=config.cancel_callback,
        )
        solver_elapsed_s = time.perf_counter() - started
        solver_log = tail(proc.stdout or "")
        if proc.returncode != 0:
            aux = _collect_calculix_failure_context(
                work_dir, job_name, proc.returncode, executable
            )
            raise SolverBackendError(
                "CalculiX modal solve failed. Last solver output:\n"
                + (solver_log or "(stdout was empty)\n")
                + "\n"
                + aux
            )
        status = "completed"

        dat_path = work_dir / f"{job_name}.dat"
        frd_path = work_dir / f"{job_name}.frd"

        modes, modal_mass_totals, modal_mass_fractions = _parse_modal_dat_details(dat_path)
        n_points = int(np.asarray(mesh.p).shape[1])
        mode_shapes = _parse_modal_frd(frd_path, n_points)
        banded = min_hz > 0.0 or max_hz > 0.0
        if not modes and banded:
            raise SolverBackendError(
                f"None of the {int(num_modes)} lowest modes lies between "
                f"{min_hz:g} and {max_hz or float('inf'):g} Hz. Raise the number of modes "
                "or widen the frequency range."
            )
        if not modes:
            raise SolverBackendError(
                "CalculiX returned no natural frequencies. Inspect the solver files in "
                + str(work_dir)
            )
        if banded:
            # The band holds every mode only when a mode above it was extracted.
            if max_hz > 0.0 and modes[-1]["mode"] >= int(num_modes) and modes[-1]["frequency_hz"] < max_hz:
                warnings.append(
                    f"All {int(num_modes)} extracted modes up to {modes[-1]['frequency_hz']:.1f} Hz "
                    "lie in the range; more modes may lie above it. Raise the number of modes "
                    "to find them."
                )
            # The CalculiX totals count every extracted mode, not only those in the band.
            modal_mass_fractions = None
        _reject_negative_eigenvalues(modes, work_dir, prestressed=bool(loads_list))
        missing =[m["mode"] for m in modes if m["mode"] not in mode_shapes]
        if missing:
            warnings.append(
                f"Mode shapes unavailable for modes {missing}; frequencies remain available."
            )

        # Build flat displacement arrays for each mode shape
        for m_idx, shape in mode_shapes.items():
            flat = np.zeros(3 * n_points, dtype=float)
            flat[0::3] = shape[:, 0]
            flat[1::3] = shape[:, 1]
            flat[2::3] = shape[:, 2]
            mode_displacements_flat[m_idx] = flat

    n_points = int(np.asarray(mesh.p).shape[1])
    # Mode numbers are those of CalculiX; a frequency band can skip the lowest.
    numbers = [int(m["mode"]) for m in modes]
    active_m = int(active_mode) if int(active_mode) in numbers else (numbers[0] if numbers else 1)
    by_number = {int(m["mode"]): m for m in modes}
    active_disp_flat = mode_displacements_flat.get(
        active_m, np.zeros(3 * n_points, dtype=float)
    )
    active_shape = mode_shapes.get(active_m, np.zeros((n_points, 3), dtype=float))
    peak_disp = (
        float(np.max(np.linalg.norm(active_shape, axis=1)))
        if active_shape.size
        else 0.0
    )

    # Auto deformation scale
    bbox = np.ptp(np.asarray(mesh.p), axis=1)
    char_len = max(float(np.max(bbox)), 1e-9)
    auto_scale = (0.05 * char_len / peak_disp) if peak_disp > 1e-9 else 1.0
    # Eigenvectors are mass normalized; their amplitudes have arbitrary units.
    # Do not impose a physical-displacement lower bound on the visual scale.

    resolved_scale = _resolve_deformation_scale(deformation_scale, auto_scale, warnings)

    freq_hz = by_number[active_m]["frequency_hz"] if active_m in by_number else 0.0

    return {
        "type": "modal",
        "backend": "CalculiX",
        "analysis_type": "Prestressed Modal" if loads_list else "Modal",
        "prestressed": bool(loads_list),
        "frequency_range_hz": [min_hz, max_hz] if (min_hz > 0.0 or max_hz > 0.0) else None,
        "input_deck": str(inp_path),
        "mesh": mesh,
        "external_status": status,
        "work_dir": str(work_dir),
        "solver_executable": executable,
        "solver_log": solver_log,
        "solver_elapsed_s": solver_elapsed_s,
        "solver_threads": solver_threads,
        "equation_solver_threads": equation_solver_threads,
        "num_modes": len(modes),
        "modes": modes,
        "modal_mass_totals": modal_mass_totals,
        "modal_mass_fractions": modal_mass_fractions,
        "frequencies_hz": [m["frequency_hz"] for m in modes],
        "frequencies_rad": [m["frequency_rad_s"] for m in modes],
        "active_mode": active_m,
        "mode_shapes": mode_shapes,
        "mode_displacements_flat": mode_displacements_flat,
        "displacement": active_disp_flat,
        "peak_displacement": peak_disp,
        "frequency_hz": freq_hz,
        "auto_deformation_scale": auto_scale,
        "deformation_scale": resolved_scale,
        "visualization_mode": f"Mode {active_m} ({freq_hz:.1f} Hz)",
        "warnings": warnings,
    }
