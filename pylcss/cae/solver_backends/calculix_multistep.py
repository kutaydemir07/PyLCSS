# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Unified multi-step, multi-physics CalculiX deck generator and solver runner.

Supports sequential multi-step workflows across all CalculiX procedures:
Static, Modal/Frequency (including multi-part & shell/beam), Linear Buckling,
Heat Transfer, Coupled/Uncoupled Thermo-Mechanical, Implicit/Explicit Dynamic,
Modal Dynamic, Steady-State Harmonic Dynamics, Complex Frequency, Submodeling,
and iterative Archard Slip Wear.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import ExternalRunConfig, SolverBackendError
from pylcss.cae.solver_backends.calculix import (
    _collect_calculix_failure_context,
    _step_convergence_metadata,
    resolve_calculix_executable,
)
from pylcss.cae.solver_backends.calculix_constraints import (
    emit_coupling_constraint,
    emit_cyclic_symmetry,
    emit_gap_elements,
    emit_linear_equations,
    emit_mechanical_joint,
    emit_point_mass_cards,
    emit_reference_point_nodes,
    emit_rigid_body_constraint,
    emit_three_axis_springs,
    emit_two_point_spring,
)
from pylcss.cae.solver_backends.calculix_dat_reader import parse_calculix_dat
from pylcss.cae.solver_backends.calculix_deck import (
    _material_block,
    emit_controls_cards,
    format_equation_solver_param,
    rotate_cloads_for_transforms,
)
from pylcss.cae.solver_backends.calculix_elements import (
    emit_beam_section_cards,
    emit_shell_section_cards,
    map_cell_type_to_calculix,
)
from pylcss.cae.solver_backends.calculix_loads import (
    emit_amplitude_card,
    emit_body_force_dload,
    emit_body_temperature_load,
    emit_cflux,
    emit_convection_film,
    emit_dflux,
    emit_initial_temperature,
    emit_initial_velocity,
    emit_per_face_dload_pressures,
    emit_physical_constants,
    emit_pretension_section,
    emit_pretension_step_load,
    emit_radiation,
    emit_temperature_bc,
)
from pylcss.cae.solver_backends.calculix_locale_fix import calculix_launch_path
from pylcss.cae.solver_backends.calculix_runtime import calculix_thread_environment
from pylcss.cae.solver_backends.execution import make_work_dir, run_process, tail
from pylcss.cae.solver_backends.frd_reader import read_frd
from pylcss.cae.solver_backends.mesh import id_lines
from pylcss.cae.solver_backends.selection import TET_FACE_CORNERS

logger = logging.getLogger(__name__)


STEP_TYPES = (
    "Static",
    "Modal",
    "Buckling",
    "Heat Transfer",
    "Coupled Thermo-Mechanical",
    "Uncoupled Thermo-Mechanical",
    "Dynamic",
    "Modal Dynamic",
    "Steady-State Dynamics",
    "Complex Frequency",
    "Submodel",
    "Slip Wear",
)


@dataclass
class AnalysisStepSpec:
    """Declarative specification for one CalculiX ``*STEP`` block."""

    name: str = "Step-1"
    step_type: str = "Static"
    nlgeom: bool = False
    perturbation: bool = False
    steady_state: bool = True
    explicit: bool = False
    direct: bool = False
    alpha: float = -0.05
    time_period: float = 1.0
    initial_inc: float = 0.1
    min_inc: float = 1e-5
    max_inc: float = 1.0
    max_increments: int = 200
    num_modes: int = 6
    min_freq_hz: float = 0.0
    max_freq_hz: float = 0.0
    storage: bool = False
    harmonic_points: int = 20
    harmonic_bias: float = 3.0
    modal_damping: list[tuple[int, int, float]] = field(default_factory=list)
    rayleigh_alpha: float = 0.0
    rayleigh_beta: float = 0.0
    equation_solver: str = "Default"
    op_mode: str = "MOD"  # "MOD" or "NEW"
    # Thermal load keywords (*DFLUX, *FILM, ...) that an OP=NEW step resets
    # besides *BOUNDARY, *CLOAD and *DLOAD.
    reset_keywords: list[str] = field(default_factory=list)
    controls: dict[str, Any] = field(default_factory=dict)
    # Boundary conditions & loads specific to this step
    boundary_lines: list[str] = field(default_factory=list)
    boundary_blocks: list[list[str]] = field(default_factory=list)
    cload_lines: list[str] = field(default_factory=list)
    cload_blocks: list[list[str]] = field(default_factory=list)
    dload_lines: list[str] = field(default_factory=list)
    dload_blocks: list[list[str]] = field(default_factory=list)
    thermal_blocks: list[list[str]] = field(default_factory=list)
    model_changes: list[dict[str, Any]] = field(default_factory=list)
    pretension_actions: list[dict[str, Any]] = field(default_factory=list)
    submodel_bcs: list[dict[str, Any]] = field(default_factory=list)
    # Output requests
    binary_output: bool = False
    node_outputs: list[str] = field(default_factory=list)
    element_outputs: list[str] = field(default_factory=list)
    contact_outputs: list[str] = field(default_factory=list)
    section_prints: list[dict[str, Any]] = field(default_factory=list)
    node_prints: list[dict[str, Any]] = field(default_factory=list)
    element_prints: list[dict[str, Any]] = field(default_factory=list)
    contact_prints: list[dict[str, Any]] = field(default_factory=list)
    extra_step_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "step_type": self.step_type,
            "nlgeom": bool(self.nlgeom),
            "perturbation": bool(self.perturbation),
            "steady_state": bool(self.steady_state),
            "explicit": bool(self.explicit),
            "direct": bool(self.direct),
            "alpha": float(self.alpha),
            "time_period": float(self.time_period),
            "initial_inc": float(self.initial_inc),
            "min_inc": float(self.min_inc),
            "max_inc": float(self.max_inc),
            "max_increments": int(self.max_increments),
            "num_modes": int(self.num_modes),
            "min_freq_hz": float(self.min_freq_hz),
            "max_freq_hz": float(self.max_freq_hz),
            "harmonic_points": int(self.harmonic_points),
            "harmonic_bias": float(self.harmonic_bias),
            "modal_damping": [list(row) for row in self.modal_damping],
            "equation_solver": self.equation_solver,
            "op_mode": self.op_mode,
            "binary_output": bool(self.binary_output),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisStepSpec":
        return cls(
            name=str(data.get("name") or "Step-1"),
            step_type=str(data.get("step_type") or "Static"),
            nlgeom=bool(data.get("nlgeom", False)),
            perturbation=bool(data.get("perturbation", False)),
            steady_state=bool(data.get("steady_state", True)),
            explicit=bool(data.get("explicit", False)),
            direct=bool(data.get("direct", False)),
            alpha=float(data.get("alpha", -0.05)),
            time_period=float(data.get("time_period", 1.0)),
            initial_inc=float(data.get("initial_inc", 0.1)),
            min_inc=float(data.get("min_inc", 1e-5)),
            max_inc=float(data.get("max_inc", 1.0)),
            max_increments=int(data.get("max_increments", 200)),
            num_modes=int(data.get("num_modes", 6)),
            min_freq_hz=float(data.get("min_freq_hz", 0.0)),
            max_freq_hz=float(data.get("max_freq_hz", 0.0)),
            harmonic_points=int(data.get("harmonic_points", 20)),
            harmonic_bias=float(data.get("harmonic_bias", 3.0)),
            modal_damping=[tuple(row) for row in (data.get("modal_damping") or ())],
            equation_solver=str(data.get("equation_solver") or "Default"),
            op_mode=str(data.get("op_mode") or "MOD"),
            binary_output=bool(data.get("binary_output", False)),
        )


def _default_outputs_for_step(step: AnalysisStepSpec) -> tuple[list[str], list[str], list[str]]:
    stype = step.step_type
    if stype == "Heat Transfer":
        return (
            step.node_outputs or ["NT", "RFL"],
            step.element_outputs or ["HFL"],
            step.contact_outputs,
        )
    if stype in ("Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical"):
        return (
            step.node_outputs or ["U", "NT", "RF", "RFL"],
            step.element_outputs or ["S", "E", "HFL"],
            step.contact_outputs,
        )
    if stype in ("Modal", "Buckling", "Complex Frequency"):
        return (
            step.node_outputs or ["U"],
            step.element_outputs,
            [],
        )
    if stype == "Steady-State Dynamics":
        return (
            step.node_outputs or ["U", "PU"],
            step.element_outputs or ["S", "PHS"],
            [],
        )
    return (
        step.node_outputs or ["U", "RF"],
        step.element_outputs or (["S", "E", "ENER", "ERR"] if stype == "Static" else ["S", "E", "ENER"]),
        step.contact_outputs,
    )


def emit_step_block(step: AnalysisStepSpec, *, output_3d: bool = False) -> list[str]:
    """Emit one complete ``*STEP`` .. ``*END STEP`` CalculiX block."""
    stype = step.step_type
    step_hdr = "*STEP"
    if step.perturbation:
        step_hdr += ", PERTURBATION"
    elif step.nlgeom and stype in {
        "Static", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical", "Dynamic", "Submodel", "Slip Wear"
    }:
        step_hdr += ", NLGEOM"
    if stype in {
        "Static", "Heat Transfer", "Coupled Thermo-Mechanical",
        "Uncoupled Thermo-Mechanical", "Dynamic", "Modal Dynamic", "Submodel", "Slip Wear"
    }:
        step_hdr += f", INC={max(1, int(step.max_increments))}"

    lines = [step_hdr]
    solver_kw = format_equation_solver_param(step.equation_solver)
    direct_kw = ", DIRECT" if step.direct else ""

    if stype in ("Static", "Submodel", "Slip Wear"):
        lines.append(f"*STATIC{solver_kw}{direct_kw}")
        if step.nlgeom or step.direct or step.initial_inc < step.time_period:
            lines.append(
                f"{step.initial_inc:.12g}, {step.time_period:.12g}, "
                f"{step.min_inc:.12g}, {step.max_inc:.12g}"
            )
    elif stype == "Modal":
        freq_solver = solver_kw or ", SOLVER=SPOOLES"
        stor = ", STORAGE=YES" if step.storage else ""
        lines.append(f"*FREQUENCY{freq_solver}{stor}")
        if step.max_freq_hz > 0.0:
            lines.append(f"{max(1, int(step.num_modes))}, {max(0.0, step.min_freq_hz):.12g}, {step.max_freq_hz:.12g}")
        elif step.min_freq_hz > 0.0:
            lines.append(f"{max(1, int(step.num_modes))}, {step.min_freq_hz:.12g}")
        else:
            lines.append(f"{max(1, int(step.num_modes))}")
    elif stype == "Buckling":
        lines.append(f"*BUCKLE{solver_kw}")
        lines.append(f"{max(1, int(step.num_modes))}")
    elif stype == "Heat Transfer":
        ss = ", STEADY STATE" if step.steady_state else ""
        lines.append(f"*HEAT TRANSFER{ss}{solver_kw}{direct_kw}")
        if not step.steady_state:
            lines.append(
                f"{step.initial_inc:.12g}, {step.time_period:.12g}, "
                f"{step.min_inc:.12g}, {step.max_inc:.12g}"
            )
    elif stype == "Coupled Thermo-Mechanical":
        ss = ", STEADY STATE" if step.steady_state else ""
        lines.append(f"*COUPLED TEMPERATURE-DISPLACEMENT{ss}{solver_kw}{direct_kw}")
        if not step.steady_state or step.nlgeom:
            lines.append(
                f"{step.initial_inc:.12g}, {step.time_period:.12g}, "
                f"{step.min_inc:.12g}, {step.max_inc:.12g}"
            )
    elif stype == "Uncoupled Thermo-Mechanical":
        ss = ", STEADY STATE" if step.steady_state else ""
        lines.append(f"*UNCOUPLED TEMPERATURE-DISPLACEMENT{ss}{solver_kw}{direct_kw}")
        if not step.steady_state or step.nlgeom:
            lines.append(
                f"{step.initial_inc:.12g}, {step.time_period:.12g}, "
                f"{step.min_inc:.12g}, {step.max_inc:.12g}"
            )
    elif stype == "Dynamic":
        exp_kw = ", EXPLICIT" if step.explicit else f", ALPHA={step.alpha:.12g}"
        lines.append(f"*DYNAMIC{exp_kw}{direct_kw}{solver_kw}")
        lines.append(
            f"{step.initial_inc:.12g}, {step.time_period:.12g}, "
            f"{step.min_inc:.12g}, {step.max_inc:.12g}"
        )
    elif stype == "Modal Dynamic":
        lines.append(f"*MODAL DYNAMIC{direct_kw}")
        lines.append(f"{step.initial_inc:.12g}, {step.time_period:.12g}")
        if step.modal_damping:
            lines.append("*MODAL DAMPING")
            for m1, m2, zeta in step.modal_damping:
                lines.append(f"{int(m1)}, {int(m2)}, {float(zeta):.12g}")
        elif step.rayleigh_alpha > 0.0 or step.rayleigh_beta > 0.0:
            lines.extend([
                "*MODAL DAMPING, RAYLEIGH",
                f", , {step.rayleigh_alpha:.12g}, {step.rayleigh_beta:.12g}",
            ])
    elif stype == "Steady-State Dynamics":
        lines.append("*STEADY STATE DYNAMICS, HARMONIC=YES")
        fmin = max(0.0, float(step.min_freq_hz))
        fmax = max(fmin + 1.0, float(step.max_freq_hz))
        lines.append(f"{fmin:.12g}, {fmax:.12g}, {max(2, int(step.harmonic_points))}, {float(step.harmonic_bias):.12g}")
        if step.modal_damping:
            lines.append("*MODAL DAMPING")
            for m1, m2, zeta in step.modal_damping:
                lines.append(f"{int(m1)}, {int(m2)}, {float(zeta):.12g}")
        elif step.rayleigh_alpha > 0.0 or step.rayleigh_beta > 0.0:
            lines.extend([
                "*MODAL DAMPING, RAYLEIGH",
                f", , {step.rayleigh_alpha:.12g}, {step.rayleigh_beta:.12g}",
            ])
    elif stype == "Complex Frequency":
        lines.append("*COMPLEX FREQUENCY, CORIOLIS")
        lines.append(f"{max(1, int(step.num_modes))}")
    else:
        raise SolverBackendError(f"Unsupported CalculiX step type: {stype!r}.")

    # *CONTROLS
    lines.extend(emit_controls_cards(step.controls))

    # *MODEL CHANGE (element activation / deactivation)
    for mc in step.model_changes:
        action = "REMOVE" if str(mc.get("action") or "REMOVE").strip().upper() == "REMOVE" else "ADD"
        elset = str(mc["elset"])
        lines.extend([f"*MODEL CHANGE, TYPE=ELEMENT, {action}", elset])

    # OP=NEW: header-only cards first remove every boundary condition and load
    # of the steps before; CalculiX applies OP only on the first card of a
    # keyword in a step, so the cards below add the ones this step keeps.
    if str(step.op_mode or "MOD").strip().upper() == "NEW":
        lines.extend(["*BOUNDARY, OP=NEW", "*CLOAD, OP=NEW", "*DLOAD, OP=NEW"])
        for keyword in step.reset_keywords:
            if keyword not in {"*BOUNDARY", "*CLOAD", "*DLOAD"}:
                lines.append(f"{keyword}, OP=NEW")
    op_kw = ""

    # Boundary conditions
    if step.boundary_lines:
        lines.append(f"*BOUNDARY{op_kw}")
        lines.extend(step.boundary_lines)
    for blk in step.boundary_blocks:
        lines.extend(blk)

    # Submodel boundary mapping
    for sb in step.submodel_bcs:
        nset = str(sb["nset"])
        gstep = int(sb.get("global_step", 1))
        d1 = int(sb.get("dof_start", 1))
        d2 = int(sb.get("dof_end", 3))
        lines.extend([f"*BOUNDARY, SUBMODEL, STEP={gstep}", f"{nset}, {d1}, {d2}"])

    # Bolt pre-tension step actions
    for pt in step.pretension_actions:
        b_lines, c_lines = emit_pretension_step_load(
            int(pt["node_id"]),
            mode=str(pt.get("mode") or "Force"),
            value=float(pt.get("value", 0.0)),
            lock_fixed=bool(pt.get("lock_fixed", False)),
            amplitude=pt.get("amplitude"),
        )
        lines.extend(b_lines)
        lines.extend(c_lines)

    # Mechanical & thermal loads
    if step.cload_lines:
        lines.append(f"*CLOAD{op_kw}")
        lines.extend(step.cload_lines)
    for blk in step.cload_blocks:
        lines.extend(blk)

    if step.dload_lines:
        lines.append(f"*DLOAD{op_kw}")
        lines.extend(step.dload_lines)
    for blk in step.dload_blocks:
        lines.extend(blk)

    for blk in step.thermal_blocks:
        lines.extend(blk)

    lines.extend(step.extra_step_lines)

    # Field outputs (*NODE FILE / *EL FILE / *CONTACT FILE, or binary *NODE OUTPUT / *ELEMENT OUTPUT)
    n_outs, e_outs, c_outs = _default_outputs_for_step(step)
    o3d = ", OUTPUT=3D" if output_3d else ""
    if n_outs:
        kw = "*NODE OUTPUT" if step.binary_output else f"*NODE FILE{o3d}"
        lines.extend([kw, ", ".join(n_outs)])
    if e_outs:
        kw = "*ELEMENT OUTPUT" if step.binary_output else f"*EL FILE{o3d}"
        lines.extend([kw, ", ".join(e_outs)])
    if c_outs:
        lines.extend(["*CONTACT FILE", ", ".join(c_outs)])

    # History outputs (*SECTION PRINT, *NODE PRINT, *EL PRINT, *CONTACT PRINT)
    for sp in step.section_prints:
        surf = str(sp["surface"])
        sname = str(sp.get("name") or f"SP_{surf}")[:72]
        keys = ", ".join(sp.get("keys") or ["SOF", "SOM", "SOAREA"])
        lines.extend([f"*SECTION PRINT, SURFACE={surf}, NAME={sname}", keys])
    for np_req in step.node_prints:
        nset = str(np_req["nset"])
        totals = f", TOTALS={str(np_req['totals']).upper()}" if np_req.get("totals") else ""
        keys = ", ".join(np_req.get("keys") or ["U", "RF"])
        lines.extend([f"*NODE PRINT, NSET={nset}{totals}", keys])
    for ep_req in step.element_prints:
        elset = str(ep_req["elset"])
        totals = f", TOTALS={str(ep_req['totals']).upper()}" if ep_req.get("totals") else ""
        keys = ", ".join(ep_req.get("keys") or ["S", "ENER"])
        lines.extend([f"*EL PRINT, ELSET={elset}{totals}", keys])
    for cp_req in step.contact_prints:
        keys = ", ".join(cp_req.get("keys") or ["CF", "CDIS", "CSTR"])
        hdr = "*CONTACT PRINT"
        if cp_req.get("slave") and cp_req.get("master"):
            hdr += f", SLAVE={cp_req['slave']}, MASTER={cp_req['master']}"
        lines.extend([hdr, keys])

    lines.append("*END STEP")
    return lines


def build_multistep_deck(
    *,
    points: np.ndarray,
    element_blocks: list[tuple[str, str, np.ndarray]],
    materials: list[dict[str, Any]],
    steps: list[AnalysisStepSpec],
    heading: str = "PyLCSS CalculiX Multi-Step Analysis",
    node_sets: dict[str, np.ndarray] | None = None,
    element_sets: dict[str, np.ndarray] | None = None,
    surfaces: dict[str, list[tuple[int, int]]] | None = None,
    amplitudes: list[dict[str, Any]] | None = None,
    initial_temperature: tuple[str, float] | None = None,
    initial_velocities: list[dict[str, Any]] | None = None,
    physical_constants: dict[str, float] | None = None,
    submodel_specs: list[dict[str, Any]] | None = None,
    extra_model_lines: list[str] | None = None,
    output_3d: bool = False,
    keyword_edits: list[dict[str, Any]] | None = None,
) -> str:
    """Assemble a complete multi-step CalculiX ``.inp`` deck from modular sections.

    ``element_blocks`` is a list of ``(calculix_type, elset_name, conn_0based)``.
    """
    pts = np.asarray(points, dtype=float)
    lines: list[str] = ["*HEADING", heading, "*NODE, NSET=NALL"]
    for idx, (x, y, z) in enumerate(pts, start=1):
        lines.append(f"{idx}, {x:.12g}, {y:.12g}, {z:.12g}")

    from pylcss.cae.solver_backends.calculix_elements import format_element_card_lines

    elem_id = 1
    for etype, elset, conn in element_blocks:
        lines.append(f"*ELEMENT, TYPE={etype}, ELSET={elset}")
        for row in np.asarray(conn, dtype=int):
            lines.extend(format_element_card_lines(elem_id, [int(v) + 1 for v in row]))
            elem_id += 1

    # Named node sets & element sets & surfaces
    for nname, nids in (node_sets or {}).items():
        lines.append(f"*NSET, NSET={nname}")
        lines.extend(id_lines(np.asarray(nids, dtype=int)))
    for ename, eids in (element_sets or {}).items():
        lines.append(f"*ELSET, ELSET={ename}")
        lines.extend(id_lines(np.asarray(eids, dtype=int)))
    for sname, face_pairs in (surfaces or {}).items():
        lines.append(f"*SURFACE, NAME={sname}, TYPE=ELEMENT")
        for eid, fid in face_pairs:
            lines.append(f"{int(eid)}, S{int(fid)}")

    # Materials & Sections
    for idx, mat in enumerate(materials, start=1):
        mname = str(mat.get("material_name") or f"MAT{idx}")
        elset = str(mat.get("element_set") or "EALL")
        kind = str(mat.get("section_kind") or "solid").lower()
        include_plast = bool(mat.get("plastic", False))
        lines.extend(
            _material_block(
                mat,
                material_name=mname,
                element_set=elset,
                include_plasticity=include_plast,
                include_solid_section=(kind == "solid"),
                section_thickness=mat.get("section_thickness"),
            )
        )
        if kind == "shell":
            lines.extend(
                emit_shell_section_cards(
                    elset,
                    mname,
                    thickness=float(mat.get("shell_thickness", 1.0)),
                    offset=float(mat.get("shell_offset", 0.0)),
                    orientation=mat.get("orientation_name"),
                    composite_plies=mat.get("composite_plies"),
                    membrane=bool(mat.get("membrane", False)),
                )
            )
        elif kind == "beam":
            lines.extend(
                emit_beam_section_cards(
                    elset,
                    mname,
                    str(mat.get("beam_profile") or "Rect"),
                    mat.get("beam_params") or {},
                    tuple(mat.get("beam_direction") or (0.0, 1.0, 0.0)),
                    truss=bool(mat.get("truss", False)),
                )
            )

    # Physical constants (radiation)
    if physical_constants:
        lines.extend(
            emit_physical_constants(
                absolute_zero=float(physical_constants.get("absolute_zero", -273.15)),
                stefan_boltzmann=float(physical_constants.get("stefan_boltzmann", 5.670374419e-11)),
            )
        )

    # Amplitudes
    for amp in amplitudes or ():
        lines.extend(
            emit_amplitude_card(
                str(amp["name"]),
                amp["points"],
                time_type=str(amp.get("time_type") or "STEP TIME"),
            )
        )

    # Initial Conditions
    if initial_temperature is not None:
        lines.extend(emit_initial_temperature(initial_temperature[0], initial_temperature[1]))
    for iv in initial_velocities or ():
        nids = np.asarray(iv["node_ids_1based"], dtype=int)
        lines.extend(
            emit_initial_velocity(
                nids,
                pts[nids - 1],
                translational=tuple(iv.get("translational") or (0.0, 0.0, 0.0)),
                angular=tuple(iv.get("angular") or (0.0, 0.0, 0.0)),
                origin=tuple(iv.get("origin") or (0.0, 0.0, 0.0)),
            )
        )

    # Submodel declarations (*SUBMODEL)
    for sub in submodel_specs or ():
        stype = str(sub.get("type") or "NODE").upper()
        global_frd = str(sub["global_frd"])
        nset = str(sub["nset"])
        lines.extend([f"*SUBMODEL, TYPE={stype}, INPUT={global_frd}", nset])

    # Extra model-level cards (ties, contacts, couplings, joints, rigid bodies, pretension, cyclic sym, equations, springs, masses, gaps)
    if extra_model_lines:
        lines.extend(extra_model_lines)

    # Ensure Modal Dynamic / Steady-State Dynamics / Complex Frequency have a preceding *FREQUENCY, STORAGE=YES
    resolved_steps: list[AnalysisStepSpec] = list(steps)
    needs_modal_base = any(
        s.step_type in {"Modal Dynamic", "Steady-State Dynamics", "Complex Frequency"}
        for s in resolved_steps
    )
    if needs_modal_base and not any(s.step_type == "Modal" for s in resolved_steps):
        base_modes = max(
            (int(s.num_modes) for s in resolved_steps if s.step_type in {"Modal Dynamic", "Steady-State Dynamics", "Complex Frequency"}),
            default=10,
        )
        # Copy base boundary lines from first step for modal basis extraction
        first_bcs = list(resolved_steps[0].boundary_lines)
        first_bc_blocks = list(resolved_steps[0].boundary_blocks)
        modal_step = AnalysisStepSpec(
            name="Modal-Basis",
            step_type="Modal",
            num_modes=base_modes,
            storage=True,
            boundary_lines=first_bcs,
            boundary_blocks=first_bc_blocks,
        )
        resolved_steps.insert(0, modal_step)
    elif needs_modal_base:
        for s in resolved_steps:
            if s.step_type == "Modal":
                s.storage = True

    for step in resolved_steps:
        lines.extend(emit_step_block(step, output_3d=output_3d))

    deck_text = "\n".join(lines) + "\n"
    if keyword_edits:
        from pylcss.cae.solver_backends.calculix_keywords import apply_keyword_edits

        deck_text = apply_keyword_edits(deck_text, keyword_edits)
    return deck_text


def run_calculix_multistep(
    deck_text: str,
    config: ExternalRunConfig | None = None,
    *,
    mesh: Any = None,
    read_section_elements: bool = False,
    serial_equation_solver: bool = False,
) -> dict[str, Any]:
    """Write and execute any multi-step / multi-physics CalculiX deck and return full FRD + DAT results."""
    if config is None:
        config = ExternalRunConfig(run_solver=True)
    warnings: list[str] = []
    job_name = config.validated_job_name(default="pylcss_multistep")
    timeout_s = config.validated_timeout() if config.run_solver else config.timeout_s
    work_dir = make_work_dir("pylcss_ms_", config.work_dir)
    inp_path = work_dir / f"{job_name}.inp"
    inp_path.write_text(deck_text, encoding="utf-8")

    executable = resolve_calculix_executable(config.executable)
    result: dict[str, Any] = {
        "type": "fea",
        "backend": "CalculiX",
        "external_status": "deck_written",
        "input_file": str(inp_path),
        "work_dir": str(work_dir),
        "solver_executable": executable,
        "mesh": mesh,
        "warnings": warnings,
    }
    if not config.run_solver:
        return result

    if executable is None:
        raise SolverBackendError("CalculiX executable not found.")
    exe_dir = str(Path(executable).resolve().parent)
    n_nodes = int(mesh.p.shape[1]) if (mesh is not None and hasattr(mesh, "p")) else 0
    thread_env = calculix_thread_environment(
        warnings, serial_equation_solver=serial_equation_solver, node_count=n_nodes
    )
    started = time.perf_counter()
    proc = run_process(
        [calculix_launch_path(executable), job_name],
        cwd=work_dir,
        timeout_s=timeout_s,
        extra_path_dirs=(exe_dir,),
        extra_env=thread_env,
        stdout_file=(work_dir / f"{job_name}.log") if config.progress_callback else None,
        cancel_callback=config.cancel_callback,
        on_cycle=config.progress_callback,
    )
    elapsed = time.perf_counter() - started
    solver_log = tail(proc.stdout or "")
    frd_path = work_dir / f"{job_name}.frd"
    dat_path = work_dir / f"{job_name}.dat"

    partial_ok = (
        proc.returncode != 0
        and bool(config.allow_partial_results)
        and frd_path.is_file()
        and frd_path.stat().st_size > 0
    )
    if proc.returncode != 0 and not partial_ok:
        ctx = _collect_calculix_failure_context(work_dir, job_name, proc.returncode, executable)
        raise SolverBackendError(
            "CalculiX multi-step solve failed:\n" + (solver_log or "(empty)\n") + "\n" + ctx
        )

    parsed_dat = parse_calculix_dat(dat_path) if dat_path.is_file() else {}
    parsed_frd = (
        read_frd(frd_path, read_section_elements=read_section_elements, collect_all_increments=True)
        if frd_path.is_file()
        else {}
    )
    conv = _step_convergence_metadata(
        work_dir, job_name, warnings, failed_returncode=proc.returncode if partial_ok else 0
    )

    disp = parsed_frd.get("displacement", np.zeros((0, 3)))
    vm = parsed_frd.get("von_mises", np.zeros(0))
    temp = parsed_frd.get("temperature", np.zeros(0))
    hfl = parsed_frd.get("heat_flux", np.zeros((0, 3)))
    hfl_mag = parsed_frd.get("heat_flux_mag", np.zeros(0))

    result.update(
        external_status="failed_with_results" if partial_ok else "completed",
        solver_log=solver_log,
        solver_elapsed_s=elapsed,
        frd_file=str(frd_path) if frd_path.is_file() else None,
        dat_file=str(dat_path) if dat_path.is_file() else None,
        nodes=parsed_frd.get("nodes"),
        node_ids=parsed_frd.get("node_ids"),
        displacement=disp.ravel() if disp.size else np.zeros(0),
        displacement_xyz=disp,
        displacement_imag=parsed_frd.get("displacement_imag"),
        peak_displacement=float(np.max(np.linalg.norm(disp, axis=1))) if disp.size else 0.0,
        stress=vm,
        peak_stress_nodal=float(np.max(vm)) if vm.size else 0.0,
        stress_tensor=parsed_frd.get("stress"),
        stress_imag=parsed_frd.get("stress_imag"),
        strain_tensor=parsed_frd.get("strain"),
        equiv_strain=parsed_frd.get("equiv_strain"),
        plastic_strain=parsed_frd.get("peeq") if parsed_frd.get("peeq", np.zeros(0)).size else None,
        nodal_force=parsed_frd.get("nodal_force"),
        ener_nodal=parsed_frd.get("ener"),
        temperature=temp if temp.size else None,
        min_temperature=float(np.min(temp)) if temp.size else None,
        max_temperature=float(np.max(temp)) if temp.size else None,
        heat_flux=hfl if hfl.size else None,
        heat_flux_mag=hfl_mag if hfl_mag.size else None,
        peak_heat_flux=float(np.max(hfl_mag)) if hfl_mag.size else None,
        reaction_heat_flux=parsed_frd.get("reaction_heat_flux"),
        increments=parsed_frd.get("increments", []),
        frd_steps=parsed_frd.get("steps", []),
        cell_blocks=parsed_frd.get("cell_blocks", []),
        dat_history=parsed_dat,
        buckling_factors=parsed_dat.get("buckling_factors", []),
        eigenvalues=parsed_dat.get("eigenvalues", []),
        complex_eigenvalues=parsed_dat.get("complex_eigenvalues", []),
        section_forces=parsed_dat.get("section_forces", {}),
        contact_history=parsed_dat.get("contact_history", {}),
        **conv,
    )
    result.update(parsed_frd.get("contact_fields") or {})
    return result


# Corner nodes joined by each midside node of a C3D10 element.
_TET10_SIDES = ((4, 0, 1), (5, 1, 2), (6, 2, 0), (7, 0, 3), (8, 1, 3), (9, 2, 3))
# Midside nodes of the tetrahedron faces S1 to S4.
_TET10_FACE_SIDES = np.asarray(((4, 5, 6), (4, 8, 7), (5, 9, 8), (6, 9, 7)))


def worn_surface(
    points: np.ndarray, element_blocks: list[tuple[str, str, np.ndarray]], faces: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes of tetrahedron faces, and the unit normal into the material at each.

    ``faces`` are (element, face) pairs: elements count from 0 over all blocks,
    faces are S1 to S4. The normal is the area-weighted one of the listed faces.
    """
    elements, local = np.asarray(faces, dtype=int).T
    inward = np.zeros((points.shape[0], 3))
    worn = np.zeros(points.shape[0], dtype=bool)
    start = 0
    for _etype, _elset, cells in element_blocks:
        here = (elements >= start) & (elements < start + cells.shape[0])
        if np.any(here):
            if cells.shape[1] not in (4, 10):
                raise SolverBackendError("Slip Wear needs Tet or Tet10 meshes on the contact surfaces.")
            rows, face = cells[elements[here] - start], local[here] - 1
            nodes = np.take_along_axis(rows, TET_FACE_CORNERS[face], axis=1)
            xyz = points[nodes]
            area = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            into = points[rows[:, :4]].mean(axis=1) - xyz.mean(axis=1)
            area[np.einsum("ij,ij->i", area, into) < 0.0] *= -1.0
            if cells.shape[1] == 10:
                nodes = np.hstack((nodes, np.take_along_axis(rows, _TET10_FACE_SIDES[face], axis=1)))
            for column in nodes.T:
                np.add.at(inward, column, area)
                worn[column] = True
        start += cells.shape[0]
    node_idx = np.flatnonzero(worn)
    normals = inward[node_idx]
    return node_idx, normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)


def friction_path(increments: list[dict[str, Any]], rows: np.ndarray) -> np.ndarray:
    """Contact pressure integrated over the slip path (MPa·mm) at the given result rows.

    Each increment adds its mean pressure times the change of the slip vector
    where the surfaces touch at both ends of it. The first one starts unloaded.
    """
    total = np.zeros(rows.size)
    pressure = np.zeros(rows.size)
    slip = np.zeros((rows.size, 2))
    touching = np.ones(rows.size, dtype=bool)
    for increment in increments:
        fields = increment.get("contact_fields") or {}

        def at_nodes(name: str) -> np.ndarray:
            values = fields.get(name)
            return np.zeros(rows.size) if values is None else np.nan_to_num(values[rows], nan=0.0)

        new_pressure = np.maximum(at_nodes("contact_pressure_mpa"), 0.0)
        new_slip = np.column_stack((at_nodes("contact_slip1_mm"), at_nodes("contact_slip2_mm")))
        closed = new_pressure > 0.0
        path = np.linalg.norm(new_slip - slip, axis=1)
        total += np.where(closed & touching, 0.5 * (pressure + new_pressure) * path, 0.0)
        pressure, slip, touching = new_pressure, new_slip, closed
    return total


def _worn_points(
    points: np.ndarray, element_blocks: list[tuple[str, str, np.ndarray]],
    node_idx: np.ndarray, moves: np.ndarray,
) -> np.ndarray:
    """Coordinates with the worn nodes moved and the other midside nodes kept between their corners."""
    offset = np.zeros_like(points)
    offset[node_idx] = moves
    worn = np.zeros(points.shape[0], dtype=bool)
    worn[node_idx] = True
    for _etype, _elset, cells in element_blocks:
        if cells.shape[1] == 10:
            for mid, a, b in _TET10_SIDES:
                free = ~worn[cells[:, mid]]
                offset[cells[free, mid]] = 0.5 * (offset[cells[free, a]] + offset[cells[free, b]])
    return points + offset


def _tet_volumes(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    a, b, c, d = (points[corners[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


@dataclass(frozen=True)
class WearPart:
    """A part of a Slip Wear model: its first node (0-based) and the axes nothing but contact holds."""

    name: str
    node_start: int
    node_count: int
    free_axes: tuple[int, ...] = ()


def seating_shifts(
    points: np.ndarray, parts: list[WearPart], sides: np.ndarray,
    inward: np.ndarray, depth: np.ndarray, pressure: np.ndarray,
) -> np.ndarray:
    """Translation (mm) of every part that closes the worn gaps, along its free axes only.

    The load pushes a loose part after the wear, but CalculiX rarely
    converges from a part that floats over a gap. Where a part starts makes
    no difference to its equilibrium, so it may start in touch. ``sides`` are
    the (slave part, master part) indices of every worn node; the least
    squares weigh each node by its contact pressure.
    """
    shifts = np.zeros((len(parts), 3))
    unknowns = [(index, axis) for index, part in enumerate(parts) for axis in part.free_axes]
    weight = np.sqrt(np.maximum(pressure, 0.0))
    if not unknowns or not np.any(weight > 0.0):
        return shifts
    matrix = np.column_stack([
        ((sides[:, 0] == index).astype(float) - (sides[:, 1] == index)) * inward[:, axis]
        for index, axis in unknowns
    ])
    # Directions the surfaces hardly resist, such as sliding, stay at zero.
    values = np.linalg.lstsq(matrix * weight[:, None], -depth * weight, rcond=0.05)[0]
    for (index, axis), value in zip(unknowns, values):
        shifts[index, axis] = value
    return shifts


def run_calculix_slip_wear(
    *,
    deck_builder,
    points: np.ndarray,
    element_blocks: list[tuple[str, str, np.ndarray]],
    interfaces: list[tuple[int, int, list[tuple[int, int]]]],
    parts: list[WearPart],
    wear_rate: float,
    cycles: int = 5,
    config: ExternalRunConfig | None = None,
    mesh: Any = None,
    read_section_elements: bool = False,
) -> dict[str, Any]:
    """Archard slip wear: solve, wear the contact surface, and solve the worn geometry again.

    Every cycle removes ``wear_rate`` (mm²/N) times the contact pressure
    integrated over the slip path of the step. ``deck_builder(points)``
    returns the CalculiX input for the worn coordinates; it must request the
    contact pressure and slip (``*CONTACT FILE`` with ``CDIS, CSTR``).
    ``interfaces`` are the worn (slave) part, its counterpart (both indices
    of ``parts``) and the worn element faces.
    """
    if not (math.isfinite(wear_rate) and wear_rate > 0.0):
        raise SolverBackendError("Slip Wear: the wear coefficient, hardness and scale must be above zero.")
    if not interfaces:
        raise SolverBackendError(
            "Slip Wear needs a frictional contact interface between the parts. "
            "Without friction CalculiX reports no slip."
        )
    cycles = max(1, int(cycles))
    points = np.asarray(points, dtype=float)
    node_idx, inward = worn_surface(
        points, element_blocks, [face for _slave, _master, faces in interfaces for face in faces]
    )
    sides = np.zeros((node_idx.size, 2), dtype=int)
    for slave, master, faces in interfaces:
        sides[np.isin(node_idx, worn_surface(points, element_blocks, faces)[0])] = slave, master
    part_of_node = np.repeat(np.arange(len(parts)), [part.node_count for part in parts])
    is_worn = np.zeros(points.shape[0], dtype=bool)
    is_worn[node_idx] = True
    corners = np.vstack([
        cells[np.any(is_worn[cells[:, :4]], axis=1), :4]
        for _etype, _elset, cells in element_blocks if cells.shape[1] in (4, 10)
    ])
    volumes = _tet_volumes(points, corners)

    depth = np.zeros(node_idx.size)
    current = points
    shifts = np.zeros((len(parts), 3))
    history: list[dict[str, float]] = []
    notes: list[str] = []
    result: dict[str, Any] = {}
    solved_shifts = shifts
    for cycle in range(1, cycles + 1):
        try:
            solved = run_calculix_multistep(
                deck_builder(current), config, mesh=mesh, read_section_elements=read_section_elements
            )
        except SolverBackendError as exc:
            if cycle == 1:
                raise
            raise SolverBackendError(f"Slip Wear cycle {cycle} of {cycles}: {exc}") from exc
        if solved["external_status"] == "deck_written":
            return solved
        if solved["external_status"] != "completed":
            result = result or solved
            notes.append(f"Slip Wear cycle {cycle} of {cycles} did not converge; its wear is not included.")
            break
        result, solved_shifts = solved, shifts
        rows = np.searchsorted(np.asarray(result["node_ids"]), node_idx + 1)
        pressure = np.zeros(node_idx.size)
        if "contact_pressure_mpa" in result:
            pressure = np.nan_to_num(result["contact_pressure_mpa"][rows], nan=0.0)
        # Wear evens the pressure out. When it peaks instead, the last cycle removed
        # more than the parts deform, and the error grows with every further cycle.
        if history and np.max(pressure) > 1.25 * history[-1]["max_contact_pressure_mpa"] > 0.0:
            notes.append(
                f"Slip Wear stopped at cycle {cycle} of {cycles}; the wear depth is that of {cycle - 1}. "
                f"The peak contact pressure rose from {history[-1]['max_contact_pressure_mpa']:.3g} to "
                f"{np.max(pressure):.3g} MPa, so one cycle removes too much material for a reliable result. "
                "Lower the wear depth scale and use more cycles."
            )
            break
        removed = wear_rate * friction_path(result.get("increments") or [], rows)
        depth += removed
        history.append({
            "cycle": cycle,
            "max_contact_pressure_mpa": float(np.max(pressure)),
            "cycle_max_wear_mm": float(np.max(removed)),
            "total_max_wear_mm": float(np.max(depth)),
        })
        shifts = seating_shifts(points, parts, sides, inward, depth, pressure)
        current = _worn_points(points, element_blocks, node_idx, depth[:, None] * inward) + shifts[part_of_node]
        if cycle < cycles and np.any(_tet_volumes(current, corners) / volumes < 0.2):
            notes.append(
                f"Slip Wear stopped after cycle {cycle} of {cycles}: a wear depth of {np.max(depth):.3g} mm "
                "uses up the elements at the contact surface. Lower the wear per cycle or use larger elements."
            )
            break
    if not np.any(depth > 0.0):
        notes.append("The contact surfaces did not wear: no slip under pressure was found.")
    for part, shift in zip(parts, solved_shifts):
        distance = float(np.linalg.norm(shift))
        if distance > 0.0:
            notes.append(
                f"{part.name} follows the wear: it started the last cycle {distance:.3g} mm closer to the "
                "worn surface. The displacements do not include this."
            )

    wear = np.zeros(points.shape[0])
    wear[node_idx] = depth
    result.update(wear_depth=wear, max_wear_depth=float(np.max(depth)), wear_history=history)
    result["warnings"].extend(notes)
    return result


__all__ = [
    "AnalysisStepSpec",
    "WearPart",
    "STEP_TYPES",
    "build_multistep_deck",
    "emit_step_block",
    "run_calculix_multistep",
    "friction_path",
    "run_calculix_slip_wear",
    "seating_shifts",
    "worn_surface",
]
