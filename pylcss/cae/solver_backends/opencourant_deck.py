# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Keyword and Engine deck generation for OpenCourant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pylcss.input_values import as_bool
from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import (
    is_shell_mesh,
    shell_deck_elements,
    mesh_to_tet4,
)
from pylcss.cae.solver_backends.opencourant_impact import append_crash_event_cards
from pylcss.cae.solver_backends.validation import (
    finite_float,
    integer,
    nonnegative_float,
    positive_float,
    validate_isotropic_material,
)


_MPA_TO_TONNE_MM_MS2 = 1.0e-6
# OpenCourant Starter reads Cowper-Symonds SRC directly in the deck's time
# unit (1/ms for *CONTROL_UNITS: mm ms mtrc_ton), whereas material cards and
# presets store C in SI 1/s.
_PER_S_TO_PER_MS = 1.0e-3


@dataclass(frozen=True, slots=True)
class _PlasticMaterial:
    density: float
    youngs_modulus: float
    poissons_ratio: float
    yield_strength: float
    tangent_modulus: float
    failure_strain: float
    strain_rate_c: float
    strain_rate_p: float
    plastic_strain_curve: tuple[float, ...]
    flow_stress_curve: tuple[float, ...]
    elastic: bool = False
    # "plastic_strain" (FAIL on the material card), "gissmo" or "principal_strain".
    failure_model: str = "plastic_strain"
    fracture_curve: tuple[tuple[float, float], ...] = ()
    damage_exponent: float = 2.0
    principal_strain_limit: float = 0.0


# Curve ids of the material cards; the event cards number theirs from 100.
_FLOW_CURVE_ID = 11
_FRACTURE_CURVE_ID = 12


def _curve_ids(material_id: int) -> tuple[int, int]:
    """Flow and fracture curve ids of a material: 11, 12 for material 1, 21, 22 for 2..."""
    return _FLOW_CURVE_ID + 10 * (material_id - 1), _FRACTURE_CURVE_ID + 10 * (material_id - 1)
_FAILURE_MODEL_IDS = {
    "plastic strain": "plastic_strain",
    "triaxiality curve (gissmo)": "gissmo",
    "principal strain": "principal_strain",
}


def _plastic_flow_curve(
    material: dict[str, Any],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate an optional MAT_024 plastic flow curve (two points or more)."""
    raw_strain = material.get("plastic_strain_curve")
    raw_stress = material.get("flow_stress_curve_mpa")
    if raw_strain is None and raw_stress is None:
        return (), ()
    if raw_strain is None or raw_stress is None:
        raise SolverBackendError(
            "Material plastic strain and flow-stress curves must be supplied together."
        )
    try:
        strains = tuple(float(value) for value in raw_strain)
        stresses_mpa = tuple(float(value) for value in raw_stress)
    except (TypeError, ValueError) as exc:
        raise SolverBackendError(
            "Material plastic flow-curve values must be numeric."
        ) from exc
    if len(strains) != len(stresses_mpa) or len(strains) < 2:
        raise SolverBackendError(
            "A plastic flow curve needs at least two strain-stress points."
        )
    if not all(np.isfinite(value) for value in strains + stresses_mpa):
        raise SolverBackendError("Material plastic flow-curve values must be finite.")
    if strains[0] < 0.0 or any(
        right <= left for left, right in zip(strains, strains[1:])
    ):
        raise SolverBackendError(
            "Material plastic strains must be non-negative and strictly increasing."
        )
    if stresses_mpa[0] <= 0.0 or any(
        right < left for left, right in zip(stresses_mpa, stresses_mpa[1:])
    ):
        raise SolverBackendError(
            "Material flow stresses must be positive and non-decreasing."
        )
    return strains, tuple(value * _MPA_TO_TONNE_MM_MS2 for value in stresses_mpa)


def _plastic_material(material: dict[str, Any]) -> _PlasticMaterial:
    """Validate and convert MPa fields to the tonne-mm-ms deck unit system."""
    validate_isotropic_material(material, validate_strain_rate=True)
    elastic = str(material.get("material_model") or "").lower() == "elastic"
    youngs_modulus_mpa = positive_float(
        material.get("E", 210000.0),
        label="Material Young's modulus",
    )
    poissons_ratio = finite_float(
        material.get("nu", material.get("poissons_ratio", 0.3)),
        label="Material Poisson's ratio",
    )
    density = positive_float(
        material.get("rho", material.get("density", 7.85e-9)),
        label="Material density",
    )
    yield_strength_mpa = nonnegative_float(
        material.get("yield_strength", 0.0 if elastic else 250.0),
        label="Material yield strength",
    )
    tangent_modulus_mpa = nonnegative_float(
        material.get("tangent_modulus", 0.0 if elastic else 2000.0),
        label="Material tangent modulus",
    )
    failure_strain = nonnegative_float(
        material.get("failure_strain", 0.0),
        label="Material failure strain",
    )
    if not as_bool(material.get("enable_fracture", True)):
        failure_strain = 0.0

    # Material inputs provide Cowper-Symonds C in 1/s; convert to 1/ms to match
    # *CONTROL_UNITS (mm, ms, mtrc_ton). Zero for both disables rate hardening.
    strain_rate_c_per_s = nonnegative_float(
        material.get("strain_rate_c", 0.0) or 0.0,
        label="Material Cowper-Symonds C",
    )
    strain_rate_c = strain_rate_c_per_s * _PER_S_TO_PER_MS
    strain_rate_p = nonnegative_float(
        material.get("strain_rate_p", 0.0) or 0.0,
        label="Material Cowper-Symonds P",
    )
    plastic_strain_curve, flow_stress_curve = _plastic_flow_curve(material)
    failure = _failure_settings(material, failure_strain)
    if failure["failure_model"] != "plastic_strain":
        # The damage model deletes the elements; the card's own FAIL stays off.
        failure_strain = 0.0
    if elastic and (
        yield_strength_mpa > 0.0
        or plastic_strain_curve
        or strain_rate_c > 0.0
        or failure_strain > 0.0
    ):
        raise SolverBackendError(
            "An elastic impact material cannot enable plasticity, rate hardening, or fracture."
        )
    return _PlasticMaterial(
        density=density,
        youngs_modulus=youngs_modulus_mpa * _MPA_TO_TONNE_MM_MS2,
        poissons_ratio=poissons_ratio,
        yield_strength=yield_strength_mpa * _MPA_TO_TONNE_MM_MS2,
        tangent_modulus=tangent_modulus_mpa * _MPA_TO_TONNE_MM_MS2,
        failure_strain=failure_strain,
        strain_rate_c=strain_rate_c,
        strain_rate_p=strain_rate_p,
        plastic_strain_curve=plastic_strain_curve,
        flow_stress_curve=flow_stress_curve,
        elastic=elastic,
        **failure,
    )


def _failure_settings(material: dict[str, Any], failure_strain: float) -> dict[str, Any]:
    if not as_bool(material.get("enable_fracture", True)):
        return {"failure_model": "plastic_strain"}
    label = str(material.get("failure_model") or "Plastic strain").strip().lower()
    model = _FAILURE_MODEL_IDS.get(label, label if label in _FAILURE_MODEL_IDS.values() else None)
    if model is None:
        raise SolverBackendError(f"Unknown failure model: {material.get('failure_model')!r}.")
    if model == "gissmo":
        rows = material.get("fracture_curve") or []
        try:
            curve = tuple((float(row[0]), float(row[1])) for row in rows)
        except (TypeError, ValueError, IndexError) as exc:
            raise SolverBackendError("The fracture curve must contain numeric pairs.") from exc
        if len(curve) < 2 or any(b[0] <= a[0] for a, b in zip(curve, curve[1:])):
            raise SolverBackendError(
                "The fracture curve needs two points or more with increasing triaxiality."
            )
        if not all(np.isfinite(x) and np.isfinite(y) and y > 0.0 for x, y in curve):
            raise SolverBackendError("Failure strains of the fracture curve must be positive.")
        exponent = positive_float(material.get("damage_exponent", 2.0), label="Damage exponent")
        if exponent < 1.0:
            raise SolverBackendError("The damage exponent must be at least 1.")
        return {"failure_model": model, "fracture_curve": curve, "damage_exponent": exponent}
    if model == "principal_strain":
        limit = positive_float(
            material.get("principal_strain_limit", 0.0), label="Principal strain limit"
        )
        return {"failure_model": model, "principal_strain_limit": limit}
    return {"failure_model": model}


def _fixed_card(*values: object) -> str:
    """One 10-column card; None leaves a field blank (needed where a format skips one)."""
    fields = []
    for value in values:
        if value is None:
            fields.append(" " * 10)
        elif isinstance(value, (int, np.integer)):
            fields.append(f"{int(value):10d}")
        else:
            text = f"{float(value):.6g}"
            if len(text) > 10:
                text = f"{float(value):.3e}"
            fields.append(text.rjust(10))
    return "".join(fields)


def _append_curve(lines: list[str], curve_id: int, rows: Any, title: str) -> None:
    lines.extend(["*DEFINE_CURVE_TITLE", title, "$#    lcid      sidr       sfa       sfo",
                  _fixed_card(curve_id, 0, 1.0, 1.0)])
    lines.extend(f"{float(x):20.10g}{float(y):20.10g}" for x, y in rows)


def _append_failure_cards(lines: list[str], material: _PlasticMaterial,
                          material_id: int = 1) -> None:
    _, fracture_curve_id = _curve_ids(material_id)
    if material.failure_model == "gissmo":
        # GISSMO (Starter: /FAIL/TAB2).  ECRIT = 0 with DCRIT = 1 accumulates
        # damage D = (eps_p / eps_f(eta))^n along the strain path without
        # softening the stress first; the element is deleted at D = 1.
        _append_curve(lines, fracture_curve_id, material.fracture_curve,
                      "Fracture strain vs stress triaxiality")
        lines.extend([
            "*MAT_ADD_DAMAGE_GISSMO",
            "$      mid               dtyp     refsz    numfip",
            _fixed_card(material_id, None, 0, 0.0, 1.0),
            "$    lcsdg     ecrit    dmgexp     dcrit    fadexp    lcregd",
            _fixed_card(fracture_curve_id, 0.0, material.damage_exponent, 1.0, 1.0, 0),
            "$    lcsrs      shrf     biaxf    lcdlim   midfail     hisvn",
            _fixed_card(0, 0.0, 0.0, 0, 0.0, 0.0),
        ])
    elif material.failure_model == "principal_strain":
        # *MAT_ADD_EROSION MXEPS (Starter: /FAIL/GENE1, maximum principal strain).
        lines.extend([
            "*MAT_ADD_EROSION",
            "$      mid      excl    mxpres     mneps    effeps    voleps    numfip       ncs",
            _fixed_card(material_id, 0, 0.0, 0.0, 0.0, 0.0, 1, 1.0),
            "$   mnpres     sigp1     sigvm     mxeps     epssh     sigth   impulse    failtm",
            _fixed_card(0.0, 0.0, 0.0, material.principal_strain_limit, 0.0, 0.0, 0.0, 0.0),
        ])


def _append_shell_part(
    lines: list[str],
    *,
    elements: np.ndarray,
    element_ids: np.ndarray,
    thickness: float,
    integration_points: int,
    hourglass_ihq: int,
    hourglass_coefficient: float,
    part_id: int = 1,
    title: str = "PyLCSS shell part",
    write_hourglass: bool = True,
) -> None:
    # A triangular *ELEMENT_SHELL repeats n3 in the n4 slot.  The Starter maps
    # ELFORM 2 to the QEPH quadrilateral (Ishell 24) and three-node shells to
    # the C0 triangle (Ish3n 2).
    pid = int(part_id)
    lines.extend(["*ELEMENT_SHELL", "$#   eid     pid      n1      n2      n3      n4"])
    for element_id, connectivity in zip(element_ids, elements):
        node_1, node_2, node_3, node_4 = (int(value) + 1 for value in connectivity)
        lines.append(f"{int(element_id)}, {pid}, {node_1}, {node_2}, {node_3}, {node_4}")

    hourglass_id = integer(
        hourglass_ihq,
        label="Hourglass formulation",
        minimum=0,
    )
    coefficient = nonnegative_float(
        hourglass_coefficient,
        label="Hourglass coefficient",
    )
    lines.extend(
        [
            "*PART",
            title,
            "$#     pid     secid       mid     eosid     hgid",
            f"{pid}, {pid}, {pid}, 0, {hourglass_id}",
            "*SECTION_SHELL",
            "$#   secid    elform      shrf       nip     propt   qr/irid     icomp     setyp",
            f"{pid}, 2, 0.833333, {integration_points}, 1.0, 0, 0, 1",
            "$#      t1        t2        t3        t4",
            f"{thickness:.12g}, {thickness:.12g}, {thickness:.12g}, {thickness:.12g}",
        ]
    )
    if hourglass_id > 0 and write_hourglass:
        lines.extend(
            [
                "*HOURGLASS",
                "$#    hgid       ihq        qm       ibq        q1        q2     qb/vdc        qw",
                (
                    f"{hourglass_id}, {hourglass_id}, {coefficient:.6g}, "
                    f"0, 1.5, 0.06, {coefficient:.6g}, {coefficient:.6g}"
                ),
            ]
        )


def _append_solid_part(lines: list[str], tetrahedra: np.ndarray, *, part_id: int = 1,
                       element_ids: np.ndarray | None = None,
                       title: str = "PyLCSS solid part") -> None:
    pid = int(part_id)
    if element_ids is None:
        element_ids = np.arange(1, len(tetrahedra) + 1)
    lines.extend(["*ELEMENT_SOLID", "$#   eid     pid      n1      n2      n3      n4"])
    for element_id, connectivity in zip(element_ids, tetrahedra):
        node_ids = [int(value) + 1 for value in connectivity]
        lines.append(
            f"{int(element_id)}, {pid}, {node_ids[0]}, {node_ids[1]}, "
            f"{node_ids[2]}, {node_ids[3]}"
        )
    lines.extend(
        [
            "*PART",
            title,
            "$#     pid     secid       mid",
            f"{pid}, {pid}, {pid}",
            # ELFORM 13 is the one-point tetrahedron with averaged nodal
            # pressure (Starter: Itetra4 = 3).  Plain ELFORM 10 locks
            # volumetrically once the material flows plastically, which
            # makes a linear-tet crash model far too stiff.
            "*SECTION_SOLID",
            "$#   secid    elform",
            f"{pid}, 13",
        ]
    )


def _append_material(
    lines: list[str],
    material: _PlasticMaterial,
    warnings: list[str] | None = None,
    material_id: int = 1,
) -> None:
    mid = int(material_id)
    flow_curve_id, _ = _curve_ids(mid)
    if material.elastic:
        lines.extend(
            [
                "*MAT_ELASTIC",
                "$#     mid        ro         e        pr",
                f"{mid}, {material.density:.12g}, {material.youngs_modulus:.12g}, {material.poissons_ratio:.12g}",
            ]
        )
        return
    if material.plastic_strain_curve:
        # MAT_024 with its flow curve as LCSS.  Without rate terms the Starter
        # maps it to LAW36; with Cowper-Symonds C and p it maps it to LAW44,
        # which keeps the curve as its yield function.  (Inline EPS/ES points
        # with C and p lost the curve: LAW44 with SIGY = 0.)  The last segment
        # is extrapolated, so the curve should reach the largest strain the
        # folds will see.
        _append_curve(lines, flow_curve_id,
                      zip(material.plastic_strain_curve, material.flow_stress_curve),
                      "True stress vs equivalent plastic strain")
        lines.extend(
            [
                "*MAT_PIECEWISE_LINEAR_PLASTICITY",
                "$#     mid        ro         e        pr      sigy      etan      fail      tdel",
                (
                    f"{mid}, {material.density:.12g}, {material.youngs_modulus:.12g}, "
                    f"{material.poissons_ratio:.12g}, {material.flow_stress_curve[0]:.12g}, 0.0, "
                    f"{material.failure_strain:.6g}, 0.0"
                ),
                "$#       c         p      lcss      lcsr        vp",
                (
                    f"{material.strain_rate_c:.6g}, {material.strain_rate_p:.6g}, "
                    f"{flow_curve_id}, 0, 0.0"
                ),
                "$#    eps1      eps2      eps3      eps4      eps5      eps6      eps7      eps8",
                "0, 0, 0, 0, 0, 0, 0, 0",
                "$#     es1       es2       es3       es4       es5       es6       es7       es8",
                "0, 0, 0, 0, 0, 0, 0, 0",
            ]
        )
        _append_failure_cards(lines, material, mid)
        return

    # The second *MAT_PLASTIC_KINEMATIC card is mandatory for OpenCourant.
    # beta=1.0 selects isotropic hardening (LAW44 factor 0.0), standard for
    # monotonic crash folding when no cyclic Bauschinger data is supplied.
    # VP=0: Cowper-Symonds on the total strain rate (Starter: strain-rate
    # choice 2).  VP=1 maps to choice 1 (equivalent plastic strain rate), but
    # in this Engine it leaves the yield stress almost unscaled: a 10 mm block
    # crushed at 100 /s with C = 40 /s, p = 5 reached 256 MPa against 250 MPa
    # static, where VP=0 gives 693 MPa (theory 550 MPa).
    lines.extend(
        [
            "*MAT_PLASTIC_KINEMATIC",
            "$#     mid        ro         e        pr      sigy      etan      beta",
            (
                f"{mid}, {material.density:.12g}, {material.youngs_modulus:.12g}, "
                f"{material.poissons_ratio:.12g}, "
                f"{material.yield_strength:.12g}, "
                f"{material.tangent_modulus:.12g}, 1.0"
            ),
            "$#     src       srp        fs        vp",
            (
                f"{material.strain_rate_c:.6g}, "
                f"{material.strain_rate_p:.6g}, "
                f"{material.failure_strain:.6g}, 0.0"
            ),
        ]
    )
    _append_failure_cards(lines, material, mid)


def _model_cards(
    mesh: Any,
    material: dict[str, Any],
    *,
    end_time: float,
    output_dt: float,
    history_dt: float,
    warnings: list[str],
    hourglass_ihq: int,
    hourglass_coefficient: float,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    shell_mode = is_shell_mesh(mesh)
    tetrahedra: np.ndarray = np.empty((0, 4), dtype=int)
    shell_elements: np.ndarray = np.empty((0, 4), dtype=int)
    shell_ids: np.ndarray = np.empty(0, dtype=int)
    quad_count = 0
    if shell_mode:
        points, shell_elements, shell_ids, quad_count = shell_deck_elements(mesh, warnings)
    else:
        points, tetrahedra = mesh_to_tet4(mesh, warnings)
    element_summary = {
        "element_count": int(shell_elements.shape[0] if shell_mode else tetrahedra.shape[0]),
        "quad_shell_count": int(quad_count),
        "triangle_shell_count": int(shell_elements.shape[0] - quad_count) if shell_mode else 0,
        # Only four-node shells have hourglass modes here: three-node shells
        # are C0 triangles and ELFORM 13 tetrahedra are constant-strain.
        "hourglass_modes": bool(quad_count),
        # The Starter maps ELFORM 2 quads to QEPH (Ishell 24), whose physical
        # stabilization energy is booked as internal energy.
        "hourglass_stabilization": "physical" if quad_count else None,
    }

    lines = [
        "*KEYWORD",
        "*CONTROL_UNITS",
        "$#  length      time      mass",
        "mm ms mtrc_ton",
        "*TITLE",
        "PyLCSS OpenCourant crash deck",
        "*CONTROL_TERMINATION",
        f"{end_time:.12g}",
        "*DATABASE_BINARY_D3PLOT",
        f"{output_dt:.12g}",
        # The OpenCourant keyword reader maps this to /TH/RWALL.  T01 stores
        # rigid-wall impulses, which PyLCSS differentiates on physical time to
        # obtain the reaction-force history.
        "*DATABASE_RWFORC",
        f"{history_dt:.12g}",
        "*NODE",
    ]
    for node_id, coordinates in enumerate(points, start=1):
        lines.append(
            f"{node_id}, {coordinates[0]:.12g}, "
            f"{coordinates[1]:.12g}, {coordinates[2]:.12g}"
        )

    parts = getattr(mesh, "crash_parts", None)
    if parts:
        _append_assembly_parts(
            lines, mesh, parts, shell_mode=shell_mode, shell_elements=shell_elements,
            shell_ids=shell_ids, tetrahedra=tetrahedra, warnings=warnings,
            hourglass_ihq=hourglass_ihq, hourglass_coefficient=hourglass_coefficient,
        )
        points = _append_spot_welds(lines, mesh, parts, points, element_summary)
        return lines, points, element_summary
    if shell_mode:
        _append_shell_part(
            lines,
            elements=shell_elements,
            element_ids=shell_ids,
            thickness=positive_float(
                getattr(mesh, "shell_thickness", 1.5),
                label="Shell thickness",
            ),
            integration_points=integer(
                getattr(mesh, "shell_nip", 5),
                label="Shell integration-point count",
                minimum=1,
            ),
            hourglass_ihq=hourglass_ihq,
            hourglass_coefficient=hourglass_coefficient,
        )
    else:
        _append_solid_part(lines, tetrahedra)
    _append_material(lines, _plastic_material(material), warnings)
    return lines, points, element_summary


def _append_assembly_parts(lines: list[str], mesh: Any, parts: list[Any], *, shell_mode: bool,
                           shell_elements: np.ndarray, shell_ids: np.ndarray,
                           tetrahedra: np.ndarray, warnings: list[str], hourglass_ihq: int,
                           hourglass_coefficient: float) -> None:
    """One *PART, section and material per part of an assembled crash model."""
    from pylcss.cae.solver_backends.mesh import crash_part_of_nodes as part_of_nodes

    if shell_mode:
        owner = part_of_nodes(mesh, shell_elements[:, 0])
        for index, part in enumerate(parts):
            members = owner == index
            _append_shell_part(
                lines,
                elements=shell_elements[members],
                element_ids=shell_ids[members],
                thickness=positive_float(part.thickness, label=f"{part.name}: shell thickness"),
                integration_points=integer(part.nip, label=f"{part.name}: shell integration points",
                                           minimum=1),
                hourglass_ihq=hourglass_ihq,
                hourglass_coefficient=hourglass_coefficient,
                part_id=index + 1,
                title=part.name,
                write_hourglass=index == 0,
            )
    else:
        owner = part_of_nodes(mesh, tetrahedra[:, 0])
        element_ids = np.arange(1, len(tetrahedra) + 1)
        for index, part in enumerate(parts):
            members = owner == index
            _append_solid_part(lines, tetrahedra[members], part_id=index + 1,
                               element_ids=element_ids[members], title=part.name)
    for index, part in enumerate(parts):
        _append_material(lines, _plastic_material(part.material), warnings, index + 1)


def _append_spot_welds(lines: list[str], mesh: Any, parts: list[Any], points: np.ndarray,
                       element_summary: dict[str, Any]) -> np.ndarray:
    """Spot-weld beams (*MAT_SPOTWELD, ELFORM 9) tied to the sheets by *CONTACT_SPOTWELD.

    Each connection gets its own part. The beam end nodes follow the mesh
    nodes; returns the deck points with them.
    """
    groups = list(getattr(mesh, "crash_spot_welds", None) or [])
    if not groups:
        return points
    first_node = points.shape[0] + 1
    first_element = int(np.asarray(mesh.t).shape[1]) + 1
    from scipy.spatial import cKDTree

    # The first end of each weld is a node of the first sheet; the viewer
    # draws the weld there as the sheet deforms.
    structure = cKDTree(np.asarray(mesh.p, dtype=float).T)
    node_rows, beam_rows, records = [], [], []
    node_id, element_id = first_node, first_element
    welded_parts: set[int] = set()
    for offset, group in enumerate(groups):
        pid = len(parts) + offset + 1
        first = _plastic_material(parts[group.first].material)
        second = _plastic_material(parts[group.second].material)
        # A weld nugget is at least as strong as the sheets it joins; it stays
        # elastic over sheets without a yield stress.
        yield_stress = max(first.yield_strength, second.yield_strength) or first.youngs_modulus
        normal = group.normal_failure_kn * 1.0e-3   # kN -> MN, the deck force unit
        shear = group.shear_failure_kn * 1.0e-3
        diameter = float(group.diameter_mm)
        lines.extend([
            "*PART",
            f"Spot welds {group.first_name} - {group.second_name}",
            "$#     pid     secid       mid",
            f"{pid}, {pid}, {pid}",
            "*SECTION_BEAM",
            "$#   secid    elform      shrf   qr/irid       cst",
            f"{pid}, 9, 1.0, 2, 1.0",
            "$#     ts1       ts2",
            f"{diameter:.6g}, {diameter:.6g}",
            "*MAT_SPOTWELD",
            "$#     mid        ro         e        pr      sigy        et        dt     tfail",
            (f"{pid}, {first.density:.12g}, {first.youngs_modulus:.12g}, "
             f"{first.poissons_ratio:.12g}, {yield_stress:.12g}, "
             f"{0.01 * first.youngs_modulus:.12g}, 0.0, 0.0"),
            "$#   efail       nrr       nrs       nrt       mrr       mss       mtt        nf",
            f"0.0, {normal:.12g}, {shear:.12g}, {shear:.12g}, 0.0, 0.0, 0.0, 0.0",
        ])
        welded_parts.update((group.first + 1, group.second + 1))
        ids = []
        for end_a, end_b in np.asarray(group.ends, dtype=float):
            node_rows.append((node_id, end_a))
            node_rows.append((node_id + 1, end_b))
            beam_rows.append(f"{element_id}, {pid}, {node_id}, {node_id + 1}")
            ids.append(element_id)
            node_id += 2
            element_id += 1
        records.append({
            "parts": [group.first_name, group.second_name],
            "element_ids": ids,
            "positions": (0.5 * (group.ends[:, 0] + group.ends[:, 1])).tolist(),
            "nodes": [int(node) for node in structure.query(np.asarray(group.ends)[:, 0])[1]],
            "diameter_mm": diameter,
            "pitch_mm": float(group.pitch_mm),
            "normal_failure_kN": float(group.normal_failure_kn),
            "shear_failure_kN": float(group.shear_failure_kn),
        })
    lines.append("*NODE")
    lines.extend(f"{nid}, {xyz[0]:.12g}, {xyz[1]:.12g}, {xyz[2]:.12g}" for nid, xyz in node_rows)
    lines.extend(["*ELEMENT_BEAM", "$#   eid     pid      n1      n2", *beam_rows])
    weld_parts = range(len(parts) + 1, len(parts) + len(groups) + 1)
    lines.extend([
        "*SET_PART_LIST", "9001", ", ".join(str(pid) for pid in weld_parts),
        "*SET_PART_LIST", "9002", ", ".join(str(pid) for pid in sorted(welded_parts)),
        "*CONTACT_SPOTWELD",
        "$#    ssid      msid     sstyp     mstyp",
        "9001, 9002, 2, 2",
        "",
        "",
    ])
    element_summary["spot_welds"] = records
    element_summary["spot_weld_count"] = sum(len(record["element_ids"]) for record in records)
    extra = np.array([xyz for _, xyz in node_rows], dtype=float).reshape(-1, 3)
    return np.vstack([points, extra])


def _build_keyword_deck(
    mesh: Any,
    material: dict[str, Any],
    constraints: list[dict[str, Any]],
    impact: dict[str, Any],
    end_time: float,
    output_dt: float,
    history_dt: float,
    gravity: dict[str, Any] | None,
    warnings: list[str],
    impactor_mass: float = 0.0,
    out_meta: dict[str, Any] | None = None,
    hourglass_ihq: int = 4,
    hourglass_coefficient: float = 0.10,
) -> str:
    """Create a keyword deck accepted by OpenCourant Starter."""
    end_time = positive_float(end_time, label="Simulation end time")
    output_dt = positive_float(output_dt, label="Animation output interval")
    history_dt = positive_float(
        output_dt if history_dt is None else history_dt,
        label="Time-history output interval",
    )
    lines, points, element_summary = _model_cards(
        mesh,
        material,
        end_time=end_time,
        output_dt=output_dt,
        history_dt=history_dt,
        warnings=warnings,
        hourglass_ihq=hourglass_ihq,
        hourglass_coefficient=hourglass_coefficient,
    )
    append_crash_event_cards(
        lines,
        mesh=mesh,
        points=points,
        constraints=constraints,
        impact=impact,
        end_time=end_time,
        gravity=gravity,
        warnings=warnings,
        impactor_mass=impactor_mass,
        out_meta=out_meta,
    )
    if out_meta is not None:
        out_meta.setdefault("measurement", {}).update(element_summary)

    # Global histories are always present in T01; *DATABASE_RWFORC adds the
    # rigid-wall impulse channels needed for a physical reaction-force curve.
    lines.append("*END")
    return "\n".join(lines) + "\n"


def _build_engine_deck(
    job_name: str,
    end_time: float,
    output_dt: float,
    history_dt: float | None = None,
    mass_scaling_dt: float = 0.0,
    mass_scaling_scale: float = 0.9,
    time_step_scale: float = 0.9,
) -> str:
    """Create the OpenCourant ``<job>_0001.rad`` Engine deck."""
    end_time = positive_float(end_time, label="Simulation end time")
    output_dt = positive_float(output_dt, label="Animation output interval")
    mass_scaling_dt = nonnegative_float(
        mass_scaling_dt,
        label="Mass-scaling target time step",
    )
    mass_scaling_scale = positive_float(
        mass_scaling_scale,
        label="Mass-scaling safety factor",
    )
    if mass_scaling_scale > 1.0:
        raise SolverBackendError("Mass-scaling safety factor must not exceed 1.0.")
    time_step_scale = positive_float(
        time_step_scale,
        label="Time-step safety factor",
    )
    if time_step_scale > 0.9:
        raise SolverBackendError("Time-step safety factor must not exceed 0.9.")
    history_dt = positive_float(
        output_dt if history_dt is None else history_dt,
        label="Time-history output interval",
    )

    lines = [
        "#OPENCOURANT ENGINE INPUT",
        f"/RUN/{job_name}/1",
        f"{end_time:.6g}",
    ]
    if mass_scaling_dt > 0.0:
        lines.extend(
            [
                "/DT/NODA/CST/0",
                f"{mass_scaling_scale:.6g}  {mass_scaling_dt:.6g}",
            ]
        )
    else:
        lines.extend(
            [
                "/DT/NODA/STOP/0",
                f"{time_step_scale:.6g}  0.0",
            ]
        )
    lines.extend(
        [
            "/ANIM/DT",
            f"0.  {output_dt:.6g}",
            "/ANIM/VECT/DISP",
            "/ANIM/VECT/VEL",
            "/ANIM/VECT/ACC",
            "/ANIM/ELEM/VONM",
            "/ANIM/ELEM/EPSP",
            "/ANIM/ELEM/ENER",
            # Current shell thickness. /ANIM/ELEM/THIN is listed in the
            # keyword reference but this Engine rejects it, so PyLCSS
            # derives thinning from THIC and the nominal thickness.
            "/ANIM/ELEM/THIC",
            "/ANIM/BRICK/TENS/STRESS",
            "/TH/TITLE",
            "/TFILE",
            f"{history_dt:.6g}",
            "",
        ]
    )
    return "\n".join(lines)
