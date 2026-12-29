# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The material of a crash study."""

from __future__ import annotations

from pylcss.cae.studies.crash_materials import (
    HARDENING_INPUTS,
    IMPACT_MATERIAL_PRESETS,
    flow_curve_values,
    fracture_curve_values,
)
from pylcss.translation import tr, tr_message

from ..curve_table import CurveTable
from ..forms import Field, Section


def _problem(check):
    """Turn a function that raises ValueError into one that returns the message."""
    def problem(rows) -> str | None:
        try:
            check(rows)
        except ValueError as exc:
            return tr_message(str(exc))
        return None
    return problem


def _reads(name: str):
    """Visible while the chosen hardening law reads the setting *name*."""
    return lambda block: name in HARDENING_INPUTS[str(block.get_property("hardening_law"))]


def _plastic(block) -> bool:
    return (block.get_property("hardening_law") == "Flow curve"
            or float(block.get_property("yield_strength") or 0.0) > 0.0)


def _fails_by(model: str):
    return lambda block: (_plastic(block) and bool(block.get_property("enable_fracture"))
                          and block.get_property("failure_model") == model)


def crash_material_layout() -> list:
    gissmo = _fails_by("Triaxiality curve (GISSMO)")
    return [
        Field("preset", tr("Material"), items=list(IMPACT_MATERIAL_PRESETS)),
        Field("youngs_modulus", tr("Young's modulus (MPa)"), minimum=0.0),
        Field("poissons_ratio", tr("Poisson's ratio")),
        Field("density", tr("Density (kg/m³)"), minimum=0.0, scale=1e12),
        Field("hardening_law", tr("Hardening"),
              tooltip=tr("Tensile test: a curve through the yield and tensile strength that levels off (Voce). "
                         "Bilinear: a constant slope, which gives too high stresses at the large strains of a "
                         "fold. Flow curve: your own points.")),
        Field("yield_strength", tr("Yield strength (MPa)"), _reads("yield_strength"), minimum=0.0,
              special_zero=tr("Elastic material")),
        Field("tensile_strength", tr("Tensile strength (MPa)"), _reads("tensile_strength"), minimum=0.0,
              tooltip=tr("Engineering value, as in a material certificate.")),
        Field("uniform_elongation", tr("Uniform elongation (%)"), _reads("uniform_elongation"), minimum=0.0,
              tooltip=tr("Elongation at the maximum force (Ag), not the elongation at break.")),
        Field("tangent_modulus", tr("Tangent modulus (MPa)"), _reads("tangent_modulus"), minimum=0.0),
        Field("flow_curve", tr("Flow curve"), _reads("flow_curve"),
              wide=True, editor=lambda block, commit: CurveTable(
                  block, "flow_curve", commit,
                  headers=(tr("Plastic strain"), tr("True stress (MPa)")),
                  check=_problem(flow_curve_values),
                  empty_text=tr("Add points from yield (plastic strain 0) upward, or paste two columns."),
              )),
        Section(tr("Failure and strain rate"), [
            Field("strain_rate_c", tr("Cowper-Symonds C (1/s)"), _plastic, minimum=0.0, special_zero=tr("Off"),
                  tooltip=tr("The flow stress is multiplied by 1 + (strain rate / C)^(1/p).")),
            Field("strain_rate_p", tr("Cowper-Symonds p"),
                  lambda block: _plastic(block) and float(block.get_property("strain_rate_c") or 0.0) > 0.0,
                  minimum=0.0),
            Field("enable_fracture", tr("Delete failed elements"), _plastic),
            Field("failure_model", tr("Failure model"),
                  lambda block: _plastic(block) and bool(block.get_property("enable_fracture")),
                  tooltip=tr("Plastic strain: one limit for every stress state. Triaxiality curve (GISSMO): "
                             "damage accumulates along the strain path against a limit that depends on the "
                             "stress state. Principal strain: a limit on the largest principal strain.")),
            Field("failure_strain", tr("Failure strain"),
                  lambda block: _plastic(block) and (not block.get_property("enable_fracture")
                                                     or block.get_property("failure_model") == "Plastic strain"),
                  minimum=0.0, special_zero=tr("Not set"),
                  tooltip=tr("Equivalent plastic strain at fracture for this element size. While elements are "
                             "not deleted, the results name the parts that exceed it.")),
            Field("fracture_curve", tr("Fracture curve"), gissmo,
                  wide=True, editor=lambda block, commit: CurveTable(
                      block, "fracture_curve", commit,
                      headers=(tr("Triaxiality"), tr("Failure strain")),
                      check=_problem(fracture_curve_values),
                  ),
                  tooltip=tr("Plastic strain at fracture against stress triaxiality: 0 shear, 1/3 uniaxial "
                             "tension, 0.577 plane strain, 2/3 biaxial tension. The default is a typical curve "
                             "for ductile sheet metal. Calibrate it for your material and element size.")),
            Field("damage_exponent", tr("Damage exponent"), gissmo, minimum=1.0,
                  tooltip=tr("1: damage grows linearly with the strain. 2: usual value for GISSMO.")),
            Field("principal_strain_limit", tr("Principal strain limit"), _fails_by("Principal strain"),
                  minimum=0.0),
        ]),
    ]
