# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The material of a part, except in a crash study."""

from __future__ import annotations

from functools import partial
from typing import Any

from pylcss.cae.solver_backends.hyperelastic import MODELS_WITH_ORDER, carried_over, constant_names
from pylcss.cae.studies.elasticity import (
    ANISO_STIFFNESS_KEYS,
    DIRECTIONAL_ELASTICITY_MODELS,
    ORTHO_STIFFNESS_KEYS,
    hyperelastic_settings,
)
from pylcss.cae.studies.fem_helpers import MATERIAL_DATABASE
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr, tr_c

from ..axes_choice import AxesChoice
from ..curve_table import CurveTable
from ..forms import Field, Section
from ..hyperelastic_constants import HyperelasticConstants
from .crash_material import crash_material_layout
from .rules import Rule, one_of
from .temperature_tables import directional_table_field, temperature_table_field


def material_layout(study: Study) -> list[Field | Section]:
    if study.kind == "crash":
        return crash_material_layout()
    preset = Field("preset", tr("Material"), items=list(MATERIAL_DATABASE))
    density = Field("density", tr("Density (kg/m³)"), minimum=0.0, scale=1e12)
    if study.kind == "lattice":
        return [preset, *_isotropic(), density]
    if study.kind in {"topopt", "generative"}:
        return [preset, *_isotropic(), density, _yield_strength()]
    return [preset, *_elasticity(study), density, *_failure(), *_plasticity(), *_thermal(study)]


def _isotropic(shown: Rule | None = None) -> list[Field]:
    return [Field("youngs_modulus", tr("Young's modulus (MPa)"), shown, minimum=0.0),
            Field("poissons_ratio", tr("Poisson's ratio"), shown)]


# -- elasticity ---------------------------------------------------------------------------
_directional = one_of("elasticity_model", *DIRECTIONAL_ELASTICITY_MODELS)


def _elasticity(study: Study) -> list[Field | Section]:
    engineering = one_of("elasticity_model", "Engineering Constants", "Lamina")
    # Across the fibres of a lamina E3 and ν13 repeat E2 and ν12.
    solid = one_of("elasticity_model", "Engineering Constants")
    return [
        Field("elasticity_model", tr("Elasticity"), labels={
            "Engineering Constants": tr("Orthotropic (E, ν, G)"), "Orthotropic": tr("Orthotropic (D_ijkl)"),
            "Lamina": tr("Lamina"), "Anisotropic": tr("Anisotropic (D_ijkl)")}),
        *_isotropic(one_of("elasticity_model", "Isotropic")),
        *(Field(key, f"{key} (MPa)", solid if key == "E3" else engineering, minimum=0.0) for key in ("E1", "E2", "E3")),
        *(Field(f"nu{pair}", f"ν{pair}", solid if pair == "13" else engineering) for pair in ("12", "13", "23")),
        *(Field(f"G{pair}", f"G{pair} (MPa)", engineering, minimum=0.0) for pair in ("12", "13", "23")),
        *(Field(key, f"{key} (MPa)", one_of("elasticity_model", "Orthotropic"),
                minimum=0.0 if key[1:3] == key[3:5] else None) for key in ORTHO_STIFFNESS_KEYS),
        Field("aniso_constants", tr("Stiffness D_ijkl (MPa)"), one_of("elasticity_model", "Anisotropic"),
              tooltip=tr("The 21 entries of *ELASTIC, TYPE=ANISO, comma separated, in this order: "
                         "{entries}. Strains in the order 11, 22, 33, 12, 13, 23; shear entries act on "
                         "engineering shear strain.", entries=", ".join(ANISO_STIFFNESS_KEYS)),
              numbers="list"),
        Field("orientation_csys", tr("Directions 1, 2, 3"), _directional,
              editor=partial(AxesChoice, study, name="orientation_csys", axes="1, 2, 3")),
        *_hyperelasticity(),
    ]


def _hyperelasticity() -> list[Field]:
    shown = one_of("elasticity_model", "Hyperelastic")

    def carry_over(name: str, block: SettingsBlock, value: Any) -> dict[str, Any]:
        """The constants of the new model, so that the material keeps its stiffness."""
        new = {"hyperelastic_model": block.get_property("hyperelastic_model"),
               "hyperelastic_order": block.get_property("hyperelastic_order"), name: value}
        numbers = carried_over(hyperelastic_settings(block), new["hyperelastic_model"], new["hyperelastic_order"])
        return {"hyperelastic_coeffs": ", ".join(f"{number:.8g}" for number in numbers)}

    def constants_text(block: SettingsBlock) -> str:
        """The constants with their names, for the report."""
        settings = hyperelastic_settings(block)
        names = constant_names(settings["hyperelastic_model"], settings["hyperelastic_order"])
        return ", ".join(f"{name} = {value:g}" for name, value in zip(names, settings["hyperelastic_coeffs"]))

    return [
        Field("hyperelastic_model", tr_c("material", "Strain energy"), shown,
              also=partial(carry_over, "hyperelastic_model")),
        Field("hyperelastic_order", tr("Terms"),
              lambda block: shown(block) and block.get_property("hyperelastic_model") in MODELS_WITH_ORDER,
              minimum=1, maximum=3, also=partial(carry_over, "hyperelastic_order")),
        Field("hyperelastic_coeffs", tr("Hyperelastic constants"), shown,
              wide=True, titled=False, editor=HyperelasticConstants, text=constants_text),
    ]


# -- strength and plasticity ----------------------------------------------------------------
def _yield_strength(shown: Rule | None = None) -> Field:
    return Field("yield_strength", tr("Yield strength (MPa)"), shown, minimum=0.0, special_zero=tr("Not set"))


def _failure() -> list[Field | Section]:
    def basis(ending: str) -> Rule:
        return lambda block: str(block.get_property("failure_criterion")).endswith(ending)

    return [
        Field("failure_criterion", tr("Safety factor basis")),
        _yield_strength(lambda block: basis("(Ductile)")(block) or _yields(block)),
        Field("tensile_strength", tr("Tensile strength (MPa)"), basis("(Brittle)"), minimum=0.0,
              special_zero=tr("Not set")),
        Field("compressive_strength", tr("Compressive strength (MPa)"),
              one_of("failure_criterion", "Mohr-Coulomb (Brittle)"), minimum=0.0, special_zero=tr("Not set"),
              tooltip=tr("As a positive number.")),
        *(Field(f"comp_{key.lower()}", f"{key} (MPa)", basis("(Composite)"), minimum=0.0, tooltip=meaning)
          for key, meaning in (
              ("Xt", tr("Tensile strength along the fibres")), ("Xc", tr("Compressive strength along the fibres")),
              ("Yt", tr("Tensile strength across the fibres")), ("Yc", tr("Compressive strength across the fibres")),
              ("S12", tr("Shear strength in the plane of the ply")))),
    ]


def _yields(block: SettingsBlock, *laws: str) -> bool:
    """Whether the material has a plasticity law, or one of *laws*."""
    law = block.get_property("plasticity")
    return block.get_property("elasticity_model") != "Hyperelastic" and (
        law in laws if laws else law != "Linear Elastic")


def _plasticity() -> list[Field]:
    return [
        Field("plasticity", tr("Plasticity"), lambda block: block.get_property("elasticity_model") != "Hyperelastic"),
        Field("tangent_modulus", tr("Tangent modulus (MPa)"),
              lambda block: _yields(block, "Bilinear Isotropic Hardening"), minimum=0.0,
              tooltip=tr("Slope of the stress-strain curve after yield. 0: perfectly plastic.")),
        Field("plastic_table", tr("Plastic stress-strain table"), lambda block: _yields(block, "Tabular Plasticity"),
              wide=True, editor=lambda block, commit: CurveTable(
                  block, "plastic_table", commit,
                  headers=(tr("True stress (MPa)"), tr("Plastic strain")),
                  empty_text=tr("Yield stress and plastic strain in pairs. The first pair has plastic strain 0."),
              )),
        Field("plastic_hardening", tr("Hardening rule"), _yields),
    ]


# -- heat and temperature ----------------------------------------------------------
def _thermal(study: Study) -> list[Section]:
    solver = study.fea_solver

    def along_axes(block: SettingsBlock) -> bool:
        return _directional(block) and bool(block.get_property("directional_thermal"))

    def uniform(block: SettingsBlock) -> bool:
        return not along_axes(block)

    def unless_cleared(key: str, used: bool = True) -> Rule:
        """A table with one value stays visible while it holds rows, so that it can be cleared."""
        return lambda block: used and (uniform(block) or bool(block.get_property(key)))

    isotropic = one_of("elasticity_model", "Isotropic")
    conducts, stores = solver.conducts_heat(), solver.stores_heat()
    return [
        Section(tr("Thermal"), [
            Field("directional_thermal", tr("Different values along 1, 2 and 3"), _directional),
            Field("thermal_expansion", tr("Thermal expansion α (1/°C)"), uniform),
            *(Field(f"thermal_expansion_{axis}", tr("Thermal expansion α{axis} (1/°C)", axis=axis), along_axes)
              for axis in "123"),
            Field("expansion_zero_temp", tr("Reference temperature of α (°C)"),
                  lambda block: bool(block.get_property("expansion_table") or block.get_property("expansion_ortho_table")),
                  tooltip=tr("Temperature from which the mean expansion coefficients of the table are measured.")),
            Field("thermal_conductivity", tr("Thermal conductivity k (W/m·K)"),
                  lambda block: conducts and uniform(block), minimum=0.0),
            *(Field(f"thermal_conductivity_{axis}", tr("Thermal conductivity k{axis} (W/m·K)", axis=axis),
                    lambda block: conducts and along_axes(block), minimum=0.0) for axis in "123"),
            Field("specific_heat", tr("Specific heat cp (J/kg·K)"), lambda _block: stores, minimum=0.0,
                  scale=1e-6),
        ], collapsed=True),
        Section(tr("Temperature-dependent properties"), [
            temperature_table_field("youngs_modulus_table", tr("Young's modulus"), "MPa", isotropic, positive=True),
            temperature_table_field("poissons_ratio_table", tr("Poisson's ratio"), "-", isotropic, positive=False),
            temperature_table_field("expansion_table", tr("Thermal expansion α"), "1/°C",
                               unless_cleared("expansion_table"), positive=False),
            temperature_table_field("conductivity_table", tr("Thermal conductivity k"), "W/m·K",
                               unless_cleared("conductivity_table", conducts), positive=True),
            temperature_table_field("specific_heat_table", tr("Specific heat cp"), "J/kg·K", lambda _block: stores,
                               positive=True, scale=1e-6),
            temperature_table_field("density_table", tr("Density"), "kg/m³", positive=True),
            directional_table_field("expansion_ortho_table", tr("Directional thermal expansion"), "α", "1/°C", along_axes,
                               positive=False),
            directional_table_field("conductivity_ortho_table", tr("Directional thermal conductivity"), "k", "W/m·K",
                               lambda block: conducts and along_axes(block), positive=True),
        ], collapsed=True),
    ]
