# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Which settings each study item shows, with labels, units and visibility rules."""

from __future__ import annotations

from pylcss.cae.studies.geometry import GEOMETRY_SOURCES, MESH_SOURCES
from pylcss.cae.studies.materials import (
    ANISO_STIFFNESS_KEYS,
    ORTHO_STIFFNESS_KEYS,
    directional_temperature_table,
    temperature_table,
)
from pylcss.cae.solver_backends.calculix_assembly import THERMAL_PROCEDURES
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.model import Study

from .analysis_steps import AnalysisStepTable
from .contact_pairs import ContactPairTable
from .curve_table import CurveTable
from .spot_welds import SpotWeldTable
from .forms import Field, Section

CAD_FILE_FILTER = "CAD Files (*.step *.stp *.iges *.igs *.brep *.brp);;All Files (*)"
MESH_FILE_FILTER = "Mesh Files (*.stl *.obj *.3mf *.ply);;All Files (*)"
FEA_MESH_FILE_FILTER = "FEA Meshes (*.inp *.msh *.unv *.vtk *.vtu);;All Files (*)"
NPZ_FILE_FILTER = "Shell Mesh (*.npz);;All Files (*)"
FREECAD_FILE_FILTER = "FreeCAD Documents (*.FCStd *.fcstd);;All Files (*)"
EXECUTABLE_FILTER = "Programs (*.exe);;All Files (*)"


def _is(name: str, *values: str):
    return lambda block: str(block.get_property(name)) in values


def _not(name: str, *values: str):
    return lambda block: str(block.get_property(name)) not in values


def _on(name: str):
    return lambda block: bool(block.get_property(name))


_TARGET_STEP_TIP = (
    "Steps of the Multi-Step analysis this acts in, such as Step-2 or Step-1, Step-3. "
    "Empty: every step. In a step it does not name it is removed."
)


def _multi_step(study: Study):
    """Visible only while the study's analysis is a Multi-Step one."""
    def visible(_block) -> bool:
        solver = getattr(study, "solver", None)
        return solver is not None and solver.has_property("analysis_type") and (
            str(solver.get_property("analysis_type")) == "Multi-Step"
        )
    return visible


# -- geometry -----------------------------------------------------------------

def geometry_layout(study: Study | None = None) -> list:
    source = _is
    source_options: dict = {}
    if study is not None and study.kind in {"fea", "topopt", "shape_opt", "size_opt"}:
        family = study.mesh.get_property("mesh_type")
        allowed = {"Plate Surface", "Shell Mesh (NPZ)"} if study.kind == "fea" and family in {"Shell", "Shell2"} else set()
        if study.kind == "fea" and family in {"Beam", "Beam2", "Truss"}:
            allowed = {"Beam Centerline", "CAD File", "CadQuery Script", "FreeCAD Part"}
        else:
            allowed.update(item for item in GEOMETRY_SOURCES
                           if item not in MESH_SOURCES and item not in {"Plate Surface", "Beam Centerline"})
        if study.kind == "fea":
            allowed.add("FEA Mesh File")
        source_options = {
            "items": [item for item in GEOMETRY_SOURCES if item in allowed]
        }
    return [
        Field("source", "Source", options=source_options),
        Field("length_x", "Length X (mm)", source("source", "Box", "Plate Surface"), minimum=0.0),
        Field("width_y", "Width Y (mm)", source("source", "Box", "Plate Surface"), minimum=0.0),
        Field("height_z", "Height Z (mm)", source("source", "Box"), minimum=0.0),
        Field("diameter", "Diameter (mm)", source("source", "Cylinder"), minimum=0.0),
        Field("length", "Length (mm)", source("source", "Cylinder", "Beam Centerline"), minimum=0.0),
        Field("axis", "Axis", source("source", "Cylinder", "Beam Centerline")),
        Field("centered", "Center on origin", source("source", "Box", "Cylinder", "Plate Surface", "Beam Centerline")),
        Field("code", "Script", source("source", "CadQuery Script"),
              tooltip="CadQuery script. Assign the solid to `result`; every parameter below is a variable."),
        Field("filepath", "CAD file", source("source", "CAD File"), file_filter=CAD_FILE_FILTER),
        Field(
            "solid_index",
            "Body index",
            lambda block: (
                str(block.get_property("source")) == "CAD File"
                and int(-1 if block.get_property("solid_index") is None else block.get_property("solid_index")) >= 0
            ),
            minimum=-1,
            special_zero="All bodies",
            tooltip="0-based solid body index inside a multi-body CAD file (-1 imports every solid together).",
        ),
        Field("filepath", "Mesh file", source("source", "Mesh File"), file_filter=MESH_FILE_FILTER),
        Field("filepath", "FEA mesh file", source("source", "FEA Mesh File"), file_filter=FEA_MESH_FILE_FILTER),
        Field("filepath", "Shell mesh", source("source", "Shell Mesh (NPZ)"), file_filter=NPZ_FILE_FILTER),
        Field("filepath", "FreeCAD file", source("source", "FreeCAD Part"), file_filter=FREECAD_FILE_FILTER),
        Field("parameters", "Parameters", source("source", "CadQuery Script", "FreeCAD Part"),
              multiline=True,
              tooltip="One parameter per line as name = value (mm). MDAO studies can drive these "
                      "parameters as design variables."),
        Field("parameter_timeout_s", "Recompute timeout (s)", source("source", "FreeCAD Part"),
              minimum=1.0),
        Section("Placement", [
            Field("translate_x", "Move X (mm)"),
            Field("translate_y", "Move Y (mm)"),
            Field("translate_z", "Move Z (mm)"),
            Field("rotation_axis", "Rotation axis"),
            Field("rotation_angle_deg", "Rotation (deg)"),
        ], visible=lambda block: str(block.get_property("source")) not in MESH_SOURCES),
    ]


# -- material -----------------------------------------------------------------

def _flow_curve_problem(rows) -> str | None:
    from pylcss.cae.studies.crash_materials import flow_curve_values

    try:
        flow_curve_values(rows)
    except ValueError as exc:
        return str(exc)
    return None


def _fracture_curve_problem(rows) -> str | None:
    from pylcss.cae.studies.crash_materials import fracture_curve_values

    try:
        fracture_curve_values(rows)
    except ValueError as exc:
        return str(exc)
    return None


def _bilinear_law(study: Study, block) -> bool:
    """Whether the material solves the bilinear plastic law (yield + hardening)."""
    if study.kind == "crash":
        return True
    return study.kind in {"fea", "shape_opt", "size_opt"} and block.get_property("plasticity") == "Bilinear Isotropic Hardening"


def _temperature_table_field(key: str, label: str, unit: str, positive: bool, visible=None) -> Field:
    """A (temperature, value) table that replaces a constant material value."""
    def check(rows) -> str | None:
        try:
            table = temperature_table(rows, label, positive=positive)
        except StudyError as exc:
            return str(exc)
        if key == "poissons_ratio_table" and any(not -1.0 < value < 0.5 for value, _temp in table):
            return "Every Poisson's ratio must lie between -1 and 0.5."
        return None

    return Field(
        key, f"{label} vs temperature", visible,
        tooltip=f"Rows of temperature and {label.lower()}; when set they replace the constant "
                "value. CalculiX interpolates linearly and keeps the end values outside the table.",
        options={"span": True, "editor": lambda block, commit: CurveTable(
            block, key, commit,
            headers=("Temperature (°C)", f"{label} ({unit})"),
            check=check,
            empty_text="Empty: the constant value applies at every temperature.",
        )},
    )


def _directional_table_field(key: str, label: str, symbol: str, unit: str, positive: bool, visible) -> Field:
    """A (temperature, value 1, value 2, value 3) table along the material axes."""
    def check(rows) -> str | None:
        try:
            directional_temperature_table(rows, label, positive=positive)
        except StudyError as exc:
            return str(exc)
        return None

    series = tuple(f"{symbol}{axis}" for axis in "123")
    return Field(
        key, f"{label} vs temperature", visible,
        tooltip=f"Rows of temperature and {label.lower()} along the material axes 1, 2 and 3; "
                "when set they replace the constant values. CalculiX interpolates linearly "
                "and keeps the end values outside the table.",
        options={"span": True, "editor": lambda block, commit: CurveTable(
            block, key, commit,
            headers=("Temperature (°C)", *(f"{name} ({unit})" for name in series)),
            series=series,
            check=check,
            empty_text="Empty: the constant values apply at every temperature.",
        )},
    )


def material_layout(study: Study) -> list:
    from pylcss.cae.studies.crash_materials import IMPACT_MATERIAL_PRESETS
    from pylcss.cae.studies.fem_helpers import MATERIAL_DATABASE

    crash = study.kind == "crash"
    flow_curve = lambda block: crash and block.get_property("hardening_law") == "Flow curve"  # noqa: E731
    # Impact presets carry rate and failure data; the others are elastic-plastic cards.
    presets = list(IMPACT_MATERIAL_PRESETS if crash else MATERIAL_DATABASE)
    fields: list = [
        Field("preset", "Material", options={"items": presets}),
        Field("youngs_modulus", "Young's modulus (MPa)", minimum=0.0),
        Field("poissons_ratio", "Poisson's ratio"),
        Field("density", "Density (kg/m³)", minimum=0.0, options={"scale": 1e12},
              tooltip="Mass density (steel: 7850 kg/m³). The solvers use tonne/mm³."),
    ]
    if study.kind in {"fea", "topopt", "crash", "shape_opt", "size_opt"}:
        fields.append(Field(
            "yield_strength", "Yield strength (MPa)", lambda block: not flow_curve(block),
            minimum=0.0, special_zero="Not set",
            tooltip="The stress limit for stress-constrained topology optimization and the basis "
                    "of the yield safety factor in FEA. FEA with bilinear isotropic hardening "
                    "and impact studies use it as the yield point.",
        ))
    if study.kind in {"fea", "shape_opt", "size_opt"}:
        brittle = lambda block: str(block.get_property("failure_criterion") or "").endswith("(Brittle)")  # noqa: E731
        comp_fail = lambda block: str(block.get_property("failure_criterion") or "").endswith("(Composite)")  # noqa: E731
        elastic = lambda block: str(block.get_property("elasticity_model") or "Isotropic")  # noqa: E731
        is_eng = lambda block: elastic(block) in {"Engineering Constants", "Lamina"}  # noqa: E731
        is_3d_eng = lambda block: elastic(block) == "Engineering Constants"  # noqa: E731
        directional = lambda block: elastic(block) in {"Engineering Constants", "Lamina", "Orthotropic", "Anisotropic"}  # noqa: E731
        is_hyper = lambda block: elastic(block) == "Hyperelastic"  # noqa: E731
        is_tab_plast = lambda block: str(block.get_property("plasticity") or "") == "Tabular Plasticity"  # noqa: E731
        fields.insert(1, Field("elasticity_model", "Elasticity model",
                               tooltip="Isotropic, orthotropic/lamina engineering constants, or hyperelastic strain energy potential."))
        fields.extend([
            Section("Engineering Constants", [
                Field("E1", "E1 (MPa)", minimum=0.0), Field("E2", "E2 (MPa)", minimum=0.0),
                Field("E3", "E3 (MPa)", is_3d_eng, minimum=0.0),
                Field("nu12", "ν12"), Field("nu13", "ν13", is_3d_eng), Field("nu23", "ν23"),
                Field("G12", "G12 (MPa)", minimum=0.0), Field("G13", "G13 (MPa)", minimum=0.0), Field("G23", "G23 (MPa)", minimum=0.0),
            ], visible=is_eng),
            Section("Orthotropic Stiffness D_ijkl (MPa)", [
                Field(key, key, minimum=0.0 if key[1] == key[2] and key[3] == key[4] else None)
                for key in ORTHO_STIFFNESS_KEYS
            ], visible=lambda block: elastic(block) == "Orthotropic"),
            Field("aniso_constants", "Stiffness D_ijkl (MPa)",
                  lambda block: elastic(block) == "Anisotropic",
                  tooltip="The 21 entries of *ELASTIC, TYPE=ANISO, comma separated, in this order: "
                          + ", ".join(ANISO_STIFFNESS_KEYS)
                          + ". Strains in the order 11, 22, 33, 12, 13, 23; shear entries act on "
                            "engineering shear strain."),
            Field("orientation_csys", "Orientation CSYS", directional,
                  tooltip="Coordinate system of the material directions 1, 2, 3; empty: the global axes."),
            Section("Hyperelastic Law", [
                Field("hyperelastic_model", "Potential"),
                Field("hyperelastic_order", "Order N", minimum=1, maximum=6),
                Field("hyperelastic_coeffs", "Coefficients (comma-separated)"),
            ], visible=is_hyper),
        ])
        fields.append(Field(
            "failure_criterion", "Safety factor basis",
            tooltip="Von Mises (ductile), Maximum Principal / Mohr-Coulomb (brittle), or Tsai-Wu / Tsai-Hill / Hashin / Max Stress (composite).",
        ))
        fields.append(Field("tensile_strength", "Tensile strength (MPa)", brittle, minimum=0.0,
                            special_zero="Not set",
                            tooltip="Ultimate tensile strength of the brittle material."))
        fields.append(Field("compressive_strength", "Compressive strength (MPa)",
                            lambda block: str(block.get_property("failure_criterion") or "").startswith("Mohr"),
                            minimum=0.0, special_zero="Not set",
                            tooltip="Ultimate compressive strength, entered as a positive number."))
        fields.append(Section("Composite Ply Strengths", [
            Field("comp_xt", "Xt (MPa)", minimum=0.0), Field("comp_xc", "Xc (MPa)", minimum=0.0),
            Field("comp_yt", "Yt (MPa)", minimum=0.0), Field("comp_yc", "Yc (MPa)", minimum=0.0),
            Field("comp_s12", "S12 (MPa)", minimum=0.0),
        ], visible=comp_fail))
        fields.append(Field(
            "plasticity", "Plasticity",
            tooltip="Linear Elastic, Bilinear Isotropic Hardening, or multi-linear Tabular Plasticity.",
        ))
        fields.append(Field(
            "plastic_hardening", "Hardening rule",
            lambda block: str(block.get_property("plasticity") or "Linear Elastic") != "Linear Elastic",
            tooltip="Isotropic, Kinematic, or Combined hardening law.",
        ))
        fields.append(Field(
            "plastic_table", "Plastic stress-strain table", is_tab_plast,
            options={"span": True, "editor": lambda block, commit: CurveTable(
                block, "plastic_table", commit,
                headers=("True stress (MPa)", "Plastic strain"),
                empty_text="Enter (yield stress, plastic strain) pairs starting at 0 plastic strain.",
            )},
        ))
        uniform_thermal = lambda block: not (directional(block) and bool(block.get_property("directional_thermal")))  # noqa: E731
        directional_thermal = lambda block: directional(block) and bool(block.get_property("directional_thermal"))  # noqa: E731
        fields.append(Section("Thermal & Damping", [
            Field("directional_thermal", "Directional expansion and conductivity", directional,
                  tooltip="Give expansion and conductivity along the material axes 1, 2, 3 of the "
                          "orientation CSYS (CalculiX TYPE=ORTHO)."),
            Field("thermal_expansion", "Thermal expansion α (1/°C)", uniform_thermal),
            *[Field(f"thermal_expansion_{axis}", f"Thermal expansion α{axis} (1/°C)", directional_thermal)
              for axis in "123"],
            Field("expansion_zero_temp", "Reference temp T0 (°C)"),
            Field("thermal_conductivity", "Thermal conductivity k (mW/mm·K)", uniform_thermal, minimum=0.0),
            *[Field(f"thermal_conductivity_{axis}", f"Thermal conductivity k{axis} (mW/mm·K)", directional_thermal,
                    minimum=0.0) for axis in "123"],
            Field("specific_heat", "Specific heat cp (mJ/t·K)", minimum=0.0),
            Field("damping_alpha", "Rayleigh damping α (1/s)", minimum=0.0),
            Field("damping_beta", "Rayleigh damping β (s)", minimum=0.0),
        ], collapsed=True))
        fields.append(Section("Temperature Dependence", [
            _temperature_table_field(key, label, unit, positive, visible)
            for key, label, unit, positive, visible in (
                ("youngs_modulus_table", "Young's modulus", "MPa", True,
                 lambda block: elastic(block) == "Isotropic"),
                ("poissons_ratio_table", "Poisson's ratio", "-", False,
                 lambda block: elastic(block) == "Isotropic"),
                # A single-value table stays visible while it holds rows, so a
                # directional material can clear it.
                ("expansion_table", "Thermal expansion α", "1/°C", False,
                 lambda block: uniform_thermal(block) or bool(block.get_property("expansion_table"))),
                ("conductivity_table", "Thermal conductivity k", "mW/mm·K", True,
                 lambda block: uniform_thermal(block) or bool(block.get_property("conductivity_table"))),
                ("specific_heat_table", "Specific heat cp", "mJ/t·K", True, None),
                ("density_table", "Density", "kg/m³", True, None),
            )
        ] + [
            _directional_table_field("expansion_ortho_table", "Directional thermal expansion", "α", "1/°C",
                                     False, directional_thermal),
            _directional_table_field("conductivity_ortho_table", "Directional thermal conductivity", "k",
                                     "mW/mm·K", True, directional_thermal),
        ], collapsed=True))
    if crash:
        fields.append(Field(
            "hardening_law", "Hardening",
            visible=lambda block: float(block.get_property("yield_strength") or 0.0) > 0.0 or flow_curve(block),
            tooltip="Bilinear: yield strength and a constant tangent modulus. Flow curve: true "
                    "stress against equivalent plastic strain from a tensile test, as *MAT_024; "
                    "beyond its last point the last segment is extended.",
        ))
        fields.append(Field(
            "flow_curve", "Flow curve", flow_curve,
            options={"span": True, "editor": lambda block, commit: CurveTable(
                block, "flow_curve", commit,
                headers=("Plastic strain", "True stress (MPa)"),
                check=_flow_curve_problem,
                empty_text="Add points from yield (plastic strain 0) upward, or paste two columns.",
            )},
        ))
    if study.kind in {"fea", "crash", "shape_opt", "size_opt"}:
        fields.append(Field(
            "tangent_modulus", "Tangent modulus (MPa)", minimum=0.0,
            visible=lambda block: float(block.get_property("yield_strength") or 0.0) > 0.0
            and _bilinear_law(study, block) and not flow_curve(block),
            tooltip="Post-yield hardening slope of the bilinear law.",
        ))
    if crash:
        has_yield = lambda block: float(block.get_property("yield_strength") or 0.0) > 0.0 or flow_curve(block)  # noqa: E731
        fracture = lambda block: has_yield(block) and bool(block.get_property("enable_fracture"))  # noqa: E731
        model = lambda block: str(block.get_property("failure_model") or "")  # noqa: E731
        fields.append(Section("Impact Behaviour", [
            Field("enable_fracture", "Delete failed elements", has_yield,
                  tooltip="Delete elements once the failure model says they have broken."),
            Field("failure_model", "Failure model", fracture,
                  tooltip="Plastic strain: delete at one equivalent plastic strain, whatever the stress "
                          "state. Triaxiality curve (GISSMO): damage builds up along the strain path "
                          "against a fracture strain that depends on stress triaxiality; the element "
                          "is deleted when damage reaches 1. Principal strain: delete when the largest "
                          "principal strain passes a limit."),
            Field("failure_strain", "Failure strain",
                  lambda block: fracture(block) and model(block) == "Plastic strain",
                  minimum=0.0),
            Field("fracture_curve", "Fracture curve",
                  lambda block: fracture(block) and model(block) == "Triaxiality curve (GISSMO)",
                  options={"span": True, "editor": lambda block, commit: CurveTable(
                      block, "fracture_curve", commit,
                      headers=("Triaxiality", "Failure strain"),
                      check=_fracture_curve_problem,
                  )},
                  tooltip="Equivalent plastic strain at fracture against stress triaxiality: "
                          "-1/3 uniaxial compression, 0 shear, 1/3 uniaxial tension, 0.577 plane "
                          "strain, 2/3 equibiaxial tension. The default is a generic ductile "
                          "sheet-metal shape; calibrate it for the material and element size."),
            Field("damage_exponent", "Damage exponent",
                  lambda block: fracture(block) and model(block) == "Triaxiality curve (GISSMO)",
                  minimum=1.0,
                  tooltip="n in the damage rate dD = n D^(1-1/n) d(eps_p) / eps_f. 1 is linear "
                          "accumulation; 2 is the usual GISSMO value."),
            Field("principal_strain_limit", "Principal strain limit",
                  lambda block: fracture(block) and model(block) == "Principal strain",
                  minimum=0.0,
                  tooltip="Largest principal strain at which an element is deleted."),
            Field("strain_rate_sensitive", "Strain-rate sensitive", has_yield,
                  tooltip="Cowper-Symonds rate hardening: the flow stress is scaled by 1 + (rate / C)^(1/p). "
                          "It applies to the bilinear law and to a flow curve."),
            Field("strain_rate_c", "Cowper-Symonds C (1/s)",
                  lambda block: has_yield(block) and bool(block.get_property("strain_rate_sensitive")),
                  minimum=0.0,
                  tooltip="Reference strain rate in 1/s (automatically scaled to 1/ms in the OpenCourant deck)."),
            Field("strain_rate_p", "Cowper-Symonds p",
                  lambda block: has_yield(block) and bool(block.get_property("strain_rate_sensitive")),
                  minimum=0.0),
        ]))
        # Provenance of the material card; it feeds the physical-validation
        # status of the result and changes no computed value.
        fields.append(Section("Data Source", [
            Field("validation_status", "Validation status"),
            Field("material_lot_id", "Material lot"),
            Field("validation_report_path", "Test report"),
            Field("validated_rate_min_per_s", "Validated rate min (1/s)", minimum=0.0),
            Field("validated_rate_max_per_s", "Validated rate max (1/s)", minimum=0.0),
        ], collapsed=True))
    return fields


# -- mesh ---------------------------------------------------------------------

def mesh_layout(study: Study) -> list:
    items = ["Shell", "Tet"] if study.kind == "crash" else ["Tet10", "Tet"]
    if study.kind == "fea":
        items = ["Tet10", "Tet10T", "Tet", "Hex", "Hex20", "Shell", "Shell2", "Beam", "Beam2", "Truss"]
    volume = _is("mesh_type", "Tet10", "Tet10T", "Tet", "Hex", "Hex20")
    hex_mesh = _is("mesh_type", "Hex", "Hex20")
    shell_mesh = _is("mesh_type", "Shell", "Shell2")
    face_mesh = _not("mesh_type", "Beam", "Beam2", "Truss")
    return [
        Field("mesh_type", "Element type", options={"items": items, "labels": {
            "Tet": "Linear tetrahedron (Tet4 / C3D4)",
            "Tet10": "Quadratic tetrahedron (Tet10 / C3D10)",
            "Tet10T": "Modified quadratic tetrahedron (C3D10T)",
            "Hex": "Linear hexahedron (Hex8 / C3D8)",
            "Hex20": "Quadratic hexahedron (Hex20 / C3D20)",
            "Shell": "Linear shell (S3 / S4)",
            "Shell2": "Quadratic shell (S6 / S8)",
            "Beam": "Linear beam (B31)",
            "Beam2": "Quadratic beam (B32)",
            "Truss": "Truss (T3D2 / T3D3)",
        }}, tooltip=("Shell meshes a surface model as it is, a thin solid at its midsurface, or "
                     "uses an imported NPZ midsurface. Tet4 uses one-point tetrahedra with "
                     "averaged nodal pressure." if study.kind == "crash"
                     else "Solid (Tet4/Tet10/C3D10T/Hex8/Hex20), Shell (S3/S4/S6/S8), or Beam/Truss elements.")),
        *([Field("shell_elements", "Shell elements", shell_mesh, options={
            "labels": {"Quad-dominant": "Quad-dominant (recommended)",
                       "Triangles": "Triangles only"},
        }, tooltip=("Quad-dominant meshes give four-node shells (QEPH, with hourglass control) and "
                   "triangles only where the surface needs them. Four-node shells fold more "
                   "softly and accurately than three-node shells; keep triangles below about 5 %."
                   if study.kind == "crash" else "Quadrilateral regions use S4/S8. Triangles use S3/S6.")),
            Field("shell_surface", "Solid parts", shell_mesh, options={
                "labels": {"Automatic": "Automatic (midsurface if thin)",
                           "Midsurface": "Midsurface",
                           "Outer skin": "Outer skin (hollow shell)"},
            }, tooltip="Where a solid part gets its shells. Midsurface: one layer halfway through "
                       "a thin wall of constant thickness, with that wall thickness measured; "
                       "the usual model of sheet metal drawn as a solid. Outer skin: shells on "
                       "every face, a closed hollow shell. Automatic takes the midsurface when "
                       "the solid is a thin wall and the outer skin otherwise. Surface models "
                       "are meshed as they are.")]
          if study.kind in {"crash", "fea"} else []),
        Field("element_size", "Element size (mm)", minimum=0.0),
        *([Field("refinement_size", "Local face size (mm)", face_mesh, minimum=0.0, special_zero="Off",
                 tooltip="Target size on the selected CAD faces. Zero disables local refinement.")]
          if study.kind in {"fea", "shape_opt", "size_opt"} else []),
        Section("Sizing and Algorithm", [
            Field("curvature_elements", "Elements per circle", face_mesh, minimum=0, maximum=360,
                  special_zero="Off",
                  tooltip="Refines curved faces so that a full circle of the curvature carries at "
                          "least this many elements. 12 to 36 resolves fillets and holes; "
                          "Off sizes curved faces by the element size alone."),
            Field("min_element_size", "Minimum size (mm)", minimum=0.0, special_zero="None",
                  tooltip="Smallest element the curvature sizing may create. It must not exceed "
                          "the element size or any local face size."),
            *([Field("growth_rate", "Growth rate", face_mesh, minimum=0.0, maximum=5.0,
                     special_zero="Default",
                     tooltip="Size ratio between neighbouring elements in the transition from a "
                             "local face size to the element size, for example 1.2. Default "
                             "spreads the transition over two element sizes.")]
              if study.kind in {"fea", "shape_opt", "size_opt"} else []),
            Field("mesh_algorithm", "Volume mesher", volume, options={
                "labels": {"Delaunay": "Delaunay", "Frontal": "Frontal",
                           "HXT": "HXT (parallel Delaunay)"},
            }, tooltip="Gmsh 3-D algorithm. Delaunay is robust; Frontal often gives better shaped "
                       "elements; HXT is a fast parallel Delaunay for large parts."),
            *([
                Field("reduced_integration", "Reduced integration (R)", lambda b: hex_mesh(b) or shell_mesh(b)),
                Field("incompatible_modes", "Incompatible modes (C3D8I)", _is("mesh_type", "Hex")),
                Field("optimize_high_order", "Optimize high-order nodes", _is("mesh_type", "Tet10", "Tet10T", "Hex20", "Shell2")),
                Field("compound_parts", "Conformal compound mesh", volume),
                Field("sweep_layers", "Sweep layers (transfinite)", hex_mesh, minimum=0, special_zero="Auto"),
            ] if study.kind == "fea" else []),
        ], collapsed=True),
    ]


def shell_section_layout(*, for_crash=True) -> list:
    return [
        Field("shell_thickness", "Thickness (mm)", minimum=0.0, special_zero="From geometry",
              tooltip="Shell thickness. Zero takes the wall thickness measured when a thin "
                      "solid is meshed at its midsurface."),
        *([Field("shell_nip", "Through-thickness points", minimum=1, maximum=10,
                 tooltip="Integration points through the thickness (NIP).")] if for_crash else [
            Field("shell_offset", "Reference offset (-0.5..+0.5)"),
            Field("reduced_integration", "Reduced integration (S4R/S8R)"),
            Field("membrane", "Membrane only (M3D*)"),
        ]),
    ]


def beam_section_layout() -> list:
    prof = _is
    return [
        Field("profile", "Cross-section profile"),
        Field("width", "Width (mm)", prof("profile", "Rect", "Box", "I-Beam", "L-Section", "T-Section"), minimum=0.0),
        Field("height", "Height (mm)", prof("profile", "Rect", "Box", "I-Beam", "L-Section", "T-Section"), minimum=0.0),
        Field("radius", "Outer radius (mm)", prof("profile", "Circ", "Pipe"), minimum=0.0),
        Field("wall_thickness", "Wall thickness (mm)", prof("profile", "Pipe", "Box", "L-Section"), minimum=0.0),
        Field("web_thickness", "Web thickness (mm)", prof("profile", "I-Beam", "T-Section"), minimum=0.0),
        Field("flange_thickness", "Flange thickness (mm)", prof("profile", "I-Beam", "T-Section"), minimum=0.0),
        Field("area", "Area (mm²)", prof("profile", "General"), minimum=0.0),
        Field("i11", "I11 (mm⁴)", prof("profile", "General"), minimum=0.0),
        Field("i12", "I12 (mm⁴)", prof("profile", "General")),
        Field("i22", "I22 (mm⁴)", prof("profile", "General"), minimum=0.0),
        Field("j", "Torsional J (mm⁴)", prof("profile", "General"), minimum=0.0),
        Field("orientation", "Width direction", tooltip="Global reference axis projected onto the cross-section."),
        Field("reduced_integration", "Reduced integration (B31R/B32R)"),
    ]

# -- conditions -----------------------------------------------------------------

def support_layout(study: Study) -> list:
    from pylcss.cae.studies.conditions import (
        CRASH_SUPPORT_LABELS,
        CRASH_SUPPORT_TYPES,
        FEA_SUPPORT_TYPES,
        SUPPORT_LABELS,
        TOPOPT_SUPPORT_TYPES,
    )

    sectioned = study.kind == "fea" and study.mesh.get_property("mesh_type") in {"Shell", "Shell2", "Beam", "Beam2", "Truss"}
    if sectioned:
        items, labels = ["Fixed", "Pinned", "Displacement", "Symmetry X", "Symmetry Y", "Symmetry Z", "Fixed Temperature"], CRASH_SUPPORT_LABELS
    elif study.kind == "crash":
        items, labels = list(CRASH_SUPPORT_TYPES), CRASH_SUPPORT_LABELS
    else:
        items = list(FEA_SUPPORT_TYPES if study.kind in {"fea", "shape_opt", "size_opt"} else TOPOPT_SUPPORT_TYPES)
        labels = SUPPORT_LABELS
    displacement = _is("support_type", "Displacement")
    cylindrical = _is("support_type", "Cylindrical")
    elastic = _is("support_type", "Elastic Support")
    comp_only = _is("support_type", "Compression-Only")
    fixed_temp = _is("support_type", "Fixed Temperature")
    submodel = _is("support_type", "Submodel")
    fields: list = [Field("support_type", "Type",
                          options={"items": items, "labels": labels})]
    if study.kind in {"fea", "shape_opt", "size_opt"} and not sectioned:
        for name, label, tip in (
            ("radial", "Radial", "Hold the face at its radius: no growth or shrinkage of the bore or shaft."),
            ("axial", "Axial", "Hold the face against sliding along the cylinder axis."),
            ("tangential", "Tangential", "Hold the face against turning about the cylinder axis."),
        ):
            fields.append(Field(f"cylindrical_{name}_fixed", f"{label} fixed", cylindrical, tooltip=tip))
        fields.extend([
            Field("foundation_stiffness", "Foundation stiffness Kx / Kn (N/mm³)", elastic, minimum=0.0),
            Field("foundation_stiffness_y", "Stiffness Ky (0=normal only)", elastic, minimum=0.0, special_zero="Off"),
            Field("foundation_stiffness_z", "Stiffness Kz (0=normal only)", elastic, minimum=0.0, special_zero="Off"),
            Field("stiffness_mode", "Stiffness basis", elastic),
            Field("gap_spring_stiffness", "Gap stiffness (N/mm)", comp_only, minimum=0.0),
            Field("gap_clearance", "Initial clearance (mm)", comp_only, minimum=0.0),
            Field("temperature_c", "Fixed temperature (°C)", fixed_temp),
            Field("submodel_global_frd", "Global FRD file", submodel),
            Field("submodel_step", "Global step number", submodel, minimum=1),
        ])
    elif study.kind == "fea":
        fields.append(Field("temperature_c", "Fixed temperature (°C)", fixed_temp))
    for axis in "xyz":
        fields.append(Field(f"displacement_{axis}_enabled", f"Prescribe U{axis}", displacement))
        fields.append(Field(
            f"displacement_{axis}", f"Displacement {axis.upper()} (mm)",
            lambda block, a=axis: str(block.get_property("support_type")) == "Displacement"
            and bool(block.get_property(f"displacement_{a}_enabled")),
        ))
    if sectioned:
        for axis in "xyz":
            fields.append(Field(f"rotation_{axis}_enabled", f"Prescribe R{axis}", displacement))
            fields.append(Field(
                f"rotation_{axis}", f"Rotation {axis.upper()} (rad)",
                lambda block, a=axis: str(block.get_property("support_type")) == "Displacement"
                and bool(block.get_property(f"rotation_{a}_enabled")),
            ))
    if study.kind in {"fea", "shape_opt", "size_opt"}:
        frame_options = {"items": ["Global"]} if sectioned else {}
        fields.extend([
            Field("vector_frame", "Displacement frame", displacement, options=frame_options),
            *(Field(f"vector_angle_{axis}", f"Rotation {axis.upper()} (°)",
                     lambda block: displacement(block) and block.get_property("vector_frame") == "Rotated Cartesian",
                     tooltip="Apply rotations about fixed global axes in X, Y, Z order.")
              for axis in "xyz"),
            Section("Amplitude & Step", [
                Field("csys_name", "Coordinate system"),
                Field("amplitude_name", "Amplitude name"),
                Field("step_name", "Target step", _multi_step(study), tooltip=_TARGET_STEP_TIP),
            ], collapsed=True),
        ])
    return fields


def load_layout(study: Study) -> list:
    from pylcss.cae.studies.conditions import LOAD_TYPES

    by_components = lambda block: (  # noqa: E731
        str(block.get_property("load_type")) in {"Force", "Bearing Load"}
        and (str(block.get_property("load_type")) == "Bearing Load"
             or str(block.get_property("force_definition") or "Components") == "Components")
    )
    by_magnitude = lambda block: (  # noqa: E731
        str(block.get_property("load_type")) == "Force"
        and str(block.get_property("force_definition") or "Components") == "Magnitude and Direction"
    )
    rotation = _is("load_type", "Rotational Velocity")
    fea = study.kind in {"fea", "shape_opt", "size_opt"}
    items = list(LOAD_TYPES if fea else [t for t in LOAD_TYPES if t != "Rotational Velocity"])
    sectioned = study.kind == "fea" and study.mesh.get_property("mesh_type") in {"Shell", "Beam"}
    if sectioned:
        items = ["Force", "Moment", "Gravity"]
        if study.mesh.get_property("mesh_type") == "Shell":
            items.insert(1, "Pressure")
    gravity_note = (" In topology optimization it is the weight of the current design and "
                    "needs another load.") if study.kind == "topopt" else ""
    fields = [
        Field("load_type", "Load type", options={"items": items},
              tooltip="Force is distributed over the selection. Pressure acts normal to faces. "
                      "Bearing load represents a pin on a cylindrical face. Moment applies a "
                      "couple to selected faces. Gravity acts on every part."
                      + (" Rotational velocity spins the part about an axis." if fea else "")
                      + gravity_note),
    ]
    if fea:
        fields.append(Field("force_definition", "Define by", _is("load_type", "Force"),
                            tooltip="Components gives the force along X, Y and Z. Magnitude and "
                                    "Direction gives its size and an axis or the face normal."))
        fields.append(Field("force_magnitude", "Magnitude (N)", by_magnitude, minimum=0.0,
                            options={"quantity": "force"},
                            tooltip="Total force on the selection, shared among its entities."))
        fields.append(Field("force_direction", "Direction", by_magnitude,
                            tooltip="A global axis, or the average normal of the selected faces."))
    fields += [
        *(Field(f"force_{axis}", f"F{axis} (N)", by_components if fea else _is("load_type", "Force", "Bearing Load"),
                options={"quantity": "force"},
                tooltip=f"Force component along {axis.upper()} [N] in the selected frame: the total on the "
                        "selection, shared among its entities.")
          for axis in "xyz"),
        *(Field(f"moment_{axis}", f"M{axis} (N·mm)", _is("load_type", "Moment"),
                tooltip=f"Moment about {axis.upper()} in the selected frame, in N·mm.")
          for axis in "xyz" if study.kind in {"fea", "topopt", "shape_opt", "size_opt"}),
    ]
    if fea:
        def vector_load(block):
            return by_components(block) or block.get_property("load_type") == "Moment"

        fields.extend([
            Field("vector_frame", "Load frame", vector_load),
            *(Field(f"vector_angle_{axis}", f"Rotation {axis.upper()} (°)",
                     lambda block: vector_load(block) and block.get_property("vector_frame") == "Rotated Cartesian",
                     tooltip="Apply rotations about fixed global axes in X, Y, Z order.")
              for axis in "xyz"),
        ])
        fields.append(Field(
            "moment_behavior", "Behavior", _is("load_type", "Moment"),
            options={"items": ["Deformable"]} if sectioned else {},
            tooltip=("Distribute the moment over the selected shell or beam nodes." if sectioned else
                     "Deformable spreads the moment over the faces. Rigid ties the faces to a rigid body."),
        ))
    fields += [
        Field("pressure", "Pressure (MPa)", _is("load_type", "Pressure"), minimum=0.0,
              tooltip="Pressure magnitude [N/mm² = MPa]; Direction sets its sense."),
        Field("direction", "Direction", _is("load_type", "Pressure"),
              tooltip="Inward pushes on the faces (compression); Outward pulls them out (suction)."),
        Field("gravity_accel", "Acceleration (m/s²)", _is("load_type", "Gravity"), minimum=0.0,
              options={"scale": 1e-3},
              tooltip="Gravitational acceleration (standard gravity: 9.80665 m/s²). The solvers use mm/s²."),
        Field("gravity_direction", "Direction", _is("load_type", "Gravity"),
              options={"items": ["-Z", "+Z", "-Y", "+Y", "-X", "+X"]}),
    ]
    if fea:
        hydro = _is("load_type", "Hydrostatic Pressure")
        var_p = _is("load_type", "Variable Pressure")
        map_p = _is("load_type", "Mapped Pressure")
        edge_l = _is("load_type", "Shell Edge Load")
        body_f = _is("load_type", "Body Force")
        bolt_p = _is("load_type", "Bolt Pre-Tension")
        fields += [
            Field("rotational_speed_rpm", "Speed (rpm)", rotation, minimum=0.0,
                  tooltip="Rotational speed of the part about the axis. The part's mass turns it "
                          "into a centrifugal load that grows with the square of the speed."),
            Field("rotation_axis", "Axis", rotation, tooltip="Global axis the part spins about."),
            *(Field(f"rotation_origin_{axis}", f"Axis point {axis.upper()} (mm)", rotation,
                    tooltip="A point on the axis of rotation.")
              for axis in "xyz"),
            Field("fluid_density", "Fluid density (t/mm³)", hydro, minimum=0.0),
            Field("hydrostatic_direction", "Gravity direction", hydro),
            *(Field(f"zero_level_{axis}", f"Free surface {axis.upper()} (mm)", hydro) for axis in "xyz"),
            Field("pressure_expression", "Pressure p(x,y,z) (MPa)", var_p),
            Field("mapped_csv_path", "Mapped CSV file (x,y,z,p)", map_p),
            Field("mapped_power", "IDW interpolation power", map_p, minimum=0.5),
            *(Field(f"edge_load_{axis}", f"Edge traction {axis.upper()} (N/mm)", edge_l) for axis in "xyz"),
            *(Field(f"body_force_{axis}", f"Body force {axis.upper()} (N/mm³)", body_f) for axis in "xyz"),
            Field("pretension_force", "Pre-tension force (N)", bolt_p, minimum=0.0),
            *(Field(f"pretension_axis_{axis}", f"Bolt axis {axis.upper()}", bolt_p) for axis in "xyz"),
            Field("pretension_lock_step", "Lock on step #", bolt_p, minimum=2),
            Field("temperature_c", "Body temperature (°C)", _is("load_type", "Body Temperature")),
            Field("heat_flux_w_mm2", "Surface heat flux (mW/mm²)", _is("load_type", "Heat Flux")),
            Field("heat_power_w", "Total heat power (mW)", _is("load_type", "Concentrated Heat Flux")),
            Field("heat_generation_w_mm3", "Body heat generation (mW/mm³)", _is("load_type", "Body Heat Generation")),
            Field("film_coefficient", "Film coefficient h (mW/mm²·K)", _is("load_type", "Convection"), minimum=0.0),
            Field("sink_temperature_c", "Sink temperature (°C)", _is("load_type", "Convection")),
            Field("emissivity", "Emissivity ε", _is("load_type", "Radiation"), minimum=0.0, maximum=1.0),
            Field("ambient_temperature_c", "Ambient temperature (°C)", _is("load_type", "Radiation")),
            Section("Amplitude, Step & Harmonic", [
                Field("amplitude_name", "Amplitude name"),
                Field("csys_name", "Coordinate system"),
                Field("step_name", "Target step", _multi_step(study), tooltip=_TARGET_STEP_TIP),
                Field("phase_deg", "Harmonic phase (°)"),
            ], collapsed=True),
        ]
    return fields


def impact_layout() -> list:
    moving_body = _is("application_scope", "Moving body + fixed wall")
    pole = _is("impactor_shape", "Rigid pole")
    has_mass = _is(
        "application_scope",
        "Fixed specimen + moving impactor",
        "Moving body + fixed wall",
    )
    return [
        Field("application_scope", "Scenario", options={"labels": {
            "Fixed specimen + moving impactor": "Moving impactor",
            "Moving body + fixed wall": "Moving body",
            "Prescribed moving wall": "Prescribed wall motion",
        }}, tooltip="Moving impactor: a rigid wall with mass strikes the supported part. "
                    "Moving body: the part travels into a fixed rigid wall. "
                    "Prescribed wall motion: the wall moves at constant speed whatever the "
                    "resistance."),
        *(Field(f"velocity_{axis}", f"Velocity {axis.upper()} (m/s)", options={"quantity": "speed"},
                tooltip=f"Initial velocity along global {axis.upper()} [m/s = mm/ms].")
          for axis in "xyz"),
        Field("impactor_mass_kg", "Impactor or ballast mass (kg)", has_mass, minimum=0.0,
              tooltip="Moving impactor: rigid sled mass (0 = constant imposed wall velocity). "
                      "Moving body + fixed wall: optional rear ballast mass distributed on the trailing face."),
        Field("impactor_shape", "Impactor shape",
              tooltip="Flat wall: a rigid plane normal to the velocity. Rigid pole: a rigid cylinder "
                      "of unlimited length across the direction of travel, as in side-pole tests. "
                      "The pole is fixed for Moving body and moves at constant speed otherwise; "
                      "it has no mass."),
        Field("pole_diameter_mm", "Pole diameter (mm)", pole, minimum=0.0,
              tooltip="FMVSS 214 and Euro NCAP side-pole tests use 254 mm."),
        Field("pole_axis", "Pole axis", pole,
              tooltip="Global axis along the pole; it must run across the direction of travel. "
                      "The pole passes through the centroid of the selected impact face, "
                      "or of the part when no face is selected."),
        Section("Contact", [
            Field("wall_friction", "Wall friction", minimum=0.0),
            Field("wall_gap_mm", "Wall gap (mm)", minimum=0.0,
                  tooltip="Initial clearance between impact face and rigid wall (0 = automatic small gap)."),
            Field("node_tolerance", "Impact face selection tolerance (mm)",
                  lambda block: not moving_body(block), minimum=0.0,
                  tooltip="Distance used to match the selected impact face to mesh nodes."),
            Field("self_contact_enabled", "Self-contact"),
            Field("self_contact_friction", "Self-contact friction", _on("self_contact_enabled"), minimum=0.0),
        ]),
    ]


# -- solvers ------------------------------------------------------------------

def fea_solver_layout(study: Study) -> list:
    modal = _is("analysis_type", "Modal")
    modes_based = _is("analysis_type", "Modal", "Linear Buckling", "Modal Dynamic", "Steady-State Dynamics", "Complex Frequency")
    thermal_type = _is("analysis_type", "Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical")
    dyn_type = _is("analysis_type", "Dynamic")
    modal_dyn = _is("analysis_type", "Modal Dynamic", "Steady-State Dynamics")
    ssd = _is("analysis_type", "Steady-State Dynamics")
    comp_freq = _is("analysis_type", "Complex Frequency")
    submod = _is("analysis_type", "Submodel")
    wear = _is("analysis_type", "Slip Wear")

    def pair_types(block) -> set[str]:
        return {
            str(pair.get("type"))
            for pair in block.get_property("contact_pairs") or []
            if isinstance(pair, dict)
        }

    def contact(block):
        return block.get_property("assembly_connection") in {
            "Frictionless Contact", "Frictional Contact",
        } or bool(pair_types(block) & {"Frictionless", "Frictional"})

    def uses_increments(block):
        atype = str(block.get_property("analysis_type") or "Static Structural")
        if atype in {"Dynamic", "Modal Dynamic", "Heat Transfer", "Coupled Thermo-Mechanical", "Uncoupled Thermo-Mechanical", "Multi-Step"}:
            return True
        return not modal(block) and (study.fea_is_nonlinear() or (len(study.parts) > 1 and contact(block)))

    def manual_increments(block):
        return uses_increments(block) and block.get_property("step_controls") == "Manual"

    fields: list = [
        Field("analysis_type", "Analysis type"),
        Field("large_deflection", "Large deflection (NLGEOM)", lambda block: not modal(block),
              tooltip="Include geometric nonlinearity (NLGEOM). CalculiX also includes it "
                      "whenever a part material is plastic or hyperelastic."),
        Field("steady_state", "Steady state", thermal_type,
              tooltip="Uncheck for transient time-stepping thermal / thermo-mechanical analysis."),
        Field("num_modes", "Number of modes", modes_based, minimum=1, maximum=200,
              tooltip="Number of eigenmodes / buckling modes to extract."),
        Field("min_frequency_hz", "Range minimum (Hz)", modal, minimum=0.0, special_zero="None"),
        Field("max_frequency_hz", "Range maximum (Hz)", modal, minimum=0.0, special_zero="None"),
        Field("prestressed_modal", "Prestressed", modal,
              tooltip="Find modes about the statically prestressed state."),
        Field("dynamic_explicit", "Explicit central difference", dyn_type),
        Field("dynamic_alpha", "HHT-alpha damping", lambda b: dyn_type(b) and not bool(b.get_property("dynamic_explicit"))),
        Field("modal_damping_ratio", "Modal damping ratio ζ", modal_dyn, minimum=0.0, maximum=1.0),
        Field("rayleigh_alpha", "Rayleigh α (1/s)", modal_dyn, minimum=0.0),
        Field("rayleigh_beta", "Rayleigh β (s)", modal_dyn, minimum=0.0),
        Field("ssd_min_freq_hz", "Harmonic min freq (Hz)", ssd, minimum=0.0),
        Field("ssd_max_freq_hz", "Harmonic max freq (Hz)", ssd, minimum=0.0),
        Field("ssd_data_points", "Harmonic sweep points", ssd, minimum=2, maximum=500),
        Field("ssd_bias", "Frequency clustering bias", ssd, minimum=1.0),
        Field("coriolis", "Coriolis gyroscopic forces", comp_freq),
        Field("submodel_global_frd", "Global FRD path", submod),
        Field("submodel_step", "Global FRD step", submod, minimum=1),
        Field("slip_wear_cycles", "Wear cycles", wear, minimum=1, maximum=500,
              tooltip="Number of solves. After each one the contact surface is worn, and the next "
                      "solve starts from the worn geometry."),
        Field("slip_wear_coeff", "Archard wear coeff k", wear, minimum=0.0,
              tooltip="Dimensionless. The wear depth is k / H times the contact pressure integrated "
                      "over the sliding distance of the step."),
        Field("slip_wear_hardness", "Surface hardness H (MPa)", wear, minimum=0.0,
              tooltip="Hardness of the worn surface. Leave it at 1 to enter k as a specific wear rate in mm²/N."),
        Field("slip_wear_scale", "Wear depth scale", wear, minimum=0.0,
              tooltip="Load cycles that one wear cycle stands for: its wear depth is multiplied by this. "
                      "Too large a value makes the pressure jump from cycle to cycle."),
    ]
    fields.append(Section("Steps", [
        Field("analysis_steps", "Steps",
              tooltip="Steps solved in order. A support or load acts in the steps its Target "
                      "step names, or in every step when it names none.",
              options={"span": True, "editor": lambda block, commit: AnalysisStepTable(block, commit)}),
    ], visible=_is("analysis_type", "Multi-Step")))
    temperature_set = lambda block: bool(block.get_property("initial_temperature_enabled"))  # noqa: E731
    fields.append(Section("Initial Conditions", [
        Field("initial_temperature_enabled", "Initial temperature",
              tooltip="Start every node at this temperature. Temperature-dependent material "
                      "data are read at it, and thermal strain is measured from it; a Body "
                      "Temperature load then changes it."),
        Field("initial_temperature_c", "Temperature (°C)", temperature_set, minimum=-273.0),
    ], collapsed=True))
    fields.append(Section("Time & Load Increments", [
        Field("step_controls", "Increments"),
        Field("time_period", "Step time period (s)", uses_increments, minimum=0.0),
        Field("direct_increment", "Fixed (DIRECT) stepping", uses_increments),
        Field("initial_increment", "Initial increment", manual_increments, minimum=0.0),
        Field("min_increment", "Minimum increment", manual_increments, minimum=0.0),
        Field("max_increment", "Maximum increment", manual_increments, minimum=0.0),
        Field("max_increments", "Maximum number of increments", manual_increments, minimum=1),
    ], visible=uses_increments))
    fields.append(Section("CalculiX Solver & Controls", [
        Field("equation_solver", "Equation solver"),
        Field("output_format", "FRD output format"),
        Field("allow_partial_results", "Load partial results on non-convergence"),
        Field("controls_reset", "*CONTROLS, RESET"),
        Field("controls_time_inc", "*CONTROLS TIME INCREMENTATION"),
        Field("controls_field", "*CONTROLS FIELD"),
        Field("controls_contact", "*CONTROLS CONTACT"),
        Field("controls_line_search", "*CONTROLS LINE SEARCH"),
        Field("external_work_dir", "Working folder"),
        Field("external_timeout_s", "Timeout (s)", minimum=1.0),
    ], collapsed=True))
    return fields


def crash_filter_layout() -> list:
    """Channel filtering of a crash result: post-processing, set on the Results page."""
    hint = ("SAE J211 / ISO 6487 channel frequency class. A change processes the "
            "stored histories again without solving.")
    return [Section("Channel Filtering", [
        Field("force_cfc", "Force CFC", tooltip=f"Rigid-wall force. {hint}"),
        Field("acceleration_cfc", "Acceleration CFC", tooltip=f"Deceleration pulse. {hint}"),
    ])]


def crash_solver_layout(study: Study | None = None) -> list:
    mass_scaling = _on("enable_mass_scaling")
    welds = []
    if study is not None and len(study.parts) > 1:
        welds.append(Section("Spot Welds", [
            Field("spot_welds", "Welded part pairs", options={"span": True, "editor": lambda block, commit: SpotWeldTable(
                block, [part.name for part in study.parts], commit)}),
        ]))
    return welds + [
        Field("end_time", "End time (ms)", minimum=0.001,
              tooltip="Run until the impactor has stopped or rebounded; the Closing Speed "
                      "check in the results flags an event cut short."),
        Field("n_frames", "Result frames", minimum=1, maximum=10000),
        Field("history_samples", "History samples", minimum=2, maximum=1_000_000),
        Section("Time Step", [
            Field("time_step_scale", "Time-step safety factor", lambda block: not mass_scaling(block),
                  minimum=0.01, maximum=0.9),
            Field("enable_mass_scaling", "Mass scaling"),
            Field("mass_scaling_target_dt", "Target time step (ms)", mass_scaling, minimum=0.0,
                  tooltip="Mass is added to nodes whose stable time step is below this target "
                          "(Radioss /DT/NODA/CST). Check the added-mass ratio in the results; "
                          "about 1 % of the model mass is the usual limit."),
        ]),
        Section("OpenCourant", [
            Field("external_work_dir", "Run output folder",
                  tooltip="Each run writes its input and results to a new subfolder."),
            Field("external_timeout_s", "Timeout (s)", minimum=1.0),
        ]),
    ]


def shape_opt_solver_layout(study: Study) -> list:
    """Objective and limits, trials, morphing rules, and the analysis run for each trial.

    The search uses SciPy's derivative-free constrained optimizer (COBYLA), as every
    trial is a full FE analysis. Connections between parts have their own outline item.
    """
    return [
        Section("Objective and Limits", [
            Field("objective", "Objective",
                  tooltip="Quantity minimized while satisfying every active constraint."),
            Field("stress_limit_mpa", "von Mises limit (MPa)", minimum=0.0, special_zero="Off",
                  tooltip="Upper stress limit (e.g. 170 MPa). Zero disables the stress constraint."),
            Field("stress_design_margin_pct", "Design margin below the limit (%)", minimum=0.0, maximum=50.0,
                  special_zero="Off",
                  visible=lambda b: float(b.get_property("stress_limit_mpa") or 0.0) > 0.0,
                  tooltip="The optimizer aims this far below the limit. An exported design analysed on a "
                          "new mesh typically reads a few percent higher at the peak, and STEP "
                          "verification checks the limit itself."),
            Field("stress_metric", "Stress metric",
                  visible=lambda b: float(b.get_property("stress_limit_mpa") or 0.0) > 0.0
                  or str(b.get_property("objective")) == "Minimize Peak Stress",
                  options={"labels": {"Peak Nodal": "Maximum nodal von Mises",
                                      "P99.5 (Robust)": "von Mises exceeded in 0.5 % of the volume",
                                      "P99 (Robust)": "von Mises exceeded in 1 % of the volume"}},
                  tooltip="Percentile metrics are weighted by element volume, so they do not depend "
                          "on local mesh density. The maximum is always reported separately."),
            Field("displacement_limit_mm", "Max displacement (mm)", minimum=0.0, special_zero="Off",
                  tooltip="Upper displacement limit in mm. Zero disables the displacement constraint."),
            Field("mass_limit_kg", "Max mass (kg)", minimum=0.0, special_zero="Off",
                  tooltip="Upper total mass limit in kg. Zero disables the mass constraint."),
        ]),
        Section("Trials", [
            Field("budget", "Trials", minimum=2, maximum=500,
                  tooltip="FE analyses beyond the baseline. Plan on at least 4 per variable "
                          "(e.g. 16 for 4 variables) and more when several constraints compete."),
            Field("stall_limit", "Stop after trials without improvement", minimum=0, maximum=500,
                  special_zero="Off",
                  tooltip="End the run early when the best design has not improved for this many trials."),
        ]),
        Section("Morphing", [
            Field("freeze_supports", "Keep support faces fixed during morphing",
                  tooltip="Hold the selected support mesh nodes in place during mesh morphing. "
                          "Cylindrical, frictionless and elastic supports are always held. "
                          "For CAD dimensions, review the support scope on the rebuilt geometry."),
            Field("freeze_loads", "Keep load faces fixed during morphing",
                  tooltip="Hold the selected load mesh nodes in place during mesh morphing. "
                          "For CAD dimensions, review the load scope on the rebuilt geometry."),
            Field("symmetry_plane", "Symmetry plane",
                  tooltip="Keep nodes on the part midplane fixed normal to this axis."),
            Field("mesh_quality_min_jacobian", "Minimum element mean ratio", minimum=0.001, maximum=0.5,
                  tooltip="Reject morphed elements below this shape-quality limit (1 = regular "
                          "tetrahedron). Below about 0.1 stresses lose accuracy. Positive Tet10 "
                          "Jacobians are checked separately."),
        ], collapsed=True),
        Section("Analysis and Solver", [
            Field("large_deflection", "Large deflection",
                  tooltip="Include geometric nonlinearity (NLGEOM) in every trial."),
            Field("external_work_dir", "Working folder"),
            Field("external_timeout_s", "Timeout (s)", minimum=1.0),
        ], collapsed=True),
    ]


def connections_layout(study: Study) -> list:
    """How the parts of an assembly are joined: automatic interfaces and pair overrides."""

    def pair_types(block) -> set[str]:
        return {
            str(pair.get("type"))
            for pair in block.get_property("contact_pairs") or []
            if isinstance(pair, dict)
        }

    def contact(block):
        return block.get_property("assembly_connection") in {
            "Frictionless Contact", "Frictional Contact",
        } or bool(pair_types(block) & {"Frictionless", "Frictional"})

    def connected(block):
        return (
            block.get_property("assembly_connection") != "None (Disconnected)"
            or bool(pair_types(block) - {"None"})
        )

    def law(*names):
        return lambda block: contact(block) and block.get_property("contact_surface_behavior") in names

    def thermal(block):
        procedures = getattr(block, "procedures", None)
        return contact(block) and callable(procedures) and bool(procedures() & THERMAL_PROCEDURES)

    return [
        Field("assembly_connection", "Connection type",
              tooltip="How touching parts are joined where no pair override applies."),
        Field("connection_tolerance_mm", "Search tolerance (mm)", connected,
              minimum=0.0, tooltip="Maximum gap used to search for automatic interfaces."),
        Field("contact_friction", "Friction coefficient",
              lambda block: block.get_property("assembly_connection") == "Frictional Contact",
              minimum=0.0),
        Field("contact_stiffness", "Contact stiffness (N/mm³)", law("Linear", "Tied"), minimum=0.0,
              special_zero="Automatic"),
        Section("Advanced Contact Settings", [
            Field("contact_formulation", "Formulation", contact),
            Field("contact_surface_behavior", "Pressure-overclosure law", contact),
            Field("contact_exponential_c0", "Clearance c0 (mm)", law("Exponential"), minimum=0.0),
            Field("contact_exponential_p0", "Contact pressure p0 (MPa)", law("Exponential"), minimum=0.0),
            Field("contact_pressure_table", "Pressure, overclosure table (MPa, mm)", law("Tabular")),
            Field("contact_small_sliding", "Small sliding",
                  lambda block: contact(block) and block.get_property("contact_formulation") == "Node-to-Surface"),
            Field("contact_adjust", "Initial gap adjust (mm)", contact, minimum=0.0, special_zero="Off"),
            Field("contact_gap_conductance", "Thermal gap conductance (mW/mm²·K)", thermal, minimum=0.0, special_zero="Off"),
            Field("self_contact", "Self-contact", contact),
        ], visible=contact, collapsed=True),
        Field("contact_pairs", "Pair overrides",
              options={"span": True, "editor": lambda block, commit: ContactPairTable(
                  block, [part.name for part in study.parts], commit,
                  selection_sets=study.selection_sets)}),
    ]
