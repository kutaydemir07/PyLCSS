# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Which settings each study item shows, with labels, units and visibility rules."""

from __future__ import annotations

from pylcss.cae.studies.geometry import GEOMETRY_SOURCES, MESH_SOURCES
from pylcss.cae.studies.model import Study

from .forms import Field, Section

CAD_FILE_FILTER = "CAD Files (*.step *.stp *.iges *.igs *.brep *.brp);;All Files (*)"
MESH_FILE_FILTER = "Mesh Files (*.stl *.obj *.3mf *.ply);;All Files (*)"
NPZ_FILE_FILTER = "Shell Mesh (*.npz);;All Files (*)"
FREECAD_FILE_FILTER = "FreeCAD Documents (*.FCStd *.fcstd);;All Files (*)"
EXECUTABLE_FILTER = "Programs (*.exe);;All Files (*)"


def _is(name: str, *values: str):
    return lambda block: str(block.get_property(name)) in values


def _not(name: str, *values: str):
    return lambda block: str(block.get_property(name)) not in values


def _on(name: str):
    return lambda block: bool(block.get_property(name))


# -- geometry -----------------------------------------------------------------

def geometry_layout(study: Study | None = None) -> list:
    source = _is
    source_options: dict = {}
    if study is not None and study.kind in {"fea", "topopt"}:
        source_options = {
            "items": [item for item in GEOMETRY_SOURCES if item not in MESH_SOURCES]
        }
    return [
        Field("source", "Source", options=source_options),
        Field("length_x", "Length X (mm)", source("source", "Box"), minimum=0.0),
        Field("width_y", "Width Y (mm)", source("source", "Box"), minimum=0.0),
        Field("height_z", "Height Z (mm)", source("source", "Box"), minimum=0.0),
        Field("diameter", "Diameter (mm)", source("source", "Cylinder"), minimum=0.0),
        Field("length", "Length (mm)", source("source", "Cylinder"), minimum=0.0),
        Field("axis", "Axis", source("source", "Cylinder")),
        Field("centered", "Center on origin", source("source", "Box", "Cylinder")),
        Field("code", "Script", source("source", "CadQuery Script"),
              tooltip="CadQuery script. Assign the solid to `result`; every parameter below is a variable."),
        Field("filepath", "CAD file", source("source", "CAD File"), file_filter=CAD_FILE_FILTER),
        Field("filepath", "Mesh file", source("source", "Mesh File"), file_filter=MESH_FILE_FILTER),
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

def _plastic_analysis(study: Study) -> bool:
    """Whether the study solves the bilinear plastic law (yield + hardening)."""
    if study.kind == "crash":
        return True
    if study.kind != "fea":
        return False
    return str(study.solver.get_property("analysis_type")) == "Nonlinear (Plastic)"


def material_layout(study: Study) -> list:
    crash = study.kind == "crash"
    fields: list = [
        Field("preset", "Material"),
        Field("youngs_modulus", "Young's modulus (MPa)", minimum=0.0),
        Field("poissons_ratio", "Poisson's ratio"),
        Field("density", "Density (t/mm³)", minimum=0.0,
              options={"quantity": "density"},
              tooltip="Mass density in tonne/mm³ (steel: 7.85e-9 = 7850 kg/m³)."),
    ]
    if study.kind in {"fea", "topopt", "crash"}:
        fields.append(Field(
            "yield_strength", "Yield strength (MPa)", minimum=0.0, special_zero="Not set",
            tooltip="The stress limit for stress-constrained topology optimization and the basis "
                    "of the yield safety factor in FEA verification. Nonlinear (Plastic) "
                    "FEA and impact studies use it as the bilinear yield point.",
        ))
        fields.append(Field(
            "tangent_modulus", "Tangent modulus (MPa)", minimum=0.0,
            visible=lambda block: float(block.get_property("yield_strength") or 0.0) > 0.0
            and _plastic_analysis(study),
            tooltip="Post-yield hardening slope of the bilinear law (Nonlinear (Plastic) FEA "
                    "and impact studies).",
        ))
    if crash:
        has_yield = lambda block: float(block.get_property("yield_strength") or 0.0) > 0.0
        fields.append(Section("Impact Behaviour", [
            Field("enable_fracture", "Delete failed elements", has_yield,
                  tooltip="Erode elements when equivalent plastic strain exceeds Failure strain."),
            Field("failure_strain", "Failure strain",
                  lambda block: has_yield(block) and bool(block.get_property("enable_fracture")),
                  minimum=0.0),
            Field("strain_rate_sensitive", "Strain-rate sensitive", has_yield,
                  tooltip="Enable Cowper-Symonds rate hardening (ignored on elastic or 8-point *MAT_024 curves)."),
            Field("strain_rate_c", "Cowper-Symonds C (1/s)",
                  lambda block: has_yield(block) and bool(block.get_property("strain_rate_sensitive")),
                  minimum=0.0,
                  tooltip="Reference strain rate in 1/s (automatically scaled to 1/ms in the OpenCourant deck)."),
            Field("strain_rate_p", "Cowper-Symonds p",
                  lambda block: has_yield(block) and bool(block.get_property("strain_rate_sensitive")),
                  minimum=0.0),
        ]))
        fields.append(Section("Material Validation", [
            Field("validation_status", "Status"),
            Field("material_lot_id", "Material lot"),
            Field("validation_report_path", "Test report"),
            Field("validated_rate_min_per_s", "Validated rate min (1/s)", minimum=0.0),
            Field("validated_rate_max_per_s", "Validated rate max (1/s)", minimum=0.0),
        ]))
    return fields


# -- mesh ---------------------------------------------------------------------

def mesh_layout(study: Study) -> list:
    items = ["Shell", "Tet"] if study.kind == "crash" else ["Tet10", "Tet"]
    return [
        Field("mesh_type", "Element type", options={"items": items, "labels": {
            "Tet": "Linear tetrahedron (Tet4)", "Tet10": "Quadratic tetrahedron (Tet10)",
        }}, tooltip=("Shell uses the exterior CAD surface or an imported NPZ midsurface. "
                     "Tet4 uses four nodes per solid element." if study.kind == "crash"
                     else "Tet4 and Tet10 use four and ten nodes per element, respectively.")),
        Field("element_size", "Element size (mm)", minimum=0.0),
        *([Field("refinement_size", "Local face size (mm)", minimum=0.0,
                 tooltip="Target size on the selected CAD faces. Zero disables local refinement.")]
          if study.kind == "fea" else []),
        Field("shell_thickness", "Shell thickness (mm)", _is("mesh_type", "Shell"), minimum=0.01),
        Field("shell_nip", "Through-thickness points", _is("mesh_type", "Shell"), minimum=1, maximum=10),
    ]


# -- conditions -----------------------------------------------------------------

def support_layout(study: Study) -> list:
    items = None
    if study.kind in {"topopt", "crash"}:
        from pylcss.cae.studies.conditions import SUPPORT_DOFS

        items = list(SUPPORT_DOFS)
    displacement = _is("support_type", "Displacement")
    fields: list = [Field("support_type", "Constraint", options={"items": items} if items else {})]
    if study.kind == "fea":
        fields.append(Field("cylindrical_axial_fixed", "Restrain axial translation",
                            _is("support_type", "Cylindrical"),
                            tooltip="Radial translation is restrained. Enable this to also restrain translation along the cylinder axis."))
    for axis in "xyz":
        fields.append(Field(f"displacement_{axis}_enabled", f"Prescribe {axis.upper()}", displacement))
        fields.append(Field(
            f"displacement_{axis}", f"Displacement {axis.upper()} (mm)",
            lambda block, a=axis: str(block.get_property("support_type")) == "Displacement"
            and bool(block.get_property(f"displacement_{a}_enabled")),
        ))
    return fields


def load_layout(study: Study) -> list:
    items = ["Force", "Pressure", "Bearing Load"] if study.kind == "topopt" else None
    force = _is("load_type", "Force", "Bearing Load")
    return [
        Field("load_type", "Load type", options={"items": items} if items else {},
              tooltip="Force is distributed over the selection. Pressure acts normal to faces. "
                      "Bearing load represents a pin on a cylindrical face. Moment applies a "
                      "couple to selected faces. Gravity acts on every part."),
        *(Field(f"force_{axis}", f"F{axis} (N)", force, options={"quantity": "force"},
                tooltip=f"Force component along global {axis.upper()} [N]: the total on the "
                        "selection, shared among its entities.")
          for axis in "xyz"),
        *(Field(f"moment_{axis}", f"M{axis} (N·mm)", _is("load_type", "Moment"),
                tooltip=f"Moment about global {axis.upper()} in N·mm.")
          for axis in "xyz" if study.kind == "fea"),
        Field("pressure", "Pressure (MPa)", _is("load_type", "Pressure"), minimum=0.0,
              tooltip="Pressure magnitude [N/mm² = MPa]; Direction sets its sense."),
        Field("direction", "Direction", _is("load_type", "Pressure"),
              tooltip="Inward pushes on the faces (compression); Outward pulls them out (suction)."),
        Field("gravity_accel", "Acceleration (mm/s²)", _is("load_type", "Gravity"), minimum=0.0,
              options={"quantity": "accel"},
              tooltip="Gravitational acceleration in mm/s² (standard gravity: 9810 mm/s² = 9.81 m/s²)."),
        Field("gravity_direction", "Direction", _is("load_type", "Gravity"),
              options={"items": ["-Z", "+Z", "-Y", "+Y", "-X", "+X"]}),
    ]


def impact_layout() -> list:
    moving_body = _is("application_scope", "Moving body + fixed wall")
    has_mass = _is(
        "application_scope",
        "Fixed specimen + moving impactor",
        "Moving body + fixed wall",
    )
    return [
        Field("application_scope", "Scenario"),
        *(Field(f"velocity_{axis}", f"Velocity {axis.upper()} (m/s)", options={"quantity": "speed"},
                tooltip=f"Initial velocity along global {axis.upper()} [m/s = mm/ms].")
          for axis in "xyz"),
        Field("impactor_mass_kg", "Impactor or ballast mass (kg)", has_mass, minimum=0.0,
              tooltip="Moving impactor: rigid sled mass (0 = constant imposed wall velocity). "
                      "Moving body + fixed wall: optional rear ballast mass distributed on the trailing face."),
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
    contact = _is("assembly_connection", "Frictionless Contact", "Frictional Contact")

    def uses_increments(block):
        return (not modal(block) and (block.get_property("analysis_type") != "Linear"
                or (len(study.parts) > 1 and contact(block))))
    # What the result shows (field, mode, deformation scale) is chosen on the
    # Results page and the viewer toolbar, next to the result itself.
    fields: list = [
        Field("analysis_type", "Analysis type", options={"labels": {"Linear": "Linear Static"}}),
        Field("num_modes", "Number of modes", modal, minimum=1, maximum=200,
              tooltip="How many natural frequencies and mode shapes to extract, lowest first."),
    ]
    if len(study.parts) > 1:
        fields.append(Section("Assembly connections", [
            Field("assembly_connection", "Connection type", _not("analysis_type", "Modal")),
            Field("connection_tolerance_mm", "Search tolerance (mm)",
                  lambda block: not modal(block) and block.get_property("assembly_connection") != "None (Disconnected)",
                  minimum=0.0, tooltip="Maximum gap used to search for automatic interfaces."),
            Field("contact_friction", "Friction coefficient",
                  lambda block: not modal(block) and block.get_property("assembly_connection") == "Frictional Contact",
                  minimum=0.0),
            Field("contact_stiffness", "Contact stiffness (N/mm³)",
                  lambda block: not modal(block) and contact(block), minimum=0.0, special_zero="Automatic"),
        ]))
    fields.append(Section("Load increments", [
        Field("initial_increment", "Initial increment", uses_increments, minimum=0.0, maximum=1.0),
        Field("min_increment", "Minimum increment", uses_increments, minimum=0.0, maximum=1.0),
        Field("max_increment", "Maximum increment", uses_increments, minimum=0.0, maximum=1.0),
        Field("max_increments", "Maximum number of increments", uses_increments, minimum=1),
    ], visible=uses_increments))
    fields.append(Section("CalculiX", [
        Field("external_solver_path", "CalculiX program", file_filter=EXECUTABLE_FILTER),
        Field("external_work_dir", "Working folder"),
        Field("external_timeout_s", "Timeout (s)", minimum=1.0),
        Field("deck_only", "Write input deck only"),
    ]))
    return fields


def crash_solver_layout() -> list:
    mass_scaling = _on("enable_mass_scaling")
    return [
        Field("end_time", "End time (ms)", minimum=0.001),
        Field("n_frames", "Result frames", minimum=1, maximum=10000),
        Field("history_samples", "History samples", minimum=2, maximum=1_000_000),
        Section("CFC filtering", [
            Field("acceleration_cfc", "Acceleration CFC"),
            Field("force_cfc", "Force CFC"),
        ]),
        Section("Time Step", [
            Field("time_step_scale", "Time-step safety factor", lambda block: not mass_scaling(block),
                  minimum=0.01, maximum=0.9),
            Field("enable_mass_scaling", "Mass scaling"),
            Field("mass_scaling_target_dt", "Target time step (ms)", mass_scaling,
                  minimum=0.0, special_zero="End time ÷ target step count",
                  tooltip="Mass scaling maintains this target by adding mass. A blank entry uses the end time divided by the target step count."),
            Field("time_steps", "Target step count",
                  lambda block: mass_scaling(block) and not block.get_property("mass_scaling_target_dt"),
                  minimum=1, maximum=100_000_000),
        ]),
        Section("OpenCourant", [
            Field("opencourant_starter_path", "Starter program", file_filter=EXECUTABLE_FILTER),
            Field("opencourant_engine_path", "Engine program", file_filter=EXECUTABLE_FILTER),
            Field("external_work_dir", "Run output folder",
                  tooltip="Each run writes its input and results to a new subfolder."),
            Field("external_timeout_s", "Timeout (s)", minimum=1.0),
            Field("deck_only", "Write input deck only"),
        ]),
    ]
