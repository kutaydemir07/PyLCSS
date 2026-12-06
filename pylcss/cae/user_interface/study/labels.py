# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Display labels, tooltips and the panel style of study settings."""

PROPERTY_LABELS = {'topology_minimum_solid_size_mm': 'Target Minimum Member Size (mm)',
 'topology_objective_tolerance': 'Objective Change Tolerance',
 'topology_overlap_tolerance': 'Minimum Topology Overlap',
 'length_x': 'Length (mm)',
 'width_y': 'Width (mm)',
 'height_z': 'Height (mm)',
 'length': 'Length (mm)',
 'width': 'Width (mm)',
 'height': 'Height (mm)',
 'diameter': 'Diameter (mm)',
 'outer_diameter': 'Outer Diameter (mm)',
 'wall_thickness': 'Wall Thickness (mm)',
 'centered': 'Center on Origin',
 'axis': 'Axis',
 'operation': 'Operation',
 'edge_selection': 'Edges',
 'radius': 'Radius (mm)',
 'count': 'Instance Count',
 'spacing': 'Spacing (mm)',
 'fuse': 'Fuse Instances',
 'translate_x': 'Move X (mm)',
 'translate_y': 'Move Y (mm)',
 'translate_z': 'Move Z (mm)',
 'rotate_x': 'Rotate X (deg)',
 'rotate_y': 'Rotate Y (deg)',
 'rotate_z': 'Rotate Z (deg)',
 'exposed_name': 'Exposed Parameter Name',
 'variable_name': 'Parameter Name',
 'value_input': 'Value',
 'filepath': 'Source File',
 'fcstd_filename': 'FreeCAD File',
 'cad_export_filename': 'File Name',
 'cad_export_format': 'Export As',
 'cad_reconstruction_method': 'CAD Recovery Method',
 'element_size': 'Element Size (mm)',
 'refinement_size': 'Local Element Size (mm)',
 'shell_thickness': 'Shell Thickness (mm)',
 'shell_nip': 'Through-Thickness Points',
 'mesh_type': 'Element Formulation',
 'analysis_type': 'Analysis Type',
 'assembly_connection': 'Assembly Interfaces',
 'connection_tolerance_mm': 'Bond Tolerance (mm)',
 'component_name': 'Component Name',
 'visualization': 'Result Display',
 'deformation_scale': 'Deformation Scale',
 'external_solver_path': 'CalculiX Application',
 'application_scope': 'Scenario Type',
 'velocity_x': 'Velocity X (mm/ms)',
 'velocity_y': 'Velocity Y (mm/ms)',
 'velocity_z': 'Velocity Z (mm/ms)',
 'node_tolerance': 'Surface Tolerance (mm)',
 'wall_friction': 'Wall Friction',
 'wall_gap_mm': 'Wall Gap (mm)',
 'impactor_mass_kg': 'Impactor Mass (kg)',
 'self_contact_enabled': 'Enable Self-Contact',
 'self_contact_friction': 'Self-Contact Friction',
 'end_time': 'End Time (ms)',
 'time_steps': 'Mass-Scaling Steps',
 'n_frames': 'Result Frames',
 'disp_scale': 'Deformation Scale',
 'stress_scale_to_mpa': 'Native Stress to MPa',
 'enable_mass_scaling': 'Mass Scaling',
 'external_timeout_s': 'Solver Timeout (s)',
 'opencourant_starter_path': 'Starter Path',
 'opencourant_engine_path': 'Engine Path',
 'external_work_dir': 'Work Directory',
 'deck_only': 'Deck Only',
 'youngs_modulus': "Young's Modulus (MPa)",
 'poissons_ratio': "Poisson's Ratio",
 'density': 'Density (t/mm³)',
 'yield_strength': 'Yield Strength (MPa)',
 'tangent_modulus': 'Tangent Modulus (MPa)',
 'failure_strain': 'Failure Strain',
 'strain_rate_sensitive': 'Strain-Rate Sensitive',
 'geometry_source': 'Source',
 'element_order': 'Order',
 'close_holes': 'Cap Open Boundaries',
 'max_surface_faces': 'Surface Triangle Limit',
 'fuse_parts': 'Boolean Union Bodies',
 'force_x': 'Force X (N)',
 'force_y': 'Force Y (N)',
 'force_z': 'Force Z (N)',
 'gravity_accel': 'Gravity Acceleration (mm/s²)',
 'gravity_direction': 'Gravity Direction',
 'pressure': 'Pressure (MPa)',
 'displacement_x': 'Prescribed Displacement X (mm)',
 'displacement_y': 'Prescribed Displacement Y (mm)',
 'displacement_z': 'Prescribed Displacement Z (mm)',
 'displacement_x_enabled': 'Prescribe X',
 'displacement_y_enabled': 'Prescribe Y',
 'displacement_z_enabled': 'Prescribe Z',
 'center_x': 'Hole Center X (mm)',
 'center_y': 'Hole Center Y (mm)',
 'center_z': 'Hole Center Z (mm)',
 'near_x': 'Near Point X (mm)',
 'near_y': 'Near Point Y (mm)',
 'near_z': 'Near Point Z (mm)',
 'box_min_x': 'Box Min X (mm)',
 'box_max_x': 'Box Max X (mm)',
 'box_min_y': 'Box Min Y (mm)',
 'box_max_y': 'Box Max Y (mm)',
 'box_min_z': 'Box Min Z (mm)',
 'box_max_z': 'Box Max Z (mm)',
 'contact_stiffness': 'Contact Stiffness (N/mm)',
 'contact_thickness': 'Contact Thickness (mm)',
 'entity_type': 'Entity Type',
 'selector_type': 'Selection Rule',
 'range_expr': 'Coordinate Range',
 'face_index': 'Face Index',
 'condition': 'Coordinate Condition',
 'tag': 'Selection Name',
 'selection_label': 'Selection Name',
 'expression': 'Expression',
 'weight': 'Load-Case Weight',
 'relative_stiffness': 'Joint Stiffness (relative)',
 'acceleration_cfc': 'Acceleration Filter (CFC)',
 'force_cfc': 'Force Filter (CFC)',
 'history_samples': 'Time-History Samples',
 'smoothing': 'Smoothing Passes',
 'nelx': 'Voxel Grid Cells X',
 'nely': 'Voxel Grid Cells Y',
 'nelz': 'Voxel Grid Cells Z',
 'volfrac': 'Target Volume Fraction',
 'penal': 'Density Penalty (SIMP p)',
 'E0': "Solid Young's Modulus (MPa)",
 'Emin': "Void Young's Modulus (MPa)",
 'nu': "Poisson's Ratio",
 'tol': 'Convergence Tolerance',
 'max_iter': 'Maximum Iterations',
 'density_cutoff': 'Solid/Void Cutoff Density',
 'yield_stress': 'Allowable Stress (MPa)',
 'load_pnorm_p': 'Load-Case Aggregation (p-norm)',
 'convergence_patience': 'Convergence Patience (iterations)',
 'validation_displacement_limit_mm': 'Displacement Limit (mm)',
 'validation_yield_safety_factor': 'Required Yield Safety Factor',
 'optimization_type': 'Optimization Type',
 'lattice_type': 'Lattice Type',
 'lattice_min_density': 'Minimum Relative Cell Density',
 'lattice_max_density': 'Solid Transition Threshold'}

PROPERTY_TOOLTIPS = {'topology_minimum_solid_size_mm': 'Length scale for the density filter. The solver uses at '
                                   'least three voxel edges and sets the filter radius to half that length. '
                                   'Check member thickness on the recovered geometry.',
 'topology_objective_tolerance': 'Maximum relative objective change between the final comparison '
                                 'grids. 0.05 means 5%; this is an application criterion, not a '
                                 'paper guarantee.',
 'topology_overlap_tolerance': 'Minimum Jaccard overlap of thresholded topologies between '
                               'comparison grids. 0.9 means 90% overlap.',
 'topology_convergence_levels': 'Number of grid levels.',
 'infill_skin_mode': 'Add a solid inward shell around the lattice. Automatic chooses a thickness '
                     'based on cell size and grid spacing.',
 'infill_allow_pitch_coarsening': 'Allow larger cells if the selected grid resolution cannot '
                                  'resolve the requested size within its sample budget.',
 'analysis_type': 'Linear           — fastest, valid for small deflections and elastic only.\n'
                  'Nonlinear (Geometric) — large rotations / deflections (NLGEOM).\n'
                  'Nonlinear (Plastic)   — plastic yielding too (requires yield_strength on '
                  'Material).',
 'visualization': 'Field used to colour the result mesh in the 3-D viewer.',
 'deformation_scale': "Multiplier on the displayed displacement (visual only). 'Auto' scales so "
                      'the peak motion is ~5 % of the bounding box.',
 'disp_scale': 'Multiplier on the displayed displacement (visual only).',
 'n_frames': 'Number of animation frames recorded for playback.',
 'end_time': 'Simulation duration. For impact: milliseconds.',
 'time_steps': 'Impact only: when mass scaling is enabled, the OpenCourant target\n'
               'time step is end_time / time_steps.  Higher = less added mass but\n'
               'a slower run; lower = faster but more artificial inertia.',
 'enable_mass_scaling': 'Hold the explicit time step at end_time / time_steps by adding mass to\n'
                        'nodes whose CFL bound is below that value (Courant /DT/NODA/CST).\n'
                        "Prevents the 'estimated remaining time' from drifting upward during\n"
                        'the run.  Slight artificial inertia is added — turn off for inertia-\n'
                        'sensitive impact studies.',
 'deck_only': 'Write the solver deck (.inp for CalculiX / .k+.rad for OpenCourant)\n'
              'but do NOT launch the solver — useful for inspecting the deck.',
 'external_solver_path': 'Override the auto-discovered CalculiX ccx binary path.',
 'external_work_dir': 'Solver working directory.  Empty = a temp dir is created per run.',
 'external_timeout_s': 'Wall-clock timeout for the external solver run (seconds).',
 'assembly_connection': 'Automatic Bonded searches component pairs whose bounding boxes are within '
                        'the specified tolerance and writes CalculiX tie constraints. Every '
                        'detected interface must be reviewed; this is not frictional contact.',
 'connection_tolerance_mm': 'Largest gap allowed for bonded interfaces.',
 'component_name': 'Name used in solver output.',
 'opencourant_starter_path': 'Override the auto-discovered OpenCourant starter binary.',
 'opencourant_engine_path': 'Override the auto-discovered OpenCourant engine binary.',
 'stress_scale_to_mpa': "Multiplier from anim_to_vtk's native deck stress unit to MPa. Use 1e6 for "
                        'tonne-mm-ms decks, 1000 for kg-mm-ms, or 1 when the converted stress is '
                        'already MPa.',
 'preset': "Pick a material from the built-in database, or 'Custom' to set fields manually.",
 'youngs_modulus': "Young's modulus E (MPa in the standard mm/t/s unit system).",
 'poissons_ratio': "Poisson's ratio ν (typical 0.27–0.34 for metals).",
 'density': 'Mass density ρ (tonne/mm³ — 7.85e-9 for steel).',
 'yield_strength': 'Initial yield stress (MPa). Linear studies use it as an allowable; the plastic '
                   'law is active only when Analysis Type is Nonlinear (Plastic).',
 'tangent_modulus': 'Bilinear hardening slope after yield (MPa).  Set to 0 for perfectly plastic.',
 'failure_strain': 'Equivalent plastic strain at element deletion (explicit impact only).',
 'exposed_name': 'Name this Number/Variable becomes when the .cad file is called from\n'
                 'the system-modeling tab via cad.fea(...)/cad.impact(...)/cad.topopt(...).\n'
                 "Empty = not exposed; for VariableNode it defaults to 'variable_name'.",
 'parameters': 'JSON list of upstream-shape property names to optimize, e.g.\n'
               '    ["wall_thickness", "fillet_r"]',
 'bounds': 'JSON dict of (min, max) per parameter, e.g.\n'
           '    {"wall_thickness": [1.0, 20.0], "fillet_r": [0.5, 5.0]}',
 'optimizer': 'Topology density update algorithm. Auto picks GCMMA for stress-limited '
              'studies, MMA for Heaviside projection and lattice optimization, and OC for '
              'plain compliance minimization.',
 'element_size': 'Target element size [mm] used when re-meshing each evaluation.',
 'penal': 'SIMP penalization exponent p. Higher gives a sharper 0/1 split; 3.0 is standard.',
 'yield_stress': 'Yield stress σ_y for the PNorm constraint: ||vm||_PNorm ≤ σ_y.',
 'stress_constraint': 'Add a P-norm von Mises stress constraint. Auto selects GCMMA.',
 'strain_rate_sensitive': "Use the material preset's internal strain-rate sensitivity for impact "
                          'runs.',
 'density_cutoff': 'Iso value the recovered shape is extracted at; material below it is removed. '
                   "0.3 is the established density-method convention. This is not the solver's "
                   'internal minimum density, which only exists to keep the stiffness matrix '
                   'non-singular. A lattice optimization applies it to the existence field that '
                   'decides where the part has material; the cells inside are graded separately.',
 'max_iter': 'Maximum optimization iterations, not a requested final count. The solve stops '
             'earlier only after the convergence tolerance holds for the configured patience.',
 'tol': 'Relative objective-change convergence tolerance (0.005 = 0.5 %, the OptiStruct OBJTOL '
        'default). It must hold for the patience count of consecutive iterations at the final '
        'projection sharpness.',
 'convergence_patience': 'Consecutive iterations that must satisfy the convergence tolerance.',
 'volfrac': 'Material budget: target optimized density volume divided by the design-domain volume. '
            'Non-design hardware is reported separately.',
 'topology_convergence_enabled': 'Repeat the solve on finer grids.',
 'structure_mode': 'Manufacturing interpretation applied after the density optimization. It does '
                   'not change or add optimizer iterations.',
 'optimization_type': 'Topology optimizes a solid and void layout. Lattice optimizes where '
                      'material is needed and the relative density of the chosen unit cell '
                      'using its homogenized stiffness.',
 'lattice_type': 'Cell family whose homogenized stiffness the lattice optimization uses. The '
                 'generated cells keep this family.',
 'lattice_min_density': 'Lowest allowed solid material fraction within a unit cell. '
                        'A separate envelope field decides where the design is void.',
 'lattice_max_density': 'Relative cell density above which the generated region becomes solid. '
                        'The threshold must be within the characterized range of the cell family.',
 'lattice_cell_size_mm': 'Lattice unit-cell pitch in model units. 0 fits the cell to the '
                         'optimized cell zone.',
 'lattice_target_relative_density': 'Target solid material as a percentage of the source body '
                                     'volume, including the outer shell.',
 'infill_cell_size_mode': 'Set a fixed cell size in mm or scale it automatically to the source body.',
 'infill_fineness': 'Sets the requested cell size to one third, one quarter, one fifth, or one sixth '
                    'of the geometric mean of the body dimensions.',
 'infill_cell_size_mm': 'Distance between successive unit cells.',
 'infill_skin_thickness_mm': 'Inward thickness of the solid outer shell. Use a section cut '
                              'to inspect the internal cells.',
 'infill_build_quality': 'Controls the grid budgets and surface sampling. Higher settings can use '
                          'more time and memory.',
 'repair_lattice_connections': 'Try to join disconnected fragments within the source body. '
                                'Repair adds material outside the periodic cell pattern.',
 'lattice_member_thickness_mm': 'Thinnest strut or TPMS wall, in model units. 0 falls back to the '
                                'voxel value.',
 'lattice_skin_thickness_mm': 'Solid skin over the lattice, in model units. 0 adds no skin.',
 'structure_cell_size_voxels': 'Lattice repeat size in recovered-grid voxels.',
 'structure_member_thickness_voxels': 'Minimum explicit strut diameter or TPMS wall thickness in '
                                      'recovered-grid voxels. The cell size must be at least four '
                                      'times this value.',
 'structure_skin_thickness_voxels': 'Outer conformal skin thickness in recovered-grid voxels.',
 'lattice_variable_density': 'Grade the explicit lattice using the optimized density field.',
 'lattice_min_relative_density': 'Lowest relative density mapped into a variable-density lattice.',
 'lattice_max_relative_density': 'Highest relative density before the solid-transition threshold.',
 'lattice_solid_transition_density': 'Density above which the recovered region remains solid '
                                     'instead of lattice.',
 'advanced_settings_visible': 'Expand the numerical study controls in the inspector.',
 'design_goal': 'Engineering objective for structural stiffness or stress-constrained minimum '
                'mass.',
 'physics_mode': 'Topology studies use structural analysis.',
 'formulation': 'Topology uses SIMP. Lattice uses the homogenized stiffness of the chosen cell '
                'type.',
 'load_aggregation': 'Weighted Sum optimizes average weighted performance. Worst Case protects the '
                     'least favourable connected load or operating case.',
 'load_pnorm_p': 'Smooth maximum exponent for multiple load cases. Higher approaches a hard worst '
                 'case but can make optimization less smooth.',
 'E0': 'Solid material modulus used by the voxel optimizer (normally derived from the connected '
       'material).',
 'Emin': 'Small void stiffness used to keep the voxel system solvable.',
 'nu': "Poisson's ratio used by the structured voxel analysis.",
 'force_x': 'Total force component in X (N), distributed over the connected target region.',
 'force_y': 'Total force component in Y (N), distributed over the connected target region.',
 'force_z': 'Total force component in Z (N), distributed over the connected target region.',
 'support_type': 'Constraint type applied to the selected topology interface.',
 'region_type': 'Keep Material creates a prescribed solid; Keep Void creates an obstacle/exclusion '
                'volume.',
 'joint_type': 'Idealized kinematic connection between two selected anchor regions.',
 'relative_stiffness': 'Penalty stiffness relative to the surrounding topology material. Use the '
                       'default unless a joint-stiffness sensitivity study is available.',
 'weight': 'Relative importance of this operating load case.',
 'replace_base_supports': "Use this case's supports instead of the global supports.",
 'replace_global_joints': "Use this case's joints instead of the global joints.",
 'time_step_scale': 'OpenCourant stability scale on the automatic CFL time step. The default 0.9 '
                    'retains margin.',
 'solver_backend': 'Numerical solver used for this analysis. Auto selects the supported installed '
                   'backend.',
 'run_external_solver': 'Run the configured external solver. When disabled, only the solver deck '
                        'is generated.',
 'history_samples': 'Requested number of history samples used for impact quality and response '
                    'metrics.',
 'force_cfc': 'SAE channel-frequency-class filter applied to force history before reporting peaks.',
 'acceleration_cfc': 'SAE channel-frequency-class filter applied to acceleration history.',
 'validation_report_path': 'Optional physical-validation evidence file associated with this impact '
                           'model.',
 'validation_status': 'Declared physical-validation state. Numerical completion alone does not '
                      'validate an impact model.',
 'validated_rate_min_per_s': 'Lowest strain rate covered by the material validation evidence.',
 'validated_rate_max_per_s': 'Highest strain rate covered by the material validation evidence.',
 'damping_alpha': 'Legacy mass-proportional damping coefficient. Keep zero unless a calibrated '
                  'damping model requires it.',
 'damping_beta': 'Legacy stiffness-proportional damping coefficient. Keep zero unless a calibrated '
                 'damping model requires it.',
 'enable_corotation': 'Legacy internal-solver geometric nonlinearity switch; OpenCourant uses its '
                      'native finite-deformation formulation.',
 'enable_contact': 'Enable contact in the selected explicit solver configuration.',
 'contact_stiffness': 'Legacy internal contact penalty scale. OpenCourant uses the generated '
                      'native contact settings.',
 'contact_thickness': 'Legacy internal contact search thickness (mm). OpenCourant derives contact '
                      'from the shell/deck definition.',
 'contact_update_interval': 'Legacy internal contact-neighbour update interval in explicit time '
                            'steps.',
 'mass_scaling_threshold': 'Legacy mass-scaling activation threshold. OpenCourant exposes a '
                           'physical target time step instead.',
 'mesh_type': 'Tet: linear C3D4 (fast). Tet10: quadratic C3D10 (more accurate, often several times '
              'slower). Shell: 3-node reference-surface triangles for explicit impact.',
 'refinement_size': 'Local element size at refinement zones [mm].  0 = no local refinement.',
 'shell_thickness': 'Physical shell thickness [mm] written to the OpenCourant shell property. The '
                    'CAD geometry must represent the intended reference surface; PyLCSS does not '
                    'extract a midsurface from a solid.',
 'shell_nip': 'Through-thickness shell integration points. Five is a practical starting value for '
              'elasto-plastic bending; verify convergence.',
 'close_holes': 'Explicitly cap open surface boundaries before remeshing. Leave off when openings, '
                'bores, or powder escape paths are intentional; enable only to repair a diagnosed '
                'surface defect.',
 'repair_surface': 'Run topological repair before remeshing.',
 'mesh_quality': 'Target mesh-quality factor for remeshing.',
 'velocity_x': 'Initial impactor velocity along X [mm/ms = m/s].',
 'velocity_y': 'Initial impactor velocity along Y [mm/ms = m/s].',
 'velocity_z': 'Initial impactor velocity along Z [mm/ms = m/s].',
 'application_scope': 'Fixed specimen + moving impactor: selected face is hit by a moving\n'
                      'finite-mass impactor/wall; connected constraints stay active.\n'
                      'Moving body + fixed wall: the mesh receives initial velocity and\n'
                      'hits a generated fixed wall; disconnect support constraints.\n'
                      'Prescribed moving wall: selected face is driven by a massless platen\n'
                      'with imposed velocity, useful for controlled crush.',
 'node_tolerance': 'Distance [mm] within which a mesh node is treated as belonging to the impact '
                   'face.',
 'wall_friction': 'Rigid-wall Coulomb friction coefficient. Zero is frictionless.',
 'self_contact_enabled': 'Add contact between deforming surfaces of the crash body.',
 'self_contact_friction': 'Coulomb friction coefficient for enabled body self-contact.',
 'wall_gap_mm': 'Initial clearance from wall to selected/leading face [mm].\n'
                'Use 0 for automatic clearance based on model size.',
 'impactor_mass_kg': 'Optional sled/impactor mass [kg].  In Fixed specimen + moving\n'
                     'impactor this is the moving rigid wall mass.  In Moving body +\n'
                     'fixed wall it is lumped onto the projectile trailing edge.\n'
                     'A zero mass moving wall is prescribed velocity, not inertial impact.',
 'enable_fracture': 'Delete elements whose plastic strain exceeds failure_strain.',
 'strain_rate_c': 'Custom Cowper-Symonds C [1/s]. Set both C and P to zero to disable rate '
                  'hardening.',
 'strain_rate_p': 'Custom Cowper-Symonds exponent P. Named impact presets supply their own '
                  'constants.',
 'condition': 'Optional NumPy boolean expression over the mesh-node coordinates\n'
              'x, y, z (mm).  Used only when no SelectFace node is connected.\n'
              'Example:  z < 0.01   or   (x < 1) & (y > 9).',
 'displacement_x': 'Prescribed X-displacement [mm] (only when constraint_type = Displacement).',
 'displacement_y': 'Prescribed Y-displacement [mm] (only when constraint_type = Displacement).',
 'displacement_z': 'Prescribed Z-displacement [mm] (only when constraint_type = Displacement).',
 'gravity_accel': 'Gravity magnitude [mm/s²].  9810 = standard Earth gravity.',
 'gravity_direction': 'Sign and axis of the gravity vector.',
 'pressure': 'Surface pressure magnitude [N/mm² = MPa]. Use Direction (Inward pushes '
             'into the solid as compression; Outward pulls away as suction).',
 'selector_type': "How this node picks faces (see the dropdown's own tooltip).",
 'direction': 'Outward-normal direction the selected face(s) must point in.',
 'entity_type': 'Geometric entity to select: face, edge, or vertex.',
 'near_x': 'X coordinate [mm] of the point used by Nearest To Point.',
 'near_y': 'Y coordinate [mm] of the point used by Nearest To Point.',
 'near_z': 'Z coordinate [mm] of the point used by Nearest To Point.',
 'box_min_x': 'Minimum X coordinate [mm] of the selection box.',
 'box_max_x': 'Maximum X coordinate [mm] of the selection box.',
 'box_min_y': 'Minimum Y coordinate [mm] of the selection box.',
 'box_max_y': 'Maximum Y coordinate [mm] of the selection box.',
 'box_min_z': 'Minimum Z coordinate [mm] of the selection box.',
 'box_max_z': 'Maximum Z coordinate [mm] of the selection box.',
 'range_expr': 'Boolean coordinate expression used to select entities, for example (x > 0) & (z < '
               '10).',
 'face_index': 'Zero-based entity index. Index selection is sensitive to upstream geometry '
               'changes.',
 'tag': 'CadQuery tag assigned upstream. Prefer tags when a stable semantic selection is '
        'available.',
 'picked_entity_indices': 'Stored entity IDs chosen in the 3-D viewer. Use the Pick control '
                          'instead of editing this list.',
 'selection_label': 'Read-only summary of the entities selected in the 3-D viewer.',
 'length_x': 'Box length along X [mm].',
 'width_y': 'Box width along Y [mm].',
 'height_z': 'Box height along Z [mm].',
 'length': 'Length or axial dimension [mm]. A connected numeric input overrides this value.',
 'width': 'Width [mm]. A connected numeric input overrides this value.',
 'height': 'Height [mm]. A connected numeric input overrides this value.',
 'param_count': 'Number of parameter input ports exposed on the node.',
 'diameter': 'Diameter [mm]. A connected numeric input overrides this value.',
 'outer_diameter': 'Tube outside diameter [mm].',
 'wall_thickness': 'Tube wall thickness [mm]; must be less than half the outside diameter.',
 'axis': 'Principal axis used for creation or orientation.',
 'centered': 'Center the primitive on the origin instead of starting at zero.',
 'operation': 'Union joins material, Cut subtracts Tool from Base, and Intersect keeps their '
              'overlap.',
 'center_x': 'Feature-center X coordinate [mm].',
 'center_y': 'Feature-center Y coordinate [mm].',
 'center_z': 'Feature-center Z coordinate [mm].',
 'radius': 'Fillet radius [mm]. It must fit the selected edge geometry.',
 'edges': 'CadQuery edge selector. All rounds every eligible edge; use a selector to scope the '
          'operation.',
 'translate_x': 'Translation along X [mm].',
 'translate_y': 'Translation along Y [mm].',
 'translate_z': 'Translation along Z [mm].',
 'rotation_axis': 'Axis about which the shape is rotated.',
 'rotation_angle_deg': 'Right-hand-rule rotation angle [degrees].',
 'count': 'Total number of pattern instances, including the original.',
 'spacing': 'Distance between adjacent pattern instances [mm].',
 'fuse': 'Boolean-union pattern instances. Leave off when separate bodies are required.',
 'assembly_name': 'Human-readable assembly name used in outputs.',
 'fuse_parts': 'Boolean-union the connected parts; leave off to retain a multi-body assembly.',
 'expression': 'Safe arithmetic expression over connected x, y, and z inputs.',
 'filepath': 'Source file. Relative paths are resolved from the saved project and repository.',
 'filename': 'Output file. Relative paths are written beside the saved project.',
 'smoothing': 'Taubin smoothing iterations for exported STL meshes. Zero preserves the recovered '
              'geometry.',
 'code': 'CadQuery Python body. It must assign the final geometry to result.',
 'param_1_name': 'Variable name assigned to Code Part input 1.',
 'param_1_value': 'Fallback numeric value for Code Part input 1 when unconnected.',
 'param_2_name': 'Variable name assigned to Code Part input 2.',
 'param_2_value': 'Fallback numeric value for Code Part input 2 when unconnected.',
 'param_3_name': 'Variable name assigned to Code Part input 3.',
 'param_3_value': 'Fallback numeric value for Code Part input 3 when unconnected.',
 'param_4_name': 'Variable name assigned to Code Part input 4.',
 'param_4_value': 'Fallback numeric value for Code Part input 4 when unconnected.',
 'param_5_name': 'Variable name assigned to Code Part input 5.',
 'param_5_value': 'Fallback numeric value for Code Part input 5 when unconnected.',
 'param_6_name': 'Variable name assigned to Code Part input 6.',
 'param_6_value': 'Fallback numeric value for Code Part input 6 when unconnected.',
 'fcstd_filename': 'FreeCAD document used by this node. Relative paths resolve from the saved '
                   'project.',
 'auto_open_on_double_click': 'Open this part in FreeCAD when the node is double-clicked.',
 'value_input': 'Numeric value produced by this node.',
 'value': 'Fallback numeric value used when the node has no connected input.',
 'variable_name': 'Stable parameter name used in formulas and system-modeling mappings.',
 'constraint_type': 'Fixed blocks all translations; directional and displacement options constrain '
                    'only selected DOFs.',
 'displacement_x_enabled': 'Apply the entered prescribed displacement in X.',
 'displacement_y_enabled': 'Apply the entered prescribed displacement in Y.',
 'displacement_z_enabled': 'Apply the entered prescribed displacement in Z.',
 'load_type': 'Force distributes the entered total vector; Gravity applies body acceleration.',
 'joint_name': 'Human-readable joint identifier used in diagnostics.',
 'case_name': 'Human-readable operating-case identifier used in result reporting.',
 'max_surface_faces': 'Recovered-surface triangle budget used before volume remeshing.',
 'geometry_source': 'Voxels are robust; Surface follows the exported shape.',
 'element_order': 'Linear for impact; Quadratic for static FEA.',
 'material_lot_id': 'Optional material batch/lot identifier used for impact traceability.',
 'deck_path': 'OpenCourant starter deck (.rad) or keyword deck (.k/.key).',
 'engine_path': 'Optional matching OpenCourant engine control file.',
 'starter_path': 'Override the auto-discovered OpenCourant starter executable.',
 'engine_executable_path': 'Override the auto-discovered OpenCourant engine executable.',
 'work_dir': 'Solver working directory. Empty creates an isolated temporary run directory.',
 'timeout_s': 'Maximum external-solver wall time [s] before PyLCSS stops waiting.',
 'cad_reconstruction_method': 'Auto recovers analytic solids when possible and fits spline CAD to '
                              'other closed boundaries, including TPMS, sheet and honeycomb '
                              'lattices. Beam lattices use cylinders/cones; Fused beam lattice '
                              'requests a checked union. STEP output must pass geometry and '
                              'transfer validation.',
 'cad_export_filename': 'Destination path and filename for the exported model.',
 'cad_export_format': 'File format to export (STEP, STL, or 3MF).',
 'nelx': 'Voxel grid cells in X.',
 'nely': 'Voxel grid cells in Y.',
 'nelz': 'Voxel grid cells in Z.'}

PANEL_QSS = '\n        #InspectorPanel { background: #1c1e22; }\n        QScrollArea { background: transparent; border: none; }\n        #qt_scrollarea_viewport { background: transparent; }\n        QGroupBox {\n            background: #24272d;\n            border: 1px solid #2f333a;\n            border-radius: 7px;\n            margin-top: 13px;\n            padding: 9px 7px 7px 7px;\n            font-size: 11px;\n            font-weight: 600;\n            color: #cdd2d9;\n        }\n        QGroupBox::title {\n            subcontrol-origin: margin;\n            subcontrol-position: top left;\n            left: 12px;\n            padding: 0 4px;\n            color: #d29922;\n            font-weight: 700;\n        }\n        QLabel { color: #aab0b8; font-size: 11px; background: transparent; }\n        QLineEdit {\n            background: #14161a;\n            border: 1px solid #313641;\n            border-radius: 6px;\n            padding: 4px 6px;\n            color: #eef1f5;\n            min-height: 18px;\n            min-width: 0px;\n            selection-background-color: #d29922;\n        }\n        QLineEdit:focus { border: 1px solid #d29922; background: #181b20; }\n        QLineEdit:disabled { color: #6b7178; background: #1a1c20; border-color: #2a2d33; }\n\n        QComboBox {\n            background: #14161a;\n            border: 1px solid #313641;\n            border-radius: 6px;\n            padding: 3px 6px;\n            color: #eef1f5;\n            min-height: 18px;\n            min-width: 0px;\n        }\n        QComboBox::drop-down { border: none; width: 14px; }\n        QComboBox QAbstractItemView {\n            background: #181b20;\n            color: #eef1f5;\n            selection-background-color: #d29922;\n            border: 1px solid #313641;\n            min-width: 130px;\n        }\n\n        QSpinBox, QDoubleSpinBox {\n            background: #14161a;\n            border: 1px solid #313641;\n            border-radius: 6px;\n            padding: 3px 6px;\n            color: #eef1f5;\n            min-height: 18px;\n            min-width: 0px;\n        }\n\n        /* Check box — explicit indicator so the tick box stays visible.\n           Checked = filled accent box, unchecked = empty dark box. */\n        QCheckBox { color: #aab0b8; spacing: 7px; background: transparent; min-width: 0px; }\n        QCheckBox::indicator {\n            width: 16px; height: 16px; border-radius: 4px;\n            border: 1px solid #3a3f48; background: #14161a;\n        }\n        QCheckBox::indicator:hover { border: 1px solid #d29922; }\n        QCheckBox::indicator:checked {\n            background: #d29922; border: 1px solid #d29922;\n        }\n        QCheckBox::indicator:disabled {\n            border: 1px solid #2a2d33; background: #1a1c20;\n        }\n\n        QPushButton {\n            background: #2a2e35; border: 1px solid #383d46;\n            border-radius: 6px; padding: 4px 6px; color: #d6dae0; font-weight: 600;\n            min-width: 0px;\n        }\n        QPushButton:hover { background: #323843; border-color: #d29922; color: #ffffff; }\n        QPushButton:pressed { background: #2a2e35; }\n    '
