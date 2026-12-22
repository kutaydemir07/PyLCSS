# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Display labels, tooltips and the panel style of study settings."""

PROPERTY_LABELS = {'topology_minimum_solid_size_mm': 'Target Minimum Member Size (mm)',
 'length_x': 'Length (mm)',
 'width_y': 'Width (mm)',
 'height_z': 'Height (mm)',
 'length': 'Length (mm)',
 'width': 'Width (mm)',
 'height': 'Height (mm)',
 'diameter': 'Diameter (mm)',
 'centered': 'Center on Origin',
 'axis': 'Axis',
 'operation': 'Operation',
 'radius': 'Radius (mm)',
 'fuse': 'Fuse Instances',
 'translate_x': 'Move X (mm)',
 'translate_y': 'Move Y (mm)',
 'translate_z': 'Move Z (mm)',
 'filepath': 'Source File',
 'solid_index': 'Body Index',
 'cad_export_filename': 'File Name',
 'cad_export_format': 'Export As',
 'element_size': 'Element Size (mm)',
 'refinement_size': 'Local Element Size (mm)',
 'curvature_elements': 'Elements per Circle',
 'min_element_size': 'Minimum Element Size (mm)',
 'growth_rate': 'Growth Rate',
 'mesh_algorithm': 'Volume Mesher',
 'shell_elements': 'Shell Elements',
 'shell_surface': 'Shell Surface',
 'shell_thickness': 'Shell Thickness (mm)',
 'shell_nip': 'Through-Thickness Points',
 'mesh_type': 'Element Formulation',
 'analysis_type': 'Analysis Type',
 'assembly_connection': 'Assembly Interfaces',
 'connection_tolerance_mm': 'Bond Tolerance (mm)',
 'contact_pairs': 'Pair Overrides',
 'spot_welds': 'Spot Welds',
 'visualization': 'Result Display',
 'deformation_scale': 'Deformation Scale',
 'application_scope': 'Scenario Type',
 'velocity_x': 'Velocity X (mm/ms)',
 'velocity_y': 'Velocity Y (mm/ms)',
 'velocity_z': 'Velocity Z (mm/ms)',
 'node_tolerance': 'Surface Tolerance (mm)',
 'wall_friction': 'Wall Friction',
 'wall_gap_mm': 'Wall Gap (mm)',
 'impactor_mass_kg': 'Impactor Mass (kg)',
 'impactor_shape': 'Impactor Shape',
 'hardening_law': 'Hardening',
 'flow_curve': 'Flow Curve',
 'failure_model': 'Failure Model',
 'fracture_curve': 'Fracture Curve',
 'damage_exponent': 'Damage Exponent',
 'principal_strain_limit': 'Principal Strain Limit',
 'pole_diameter_mm': 'Pole Diameter (mm)',
 'pole_axis': 'Pole Axis',
 'self_contact_enabled': 'Enable Self-Contact',
 'self_contact_friction': 'Self-Contact Friction',
 'end_time': 'End Time (ms)',
 'n_frames': 'Result Frames',
 'disp_scale': 'Deformation Scale',
 'enable_mass_scaling': 'Mass Scaling',
 'external_timeout_s': 'Solver Timeout (s)',
 'external_work_dir': 'Work Directory',
 'youngs_modulus': "Young's Modulus (MPa)",
 'poissons_ratio': "Poisson's Ratio",
 'density': 'Density (t/mm³)',
 'yield_strength': 'Yield Strength (MPa)',
 'tangent_modulus': 'Tangent Modulus (MPa)',
 'failure_strain': 'Failure Strain',
 'strain_rate_sensitive': 'Strain-Rate Sensitive',
 'element_order': 'Order',
 'force_x': 'Force X (N)',
 'force_y': 'Force Y (N)',
 'force_z': 'Force Z (N)',
 'gravity_accel': 'Gravity Acceleration (m/s²)',
 'gravity_direction': 'Gravity Direction',
 'pressure': 'Pressure (MPa)',
 'displacement_x': 'Prescribed Displacement X (mm)',
 'displacement_y': 'Prescribed Displacement Y (mm)',
 'displacement_z': 'Prescribed Displacement Z (mm)',
 'near_x': 'Near Point X (mm)',
 'near_y': 'Near Point Y (mm)',
 'near_z': 'Near Point Z (mm)',
 'box_min_x': 'Box Min X (mm)',
 'box_max_x': 'Box Max X (mm)',
 'box_min_y': 'Box Min Y (mm)',
 'box_max_y': 'Box Max Y (mm)',
 'box_min_z': 'Box Min Z (mm)',
 'box_max_z': 'Box Max Z (mm)',
 'contact_stiffness': 'Contact Stiffness (N/mm³)',
 'entity_type': 'Entity Type',
 'selector_type': 'Selection Rule',
 'range_expr': 'Coordinate Range',
 'face_index': 'Face Index',
 'condition': 'Coordinate Condition',
 'tag': 'Selection Name',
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
 'density_cutoff': 'Retained Threshold',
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
 'infill_skin_mode': 'Add a solid inward shell around the lattice. Automatic chooses a thickness '
                     'based on cell size and grid spacing.',
 'infill_allow_pitch_coarsening': 'Allow larger cells if the selected grid resolution cannot '
                                  'resolve the requested size within its sample budget.',
 'analysis_type': 'Static Structural solves the loads and supports; Large deflection and '
                  'material plasticity make it nonlinear. Modal extracts natural frequencies.',
 'visualization': 'Field used to colour the result mesh in the 3-D viewer.',
 'deformation_scale': "Multiplier on the displayed displacement (visual only). 'Auto' scales so "
                      'the peak motion is ~5 % of the bounding box.',
 'disp_scale': 'Multiplier on the displayed displacement (visual only).',
 'n_frames': 'Number of animation frames recorded for playback.',
 'end_time': 'Simulation duration. For impact: milliseconds; run until the impactor has stopped '
             'or rebounded.',
 'enable_mass_scaling': 'Hold the explicit time step at the target by adding mass to nodes whose\n'
                        'stable time step is smaller (Radioss /DT/NODA/CST). Faster runs, but the\n'
                        'added mass changes the inertia: keep it below about 1 % of the model mass\n'
                        'and check the added-mass ratio in the results.',
 'external_work_dir': 'Solver working directory.  Empty = a temp dir is created per run.',
 'external_timeout_s': 'Wall-clock timeout for the external solver run (seconds).',
 'assembly_connection': 'Type of every part pair the automatic search finds within the search '
                        'tolerance: Automatic Bonded writes a CalculiX tie, Frictionless and '
                        'Frictional Contact a surface-to-surface penalty contact, None leaves the '
                        'parts unconnected. Pair overrides set another type for named pairs. '
                        'Review every detected interface.',
 'connection_tolerance_mm': 'Largest gap at which the automatic search connects two parts.',
 'spot_welds': 'Spot welds between two sheet parts, placed at a pitch where their flanges '
                'overlap: *MAT_SPOTWELD beams tied to both sheets by *CONTACT_SPOTWELD.',
 'contact_pairs': 'Connection type of named part pairs, as Ansys contact regions: Bonded, '
                  'Frictionless, Frictional (with its own friction coefficient) or None. '
                  'Pairs not listed use the connection type above. A listed pair must touch '
                  'within the search tolerance.',
 'preset': "Pick a material from the built-in database, or 'Custom' to set fields manually.",
 'youngs_modulus': "Young's modulus E (MPa in the standard mm/t/s unit system).",
 'poissons_ratio': "Poisson's ratio ν (typical 0.27–0.34 for metals).",
 'density': 'Mass density ρ (tonne/mm³ — 7.85e-9 for steel).',
 'yield_strength': 'Initial yield stress (MPa). Linear studies use it as the allowable of the safety factor; the plastic law uses it when Plasticity is Bilinear Isotropic Hardening.',
 'tangent_modulus': 'Bilinear hardening slope after yield (MPa).  Set to 0 for perfectly plastic.',
 'failure_strain': 'Equivalent plastic strain at element deletion (explicit impact only).',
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
 'density_cutoff': 'Elements whose density reaches the retained threshold form the result '
                   'geometry. It is set on the Results page after the solve, where Apply '
                   'rebuilds the geometry from the solved densities without optimizing again. '
                   "It is not the solver's internal minimum density, which only keeps the "
                   'stiffness matrix non-singular. A lattice optimization uses it as the '
                   'envelope threshold of its existence field.',
 'max_iter': 'Maximum optimization iterations, not a requested final count. The solve stops '
             'earlier only after the convergence tolerance holds for the configured patience.',
 'tol': 'Relative objective-change convergence tolerance (0.005 = 0.5 %, the OptiStruct OBJTOL '
        'default). It must hold for the patience count of consecutive iterations at the final '
        'projection sharpness.',
 'convergence_patience': 'Consecutive iterations that must satisfy the convergence tolerance.',
 'volfrac': 'Material budget: target optimized density volume divided by the design-domain volume. '
            'Non-design hardware is reported separately.',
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
 'infill_coordinate_system': 'Cartesian tiles straight cells. Cylindrical and Spherical wrap the cells '
                             'around an axis or the body centre so they follow round parts.',
 'infill_cell_size_y_mm': 'Cell size along Y for stretched cells. 0 uses the main cell size.',
 'infill_cell_size_z_mm': 'Cell size along Z for stretched cells. 0 uses the main cell size.',
 'infill_cylindrical_circumferential_cells': 'Whole number of cells around the circumference, so the '
                                             'pattern closes without a seam.',
 'infill_extrusion_axis': 'Axis the 2-D honeycomb, isogrid or square walls are extruded along.',
 'infill_grading_mode': 'Vary the density through the part. Linear and Radial ramp it, Surface Distance '
                        'makes the skin region dense, Attractor reinforces around points, Formula uses '
                        'an expression and Field File maps a point cloud such as an exported stress field.',
 'infill_grading_min_density': 'Lowest relative density of the graded infill.',
 'infill_grading_max_density': 'Highest relative density of the graded infill.',
 'infill_grading_formula': 'Density as an expression of x, y, z (mm), xn, yn, zn (0 to 1 across the part), '
                           'r (distance from the centre) and d (depth below the surface). Clipped to 2–98%.',
 'infill_grading_attractors': 'Points to reinforce, as x, y, z, radius in mm, separated by semicolons. '
                              'The density rises to the maximum at each point and falls off over its radius.',
 'infill_grading_field_path': 'Text or CSV file with x, y, z, value per row (the first four numeric '
                              'columns, in model mm), or an N×4 .npy array. Values are scaled between '
                              'the 5th and 98th percentiles onto the density range.',
 'infill_grading_field_invert': 'Map high field values to low density instead of high density.',
 'infill_cell_size_grading_mode': 'Change the cell size continuously. Linear X/Y/Z grade one cell axis '
                                  'exactly, from the cell size to the end cell size (with a rotation, the '
                                  'rotated axis; in cylindrical coordinates only Radial or the cylinder '
                                  'axis). Radial, Formula and Field File set a 3-D cell-size field: cells '
                                  'follow it in the least-squares sense and the result reports the '
                                  'remaining cell-size error.',
 'infill_cell_size_formula': 'Local cell size in mm as an expression of x, y, z (mm), xn, yn, zn (0 to 1 '
                             'across the part) and r (mm from the part centre). The cell size above sets '
                             'only the Y/Z aspect ratio.',
 'infill_cell_size_field_path': 'Text or CSV file with x, y, z, cell size (mm) per row, interpolated '
                                'between points by inverse-distance weighting.',
 'infill_cell_size_end_mm': 'Cell size at the far end of the cell-size grading.',
 'infill_hybrid_second_family': 'Blend into a second surface cell of the same kind across the part.',
 'infill_hybrid_blend_axis': 'Direction of the blend from the first cell to the second.',
 'infill_hybrid_transition_width': 'Width of the blend zone as a fraction of the part.',
 'infill_smooth_blend_radius_mm': 'Rounds the joints between cells, outer shell and kept solids. '
                                  'Adds a little material; the delivered density is measured afterwards.',
 'infill_normalize_tpms_thickness': 'Keep the surface-cell wall thickness even across the cell instead of '
                                    'thinning at saddles and necks.',
 'infill_spinodoid_theta_x': 'Cone angle around X. 0 removes waves along X; 90 with all three gives an '
                             'isotropic foam, one small angle gives plates, two give columns.',
 'infill_spinodoid_theta_y': 'Cone angle around Y. See Cone angle X.',
 'infill_spinodoid_theta_z': 'Cone angle around Z. See Cone angle X.',
 'infill_effective_stiffness': 'Homogenize the cell at the delivered density and report its Young\'s and '
                               'shear moduli as fractions of the solid\'s (solid Poisson ratio 0.3), in the '
                               'lattice axes. Stochastic cells use one periodic sample with the same '
                               'statistics. Adds a few seconds per run.',
 'infill_surface_remesh': 'Replace the marching-cubes triangles with even, well-shaped ones of about the '
                          'sampling size (isotropic remeshing). Kept only if the surface stays closed, does '
                          'not intersect itself and keeps its volume within 0.3 %. Slower on large infills.',
 'infill_mesh_lattice_file': 'Volume mesh (Gmsh .msh, Abaqus/CalculiX .inp, VTK, MED, ...) whose edges become '
                             'struts, in model coordinates. Empty: a tetrahedral mesh of the part with the '
                             'cell size, its boundary struts lying along the surface. A graded mesh grades '
                             'the strut length.',
 'infill_mesh_lattice_cell': 'Struts on the mesh edges, or a strut cell mapped into every hexahedron of the '
                             'mesh so it follows the curved elements.',
 'infill_voronoi_seed_count': 'Number of foam cells. 0 sets it from the cell size (one cell per cell-size cube).',
 'infill_build_direction': 'Print direction used for the overhang check.',
 'infill_overhang_limit_deg': 'Down-facing surfaces flatter than this angle from the build plate count '
                              'as unsupported overhang.',
 'repair_lattice_connections': 'Try to join disconnected fragments within the source body. '
                                'Repair adds material outside the periodic cell pattern.',
 'lattice_skin_thickness_mm': 'Solid skin over the lattice, in model units. 0 adds no skin.',
 'design_goal': 'Engineering objective for structural stiffness or stress-constrained minimum '
                'mass.',
 'load_aggregation': 'Weighted Sum optimizes average weighted performance. Worst Case protects the '
                     'least favourable connected load or operating case.',
 'load_pnorm_p': 'Smooth maximum exponent for multiple load cases. Higher approaches a hard worst '
                 'case but can make optimization less smooth.',
 'E0': 'Solid material modulus used by the voxel optimizer, taken from the part material.',
 'Emin': 'Small void stiffness used to keep the voxel system solvable.',
 'nu': "Poisson's ratio used by the structured voxel analysis.",
 'force_x': 'Total force component in X (N), distributed over the selection.',
 'force_y': 'Total force component in Y (N), distributed over the selection.',
 'force_z': 'Total force component in Z (N), distributed over the selection.',
 'support_type': 'Constraint type applied to the selected topology interface.',
 'region_type': 'Keep Material creates a prescribed solid; Keep Void creates an obstacle/exclusion '
                'volume.',
 'joint_type': 'Idealized kinematic connection between two selected anchor regions.',
 'relative_stiffness': 'Penalty stiffness relative to the surrounding topology material. Use the '
                       'default unless a joint-stiffness sensitivity study is available.',
 'weight': 'Relative importance of this operating load case.',
 'time_step_scale': 'OpenCourant stability scale on the automatic CFL time step. The default 0.9 '
                    'retains margin.',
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
 'contact_formulation': 'Surface-to-Surface and Node-to-Surface are penalty contact. Mortar uses Lagrange '
                        'multipliers: fewer iterations at a higher cost each, static analyses only. '
                        'All contact interfaces of a model use the same formulation.',
 'contact_surface_behavior': 'Contact pressure against penetration. Linear uses the contact stiffness. Hard uses the '
                             "solver's own stiffness, and no penetration with Mortar. Exponential builds up pressure "
                             'before the surfaces touch. Tabular needs Node-to-Surface or Mortar. Tied glues the '
                             'surfaces also in tension and needs Surface-to-Surface.',
 'contact_exponential_c0': 'Clearance at which the contact pressure has dropped to 1 % of p0. Small values give hard contact.',
 'contact_exponential_p0': 'Contact pressure at zero clearance.',
 'contact_pressure_table': 'Pressure, overclosure points separated by semicolons, for example 0, 0; 100, 0.001. The '
                           'pressure stays constant outside the table.',
 'contact_small_sliding': 'Pair each node with one face for a whole increment instead of searching again in every '
                          'iteration. Converges better when the parts slide little.',
 'contact_adjust': 'Move contact nodes onto the opposite surface before the first step where the gap is at most this '
                   'large. Penetrating nodes always move. Use it when parts that should touch have a small gap, '
                   'which otherwise often prevents convergence.',
 'contact_gap_conductance': 'Heat flow through closed contact per area and temperature difference. Off lets no heat through.',
 'self_contact': 'Also detect contact between surfaces of the same part that face each other within the search '
                 'tolerance, such as the sides of a slot. Uses the friction coefficient of the connection type.',
 'contact_stiffness': "Contact pressure per mm of penetration (N/mm³). Automatic uses 5 × the softer part's Young's modulus per mm for matching frictional surface meshes with a linear law. Otherwise it uses 50 × the lowest assembly modulus per mm.",
 'mesh_type': 'Tet: linear C3D4 (fast). Tet10: quadratic C3D10 (more accurate, often several times '
              'slower). Shell: quad-dominant or triangle reference-surface shells for explicit impact.',
 'refinement_size': 'Local element size at refinement zones [mm].  0 = no local refinement.',
 'curvature_elements': 'Minimum number of elements around a full circle of face curvature. 0 = off.',
 'min_element_size': 'Smallest element the curvature sizing may create [mm]. 0 = no lower bound.',
 'growth_rate': 'Size ratio between neighbouring elements in a local-size transition. 0 = default.',
 'mesh_algorithm': 'Gmsh 3-D algorithm: Delaunay, Frontal or HXT (parallel Delaunay).',
 'shell_elements': 'Quad-dominant: four-node shells with triangles only where needed. '
                   'Triangles only: three-node shells everywhere.',
 'shell_surface': 'Which surface of a solid part carries the shells. Automatic takes the '
                  'midsurface of a thin solid and the outer skin of anything else. A surface '
                  'model is meshed as it is.',
 'shell_thickness': 'Physical shell thickness [mm] written to the OpenCourant shell property. '
                    'Zero (From geometry) takes the wall thickness measured on a midsurface mesh.',
 'shell_nip': 'Through-thickness shell integration points. Five is a practical starting value for '
              'elasto-plastic bending; verify convergence.',
 'mesh_quality': 'Target mesh-quality factor for remeshing.',
 'velocity_x': 'Initial impactor velocity along X [mm/ms = m/s].',
 'velocity_y': 'Initial impactor velocity along Y [mm/ms = m/s].',
 'velocity_z': 'Initial impactor velocity along Z [mm/ms = m/s].',
 'application_scope': 'Moving impactor: selected face is hit by a moving\n'
                      'finite-mass impactor/wall; connected constraints stay active.\n'
                      'Moving body: the mesh receives initial velocity and\n'
                      'hits a generated fixed wall; disconnect support constraints.\n'
                      'Prescribed wall motion: selected face is driven by a massless platen\n'
                      'with imposed velocity, useful for controlled crush.',
 'node_tolerance': 'Distance [mm] within which a mesh node is treated as belonging to the impact '
                   'face.',
 'wall_friction': 'Rigid-wall Coulomb friction coefficient. Zero is frictionless.',
 'impactor_shape': 'Flat wall: a rigid plane normal to the velocity.\n'
                   'Rigid pole: a rigid cylinder of unlimited length across the\n'
                   'direction of travel, as in side-pole tests. The pole is fixed for\n'
                   'Moving body and moves at constant speed otherwise; it has no mass.',
 'pole_diameter_mm': 'Pole diameter [mm]. FMVSS 214 and Euro NCAP side-pole tests use 254 mm.',
 'pole_axis': 'Global axis along the pole; it must run across the direction of travel.\n'
              'The pole passes through the centroid of the selected impact face,\n'
              'or of the part when no face is selected.',
 'self_contact_enabled': 'Contact between deforming surfaces: the folds of a crushed wall and, '
                         'in an assembly, the parts with each other.',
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
 'condition': 'Boolean expression over the mesh-node coordinates x, y, z (mm), e.g. z < 0.01 or (x < 1) & (y > 9).',
 'displacement_x': 'Prescribed displacement along X [mm].',
 'displacement_y': 'Prescribed displacement along Y [mm].',
 'displacement_z': 'Prescribed displacement along Z [mm].',
 'gravity_accel': 'Gravity magnitude [m/s²]; standard gravity is 9.80665 m/s².',
 'gravity_direction': 'Sign and axis of the gravity vector.',
 'pressure': 'Surface pressure magnitude [N/mm² = MPa]. Use Direction (Inward pushes '
             'into the solid as compression; Outward pulls away as suction).',
 'selector_type': 'How the rule selects entities: by direction, position, box, coordinate range, tag or a mesh-node expression.',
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
 'face_index': 'Zero-based entity index. It changes whenever the CAD model is rebuilt.',
 'tag': 'Face tag set in the CadQuery script; it survives dimension changes.',
 'picked_entity_indices': 'Stored entity IDs chosen in the 3-D viewer. Use the Pick control '
                          'instead of editing this list.',
 'length_x': 'Box length along X [mm].',
 'width_y': 'Box width along Y [mm].',
 'height_z': 'Box height along Z [mm].',
 'length': 'Length or axial dimension [mm].',
 'width': 'Width [mm].',
 'height': 'Height [mm].',
 'param_count': 'Number of parameter input ports exposed on the node.',
 'diameter': 'Diameter [mm].',
 'axis': 'Principal axis used for creation or orientation.',
 'centered': 'Center the primitive on the origin instead of starting at zero.',
 'operation': 'Union joins material, Cut subtracts Tool from Base, and Intersect keeps their '
              'overlap.',
 'radius': 'Fillet radius [mm]. It must fit the selected edge geometry.',
 'edges': 'CadQuery edge selector. All rounds every eligible edge; use a selector to scope the '
          'operation.',
 'translate_x': 'Translation along X [mm].',
 'translate_y': 'Translation along Y [mm].',
 'translate_z': 'Translation along Z [mm].',
 'rotation_axis': 'Axis about which the shape is rotated.',
 'rotation_angle_deg': 'Right-hand-rule rotation angle [degrees].',
 'fuse': 'Boolean-union pattern instances. Leave off when separate bodies are required.',
 'filepath': 'Source file. Relative paths are resolved from the saved project and repository.',
 'solid_index': '0-based solid body index inside a multi-body CAD file (-1 imports every solid together).',
 'smoothing': 'Taubin smoothing iterations for exported STL meshes. Zero preserves the recovered '
              'geometry.',
 'code': 'CadQuery Python body. It must assign the final geometry to result.',
 'value': 'Fallback numeric value used when the node has no connected input.',
 'constraint_type': 'Fixed blocks all translations; directional and displacement options constrain '
                    'only selected DOFs.',
 'load_type': 'Force distributes the entered total vector; Gravity applies body acceleration.',
 'element_order': 'Linear for impact; Quadratic for static FEA.',
 'material_lot_id': 'Optional material batch/lot identifier used for impact traceability.',
 'work_dir': 'Solver working directory. Empty creates an isolated temporary run directory.',
 'cad_export_filename': 'Destination path and filename for the exported model.',
 'cad_export_format': 'File format to export (STEP, STL, or 3MF).',
 'nelx': 'Voxel grid cells in X.',
 'nely': 'Voxel grid cells in Y.',
 'nelz': 'Voxel grid cells in Z.'}

PANEL_QSS = '\n        #InspectorPanel { background: #1c1e22; }\n        QScrollArea { background: transparent; border: none; }\n        #qt_scrollarea_viewport { background: transparent; }\n        QGroupBox {\n            background: #24272d;\n            border: 1px solid #2f333a;\n            border-radius: 7px;\n            margin-top: 13px;\n            padding: 9px 7px 7px 7px;\n            font-size: 11px;\n            font-weight: 600;\n            color: #cdd2d9;\n        }\n        QGroupBox::title {\n            subcontrol-origin: margin;\n            subcontrol-position: top left;\n            left: 12px;\n            padding: 0 4px;\n            color: #d29922;\n            font-weight: 700;\n        }\n        QLabel { color: #aab0b8; font-size: 11px; background: transparent; }\n        QLineEdit {\n            background: #14161a;\n            border: 1px solid #313641;\n            border-radius: 6px;\n            padding: 4px 6px;\n            color: #eef1f5;\n            min-height: 18px;\n            min-width: 0px;\n            selection-background-color: #d29922;\n        }\n        QLineEdit:focus { border: 1px solid #d29922; background: #181b20; }\n        QLineEdit:disabled { color: #6b7178; background: #1a1c20; border-color: #2a2d33; }\n\n        QComboBox {\n            background: #14161a;\n            border: 1px solid #313641;\n            border-radius: 6px;\n            padding: 3px 6px;\n            color: #eef1f5;\n            min-height: 18px;\n            min-width: 0px;\n        }\n        QComboBox::drop-down { border: none; width: 14px; }\n        QComboBox QAbstractItemView {\n            background: #181b20;\n            color: #eef1f5;\n            selection-background-color: #d29922;\n            border: 1px solid #313641;\n            min-width: 130px;\n        }\n\n        QSpinBox, QDoubleSpinBox {\n            background: #14161a;\n            border: 1px solid #313641;\n            border-radius: 6px;\n            padding: 3px 6px;\n            color: #eef1f5;\n            min-height: 18px;\n            min-width: 0px;\n        }\n\n        /* Check box — explicit indicator so the tick box stays visible.\n           Checked = filled accent box, unchecked = empty dark box. */\n        QCheckBox { color: #aab0b8; spacing: 7px; background: transparent; min-width: 0px; }\n        QCheckBox::indicator {\n            width: 16px; height: 16px; border-radius: 4px;\n            border: 1px solid #3a3f48; background: #14161a;\n        }\n        QCheckBox::indicator:hover { border: 1px solid #d29922; }\n        QCheckBox::indicator:checked {\n            background: #d29922; border: 1px solid #d29922;\n        }\n        QCheckBox::indicator:disabled {\n            border: 1px solid #2a2d33; background: #1a1c20;\n        }\n\n        QPushButton {\n            background: #2a2e35; border: 1px solid #383d46;\n            border-radius: 6px; padding: 4px 6px; color: #d6dae0; font-weight: 600;\n            min-width: 0px;\n        }\n        QPushButton:hover { background: #323843; border-color: #d29922; color: #ffffff; }\n        QPushButton:pressed { background: #2a2e35; }\n        QPushButton#SectionHeader, QPushButton#SectionHeader:checked {\n            background: #262a31; border: 1px solid #2f333a; border-radius: 6px;\n            padding: 6px 8px; text-align: left; color: #e3e6ea; font-size: 12px; font-weight: 600;\n        }\n        QPushButton#SectionHeader:hover { background: #2c3139; border-color: #3d434d; color: #ffffff; }\n    '
