# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Shared display fields supported by cached solver results."""

import numpy as np

PLASTIC_STRAIN_FIELD = "Equivalent Plastic Strain"
SHAPE_CHANGE_FIELD = "Shape Change (mm)"
CONTACT_FIELDS = (
    ("Contact Pressure", "contact_pressure_mpa", "MPa"),
    ("Contact Opening", "contact_opening_mm", "mm"),
    ("Contact Shear", "contact_shear_mpa", "MPa"),
    ("Contact Slip", "contact_slip_mm", "mm"),
)
THERMAL_AND_EXTRA_FIELDS = (
    ("Temperature", "temperature", "°C"),
    ("Heat Flux", "heat_flux_mag", "mW/mm²"),
    ("Reaction Heat Flux", "reaction_heat_flux", "mW"),
    ("Composite Failure Index", "composite_failure_index", ""),
    ("Wear Depth", "wear_depth", "mm"),
    ("Stress Error Estimate", "stress_error_pct", "%"),
)

DISPLACEMENT_COMPONENT_FIELDS = ("Displacement X", "Displacement Y", "Displacement Z")
# Tensor columns as CalculiX writes them: xx, yy, zz, xy, yz, zx.
STRESS_COMPONENT_FIELDS = {
    "Stress XX": (0, "Normal Stress XX (MPa)"),
    "Stress YY": (1, "Normal Stress YY (MPa)"),
    "Stress ZZ": (2, "Normal Stress ZZ (MPa)"),
    "Stress XY": (3, "Shear Stress XY (MPa)"),
    "Stress YZ": (4, "Shear Stress YZ (MPa)"),
    "Stress ZX": (5, "Shear Stress ZX (MPa)"),
}
STRESS_PRINCIPAL_FIELDS = (
    "Maximum Principal Stress", "Middle Principal Stress", "Minimum Principal Stress",
    "Stress Intensity (Tresca)",
)
EQUIVALENT_STRAIN_FIELD = "Equivalent Strain"
# CalculiX writes the tensorial shear strain; the shear fields show the
# engineering shear strain (twice the tensor component), as Ansys does.
STRAIN_COMPONENT_FIELDS = {
    "Strain XX": (0, 1.0, "Normal Strain XX"),
    "Strain YY": (1, 1.0, "Normal Strain YY"),
    "Strain ZZ": (2, 1.0, "Normal Strain ZZ"),
    "Shear Strain XY": (3, 2.0, "Engineering Shear Strain XY"),
    "Shear Strain YZ": (4, 2.0, "Engineering Shear Strain YZ"),
    "Shear Strain ZX": (5, 2.0, "Engineering Shear Strain ZX"),
}
STRAIN_PRINCIPAL_FIELDS = ("Maximum Principal Strain", "Minimum Principal Strain")
# Crash playback fields: frame key, legend array name and legend title.
CRASH_FIELDS = {
    "Von Mises Stress": ("stress_vm", "VonMises", "Von Mises Stress (MPa)"),
    "Displacement": ("displacement", "Displacement", "Displacement (mm)"),
    "Plastic Strain": ("eps_p", "CrashPlasticStrain", "Equivalent Plastic Strain"),
    "Shell Thickness": ("shell_thickness", "ShellThickness", "Shell Thickness (mm)"),
    "Shell Thinning": ("thinning", "ShellThinning", "Shell Thinning (% of nominal)"),
    "Failed Elements": ("failed", "VonMises", "Element Failure (0=intact, 1=failed)"),
}
FIELD_UNITS = {
    "DisplacementX": "mm", "DisplacementY": "mm", "DisplacementZ": "mm",
    "MaxPrincipal": "MPa", "MidPrincipal": "MPa", "MinPrincipal": "MPa", "StressIntensity": "MPa",
    "StressXX": "MPa", "StressYY": "MPa", "StressZZ": "MPa",
    "StressXY": "MPa", "StressYZ": "MPa", "StressZX": "MPa",
    "ShapeChange": "mm",
    "temperature": "°C", "heat_flux_mag": "mW/mm²", "reaction_heat_flux": "mW",
    "contact_pressure_mpa": "MPa", "contact_opening_mm": "mm",
    "contact_shear_mpa": "MPa", "contact_slip_mm": "mm",
    "wear_depth": "mm", "HarmonicDispAmp": "mm", "HarmonicDispPhase": "°",
}


def result_field_name(data, field):
    """Translate legacy FEA field labels while keeping crash fields intact."""
    if data.get("type") in {"fea", "external_solver"} and field == "Plastic Strain":
        return PLASTIC_STRAIN_FIELD
    if data.get("type") == "topopt_voxel" and field == "STL Shape":
        return "Recovered Surface"
    if data.get("type") == "crash" and field == "Deformed Animation":
        return "Deformed Shape"
    for prefix in ("FEA ", "FEA Solid ", "FEA Lattice "):
        if field == prefix + "Plastic Strain":
            return prefix + PLASTIC_STRAIN_FIELD
    return field


def result_deformation_scale(data):
    if data.get("is_envelope"):
        return 0.0
    value = data.get("deformation_scale", 1.0)
    if isinstance(value, str):
        if value.lower() == "auto":
            value = data.get("auto_deformation_scale", 1.0)
        elif value.startswith("True"):
            return 1.0
        else:
            value = value.rstrip("xX×")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


def has_field(data, name):
    value = data.get(name)
    return value is not None and np.asarray(value).size > 0


def density_preview_values(data):
    """Sorted density values in the source design space for the threshold readout."""
    if data.get("generated_lattice") or data.get("lattice_optimization") or not has_field(data, "density"):
        return None
    density = np.asarray(data["density"], dtype=np.float32)
    mask = data.get("design_domain")
    if mask is not None:
        density = density[np.asarray(mask, dtype=bool)]
    return np.sort(density.ravel()) if density.size else None


def _nodal_tensor(data, key, n_points):
    tensor = np.asarray(data.get(key) if data.get(key) is not None else [], dtype=float)
    if tensor.ndim == 2 and tensor.shape[1] >= 6 and tensor.shape[0] == n_points and n_points:
        return tensor
    return None


def _principal_values(tensor):
    """Principal values, ascending, of symmetric tensors stored as xx, yy, zz, xy, yz, zx."""
    matrices = np.zeros((tensor.shape[0], 3, 3), dtype=float)
    matrices[:, 0, 0] = tensor[:, 0]
    matrices[:, 1, 1] = tensor[:, 1]
    matrices[:, 2, 2] = tensor[:, 2]
    matrices[:, 0, 1] = matrices[:, 1, 0] = tensor[:, 3]
    matrices[:, 1, 2] = matrices[:, 2, 1] = tensor[:, 4]
    matrices[:, 2, 0] = matrices[:, 0, 2] = tensor[:, 5]
    return np.linalg.eigvalsh(matrices)


def derived_nodal_field(data, field):
    """``(values, array_name, legend_title)`` of a field derived from cached nodal results.

    Returns None for a field that is not derived here (von Mises stress,
    displacement magnitude, safety factor, plastic strain) or whose data is missing.
    """
    mesh = data.get("mesh")
    if mesh is None or not hasattr(mesh, "p"):
        return None
    n_points = int(np.asarray(mesh.p).shape[1])
    for label, key, unit in (*CONTACT_FIELDS, *THERMAL_AND_EXTRA_FIELDS):
        if field == label and has_field(data, key):
            values = np.asarray(data[key], dtype=float).reshape(-1)
            if values.size == n_points:
                title = f"{label} ({unit})" if unit else label
                return values, key, title
    custom_derived = data.get("derived_fields")
    if isinstance(custom_derived, dict) and field in custom_derived:
        values = np.asarray(custom_derived[field], dtype=float).reshape(-1)
        if values.size == n_points:
            return values, f"Derived_{field}", field
    if field == "Harmonic Displacement Amplitude" and has_field(data, "displacement_imag"):
        d_re = np.asarray(data.get("displacement_xyz") if data.get("displacement_xyz") is not None else np.asarray(data["displacement"]).reshape(-1, 3), dtype=float)[:n_pts] if (n_pts := n_points) else np.zeros((0, 3))
        d_im = np.asarray(data["displacement_imag"], dtype=float)[:n_points]
        if d_re.shape == (n_points, 3) and d_im.shape == (n_points, 3):
            amp = np.sqrt(np.sum(d_re**2 + d_im**2, axis=1))
            return amp, "HarmonicDispAmp", "Harmonic Displacement Amplitude (mm)"
    if field == "Harmonic Displacement Phase" and has_field(data, "displacement_imag"):
        d_re = np.asarray(data.get("displacement_xyz") if data.get("displacement_xyz") is not None else np.asarray(data["displacement"]).reshape(-1, 3), dtype=float)[:n_points]
        d_im = np.asarray(data["displacement_imag"], dtype=float)[:n_points]
        if d_re.shape == (n_points, 3) and d_im.shape == (n_points, 3):
            phase = np.degrees(np.arctan2(np.linalg.norm(d_im, axis=1), np.linalg.norm(d_re, axis=1)))
            return phase, "HarmonicDispPhase", "Harmonic Phase Angle (deg)"
    if field == SHAPE_CHANGE_FIELD:
        values = np.asarray(data.get("shape_change_mm") if data.get("shape_change_mm") is not None else [], dtype=float).reshape(-1)
        if values.size != n_points:
            return None
        return values, "ShapeChange", "Shape Change (mm)"
    if field in DISPLACEMENT_COMPONENT_FIELDS:
        displacement = np.asarray(data.get("displacement") if data.get("displacement") is not None else [], dtype=float).reshape(-1)
        if displacement.size != 3 * n_points:
            return None
        axis = field[-1]
        values = displacement.reshape((3, n_points), order="F")["XYZ".index(axis)]
        return values, f"Displacement{axis}", f"Directional Displacement {axis} (mm)"
    if field in STRESS_COMPONENT_FIELDS or field in STRESS_PRINCIPAL_FIELDS:
        stress = _nodal_tensor(data, "stress_tensor", n_points)
        if stress is None:
            return None
        if field in STRESS_COMPONENT_FIELDS:
            column, title = STRESS_COMPONENT_FIELDS[field]
            return stress[:, column], field.replace(" ", ""), title
        principal = _principal_values(stress)
        return {
            "Maximum Principal Stress": (principal[:, 2], "MaxPrincipal", "Maximum Principal Stress (MPa)"),
            "Middle Principal Stress": (principal[:, 1], "MidPrincipal", "Middle Principal Stress (MPa)"),
            "Minimum Principal Stress": (principal[:, 0], "MinPrincipal", "Minimum Principal Stress (MPa)"),
            "Stress Intensity (Tresca)": (
                principal[:, 2] - principal[:, 0], "StressIntensity", "Stress Intensity, Tresca (MPa)"
            ),
        }[field]
    if field == EQUIVALENT_STRAIN_FIELD:
        values = np.asarray(data.get("equiv_strain") if data.get("equiv_strain") is not None else [], dtype=float).reshape(-1)
        if values.size != n_points:
            return None
        return values, "EquivalentStrain", "Equivalent Strain (von Mises)"
    if field in STRAIN_COMPONENT_FIELDS or field in STRAIN_PRINCIPAL_FIELDS:
        strain = _nodal_tensor(data, "strain_tensor", n_points)
        if strain is None:
            return None
        if field in STRAIN_COMPONENT_FIELDS:
            column, factor, title = STRAIN_COMPONENT_FIELDS[field]
            return factor * strain[:, column], field.replace(" ", ""), title
        principal = _principal_values(strain)
        if field == "Maximum Principal Strain":
            return principal[:, 2], "MaxPrincipalStrain", "Maximum Principal Strain"
        return principal[:, 0], "MinPrincipalStrain", "Minimum Principal Strain"
    return None


def available_result_fields(data):
    if not isinstance(data, dict):
        return ["Default View"]
    kind = data.get("type")
    fields = []
    if kind in {"fea", "external_solver"}:
        if has_field(data, "stress"):
            fields.append("Von Mises Stress")
        if has_field(data, "displacement"):
            fields.append("Displacement")
            if not data.get("is_envelope"):
                fields.extend(DISPLACEMENT_COMPONENT_FIELDS)
        if has_field(data, "safety_factor") or (
            has_field(data, "stress") and float(data.get("yield_strength") or 0) > 0
        ):
            fields.append("Safety Factor")
        tensor = np.asarray(data.get("stress_tensor") if data.get("stress_tensor") is not None else [])
        if tensor.ndim == 2 and tensor.shape[0] and tensor.shape[1] >= 6:
            fields.extend(STRESS_PRINCIPAL_FIELDS)
            fields.extend(STRESS_COMPONENT_FIELDS)
        if has_field(data, "equiv_strain"):
            fields.append(EQUIVALENT_STRAIN_FIELD)
        strain = np.asarray(data.get("strain_tensor") if data.get("strain_tensor") is not None else [])
        if strain.ndim == 2 and strain.shape[0] and strain.shape[1] >= 6:
            fields.extend(STRAIN_PRINCIPAL_FIELDS)
            fields.extend(STRAIN_COMPONENT_FIELDS)
        if has_field(data, "plastic_strain"):
            fields.append(PLASTIC_STRAIN_FIELD)
        if has_field(data, "shape_change_mm"):
            fields.append(SHAPE_CHANGE_FIELD)
        fields.extend(label for label, key, _unit in CONTACT_FIELDS if has_field(data, key))
        fields.extend(label for label, key, _unit in THERMAL_AND_EXTRA_FIELDS if has_field(data, key))
        if has_field(data, "displacement_imag"):
            fields.extend(("Harmonic Displacement Amplitude", "Harmonic Displacement Phase"))
        if isinstance(data.get("derived_fields"), dict):
            fields.extend(str(k) for k in data["derived_fields"].keys())
        if isinstance(data.get("modes"), list) and data["modes"]:
            for mode in data["modes"]:
                num = int(mode.get("mode", 0))
                if mode.get("buckling_factor") is not None:
                    fields.append(f"Mode {num} (BLF={float(mode['buckling_factor']):.3g})")
                else:
                    fields.append(f"Mode {num} ({float(mode.get('frequency_hz', 0.0)):.1f} Hz)")
    elif kind == "topopt_voxel":
        source = data.get("topology_source") or data
        generated = bool(data.get("generated_lattice"))
        if has_field(source, "density"):
            fields.append("Density")
        recovered = source.get("recovered_shape")
        if isinstance(recovered, dict) and has_field(recovered, "faces"):
            fields.append("Recovered Surface")
        if any(body.get(key) is not None for body in (source, data) for key in ("cad_shape", "shape")):
            fields.append("CAD")
        analyses = [("FEA ", data)]
        if generated:
            analyses = [("FEA Solid ", source), ("FEA Lattice ", data)]
        for prefix, body in analyses:
            validation = body.get("validation")
            if isinstance(validation, dict) and validation.get("type") in {"fea", "external_solver"}:
                fields.extend(prefix + field for field in available_result_fields(validation)
                              if field != "Default View")
        if (generated or data.get("study_kind") == "lattice_infill") and isinstance(data.get("recovered_shape"), dict) and has_field(data["recovered_shape"], "faces"):
            fields.append("Lattice")
    elif kind == "modal":
        shapes = data.get("mode_displacements_flat") or {}
        for mode in data.get("modes") or []:
            number = int(mode["mode"])
            if number in shapes or str(number) in shapes:
                fields.append(f"Mode {number} ({float(mode['frequency_hz']):.1f} Hz)")
    elif kind == "crash":
        frames = data.get("frames") or []
        if frames:
            fields.append("Deformed Shape")
            for label, (key, _, _) in CRASH_FIELDS.items():
                if any(has_field(frame, key) for frame in frames):
                    fields.append(label)
    return fields or ["Default View"]


def topopt_view_mode(data, mode):
    """Map saved view names onto available, already computed results."""
    mesh_mode = "Lattice" if data.get("generated_lattice") or data.get("study_kind") == "lattice_infill" else "Recovered Surface"
    mode = {
        "Surface": mesh_mode, "Recovered Shape": mesh_mode, "STL Shape": mesh_mode,
        "Recovered Surface (Mesh)": mesh_mode, "Manufactured Mesh": mesh_mode,
        "Reconstructed CAD (B-rep)": "CAD", "Voxel Density": "Density",
    }.get(str(mode), result_field_name(data, str(mode)))
    if mode == "CAD" and "CAD" not in available_result_fields(data):
        return mesh_mode
    if data.get("generated_lattice") and mode.startswith("FEA ") and not mode.startswith(("FEA Solid ", "FEA Lattice ")):
        prefix = "FEA Lattice " if data.get("validation") else "FEA Solid "
        return prefix + mode[len("FEA "):]
    return mode


def topopt_view_result(data, mode):
    """Keep the original solve viewable after generating a lattice."""
    source = data.get("topology_source") or data
    if mode in {"Density", "Recovered Surface"} or str(mode).startswith("FEA Solid "):
        return source
    if mode == "CAD" and data.get("cad_shape") is None and data.get("shape") is None:
        return source
    return data


def activate_modal_mode(data, field):
    """Update the selected eigenvector and its visual scale without a solve."""
    if data.get("type") != "modal" or not str(field).startswith("Mode "):
        return
    number = int(str(field).split()[1])
    shapes = data.get("mode_displacements_flat") or {}
    displacement = shapes.get(number, shapes.get(str(number)))
    if displacement is None:
        return
    displacement = np.asarray(displacement, dtype=float).reshape(-1)
    peak = float(np.max(np.linalg.norm(displacement.reshape(-1, 3), axis=1)))
    mesh = data.get("mesh")
    length = float(np.max(np.ptp(mesh.p, axis=1))) if mesh is not None else 1.0
    auto_scale = 0.05 * length / peak if peak > 0 else 1.0
    choice = data.get("_scale_choice")
    was_auto = choice == "Auto" if choice is not None else np.isclose(
        result_deformation_scale(data), data.get("auto_deformation_scale", 1.0)
    )
    data.update(displacement=displacement, active_mode=number, peak_displacement=peak, auto_deformation_scale=auto_scale)
    if was_auto:
        data["deformation_scale"] = auto_scale
    for mode in data.get("modes") or []:
        if int(mode["mode"]) == number:
            data["frequency_hz"] = mode["frequency_hz"]
            break


def _component_partition(data):
    """Return ``[(name, elem_count, node_count), ...]`` if *data* carries a multi-body assembly."""
    if not isinstance(data, dict):
        return None
    mesh = data.get("mesh")
    if mesh is None or not hasattr(mesh, "t") or not hasattr(mesh, "p"):
        return None
    components = data.get("components")
    if not isinstance(components, (list, tuple)) or len(components) < 2:
        return None
    n_cells = int(np.asarray(mesh.t).shape[1])
    rows = []
    total_elems = 0
    for comp in components:
        if not isinstance(comp, dict):
            return None
        name = str(comp.get("name") or "").strip()
        try:
            n_el = int(comp.get("elements") or 0)
            n_nd = int(comp.get("nodes") or 0)
        except (TypeError, ValueError):
            return None
        if not name or n_el <= 0:
            return None
        rows.append((name, n_el, n_nd))
        total_elems += n_el
    if total_elems != n_cells:
        return None
    return rows


def result_part_names(data):
    """Return displayable part names when *data* is a multi-part result (empty otherwise)."""
    if not isinstance(data, dict):
        return []
    partition = _component_partition(data)
    if partition is not None:
        return [name for name, _el, _nd in partition]
    mesh = data.get("mesh")
    crash_parts = getattr(mesh, "crash_parts", None) if mesh is not None else None
    if crash_parts is not None and len(crash_parts) >= 2:
        return [str(part.name) for part in crash_parts]
    return []


def result_visible_masks(data, hidden_parts):
    """Return ``(visible_cells, visible_nodes)`` boolean masks for *hidden_parts*.

    Returns ``(None, None)`` when no parts are hidden or *data* is not a
    multi-part mesh result.
    """
    hidden = {str(name) for name in (hidden_parts or ())}
    if not hidden or not isinstance(data, dict):
        return None, None
    mesh = data.get("mesh")
    if mesh is None or not hasattr(mesh, "t") or not hasattr(mesh, "p"):
        return None, None
    t_arr = np.asarray(mesh.t, dtype=int)
    p_arr = np.asarray(mesh.p)
    if t_arr.ndim != 2 or p_arr.ndim != 2:
        return None, None
    n_cells = int(t_arr.shape[1])
    n_nodes = int(p_arr.shape[1])

    partition = _component_partition(data)
    if partition is not None:
        if not any(name in hidden for name, _el, _nd in partition):
            return None, None
        cell_mask = np.ones(n_cells, dtype=bool)
        total_nodes = sum(nd for _name, _el, nd in partition)
        use_node_slices = total_nodes == n_nodes
        node_mask = np.ones(n_nodes, dtype=bool) if use_node_slices else np.zeros(n_nodes, dtype=bool)
        elem_off = 0
        node_off = 0
        for name, n_el, n_nd in partition:
            if name in hidden:
                cell_mask[elem_off : elem_off + n_el] = False
                if use_node_slices:
                    node_mask[node_off : node_off + n_nd] = False
            elem_off += n_el
            node_off += n_nd
        if not use_node_slices and np.any(cell_mask):
            visible_nodes = np.unique(t_arr[:, cell_mask])
            valid = visible_nodes[(visible_nodes >= 0) & (visible_nodes < n_nodes)]
            node_mask[valid] = True
        return cell_mask, node_mask

    crash_parts = getattr(mesh, "crash_parts", None)
    if crash_parts is not None and len(crash_parts) >= 2:
        hidden_indices = [
            idx for idx, part in enumerate(crash_parts) if str(part.name) in hidden
        ]
        if not hidden_indices:
            return None, None
        from pylcss.cae.solver_backends.mesh import crash_part_of_nodes

        elem_owner = crash_part_of_nodes(mesh, t_arr[0])
        node_owner = crash_part_of_nodes(mesh, np.arange(n_nodes, dtype=int))
        cell_mask = ~np.isin(elem_owner, hidden_indices)
        node_mask = ~np.isin(node_owner, hidden_indices)
        return cell_mask, node_mask

    return None, None
