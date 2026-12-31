# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The result fields that can be shown."""

import re

import numpy as np

from pylcss.cae.solver_backends.calculix_post import activate_result_increment, principal_stresses
from pylcss.cae.solver_backends.coordinate_axes import rotate_symmetric_tensor
from pylcss.cae.solver_backends.stress_error import add_stress_error
from pylcss.translation import english, N_, tr, tr_c, tr_message

from .calculated_fields import calculated_field, calculated_values

PLASTIC_STRAIN_FIELD = "Equivalent Plastic Strain"
SHAPE_CHANGE_FIELD = "Shape Change (mm)"
CONTACT_FIELDS = (
    ("Contact Pressure", "contact_pressure_mpa", "MPa"),
    ("Contact Opening", "contact_opening_mm", "mm"),
    ("Contact Shear", "contact_shear_mpa", "MPa"),
    ("Contact Slip", "contact_slip_mm", "mm"),
)
STRESS_ERROR_FIELD = "Stress Error Estimate"
THERMAL_AND_EXTRA_FIELDS = (
    ("Temperature", "temperature", "°C"),
    ("Heat Flux", "heat_flux_mag", "kW/m²"),
    ("Wear Depth", "wear_depth", "mm"),
    (STRESS_ERROR_FIELD, "stress_error_pct", "%"),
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
    # In the directions 1, 2, 3 of the material.
    "Stress 11": (0, "Normal Stress 11 (MPa)"),
    "Stress 22": (1, "Normal Stress 22 (MPa)"),
    "Stress 33": (2, "Normal Stress 33 (MPa)"),
    "Stress 12": (3, "Shear Stress 12 (MPa)"),
    "Stress 23": (4, "Shear Stress 23 (MPa)"),
    "Stress 13": (5, "Shear Stress 13 (MPa)"),
}
_MATERIAL_STRESS_FIELDS = tuple(name for name in STRESS_COMPONENT_FIELDS if name[-1].isdigit())
STRESS_PRINCIPAL_FIELDS = (
    "Maximum Principal Stress", "Middle Principal Stress", "Minimum Principal Stress",
    "Stress Intensity (Tresca)",
)
# Columns of the section forces of beams, whose sections have a width and a height direction.
BEAM_FORCE_FIELDS = {
    "Axial Force": (0, "N"),
    "Shear Force along Width": (1, "N"),
    "Shear Force along Height": (2, "N"),
    "Torsional Moment": (3, "N·mm"),
    "Bending Moment about Width": (4, "N·mm"),
    "Bending Moment about Height": (5, "N·mm"),
}
EQUIVALENT_STRAIN_FIELD = "Equivalent Strain"
HARMONIC_AMPLITUDE_FIELD = "Harmonic Displacement Amplitude"
HARMONIC_PHASE_FIELDS = ("Harmonic Phase X", "Harmonic Phase Y", "Harmonic Phase Z")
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
    "Shell Thinning": ("thinning", "ShellThinning", "Shell Thinning (% of nominal)"),
    "Failed Elements": ("failed", "VonMises", "Deleted Elements (0 = intact, 1 = deleted)"),
}
FIELD_UNITS = {
    "DisplacementX": "mm", "DisplacementY": "mm", "DisplacementZ": "mm",
    "MaxPrincipal": "MPa", "MidPrincipal": "MPa", "MinPrincipal": "MPa", "StressIntensity": "MPa",
    "StressXX": "MPa", "StressYY": "MPa", "StressZZ": "MPa",
    "StressXY": "MPa", "StressYZ": "MPa", "StressZX": "MPa",
    **{name.replace(" ", ""): "MPa" for name in _MATERIAL_STRESS_FIELDS},
    "ShapeChange": "mm", "ShellThickness": "mm", "ShellThinning": "%",
    "temperature": "°C", "heat_flux_mag": "kW/m²",
    "contact_pressure_mpa": "MPa", "contact_opening_mm": "mm",
    "contact_shear_mpa": "MPa", "contact_slip_mm": "mm",
    "wear_depth": "mm", "HarmonicDispAmp": "mm",
    **{f"BeamForce{column}": unit for column, unit in BEAM_FORCE_FIELDS.values()},
    "HarmonicPhaseX": "°", "HarmonicPhaseY": "°", "HarmonicPhaseZ": "°",
}


def field_unit(field, array_name):
    """The unit of the values that color the model, stored as *array_name*."""
    if str(field).startswith("Mode "):
        return ""  # a mode shape has no size of its own
    if array_name == "VonMises":
        return "MPa" if field == "Von Mises Stress" else ""
    return {"Displacement": "mm", **FIELD_UNITS}.get(array_name, "")


# A topology result has the fields of its checks beside its own.
_FEA_PREFIXES = {
    "FEA solid ": N_("FEA solid: {field}"),
    "FEA lattice ": N_("FEA lattice: {field}"),
    "FEA ": N_("FEA: {field}"),
}


def field_label(field):
    """Name of a result field on screen: "Von Mises Stress" reads "Von Mises stress"."""
    text = str(field)
    if text.startswith("Mode "):
        return text
    if text == "Failed Elements":  # the name in files
        return "Deleted elements"
    first, *rest = text.split(" ")
    words = [
        "von" if word == "Von" else word if word == "Mises" or len(word) < 2 or not word[:2].istitle()
        else word[0].lower() + word[1:]
        for word in rest
    ]
    return " ".join([first, *words])


def shown_field(field):
    """:func:`field_label` in the chosen language, also for a legend title with its unit."""
    text = field_label(english(field))
    mode = re.fullmatch(r"Mode (\d+)(.*)", text)
    if mode is not None:
        factor = re.fullmatch(r" \(BLF=(.*)\)", mode[2])
        if factor is not None:
            return tr("Mode {number} (load factor {factor})", number=mode[1], factor=factor[1])
        return tr("Mode {number}", number=mode[1]) + mode[2]
    for prefix, whole in _FEA_PREFIXES.items():
        if text.startswith(prefix):
            return tr(whole, field=shown_field(str(field)[len(prefix):]))
    if text == "Density":  # the share of material in an element, not the density of a material
        return tr_c("field", "Density")
    shown = tr(text)
    name, bracket, unit = text.rpartition(" (")
    # The title "Displacement Z (mm)" is put together when it is drawn; the catalogs have the name alone.
    return f"{tr(name)} ({unit}" if bracket and shown == text else shown


def result_field_name(data, field):
    """Return the current name of a field that older files call differently."""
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


# Enlargement of the drawn movement. A mode shape has no size of its own, so it is only enlarged
# relative to the automatic size.
DEFORMATION_CHOICES = ("Auto", "True (1x)", "2x", "5x", "10x", "25x", "50x", "100x", "200x")
MODE_SHAPE_CHOICES = ("Auto", "0.5x auto", "2x auto", "5x auto")


def deformation_choices(data):
    """The enlargements that suit the shown movement."""
    return MODE_SHAPE_CHOICES if _is_mode_shape(data) else DEFORMATION_CHOICES


def _is_mode_shape(data):
    return data.get("type") == "modal" or str(data.get("visualization_mode") or "").startswith("Mode ")


def deformation_label(choice):
    """The name of an enlargement on the screen: "2x auto" reads "2× auto"."""
    text = str(choice)
    if text in {"Auto", "True (1x)"}:
        return tr("Auto") if text == "Auto" else tr("True (1×)")
    factor = text.split("x")[0]
    return tr("{factor}× auto", factor=factor) if text.endswith("auto") else f"{factor}×"


def chosen_deformation_scale(choice, auto):
    """The number behind an entry of the enlargement list, or None if the text is none."""
    text = str(choice).strip().lower().replace("×", "x")
    if text.startswith("true"):
        return 1.0
    factor = text.removesuffix("auto").strip().rstrip("x")
    try:
        return float(factor or 1.0) * (float(auto or 1.0) if text.endswith("auto") else 1.0)
    except ValueError:
        return None


# Nodal results that change with the increment: payload key and snapshot key.
_INCREMENT_FIELDS = {
    "stress": "von_mises", "stress_tensor": "stress", "stress_imag": "stress_imag",
    "strain_tensor": "strain", "equiv_strain": "equiv_strain", "plastic_strain": "peeq",
    "displacement_imag": "displacement_imag", "temperature": "temperature",
    "heat_flux": "heat_flux", "heat_flux_mag": "heat_flux_mag",
    "beam_forces": "beam_forces",
}


def increment_choices(data):
    """``[(index, label)]`` of the stored increments that can be shown.

    Eigenmodes are shown as mode fields, and a snapshot with only an imaginary
    part belongs to the one before it.
    """
    choices = []
    for index, snap in enumerate(data.get("increments") or []):
        if snap.get("ictype") in (2, 4):
            continue
        if not any(snap.get(key) is not None for key in ("displacement", "von_mises", "temperature")):
            continue
        if snap.get("label"):
            choices.append((index, tr_message(snap["label"])))
            continue
        value = float(snap.get("time", index))
        harmonic = snap.get("displacement_imag") is not None or snap.get("stress_imag") is not None
        point = f"f = {value:.5g} Hz" if harmonic else f"t = {value:.4g}"
        # The result file counts each stored increment as a step of its own.
        step = snap.get("analysis_step") or snap.get("deck_step") or snap.get("step", 1)
        choices.append((index, tr("Step {step} · Inc {number} ({point})",
                                  step=step, number=index + 1, point=point)))
    return choices


def increment_view(data, index):
    """The result as it was at one stored increment, for the 3D view.

    A field that is only known for the end of the analysis is left out, so the
    view never mixes two increments. The error estimate is made when it is drawn.
    """
    view = activate_result_increment(data, index, estimate_error=False)
    view["_whole_result"] = data.get("_whole_result", data)
    snap = data["increments"][index]
    for key, source in _INCREMENT_FIELDS.items():
        if snap.get(source) is None:
            view[key] = None
    stored_contact = snap.get("contact_fields") or {}
    for _label, key, _unit in CONTACT_FIELDS:
        if key not in stored_contact:
            view[key] = None
    for key in ("wear_depth", "safety_factor"):
        view[key] = snap.get(key)
    if "Von Mises" not in str(data.get("safety_factor_basis") or "Von Mises"):
        # The view derives the safety factor from the von Mises stress.
        view["yield_strength"] = 0.0
    fields = available_result_fields(view)
    if view.get("visualization_mode") not in fields:
        view["visualization_mode"] = fields[0] if fields else "Displacement"
    return view


def has_field(data, name):
    value = data.get(name)
    return value is not None and np.asarray(value).size > 0


def cycle_note(data):
    """Second legend line of a harmonic displacement: the instant of the cycle shown."""
    phase = data.get("harmonic_phase_deg")
    return "" if phase is None else "\n" + tr("At {phase:.0f}° of the cycle, its peak", phase=float(phase))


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


def derived_nodal_field(data, field):
    """``(values, array_name, legend_title)`` of a field derived from cached nodal results.

    Returns None for a field that is not derived here (von Mises stress,
    displacement magnitude, safety factor, plastic strain) or whose data is missing.
    """
    mesh = data.get("mesh")
    if mesh is None or not hasattr(mesh, "p"):
        return None
    n_points = int(np.asarray(mesh.p).shape[1])
    if field == STRESS_ERROR_FIELD and "_whole_result" in data and data.get("stress_error_pct") is None:
        add_stress_error(data)
    for label, key, unit in (*CONTACT_FIELDS, *THERMAL_AND_EXTRA_FIELDS):
        if field == label and has_field(data, key):
            values = np.asarray(data[key], dtype=float).reshape(-1)
            if values.size == n_points:
                title = f"{label} ({unit})" if unit else label
                return values, key, title
    calculated = calculated_field(data, field)
    if calculated is not None:
        return calculated_values(data, calculated), f"Calculated_{field}", field
    if field == HARMONIC_AMPLITUDE_FIELD or field in HARMONIC_PHASE_FIELDS:
        if not has_field(data, "displacement_imag"):
            return None
        real = data.get("displacement_xyz")
        real = np.asarray(data["displacement"] if real is None else real, dtype=float).reshape(-1, 3)[:n_points]
        imag = np.asarray(data["displacement_imag"], dtype=float)[:n_points]
        if real.shape != (n_points, 3) or imag.shape != (n_points, 3):
            return None
        if field == HARMONIC_AMPLITUDE_FIELD:
            from pylcss.cae.solver_backends.calculix_increments import displacement_amplitude

            return displacement_amplitude(real, imag), "HarmonicDispAmp", (
                "Displacement amplitude (mm)\n" + tr("Largest in a cycle")
            )
        from pylcss.cae.solver_backends.calculix_post import harmonic_magnitude_and_phase

        # Each component moves as A cos(wt + phase) under a load F cos(wt).
        axis = field[-1]
        column = "XYZ".index(axis)
        amplitude, phase = harmonic_magnitude_and_phase(real[:, column], imag[:, column])
        still = amplitude <= 1e-6 * float(np.max(np.hypot(real, imag), initial=0.0))
        return np.where(still, np.nan, phase), f"HarmonicPhase{axis}", (
            f"{field} (°)\nA cos(ωt + phase), load cos(ωt)"
        )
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
        return values, f"Displacement{axis}", f"Displacement {axis} (mm)" + cycle_note(data)
    if field in STRESS_COMPONENT_FIELDS or field in STRESS_PRINCIPAL_FIELDS:
        stress = _nodal_tensor(data, "stress_tensor", n_points)
        if stress is None:
            return None
        in_phase = "\n" + tr("Part in phase with the load") if has_field(data, "stress_imag") else ""
        if field in STRESS_COMPONENT_FIELDS:
            column, title = STRESS_COMPONENT_FIELDS[field]
            if field in _MATERIAL_STRESS_FIELDS:
                if not has_field(data, "material_axes"):
                    return None
                stress = rotate_symmetric_tensor(stress, np.asarray(data["material_axes"]))
            return stress[:, column], field.replace(" ", ""), title + in_phase
        largest, middle, smallest = principal_stresses(stress)
        values, name, title = {
            "Maximum Principal Stress": (largest, "MaxPrincipal", "Maximum Principal Stress (MPa)"),
            "Middle Principal Stress": (middle, "MidPrincipal", "Middle Principal Stress (MPa)"),
            "Minimum Principal Stress": (smallest, "MinPrincipal", "Minimum Principal Stress (MPa)"),
            "Stress Intensity (Tresca)": (
                largest - smallest, "StressIntensity", "Stress Intensity (Tresca) (MPa)"
            ),
        }[field]
        return values, name, title + in_phase
    if field in BEAM_FORCE_FIELDS:
        column, unit = BEAM_FORCE_FIELDS[field]
        forces = np.asarray(data.get("beam_forces") if data.get("beam_forces") is not None else [], dtype=float)
        if forces.shape != (n_points, len(BEAM_FORCE_FIELDS)):
            return None
        return forces[:, column], f"BeamForce{column}", f"{field} ({unit})"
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
        largest, _middle, smallest = principal_stresses(strain)
        if field == "Maximum Principal Strain":
            return largest, "MaxPrincipalStrain", "Maximum Principal Strain"
        return smallest, "MinPrincipalStrain", "Minimum Principal Strain"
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
        if has_field(data, "beam_forces"):
            known = np.isfinite(np.asarray(data["beam_forces"], dtype=float)).any(axis=0)
            fields.extend(name for name, (column, _unit) in BEAM_FORCE_FIELDS.items() if known[column])
        tensor = np.asarray(data.get("stress_tensor") if data.get("stress_tensor") is not None else [])
        if tensor.ndim == 2 and tensor.shape[0] and tensor.shape[1] >= 6:
            fields.extend(STRESS_PRINCIPAL_FIELDS)
            fields.extend(name for name in STRESS_COMPONENT_FIELDS
                          if name not in _MATERIAL_STRESS_FIELDS or has_field(data, "material_axes"))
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
        fields.extend(label for label, key, _unit in THERMAL_AND_EXTRA_FIELDS if has_field(data, key) or (
            label == STRESS_ERROR_FIELD and has_field(data.get("_whole_result", {}), key) and has_field(data, "stress")))
        if has_field(data, "displacement_imag"):
            fields.extend((HARMONIC_AMPLITUDE_FIELD, *HARMONIC_PHASE_FIELDS))
        fields.extend(name for name in data.get("calculated_fields") or () if calculated_field(data, name) is not None)
        if isinstance(data.get("modes"), list) and data["modes"]:
            for mode in data["modes"]:
                num = int(mode.get("mode", 0))
                if mode.get("buckling_factor") is not None:
                    fields.append(f"Mode {num} (BLF={float(mode['buckling_factor']):.3g})")
                else:
                    fields.append(f"Mode {num} ({float(mode.get('frequency_hz', 0.0)):.1f} Hz)")
    elif kind == "topopt_voxel" and data.get("study_kind") == "lattice_infill":
        fields.append("Lattice")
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
        if generated and isinstance(data.get("recovered_shape"), dict) and has_field(data["recovered_shape"], "faces"):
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
                if key == "failed" and not data.get("n_failed"):
                    continue
                if any(has_field(frame, key) for frame in frames):
                    fields.append(label)
    return fields or ["Default View"]


def topopt_view_mode(data, mode):
    """Return the field of a saved view, if the result has it."""
    if data.get("study_kind") == "lattice_infill":
        return "Lattice"
    mesh_mode = "Lattice" if data.get("generated_lattice") else "Recovered Surface"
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
    """Return the density result, which can still be shown after a lattice was created."""
    source = data.get("topology_source") or data
    if mode in {"Density", "Recovered Surface"} or str(mode).startswith("FEA Solid "):
        return source
    if mode == "CAD" and data.get("cad_shape") is None and data.get("shape") is None:
        return source
    return data


def activate_modal_mode(data, field):
    """Choose the shown mode and its scale.

    A structural result with buckling or modal steps shows its loaded shape
    again once a field other than a mode is selected.
    """
    shapes = data.get("mode_displacements_flat") or {}
    if not shapes:
        return
    modal = data.get("type") == "modal"
    if str(field).startswith("Mode "):
        number = int(str(field).split()[1])
        displacement = shapes.get(number, shapes.get(str(number)))
    elif modal or data.get("active_mode") is None or data.get("displacement_xyz") is None:
        return
    else:
        number, displacement = None, data["displacement_xyz"]
        if data.get("harmonic_phase_deg") is not None:
            from pylcss.cae.solver_backends.calculix_post import evaluate_harmonic_phase

            displacement = evaluate_harmonic_phase(displacement, data["displacement_imag"], data["harmonic_phase_deg"])
    if displacement is None:
        return
    displacement = np.asarray(displacement, dtype=float).reshape(-1)
    peak = float(np.max(np.linalg.norm(displacement.reshape(-1, 3), axis=1)))
    if number is not None and peak > 0:
        # Only the shape has a meaning, so its largest movement is 1.
        displacement, peak = displacement / peak, 1.0
    mesh = data.get("mesh")
    length = float(np.max(np.ptp(mesh.p, axis=1))) if mesh is not None else 1.0
    auto_scale = 0.05 * length / peak if peak > 0 else 1.0
    if number is None:
        auto_scale = float(np.clip(auto_scale, 1.0, 200.0))
    choice = data.get("_scale_choice")
    if choice is None:
        relative = np.isclose(result_deformation_scale(data), data.get("auto_deformation_scale", 1.0))
        choice = "Auto" if relative else ""
    if number is not None and choice not in MODE_SHAPE_CHOICES or number is None and choice in MODE_SHAPE_CHOICES:
        choice = "Auto"
    data.update(displacement=displacement, active_mode=number, auto_deformation_scale=auto_scale)
    if modal:
        data["peak_displacement"] = peak
    if choice in MODE_SHAPE_CHOICES:
        data["_scale_choice"] = choice
        data["deformation_scale"] = chosen_deformation_scale(choice, auto_scale)
    for mode in data.get("modes") or []:
        if modal and int(mode["mode"]) == number:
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


def ply_choices(data):
    """``(number, label)`` of the plies of a laminate, the bottom one first."""
    angles = data.get("ply_angles") if data.get("cell_plies") is not None else None
    return [(number, ply_label(number, angle)) for number, angle in enumerate(angles or [], start=1)]


def ply_label(number, angle):
    return tr("Ply {number} ({angle}°)", number=number, angle=f"{angle:g}")


def ply_masks(data, ply):
    """``(elements, nodes)`` of one ply as masks, or ``(None, None)`` for all plies."""
    plies = data.get("cell_plies")
    if not ply or plies is None or not np.any(plies == ply):
        return None, None
    mesh = data["mesh"]
    elements, nodes = plies == ply, np.zeros(np.asarray(mesh.p).shape[1], dtype=bool)
    nodes[np.asarray(mesh.t)[:, elements]] = True
    return elements, nodes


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
