# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Background workers for topology result tools: CAD build, lattice, export."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import numpy as np
from PySide6 import QtCore

logger = logging.getLogger(__name__)

__all__ = [
    "TopOptCadDisplayWorker",
    "TopOptCadPreviewWorker",
    "TopOptLatticeDisplayWorker",
    "TopOptLatticeWorker",
    "TopOptMeshExportWorker",
    "TopOptStepExportWorker",
]


#: STEP application protocol. AP242 is the current MBD schema and supersedes
#: AP214; OCCT still defaults to AP214IS, which is what this file used to
#: inherit silently.
STEP_SCHEMA = "AP242DIS"
#: Model units. Everything in PyLCSS is millimetres, and a STEP file that does
#: not say so is only correct by the receiving system's assumption.
STEP_UNIT = "MM"


def _write_step_shape(shape, path, product_name, require_solid=True):
    """Write STEP with declared units, schema and part name, and verify it.

    CadQuery's exporter sets only the pcurve and precision statics, so
    everything else fell through to OCCT's defaults: AP214IS, and a product
    name of "Open CASCADE STEP translator 7.8". That name is what the receiving
    CAD or PDM system shows as the part, so every body PyLCSS ever exported
    arrived labelled as the translator that wrote it.

    OCCT reads these statics when the writer is constructed, and 7.6 onward
    needs a writer to have existed before they take effect, hence the discarded
    one below. The write status is checked because ``Write`` reports failure by
    return code rather than by raising.

    The statics are process-global and shared with every other OCCT STEP write
    in this interpreter — CAD export and the temporary body the
    mesher hands to CalculiX among them — so they are restored afterwards. A
    topology export must not leave the next unrelated file carrying this part's
    name.
    """
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Writer

    solid = shape.val() if hasattr(shape, "val") else shape
    if not hasattr(solid, "exportStep"):
        raise RuntimeError(
            "The topology result did not produce a CAD body to write as STEP."
        )

    name = str(product_name or "").strip() or "PyLCSS topology result"
    settings = {
        "write.step.unit": STEP_UNIT,
        "write.step.schema": STEP_SCHEMA,
        "write.step.product.name": name,
    }
    STEPControl_Writer()
    previous = {key: Interface_Static.CVal_s(key) for key in settings}
    try:
        for key, value in settings.items():
            Interface_Static.SetCVal_s(key, value)
        from pylcss.cae.design_studio.topology_optimization.geometry.step_export import export_cad_model
        export_cad_model(solid, export_path=path, product_name=name,
                         require_solid=require_solid)
    finally:
        for key, value in previous.items():
            Interface_Static.SetCVal_s(key, value)
    return True


def _external_write_cad_step(
    payload,
    path,
    reconstruction_strategy="auto",
    product_name="",
):
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import (
        reconstruct_topopt_cad,
    )

    shape, report = reconstruct_topopt_cad(
        payload,
        source_geometry="Recovered Shape",
        reconstruction_strategy=str(reconstruction_strategy or "auto"),
        sew_tolerance=1e-4,
        return_report=True,
    )
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import require_step_export_ready
    require_step_export_ready(report)
    # The name comes from the caller's destination, not from ``path``: the
    # export writes to a temporary beside it and commits atomically, so
    # ``path`` here is ".bracket_a8f31c.step".
    return _write_step_shape(shape, path, product_name, require_solid=True)


def _external_write_cad_brep(payload, path, reconstruction_strategy="auto",
                             reconstruction_options=None, *, progress_callback=None):
    """Build the CAD body shared by viewing and export in an isolated process."""
    return _external_build_cad_brep(
        payload, path, reconstruction_strategy, reconstruction_options,
        progress_callback=progress_callback,
    )


def _external_build_cad_brep(payload, path, reconstruction_strategy,
                            reconstruction_options, *, progress_callback):
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import (
        reconstruct_topopt_cad,
    )

    options = dict(reconstruction_options or {})
    options.pop("preview_only", None)
    options.update(source_geometry="Recovered Shape",
                   reconstruction_strategy=str(reconstruction_strategy or "auto"),
                   return_report=True, progress_callback=progress_callback)
    options.setdefault("sew_tolerance", 1e-4)
    shape, report = reconstruct_topopt_cad(payload, **options)
    if progress_callback:
        progress_callback({"type": "topopt_progress", "status_only": True,
                           "stage": "CAD reconstruction — Preparing display mesh"}, None, 0, 0)
    body = shape.val() if hasattr(shape, "val") else shape
    try:
        report["_preview_mesh"] = _external_prepare_cad_display(body)
    except Exception:
        # Keep the body that could not be displayed, so the failure can be
        # reproduced from the diagnostics without rerunning the study.
        checkpoint = options.get("failure_checkpoint_dir")
        if checkpoint:
            from OCP.BRepTools import BRepTools
            os.makedirs(checkpoint, exist_ok=True)
            BRepTools.Write_s(body.wrapped, os.path.join(checkpoint, "cad_body.brep"))
        raise
    report["worker_pid"] = os.getpid()
    # Keep the transfer small: the prepared display mesh travels separately,
    # and importing BREP must not reimport OCC's triangulation as well.
    from OCP.BRepTools import BRepTools
    from OCP.TopTools import TopTools_FormatVersion_VERSION_1
    if not BRepTools.Write_s(body.wrapped, str(path), False, False,
                            TopTools_FormatVersion_VERSION_1):
        raise RuntimeError("Could not transfer the reconstructed CAD body")
    return report


def _external_prepare_cad_display(shape):
    """Prepare a complete native-face display mesh in the isolated CAD process."""
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import (
        tessellate_cad_absolute,
    )
    body = shape.val() if hasattr(shape, "val") else shape
    box = body.BoundingBox()
    tolerance = max(float(np.linalg.norm([box.xlen, box.ylen, box.zlen])) * 1e-3, 1e-7)
    face_count = len(body.Faces())
    if not face_count:
        raise ValueError("CAD display requires at least one native face")
    # Small valid trims can remain unmeshed at the normal preview deflection.
    # Retry once at a scale-relative finer deflection; the tessellator isolates
    # both topology and geometry on every call and scales the deflection of
    # an isolated face to its own size. Never display a partial body.
    display_parameters = ((tolerance, .3), (tolerance / 5., .1))
    for attempt, (deflection, angle) in enumerate(display_parameters):
        vertices, faces, face_ranges = tessellate_cad_absolute(
            body, deflection, angle, return_face_ranges=True,
            max_triangles=2_000_000, max_vertices=2_000_000,
            missing_face_mesh_parameters=display_parameters,
        )
        ranges = np.asarray(face_ranges)
        if ranges.shape != (face_count, 4):
            raise RuntimeError("CAD display tessellation does not match the native faces")
        missing = np.flatnonzero((ranges[:, 1] <= ranges[:, 0]) |
                                 (ranges[:, 3] <= ranges[:, 2]))
        if not len(missing):
            return {"vertices": vertices, "faces": faces, "face_ranges": face_ranges,
                    # Isolated faces can use either fixed display level;
                    # report conservative upper bounds plus the global pass.
                    "tessellation_tolerance": max(p[0] for p in display_parameters),
                    "tessellation_angular_tolerance": max(p[1] for p in display_parameters),
                    "tessellation_global_tolerance": deflection,
                    "tessellation_global_angular_tolerance": angle,
                    "tessellation_face_retry_parameters": display_parameters,
                    "tessellation_retry": bool(attempt)}
    indices = ", ".join(map(str, missing[:8]))
    if len(missing) > 8:
        indices += ", ..."
    raise RuntimeError(
        f"CAD display tessellation omitted {len(missing)} of {face_count} native faces "
        f"after a finer retry (face indices: {indices}). No partial display was returned."
    )


#: Chordal deviation as a fraction of the body's bounding-box diagonal. The
#: previous fixed 0.01 mm was calibrated for a part around 100 mm across and
#: silently changed meaning with size: on a 500 mm bracket it emitted five
#: times the triangles that deviation buys, and on a 10 mm fitting it was
#: coarser than the printer's own resolution.
STL_RELATIVE_TOLERANCE = 1.0e-4
#: Clamps in model units, so a tiny part still gets a usable mesh and a huge
#: one cannot ask for an unbounded triangle count.
STL_MINIMUM_TOLERANCE = 5.0e-4
STL_MAXIMUM_TOLERANCE = 0.25
#: Radians. Independent of size, so it is left fixed.
STL_ANGULAR_TOLERANCE = 0.1


def _tessellation_tolerance(shape) -> float:
    """Chordal tolerance scaled to the body being exported."""
    try:
        box = shape.BoundingBox()
        diagonal = float(
            np.linalg.norm([box.xlen, box.ylen, box.zlen])
        )
    except Exception:
        logger.debug("Could not measure the body; using the default STL tolerance.")
        return 0.01
    if not np.isfinite(diagonal) or diagonal <= 0.0:
        return 0.01
    return float(
        np.clip(
            diagonal * STL_RELATIVE_TOLERANCE,
            STL_MINIMUM_TOLERANCE,
            STL_MAXIMUM_TOLERANCE,
        )
    )


def _temporary_export_path(path: str | os.PathLike[str]) -> str:
    """Return a closed temporary file beside an export destination."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.stem}_",
        suffix=target.suffix,
        dir=target.parent,
    )
    os.close(descriptor)
    return temporary


def _cad_stl_boundary(vertices, faces):
    """Weld CAD seams at double roundoff without float32 or small-face removal."""
    import trimesh

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    sites, inverse = np.unique(vertices, axis=0, return_inverse=True)
    faces = inverse[faces]

    def boundary(points, triangles):
        corners = points[triangles]
        area = np.linalg.norm(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]), axis=1)
        return trimesh.Trimesh(points, triangles[area > 0.], process=False), int(np.count_nonzero(area == 0.))

    mesh, removed = boundary(sites, faces)
    weld_tolerance = 0.
    maximum_weld = 0.
    if not mesh.is_watertight:
        from scipy.spatial import cKDTree

        # Faces independently evaluate shared CAD edges. Only floating point
        # evaluation roundoff may be merged; model/tessellation tolerances
        # cannot justify losing a small preserved geometric feature.
        scale = max(float(np.max(np.abs(sites))), float(np.max(np.ptp(sites, axis=0))), np.finfo(float).tiny)
        weld_tolerance = 64 * np.finfo(float).eps * scale
        parents = np.arange(len(sites), dtype=np.int64)

        def root(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        for first, second in cKDTree(sites).query_pairs(weld_tolerance, output_type="ndarray"):
            a, b = root(first), root(second)
            if a != b:
                parents[max(a, b)] = min(a, b)
        remap = np.array([root(index) for index in range(len(sites))])
        maximum_weld = float(np.max(np.linalg.norm(sites-sites[remap], axis=1)))
        if maximum_weld > weld_tolerance:
            raise ValueError("CAD seam welding would exceed coordinate roundoff.")
        mesh, removed = boundary(sites, remap[faces])
    if (not mesh.is_watertight or not mesh.is_winding_consistent
            or not np.isfinite(mesh.volume) or mesh.volume <= 0):
        raise ValueError("CAD tessellation did not produce a closed, consistently oriented positive-volume STL mesh.")
    from pylcss.cae.design_studio.topology_optimization.geometry.mesh_screening import screen_mesh_intersections
    screening = screen_mesh_intersections(mesh.vertices, mesh.faces, include_boundary_contacts=False)
    if screening.get("screening_scope") != "full" or screening.get("self_intersecting_faces") != 0:
        raise ValueError("CAD tessellation has unresolved triangle intersections.")
    return mesh, {"removed_exact_zero_area_triangles": removed,
                  "seam_weld_tolerance": weld_tolerance,
                  "maximum_seam_vertex_displacement": maximum_weld,
                  "intersections": screening}


_STL_RECORD = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
_STL_WRITE_BATCH = 1_000_000


def _write_certified_stl(path, vertices, faces):
    """Write a binary STL and certify the boundary a reader gets back.

    Binary STL is what Inspire, Ansys and nTop export; an ASCII copy of a
    multi-million-triangle lattice is gigabytes of text. STL keeps float32
    corners, not indexed topology, so identical stored corners are welded and
    must close a consistently oriented, positive-volume boundary. A triangle
    whose corners the rounding merges has no area and is left out; a thin
    triangle with three distinct corners stays. A sliver narrower than the
    float32 spacing can also fold onto itself: two coincident triangles of
    opposite orientation at merged corners, which bound no volume and are left
    out as a pair. Any other coincidence stays and fails the check. Returns the
    written triangle count and the coordinate report.
    """
    import trimesh

    corners = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if (corners.ndim != 2 or corners.shape[1:] != (3,) or faces.ndim != 2 or faces.shape[1:] != (3,)
            or not len(faces) or not np.isfinite(corners).all()
            or faces.min() < 0 or faces.max() >= len(corners)):
        raise ValueError("The certified STL mesh contains invalid triangles.")
    # Adding zero turns -0.0 into 0.0, so equal coordinates weld bytewise.
    stored = corners.astype(np.float32) + np.float32(0.0)
    if not np.isfinite(stored).all():
        raise ValueError("STL coordinates exceed the single-precision range.")
    keys = np.ascontiguousarray(stored).view(np.dtype((np.void, 12))).ravel()
    _, first, site = np.unique(keys, return_index=True, return_inverse=True)
    sites = stored[first]
    welded = site.reshape(-1)[faces]
    distinct = (welded[:, 0] != welded[:, 1]) & (welded[:, 1] != welded[:, 2]) & (welded[:, 0] != welded[:, 2])
    welded = welded[distinct]
    # Only triangles at corners the rounding merged can newly coincide.
    merged = np.bincount(site.reshape(-1), minlength=len(sites)) > 1
    candidates = np.flatnonzero(merged[welded].any(axis=1))
    folded = np.zeros(len(welded), dtype=bool)
    if len(candidates) > 1:
        _, group, uses = np.unique(np.sort(welded[candidates], axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
        group = group.reshape(-1)
        paired = candidates[uses[group] == 2]
        paired = paired[np.argsort(group[uses[group] == 2], kind="stable")]
        first_of, second_of = welded[paired[0::2]], welded[paired[1::2]]
        same_orientation = np.zeros(len(first_of), dtype=bool)
        for shift in range(3):
            same_orientation |= np.all(np.roll(second_of, shift, axis=1) == first_of, axis=1)
        folded[paired[0::2][~same_orientation]] = True
        folded[paired[1::2][~same_orientation]] = True
        welded = welded[~folded]
    boundary = trimesh.Trimesh(sites.astype(np.float64), welded, process=False)
    if (not len(welded) or not boundary.is_watertight or not boundary.is_winding_consistent
            or not np.isfinite(boundary.volume) or boundary.volume <= 0):
        raise ValueError("The STL corners do not close a consistently oriented positive-volume boundary.")
    with open(path, "wb") as stream:
        stream.write(b"Binary STL exported by PyLCSS".ljust(80, b"\0"))
        stream.write(np.asarray([len(welded)], dtype="<u4").tobytes())
        for start in range(0, len(welded), _STL_WRITE_BATCH):
            triangles = sites[welded[start:start + _STL_WRITE_BATCH]]
            normals = np.cross((triangles[:, 1] - triangles[:, 0]).astype(np.float64),
                               (triangles[:, 2] - triangles[:, 0]).astype(np.float64))
            lengths = np.linalg.norm(normals, axis=1)
            np.divide(normals, lengths[:, None], out=normals, where=lengths[:, None] > 0)
            records = np.zeros(len(triangles), dtype=_STL_RECORD)
            records["normal"] = normals
            records["vertices"] = triangles
            records.tofile(stream)
    return len(welded), {
        "encoding": "binary_float32",
        "maximum_coordinate_rounding": float(np.max(np.abs(stored - corners))),
        "collapsed_triangles_omitted": int(np.count_nonzero(~distinct)),
        "folded_triangle_pairs_omitted": int(np.count_nonzero(folded)) // 2,
    }


def _commit_export(temporary: str, destination: str) -> None:
    """Atomically replace ``destination`` with a verified non-empty file."""
    if not os.path.isfile(temporary) or os.path.getsize(temporary) <= 0:
        raise RuntimeError("The exporter did not create a non-empty file.")
    os.replace(temporary, destination)


def _write_binary_stl(path: str, vertices: object, faces: object) -> int:
    """Write a validated binary STL and return its triangle count."""
    vertices_array = np.asarray(vertices, dtype=np.float32)
    faces_array = np.asarray(faces, dtype=np.int64)
    if vertices_array.ndim != 2 or vertices_array.shape[1:] != (3,):
        raise ValueError("STL vertices must have shape (n, 3).")
    if faces_array.ndim != 2 or faces_array.shape[1:] != (3,):
        raise ValueError("STL faces must have shape (n, 3).")
    if not len(vertices_array) or not len(faces_array):
        raise ValueError("The STL mesh does not contain any triangles.")
    if not np.isfinite(vertices_array).all():
        raise ValueError("STL vertices contain NaN or infinite coordinates.")
    if faces_array.min() < 0 or faces_array.max() >= len(vertices_array):
        raise ValueError("STL faces reference vertices outside the mesh.")

    triangles = vertices_array[faces_array]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1.0e-12):
        raise ValueError("STL contains a degenerate zero-area triangle.")
    normals /= lengths[:, None]

    records = np.empty(
        len(faces_array),
        dtype=np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("vertices", "<f4", (3, 3)),
                ("attribute", "<u2"),
            ]
        ),
    )
    records["normal"] = normals
    records["vertices"] = triangles
    records["attribute"] = 0
    with open(path, "wb") as stream:
        stream.write(b"Binary STL exported by PyLCSS".ljust(80, b"\0"))
        stream.write(np.asarray([len(records)], dtype="<u4").tobytes())
        records.tofile(stream)
    return int(len(records))


def _topopt_cad_payload(
    topo_output,
    *,
    density_cutoff=0.30,
    extrusion_axis="none",
    passive_regions=None,
):
    """Return the self-contained payload shared by preview and STEP export."""
    payload = dict(topo_output or {})
    payload["density_cutoff"] = float(density_cutoff or 0.30)
    regions = dict(passive_regions or {})
    if regions:
        payload["passive_regions"] = regions
    else:
        payload.setdefault("passive_regions", {})
    payload["extrusion_axis"] = str(extrusion_axis or "none").strip().lower()
    return payload


_LATTICE_INPUT_REFERENCE = "__pylcss_lattice_input_reference__"
# Path step to the n-th object held by a CadQuery Workplane, as from val().
_WORKPLANE_OBJECT = "__pylcss_workplane_object__"


def _lattice_job_input(result):
    """Send generation inputs, leaving analysis and viewer caches in Qt.

    Keep omitted keys as placeholders so the child's result delta still
    removes obsolete analysis fields when it is applied to the original solve.
    Unchanged metadata is restored from the parent, never from placeholders.
    """
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import topology_source

    source = topology_source(result)
    required = {
        "type", "density", "recovery_density", "design_density", "bounds",
        "recovery_cutoff", "density_cutoff", "passive_solid_mask",
        "passive_void_mask", "passive_regions", "cad_shape", "shape",
        "source_cad_shape", "mass", "volume", "source_volume",
        "physics_mode", "multibody", "lattice_optimization", "density_equivalent_volume",
        "lattice_existence", "lattice_cell_density", "target_vol_frac", "verification_criteria",
    }
    payload = {key: value if key in required else None for key, value in source.items()}
    recovered = source.get("recovered_shape")
    if isinstance(recovered, dict):
        payload["recovered_shape"] = _lattice_display_input(recovered)
    return payload


def _lattice_display_input(recovered):
    """Display preparation consumes triangles, never CAD or analysis caches."""
    return {key: recovered[key] for key in ("vertices", "faces") if key in recovered}


def _lattice_native_reference_paths(value, path=(), references=None):
    """Identify inherited CAD objects without transferring them back to Qt."""
    import cadquery as cq
    references = {} if references is None else references
    if isinstance(value, (cq.Shape, cq.Workplane)):
        references.setdefault(id(value), path)
        for index, item in enumerate(getattr(value, "objects", ()) if isinstance(value, cq.Workplane) else ()):
            if isinstance(item, cq.Shape):
                references.setdefault(id(item), path + (_WORKPLANE_OBJECT, index))
    elif isinstance(value, dict):
        for key, item in value.items():
            _lattice_native_reference_paths(item, path + (key,), references)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _lattice_native_reference_paths(item, path + (index,), references)
    return references


def _encode_lattice_references(value, references, *, new_bodies=False):
    """Replace inherited CAD objects by their input paths.

    With *new_bodies*, CAD objects made by the job stay in place for the
    job's BREP result transfer; otherwise they are an error.
    """
    import cadquery as cq
    if isinstance(value, (cq.Shape, cq.Workplane)):
        if id(value) in references:
            return {_LATTICE_INPUT_REFERENCE: references[id(value)]}
        if new_bodies:
            return value
        raise RuntimeError("Lattice generation returned an unexpected native CAD object")
    if isinstance(value, dict):
        return {key: _encode_lattice_references(item, references, new_bodies=new_bodies) for key, item in value.items()}
    if isinstance(value, list):
        return [_encode_lattice_references(item, references, new_bodies=new_bodies) for item in value]
    if isinstance(value, tuple):
        return tuple(_encode_lattice_references(item, references, new_bodies=new_bodies) for item in value)
    return value


def _decode_lattice_references(value, source):
    if isinstance(value, dict):
        if set(value) == {_LATTICE_INPUT_REFERENCE}:
            original = source
            keys = iter(value[_LATTICE_INPUT_REFERENCE])
            for key in keys:
                original = original.objects[next(keys)] if key == _WORKPLANE_OBJECT else original[key]
            return original
        return {key: _decode_lattice_references(item, source) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_lattice_references(item, source) for item in value]
    if isinstance(value, tuple):
        return tuple(_decode_lattice_references(item, source) for item in value)
    return value


def _external_generate_lattice(result, settings, *, progress_callback=None):
    """Generate physical cells in the isolated process; return a data delta."""
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
        generate_lattice_geometry, topology_source,
    )
    source = topology_source(result)
    output = generate_lattice_geometry(result, settings, progress_callback=progress_callback)
    # Prepare the bounded preview before the full manufacturing mesh leaves
    # the generation process. Keep native display filters in their own child:
    # a reducer crash must not discard the completed manufacturing mesh.
    from .cad_background import run_cad_job
    try:
        output["lattice_preview_mesh"] = run_cad_job(
            "lattice_display",
            _lattice_display_input(output["recovered_shape"]),
            output["generated_lattice"]["settings"].get("lattice_quality") or "High",
            progress_callback=progress_callback,
        )
    except Exception as exc:
        # Preview failure must not discard a valid manufacturing/export mesh.
        output["_lattice_display_error"] = str(exc)
        logger.exception("Could not prepare lattice display")
    # Retain the application's original CAD context. Reimporting an unchanged
    # fitted body through OCC's binary pickle is unnecessary and can fail.
    updates = {key: value for key, value in output.items()
               if key != "topology_source" and (key not in source or value is not source[key])}
    return {
        "updates": _encode_lattice_references(updates, _lattice_native_reference_paths(source)),
        "removed_keys": tuple(key for key in source if key not in output),
        "worker_pid": os.getpid(),
    }


def _external_lattice_infill(name, values, design_domain, *, progress_callback=None):
    """Build a lattice infill in the isolated process; inherited CAD bodies return as references."""
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_infill import LatticeInfillSettings

    def stage(info, _density=None, step=0, total=0):
        # Only stage names cross the process boundary; previews stay here.
        if callable(progress_callback) and isinstance(info, dict) and isinstance(info.get("stage"), str):
            progress_callback({"status_only": True, "stage": info["stage"]}, None, int(step or 0), int(total or 0))

    settings = LatticeInfillSettings(name, values)
    settings.inputs = {"design_domain": design_domain}
    output = settings.run(progress_callback=stage)
    if output is None:
        raise ValueError(settings.get_error() or "Lattice infill did not produce a result.")
    # As for Generate Lattice: Qt only draws a bounded preview of the cells.
    from pylcss.cae.design_studio.topology_optimization.geometry.lattice_display import lattice_display_quality
    from .cad_background import run_cad_job
    try:
        output["lattice_preview_mesh"] = run_cad_job(
            "lattice_display", _lattice_display_input(output["recovered_shape"]),
            lattice_display_quality(output), progress_callback=progress_callback)
    except Exception as exc:
        output["_lattice_display_error"] = str(exc)
        logger.exception("Could not prepare lattice display")
    references = _lattice_native_reference_paths({"design_domain": design_domain})
    # CAD bodies made here (e.g. a compound of assembly parts) return as BREP.
    return {"output": _encode_lattice_references(output, references, new_bodies=True), "values": settings.values()}


def run_lattice_infill_job(settings, progress_callback=None, cancel_callback=None):
    """Run Lattice Infill settings in the CAD worker process.

    The interface thread only waits on the process, so it stays responsive,
    and Stop ends the process at once. Returns None when stopped or failed;
    a failure reason is left on *settings*.
    """
    from .cad_background import CadJobCancelled, run_cad_job

    design_domain = settings.inputs.get("design_domain")
    try:
        transfer = run_cad_job("lattice_infill", settings.properties()["name"], settings.values(), design_domain,
                               progress_callback=progress_callback, cancel_callback=cancel_callback)
    except CadJobCancelled:
        return None
    except Exception as exc:
        settings.set_error(str(exc))
        return None
    # The build grid chosen in the worker is part of the study's settings.
    settings.update({key: value for key, value in transfer["values"].items()
                     if value != settings.get_property(key)})
    return _decode_lattice_references(transfer["output"], {"design_domain": design_domain})


def _external_run_topopt(name, values, inputs, solved_result=None, *, progress_callback=None):
    """Run topology optimization & surface recovery in an isolated subprocess.

    With *solved_result* only the result geometry is rebuilt.
    """
    from time import monotonic
    from pylcss.cae.design_studio.topology_optimization.integration.topology_settings import (
        TopologyOptimizationSettings,
    )

    last_preview = 0.0

    def relay(info, density=None, step=0, total=0):
        nonlocal last_preview
        if not callable(progress_callback) or not isinstance(info, dict):
            return
        step_i, total_i = int(step or 0), int(total or 0)
        if info.get("type") == "topopt_voxel" and not info.get("status_only"):
            now = monotonic()
            is_final = "finished" in str(info.get("stage", "")).lower() or (total_i > 0 and step_i >= total_i)
            if is_final or (now - last_preview) >= 0.5:
                last_preview = now
                compact = {
                    k: v
                    for k, v in info.items()
                    if k in {
                        "type", "stage", "density", "bounds", "origin", "voxel_size",
                        "density_cutoff", "display_density_cutoff", "visualization_mode",
                        "recovered_shape", "study_kind", "iteration", "compliance",
                        "volfrac", "change", "target_vol_frac", "final_vol_frac",
                    }
                }
                if "density" in compact and compact["density"] is not None:
                    compact["density"] = np.asarray(compact["density"], dtype=np.float32)
                progress_callback({"_preview_payload": compact, "stage": str(info.get("stage") or "")}, None, step_i, total_i)
                return
        stage = info.get("stage")
        if isinstance(stage, str):
            progress_callback({"status_only": True, "stage": stage}, None, step_i, total_i)

    settings = TopologyOptimizationSettings(name, values)
    settings.inputs = dict(inputs or {})
    output = settings.run(progress_callback=relay, solved_result=solved_result)
    if output is None:
        raise ValueError(settings.get_error() or "Topology optimization did not produce a result.")
    design_domain = settings.inputs.get("design_domain")
    references = _lattice_native_reference_paths({"design_domain": design_domain}) if design_domain is not None else {}
    return {
        "output": _encode_lattice_references(output, references, new_bodies=True),
        "values": settings.values(),
        "resolved_voxel_meshing": dict(getattr(settings, "_resolved_voxel_meshing", {}) or {}),
    }


def run_topopt_job(settings, progress_callback=None, cancel_callback=None, *, solved_result=None):
    """Run Topology Optimization in an isolated worker process off the GUI GIL.

    *solved_result*, the ``solver_result`` of an earlier output of the same
    settings, rebuilds only the result geometry.
    """
    from .cad_background import CadJobCancelled, run_cad_job

    inputs = dict(settings.inputs or {})
    design_domain = inputs.get("design_domain")
    try:
        transfer = run_cad_job(
            "topopt",
            settings.properties()["name"],
            settings.values(),
            inputs,
            solved_result,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
    except CadJobCancelled:
        return None
    except Exception as exc:
        settings.set_error(str(exc))
        return None
    settings.update({
        key: value
        for key, value in transfer.get("values", {}).items()
        if value != settings.get_property(key)
    })
    if transfer.get("resolved_voxel_meshing"):
        settings._resolved_voxel_meshing = dict(transfer["resolved_voxel_meshing"])
    base_refs = {"design_domain": design_domain} if design_domain is not None else {}
    return _decode_lattice_references(transfer["output"], base_refs)


def _external_run_shape_opt(study_dict, project_dir, *, progress_callback=None):
    """Run Shape & Size Optimization (COBYLA) inside an isolated worker process."""
    from pylcss.cae.studies.model import Study
    from pylcss.cae.studies.runner import GeometryCache
    from pylcss.cae.studies.shape_optimization import run_shape_optimization

    study = Study.from_dict(dict(study_dict), project_dir)
    result = run_shape_optimization(
        study,
        GeometryCache(),
        progress_callback=progress_callback,
    )
    for payload in result.results.values():
        if isinstance(payload, dict) and isinstance(payload.get("shape_opt"), dict):
            payload["shape_opt"]["worker_pid"] = os.getpid()
    return result


def run_shape_opt_job(study, progress_callback=None, cancel_callback=None):
    """Run Shape & Size Optimization in an isolated background subprocess off the GUI GIL."""
    from pylcss.cae.studies.runner import StudyCancelled
    from .cad_background import CadJobCancelled, run_cad_job

    try:
        return run_cad_job(
            "shape_opt",
            study.to_dict(),
            study.project_dir,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
    except CadJobCancelled as exc:
        raise StudyCancelled(str(exc)) from exc


def _external_build_non_design(enabled, raw_regions, design_domain):
    """Build and pre-tessellate non-design face layers in an isolated subprocess."""
    from types import SimpleNamespace
    from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import (
        private_cad_mesh_copy,
    )
    from pylcss.cae.design_studio.topology_optimization.geometry.non_design import (
        non_design_payloads,
    )

    props = {
        "non_design_enabled": bool(enabled),
        "non_design_regions": str(raw_regions or "[]"),
    }
    stub = SimpleNamespace(get_property=lambda key, default=None: props.get(key, default))
    payloads = non_design_payloads(stub, design_domain)
    meshes = []
    for entry in payloads:
        layer = entry["geometry"]
        vertices, triangles = private_cad_mesh_copy(layer).tessellate(0.05, 0.1)
        np_verts = np.ascontiguousarray(
            [(v.x, v.y, v.z) for v in vertices], dtype=np.float64
        ).reshape(-1, 3)
        np_tris = np.ascontiguousarray(triangles, dtype=np.int64).reshape(-1, 3)
        meshes.append({"vertices": np_verts, "triangles": np_tris})
    return {"payloads": payloads, "meshes": meshes}


def run_non_design_job(enabled, raw_regions, design_domain, *, cancel_callback=None):
    """Compute non-design OCCT face layers and tessellations in a child process."""
    from .cad_background import run_cad_job

    return run_cad_job(
        "non_design",
        bool(enabled),
        str(raw_regions or "[]"),
        design_domain,
        cancel_callback=cancel_callback,
    )


def _external_prepare_lattice_display(recovered, quality="High", *, progress_callback=None):
    from pylcss.cae.design_studio.topology_optimization.geometry.lattice_display import prepare_lattice_display
    if progress_callback:
        progress_callback({'status_only': True, 'stage': 'Preparing lattice display'}, None, 0, 0)
    return prepare_lattice_display(recovered, quality=quality)


def _restore_lattice_output(result, transfer):
    from pylcss.cae.design_studio.topology_optimization.integration.lattice_optimization import (
        _copy_containers, topology_source,
    )
    source = topology_source(result)
    output = dict(source)
    for key in transfer["removed_keys"]:
        output.pop(key, None)
    output.update(_decode_lattice_references(transfer["updates"], source))
    archived = _copy_containers(source)
    output["topology_source"] = archived
    output["generated_lattice"]["worker_pid"] = transfer["worker_pid"]
    return output


class TopOptLatticeWorker(QtCore.QThread):
    """Generate cells from a saved solve while the inspector stays responsive."""

    lattice_finished = QtCore.Signal(object)
    lattice_error = QtCore.Signal(str)
    lattice_cancelled = QtCore.Signal()
    lattice_progress = QtCore.Signal(object, object, int, int)

    def __init__(self, result, settings, parent=None):
        super().__init__(parent)
        self.result = result
        self.settings = dict(settings)

    def run(self):
        from .cad_background import CadJobCancelled, run_cad_job
        try:
            if self.isInterruptionRequested():
                raise CadJobCancelled("Lattice generation cancelled")
            transfer = run_cad_job(
                "lattice", _lattice_job_input(self.result), self.settings,
                cancel_callback=self.isInterruptionRequested,
                progress_callback=self.lattice_progress.emit,
            )
            if self.isInterruptionRequested():
                raise CadJobCancelled("Lattice generation cancelled")
            output = _restore_lattice_output(self.result, transfer)
            if self.isInterruptionRequested():
                raise CadJobCancelled("Lattice generation cancelled")
            self.lattice_finished.emit(output)
        except (InterruptedError, CadJobCancelled):
            self.lattice_cancelled.emit()
        except Exception as exc:
            logger.exception("TopOpt lattice generation failed")
            self.lattice_error.emit(str(exc))


class TopOptLatticeDisplayWorker(QtCore.QThread):
    """Prepare a saved lattice's missing display cache outside Qt/native state."""

    display_finished = QtCore.Signal(object)
    display_error = QtCore.Signal(str)
    display_cancelled = QtCore.Signal()

    def __init__(self, recovered, *, quality="High", parent=None):
        super().__init__(parent)
        self.recovered = recovered
        self.quality = quality

    def run(self):
        from .cad_background import CadJobCancelled, run_cad_job
        try:
            if self.isInterruptionRequested():
                raise CadJobCancelled('Lattice display cancelled')
            display = run_cad_job('lattice_display', _lattice_display_input(self.recovered),
                                  self.quality,
                                  cancel_callback=self.isInterruptionRequested)
            if self.isInterruptionRequested():
                raise CadJobCancelled('Lattice display cancelled')
            self.display_finished.emit(display)
        except CadJobCancelled:
            self.display_cancelled.emit()
        except Exception as exc:
            self.display_error.emit(str(exc))


class TopOptCadDisplayWorker(QtCore.QThread):
    """Restore a missing display cache without rebuilding or meshing on Qt."""

    display_finished = QtCore.Signal(object)
    display_error = QtCore.Signal(str)
    display_cancelled = QtCore.Signal()
    display_progress = QtCore.Signal(object, object, int, int)

    def __init__(self, shape, *, parent=None):
        super().__init__(parent)
        self.shape = shape
        self.preview_mesh = None

    def run(self):
        from .cad_background import CadJobCancelled, run_cad_job
        try:
            if self.isInterruptionRequested():
                raise CadJobCancelled("CAD display cancelled")
            self.display_progress.emit(
                {"type": "topopt_progress", "status_only": True,
                 "stage": "Preparing CAD display in the background"}, None, 0, 0)
            self.preview_mesh = run_cad_job(
                "display_mesh", self.shape, cancel_callback=self.isInterruptionRequested)
            self.display_finished.emit(self.preview_mesh)
        except CadJobCancelled:
            self.display_cancelled.emit()
        except Exception as exc:
            self.display_error.emit(str(exc))


class TopOptCadPreviewWorker(QtCore.QThread):
    """Build the real TopOpt CAD body without blocking the viewer."""

    preview_finished = QtCore.Signal(object, object)
    preview_error = QtCore.Signal(str)
    preview_cancelled = QtCore.Signal()
    preview_progress = QtCore.Signal(object, object, int, int)

    def __init__(
        self,
        topo_output,
        *,
        density_cutoff=0.30,
        extrusion_axis="none",
        passive_regions=None,
        reconstruction_strategy="auto",
        parent=None,
    ):
        super().__init__(parent)
        self.topo_output = dict(topo_output or {})
        self.density_cutoff = float(density_cutoff or 0.30)
        self.extrusion_axis = str(extrusion_axis or "none").strip().lower()
        self.passive_regions = dict(passive_regions or {})
        self.reconstruction_strategy = str(
            reconstruction_strategy or "auto"
        ).strip().lower()
        self.preview_mesh = None

    def run(self):
        from .cad_background import CadJobCancelled, reconstruct_cad_in_background
        try:
            payload = _topopt_cad_payload(
                self.topo_output,
                density_cutoff=self.density_cutoff,
                extrusion_axis=self.extrusion_axis,
                passive_regions=self.passive_regions,
            )
            shape, report, self.preview_mesh = reconstruct_cad_in_background(
                payload, reconstruction_strategy=self.reconstruction_strategy,
                progress_callback=self.preview_progress.emit,
                cancel_callback=self.isInterruptionRequested,
            )
            self.preview_finished.emit(shape, report)
        except CadJobCancelled:
            self.preview_cancelled.emit()
        except Exception as exc:
            import traceback

            traceback.print_exc()
            self.preview_error.emit(str(exc))


class TopOptMeshExportWorker(QtCore.QThread):
    """Coordinate isolated topology STL/3MF export without blocking Qt."""

    export_finished = QtCore.Signal(object)
    export_error = QtCore.Signal(str)
    export_cancelled = QtCore.Signal()

    def __init__(
        self,
        path,
        *,
        cad_shape=None,
        recovered_shape=None,
        topology_result=None,
        structure_options=None,
        member_plan=None,
        export_format="stl",
        parent=None,
    ):
        super().__init__(parent)
        self.path = str(path)
        self.cad_shape = cad_shape
        self.recovered_shape = recovered_shape
        self.topology_result = dict(topology_result or {})
        self.structure_options = structure_options
        self.member_plan = member_plan
        self.export_format = str(export_format).lower()

    def _export_stl(self, temporary: str) -> dict[str, object]:
        # Exact CAD restoration can add material/bores beyond the recovered
        # voxel contour. Once validated, export that final body rather than
        # silently returning to the earlier approximated manufacturing mesh.
        report = self.topology_result.get("cad_reconstruction") or {}
        integration = report.get("stages", {}).get("solid_integration", {})
        non_design = integration.get("non_design", {})
        restored_cad = (
            all(report.get(key) is True for key in ("valid", "is_solid", "export_ready"))
            and report.get("validation_status") == "passed"
            and non_design.get("applied") is True
            and non_design.get("source_cad_applied") is True
            and not non_design.get("error")
        )
        recovered = self.recovered_shape
        if not isinstance(recovered, dict):
            recovered = self.topology_result.get("recovered_shape")
        if isinstance(recovered, dict):
            self.recovered_shape = recovered
        cad_tessellation_failure = None
        if self.cad_shape is not None and (restored_cad or not self.topology_result):
            try:
                return self._export_cad_stl(temporary, restored_cad, non_design)
            except (ValueError, RuntimeError, MemoryError) as error:
                if not self.topology_result:
                    raise
                cad_tessellation_failure = str(error)
                logger.warning('CAD STL tessellation rejected; checking preserved recovered boundary: %s', error)

        try:
            return self._export_recovered_stl(temporary, cad_tessellation_failure)
        except (ValueError, RuntimeError, MemoryError) as error:
            if cad_tessellation_failure:
                raise ValueError(f'CAD tessellation was rejected ({cad_tessellation_failure}); '
                                 f'the recovered STL fallback also failed: {error}') from error
            raise

    def _export_cad_stl(self, temporary, restored_cad, non_design):
        from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import (
            tessellate_cad_absolute,
        )

        shape = (
            self.cad_shape.val()
            if hasattr(self.cad_shape, "val")
            else self.cad_shape
        )
        from OCP.BRep import BRep_Tool
        if (not shape.isValid() or not shape.Solids()
                or not all(BRep_Tool.IsClosed_s(shell.wrapped) for shell in shape.Shells())):
            raise ValueError("CAD STL export requires a valid closed solid, not a fitted surface preview.")
        tolerance = _tessellation_tolerance(shape)
        vertices, triangles = tessellate_cad_absolute(
            shape, tolerance, STL_ANGULAR_TOLERANCE,
            max_triangles=2_000_000 if self.topology_result else None,
            max_vertices=2_000_000 if self.topology_result else None,
        )
        mesh, tessellation_validation = _cad_stl_boundary(vertices, triangles)
        vertices, triangles = mesh.vertices, mesh.faces
        triangle_count, coordinates = _write_certified_stl(temporary, vertices, triangles)
        preservation = {
            "method": "Tessellation of the final CAD solid",
            "exact_cad_restoration_applied": restored_cad,
            "source_cad_applied": non_design.get("source_cad_applied") if restored_cad else None,
            "chordal_tolerance": tolerance,
        }
        return {
            "format": "stl",
            "path": self.path,
            "triangles": triangle_count,
            "chordal_tolerance": tolerance,
            "relative_occ_deflection": False,
            **coordinates,
            "tessellation_validation": tessellation_validation,
            "recovered_shape": None,
            "stl_shape": {"vertices": vertices, "faces": triangles,
                          "non_design_preservation": preservation},
            "source": "Validated restored CAD boundary" if restored_cad else "CAD solid boundary",
            "non_design_preservation": preservation,
        }

    def _export_recovered_stl(self, temporary, cad_tessellation_failure=None):
        recovered = self.recovered_shape
        computed_here = not isinstance(recovered, dict)
        if computed_here and self.topology_result:
            field = (
                self.topology_result.get("recovery_density")
                if self.topology_result.get("recovery_density") is not None
                else self.topology_result.get("density")
            )
            if field is not None:
                from pylcss.cae.design_studio.topology_optimization.geometry.cad_features import _payload_bounds
                from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import _structure_options

                bounds = _payload_bounds(self.topology_result)
                cutoff = float(
                    self.topology_result.get("recovery_cutoff")
                    or self.topology_result.get("density_cutoff")
                    or 0.5
                )
                try:
                    from pylcss.cae.design_studio.topology_optimization.geometry.surface_recovery import (
                        _recover_voxel_shape,
                    )
                    from pylcss.cae.design_studio.topology_optimization.geometry.recovery_payload import (
                        surface_recovery_constraints,
                    )
                    recovered = _recover_voxel_shape(
                        np.asarray(field, dtype=float),
                        bounds,
                        cutoff,
                        **surface_recovery_constraints(self.topology_result),
                        extrusion_axis=self.topology_result.get("extrusion_axis") or "none",
                        structure_options=_structure_options(self.topology_result, self.structure_options),
                        member_plan=self.member_plan,
                    )
                    if isinstance(recovered, dict):
                        self.recovered_shape = recovered
                except Exception:
                    logger.debug("Failed on-demand surface recovery in export worker", exc_info=True)
        if not isinstance(recovered, dict):
            raise ValueError("The topology result has no recovered mesh to export.")
        vertices = np.asarray(recovered.get("vertices"), dtype=float)
        faces = np.asarray(recovered.get("faces"), dtype=int)

        import trimesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
            raise ValueError("The recovered manufacturing boundary must be closed and consistently oriented.")
        reduction = recovered.get("mesh_reduction")
        previous_restoration = (recovered.get("preserved_geometry") or {}).get("surface_restoration") or {}
        if reduction is None and previous_restoration.get("certified") is not True:
            from pylcss.cae.design_studio.topology_optimization.geometry.mesh_reduction import compact_mesh
            vertices, faces, reduction = compact_mesh(
                mesh.vertices, mesh.faces, tolerance=float(np.linalg.norm(mesh.extents))*1e-3)
        else:
            vertices, faces = mesh.vertices, mesh.faces
        from pylcss.cae.design_studio.topology_optimization.geometry.preserved_surface import (
            restore_preserved_surface,
        )
        vertices, faces, preservation = restore_preserved_surface(
            vertices, faces, dict(self.topology_result, recovered_shape=recovered),
            validate_only=previous_restoration.get("certified") is True,
            sampling_cache=(recovered.get("preserved_surface_sampling")
                            if previous_restoration.get("certified") is True else None),
        )
        # Keep frozen sampled operands out of public export diagnostics. The
        # original recovery owns its private cache; this export does not alter it.
        preservation.pop("_sampling_cache", None)
        if preservation.get("certified") is not True:
            raise ValueError("The recovered STL boundary did not pass preserved-region certification.")
        if cad_tessellation_failure and preservation.get("source_cad_applied") is not True:
            raise ValueError('CAD tessellation failed and the recovered boundary lacks its original CAD source certificate.')
        preservation = dict(preservation, exact_cad_restoration_applied=False)
        # Restoration follows simplification. Retain its original CAD region
        # boundaries in both the STL and its display; never simplify. The
        # writer certifies the closed boundary as stored in the file.
        triangle_count, coordinates = _write_certified_stl(temporary, vertices, faces)
        warning = (f'CAD tessellation was rejected: {cad_tessellation_failure} '
                   'STL uses the recovered surface with certified tessellated original CAD regions.'
                   if cad_tessellation_failure else None)
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_display import lattice_cell_result
        return {
            "format": "stl", "path": self.path, "triangles": triangle_count,
            **coordinates,
            "source": ("Recovered boundary with certified tessellated CAD regions"
                       if preservation.get("applied") else "Recovered manufacturing boundary"),
            "cad_tessellation_fallback": bool(cad_tessellation_failure),
            "cad_tessellation_error": cad_tessellation_failure,
            "warnings": [warning] if warning else [],
            "mesh_reduction": reduction,
            # Only a surface recovered here is new to the caller.
            "recovered_shape": recovered if computed_here else None,
            # Lattice cells display their prepared preview; never ship the
            # full manufacturing mesh back for display.
            "stl_shape": (None if lattice_cell_result(self.topology_result) else
                          {"vertices": vertices, "faces": faces,
                           "non_design_preservation": preservation}),
            "non_design_preservation": preservation,
        }

    def _export_inp(self, temporary: str) -> dict[str, object]:
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_infill_fea import write_infill_inp

        details = write_infill_inp(self.topology_result, temporary)
        details["path"] = self.path
        return details

    def _export_faceted_step(self, temporary: str) -> dict[str, object]:
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_infill_fea import (
            write_infill_faceted_step,
        )

        details = write_infill_faceted_step(self.topology_result, temporary)
        details["path"] = self.path
        return details

    def _export_3mf(self, temporary: str) -> dict[str, object]:
        from pylcss.cae.design_studio.topology_optimization.geometry.cad_reconstruction import (
            build_topopt_beam_lattice,
        )
        from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import (
            write_beam_lattice_3mf,
            topopt_export_formats,
        )

        if "3MF" not in topopt_export_formats(self.topology_result):
            raise ValueError("3MF members would omit preserved material. Export the complete body as STEP or STL.")
        lattice = build_topopt_beam_lattice(
            self.topology_result,
            self.structure_options,
            self.member_plan,
        )
        write_beam_lattice_3mf(temporary, lattice)
        return {
            "format": "3mf",
            "path": self.path,
            "beams": int(len(lattice.beams)),
            "nodes": int(len(lattice.nodes)),
        }

    def run(self):
        temporary = ""
        try:
            temporary = _temporary_export_path(self.path)
            from .cad_background import CadJobCancelled, run_cad_job

            # Strip display/analysis caches that are never needed for STL/3MF
            # generation so parent QThread pickling stays fast and light.
            skip_keys = {
                "cad_preview_mesh", "lattice_preview_mesh", "validation",
                "_geometry_fingerprint_cache", "_beam_lattice_surface",
                "design_domain", "shape", "cad_shape",
            }
            if self.recovered_shape is not None:
                skip_keys.add("recovered_shape")
            pruned_result = {
                k: v for k, v in self.topology_result.items() if k not in skip_keys
            }

            # OCC can retain the GIL in tessellation even inside QThread, and
            # cleaning a shared shape also invalidates the viewer's mesh.
            # Pickling gives the child its own CAD body and recovery arrays.
            details = run_cad_job("mesh", {
                "path": self.path,
                "cad_shape": self.cad_shape,
                "recovered_shape": self.recovered_shape,
                "topology_result": pruned_result,
                "structure_options": self.structure_options,
                "member_plan": self.member_plan,
                "export_format": self.export_format,
            }, temporary, cancel_callback=self.isInterruptionRequested)
            if self.isInterruptionRequested():
                self.export_cancelled.emit()
                return
            _commit_export(temporary, self.path)
            temporary = ""
            self.export_finished.emit(details)
        except Exception as exc:
            if self.isInterruptionRequested() or type(exc).__name__ == "CadJobCancelled":
                self.export_cancelled.emit()
                return
            logger.exception("Topology %s export failed", self.export_format.upper())
            self.export_error.emit(str(exc))
        finally:
            if temporary and os.path.exists(temporary):
                try:
                    os.remove(temporary)
                except OSError:
                    pass


class TopOptStepExportWorker(QtCore.QThread):
    """Background worker for TopOpt STEP export."""

    export_finished = QtCore.Signal(str)
    export_error = QtCore.Signal(str)
    export_cancelled = QtCore.Signal()

    def __init__(
        self,
        topo_output,
        path,
        *,
        density_cutoff=0.30,
        extrusion_axis="none",
        passive_regions=None,
        reconstruction_strategy="auto",
        cached_shape=None,
        parent=None,
    ):
        super().__init__(parent)
        self.topo_output = dict(topo_output or {})
        self.path = str(path)
        self.density_cutoff = float(density_cutoff or 0.30)
        self.extrusion_axis = str(extrusion_axis or "none").strip().lower()
        self.passive_regions = dict(passive_regions or {})
        self.reconstruction_strategy = str(
            reconstruction_strategy or "auto"
        ).strip().lower()
        self.cached_shape = cached_shape
        self.reconstruction_report = None
        self.preview_mesh = None

    @staticmethod
    def _bounds_tuple(bounds_payload):
        if (
            isinstance(bounds_payload, dict)
            and "min" in bounds_payload
            and "max" in bounds_payload
        ):
            mins = np.asarray(bounds_payload["min"], dtype=float)
            maxs = np.asarray(bounds_payload["max"], dtype=float)
            if mins.size >= 3 and maxs.size >= 3 and np.all(maxs[:3] > mins[:3]):
                return mins[:3], maxs[:3]
        return None

    def run(self):
        temporary = ""
        try:
            from pylcss.cae.design_studio.topology_optimization.geometry.lattice_cad import topopt_export_formats
            from pylcss.cae.design_studio.topology_optimization.geometry.cad_config import require_step_export_ready
            if "STEP" not in topopt_export_formats(self.topo_output):
                raise ValueError("Export this complete lattice body as STL. A supported CAD representation including all its material is not available.")
            if self.cached_shape is not None:
                require_step_export_ready(self.topo_output.get("cad_reconstruction"))
            temporary = _temporary_export_path(self.path)
            product_name = Path(self.path).stem
            from .cad_background import run_cad_job

            if self.cached_shape is not None:
                # Cached exports need the same isolation as a fresh fit: STEP
                # transfer, validation and OCC's global settings can stall Qt.
                run_cad_job(
                    "step_shape", self.cached_shape, temporary, product_name,
                    True,
                    cancel_callback=self.isInterruptionRequested,
                )
            else:
                payload = _topopt_cad_payload(
                    self.topo_output,
                    density_cutoff=self.density_cutoff,
                    extrusion_axis=self.extrusion_axis,
                    passive_regions=self.passive_regions,
                )

                # An export can be the first request for CAD. Retain that
                # constructed body so the next export uses the same cache as a
                # solve or CAD preview, instead of fitting it again.
                from .cad_background import reconstruct_cad_in_background
                self.cached_shape, self.reconstruction_report, self.preview_mesh = reconstruct_cad_in_background(
                    payload, reconstruction_strategy=self.reconstruction_strategy,
                    cancel_callback=self.isInterruptionRequested,
                )
                require_step_export_ready(self.reconstruction_report)
                run_cad_job(
                    "step_shape", self.cached_shape, temporary, product_name,
                    True,
                    cancel_callback=self.isInterruptionRequested,
                )

            if self.isInterruptionRequested():
                self.export_cancelled.emit()
                return
            _commit_export(temporary, self.path)
            temporary = ""
            self.export_finished.emit(self.path)
        except Exception as exc:
            if self.isInterruptionRequested() or type(exc).__name__ == "CadJobCancelled":
                self.export_cancelled.emit()
                return
            logger.exception("Topology STEP export failed")
            self.export_error.emit(str(exc))
        finally:
            if temporary and os.path.exists(temporary):
                try:
                    os.remove(temporary)
                except OSError:
                    pass


def _external_write_cad_mesh(options, temporary):
    """Run mesh recovery/tessellation only in the private CAD subprocess."""
    exporter = TopOptMeshExportWorker(**options)
    if exporter.export_format == "stl":
        details = exporter._export_stl(temporary)
    elif exporter.export_format == "3mf":
        details = exporter._export_3mf(temporary)
    elif exporter.export_format == "inp":
        details = exporter._export_inp(temporary)
    elif exporter.export_format == "fstep":
        details = exporter._export_faceted_step(temporary)
    else:
        raise ValueError(f"Unsupported topology export: {exporter.export_format}.")
    details["worker_pid"] = os.getpid()
    return details


def _pre_tessellate_cad_dict(shape):
    """Build display triangulation dict inside the isolated CAD worker process."""
    try:
        topo_shape = shape.toCompound() if hasattr(shape, "toCompound") else (
            shape.val() if hasattr(shape, "val") else shape
        )
        if not hasattr(topo_shape, "Faces"):
            return None
        occ_faces = topo_shape.Faces()
        if not occ_faces:
            return None
        from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import (
            tessellate_cad_absolute,
        )

        box = topo_shape.BoundingBox()
        diagonal = (box.xlen ** 2 + box.ylen ** 2 + box.zlen ** 2) ** 0.5
        verts, tris, ranges = tessellate_cad_absolute(
            topo_shape,
            max(1e-4, min(0.1, diagonal * 1e-3)),
            0.5,
            return_face_ranges=True,
        )
        if len(ranges) == len(occ_faces):
            return {
                "vertices": np.ascontiguousarray(verts, dtype=np.float64),
                "faces": np.ascontiguousarray(tris, dtype=np.int64),
                "face_ranges": tuple(ranges),
            }
    except Exception:
        logger.debug("Optional isolated CAD display pre-tessellation skipped.", exc_info=True)
    return None


def _external_import_cad_part(
    geom_values: dict,
    project_dir: str | None = None,
    split_solids: bool = False,
    remap_specs: list[dict] | None = None,
) -> dict:
    """Import a CAD part, split multi-solid files, and tessellate in a worker process."""
    import cadquery as cq

    from pylcss.cae.studies.geometry import (
        GeometrySettings,
        build_part_geometry,
        cad_solid_names,
        cad_solids,
    )
    from pylcss.cae.studies.model import compute_multibody_remap

    settings = GeometrySettings("Part", dict(geom_values or {}))
    settings._project_dir = project_dir
    shape = build_part_geometry(settings)
    solids = cad_solids(shape)
    raw_idx = settings.get_property("solid_index")
    solid_idx = int(-1 if raw_idx is None else raw_idx)
    should_split = bool(
        split_solids
        and settings.source == "CAD File"
        and solid_idx < 0
        and len(solids) > 1
    )
    if should_split:
        resolved = settings.resolved_path()
        names = (
            cad_solid_names(resolved, len(solids))
            if resolved is not None
            else [f"Body {idx + 1}" for idx in range(len(solids))]
        )
        remapped = compute_multibody_remap(shape, list(remap_specs or [])) if remap_specs else {}
        bodies = []
        for solid in solids:
            solid_wp = cq.Workplane("XY").newObject([solid])
            bodies.append({
                "shape": solid_wp,
                "display_mesh": _pre_tessellate_cad_dict(solid_wp),
            })
        return {
            "split": True,
            "solid_count": len(solids),
            "body_names": names,
            "bodies": bodies,
            "remapped": remapped,
            "worker_pid": os.getpid(),
        }
    return {
        "split": False,
        "solid_count": len(solids),
        "shape": shape,
        "display_mesh": _pre_tessellate_cad_dict(shape),
        "worker_pid": os.getpid(),
    }


def _attach_display_mesh(shape, display_mesh) -> None:
    if shape is None or display_mesh is None:
        return
    topo_shape = shape.toCompound() if hasattr(shape, "toCompound") else (
        shape.val() if hasattr(shape, "val") else shape
    )
    try:
        topo_shape._pylcss_display_mesh = display_mesh
        if shape is not topo_shape:
            shape._pylcss_display_mesh = display_mesh
    except Exception:
        pass


def run_cad_import_job(
    geom_values: dict,
    project_dir: str | None = None,
    *,
    split_solids: bool = False,
    remap_specs: list[dict] | None = None,
    cancel_callback=None,
) -> dict:
    """Run CAD import, multi-body splitting, and display tessellation in a worker process."""
    from .cad_background import run_cad_job

    payload = run_cad_job(
        "cad_import",
        dict(geom_values or {}),
        project_dir,
        bool(split_solids),
        list(remap_specs or []) if remap_specs else None,
        cancel_callback=cancel_callback,
    )
    if payload.get("split"):
        for body in payload.get("bodies") or ():
            _attach_display_mesh(body.get("shape"), body.get("display_mesh"))
    else:
        _attach_display_mesh(payload.get("shape"), payload.get("display_mesh"))
    return payload
