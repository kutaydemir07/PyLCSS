# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Pictures of the model for a report, from the viewer or without a window."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui

from pylcss.cae.solver_backends.stress_error import add_stress_error
from pylcss.cae.user_interface.cad.color_legend import color_scale
from pylcss.cae.user_interface.cad.result_fields import (
    CRASH_FIELDS,
    PLASTIC_STRAIN_FIELD,
    SHAPE_CHANGE_FIELD,
    activate_modal_mode,
    available_result_fields,
    shown_field,
    increment_view,
)
from pylcss.cae.user_interface.cad.result_presentation import (
    analysis_label,
    fea_result,
    format_number,
    shown_increment,
)
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.language import dotted
from pylcss.user_interface.report import ColorScale, Figure, typeset

logger = logging.getLogger(__name__)

__all__ = ["capture_viewer_snapshots", "render_offscreen_snapshots", "reported_increment"]

_MOST_PICTURES, _MOST_MODES = 4, 6
_BLANK = 250  # a color channel above this belongs to the white paper


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _deformation_text(scale: float | None) -> str:
    """How much the drawn shape exaggerates the computed displacement."""
    if scale is None:
        return ""
    if scale == 0.0:
        return tr("Undeformed shape")
    if scale == 1.0:
        return tr("Deformation at true scale (1×)")
    return tr("Deformation drawn {scale}×", scale=format_number(scale))


def _frame_title(field: str, frames: Sequence[Any], index: int) -> str:
    return tr("{field} at {time} ms", field=field, time=format_number(float(frames[index]["time"])))


def _frames_to_show(count: int) -> list[int]:
    """The first, the last and two frames between them."""
    return sorted({round(share * (count - 1) / 3) for share in range(4)})


def _is_mode(field: str) -> bool:
    return field.startswith("Mode ")


def _field_titles(data: Mapping[str, Any]) -> dict[str, str]:
    """Titles of the buckling modes, whose names in the viewer are short."""
    fields = [field for field in available_result_fields(dict(data)) if _is_mode(field)]
    modes = data.get("modes") or []
    if len(fields) != len(modes):
        return {}
    return {
        field: tr("Mode {mode}, buckling load factor {buckling_factor}",
                  mode=mode['mode'], buckling_factor=format_number(float(mode['buckling_factor'])))
        for field, mode in zip(fields, modes) if mode.get("buckling_factor") is not None
    }


def _fields_to_show(data: Mapping[str, Any], available: Sequence[str]) -> list[str]:
    if data.get("type") == "topopt_voxel":
        if data.get("study_kind") == "lattice_infill":
            return []
        wanted = ["Recovered Surface", "Density", "FEA Von Mises Stress", "FEA Displacement",
                  "FEA Solid Von Mises Stress", "FEA Lattice Von Mises Stress"]
    else:
        wanted = [field for field in available if _is_mode(field)][:_MOST_MODES] + [
            "Von Mises Stress", "Displacement", "Temperature", "Heat Flux", "Safety Factor",
            PLASTIC_STRAIN_FIELD, "Contact Pressure", "Wear Depth",
        ]
    return [field for field in wanted if field in available]


def reported_increment(payload: Mapping[str, Any], viewer: Any = None) -> dict[str, Any]:
    """The result at the increment that the user chose in the viewer, or else at the one of its maximum.

    A result opens at its last increment, and a part that is unloaded at the end shows nothing there.
    """
    data = dict(payload)
    increments, shown = data.get("increments") or [], data.get("active_increment")
    if shown is None or len(increments) < 2 or data.get("type") == "modal":
        return data
    chosen = getattr(viewer, "shown_increment", lambda: None)()
    if chosen is None or chosen == shown:
        key = next((key for key in ("peak_stress_nodal", "peak_displacement", "max_temperature")
                    if data.get(key) is not None), "")
        chosen = _mapping(_mapping(data.get("peak_increments")).get(key)).get("increment")
    if chosen is None or chosen == shown or not 0 <= int(chosen) < len(increments):
        return data
    data = increment_view(data, int(chosen))
    add_stress_error(data)
    for key in ("compliance", "strain_energy"):
        if increments[int(chosen)].get(key) is not None:
            data[key] = increments[int(chosen)][key]
    return data


# ---- Cutting ----


def _printed(image: QtGui.QImage) -> tuple[int, int, int, int] | None:
    """The rows and columns that are not blank: top, bottom, left, right."""
    image = image.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    ink = pixels[:, :3 * image.width()].reshape(image.height(), image.width(), 3).min(axis=2) < _BLANK
    rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if not rows.size:
        return None
    return int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])


def _without_margins(figures: Sequence[Figure]) -> list[Figure]:
    """Cut the white margins, by the same amount so that the pictures can be compared.

    Empty pictures are left out.
    """
    images = [QtGui.QImage.fromData(figure.png_bytes) for figure in figures]
    places = [None if image.isNull() else _printed(image) for image in images]
    kept = [(figure, image, place) for figure, image, place in zip(figures, images, places) if place]
    if not kept:
        return []
    edges = np.array([place for _figure, _image, place in kept])
    top, bottom, left, right = edges[:, 0].min(), edges[:, 1].max(), edges[:, 2].min(), edges[:, 3].max()
    margin = 8
    area = QtCore.QRect(QtCore.QPoint(int(left) - margin, int(top) - margin),
                        QtCore.QPoint(int(right) + margin, int(bottom) + margin))
    return [
        replace(figure, png_bytes=_png(image.copy(area.intersected(image.rect()))))
        for figure, image, _place in kept
    ]


def _png(image: QtGui.QImage) -> bytes:
    data = QtCore.QBuffer()
    data.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    image.save(data, "PNG")
    return data.data().data()


# ---- From the viewer ----


def _camera_pose(viewer: Any) -> dict[str, Any]:
    camera = viewer.renderer.GetActiveCamera()
    return {
        name: getattr(camera, f"Get{name}")()
        for name in ("Position", "FocalPoint", "ViewUp", "ClippingRange", "ParallelScale",
                     "WindowCenter", "ViewAngle")
    }


def _set_camera_pose(viewer: Any, pose: Mapping[str, Any]) -> None:
    camera = viewer.renderer.GetActiveCamera()
    for name, value in pose.items():
        getattr(camera, f"Set{name}")(*(value if isinstance(value, tuple) else (value,)))
    viewer.renderer.ResetCameraClippingRange()


def capture_viewer_snapshots(viewer: Any, payload: Mapping[str, Any]) -> list[Figure]:
    """Pictures of the main result fields, crash frames or designs, as the user looks at them.

    The viewer shows each of them for a moment and goes back to its state afterwards. It sends
    no signals meanwhile, so the Results page keeps the field the user is looking at. The list
    is empty if the viewer cannot draw the result yet.
    """
    if viewer is None or not hasattr(viewer, "capture_png_bytes"):
        return []
    widget = getattr(viewer, "vtkWidget", None)
    if widget is None or getattr(widget, "_closed", False):
        return []
    if not widget.isVisible() or widget.width() <= 0 or widget.height() <= 0:
        return []

    was_light = bool(getattr(viewer, "_light_mode", False))
    field_before = getattr(viewer, "_active_result_mode", None)
    data_before = getattr(viewer, "_last_result_data", None)
    camera = _camera_pose(viewer)
    frames = getattr(viewer, "_crash_frames", None) or []
    was_playing = bool(frames) and viewer.player.is_playing()
    signals = QtCore.QSignalBlocker(viewer)
    try:
        if not was_light:
            viewer.apply_theme("light")
        return _without_margins(_views(viewer, payload, frames, camera, str(field_before or "")))
    finally:
        try:
            if frames:
                viewer._render_crash_frame(viewer.player.index())
                if was_playing:
                    viewer.player.play()
            elif data_before is not None:
                shown = dict(data_before)
                if field_before:
                    shown["visualization_mode"] = field_before
                shown["_reset_camera"] = False
                viewer.render_simulation(shown)
            elif field_before:
                viewer.set_result_field(field_before)
        except Exception:
            logger.debug("Could not restore the result in the viewer.", exc_info=True)
        _set_camera_pose(viewer, camera)
        if not was_light:
            viewer.apply_theme("dark")
        # With some drivers the first frame on the screen after off-screen ones is black. The changes
        # above have asked for one more, which is drawn when the window is idle again.
        widget.GetRenderWindow().Render()
        del signals


def _printed_scale(scale: ColorScale, field: str, payload: Mapping[str, Any]) -> ColorScale:
    """The legend without what the title and the caption of the picture say already."""
    title = scale.title
    if _is_mode(field):
        title = tr("Relative displacement")
    elif field == "Displacement" and payload.get("displacement_imag") is None:
        title = tr("Displacement (mm)")
    return replace(scale, title=title, labels=[typeset(label) for label in scale.labels])


def _views(viewer: Any, payload: Mapping[str, Any], frames: Sequence[Any],
           camera: Mapping[str, Any], active: str) -> list[Figure]:
    figures: list[Figure] = []
    modal = payload.get("type") == "modal"

    def take(show: Callable[[], Any], title: str, *captions: str, field: str = "") -> None:
        try:
            show()
            _set_camera_pose(viewer, camera)
            scale = viewer.color_scale()
            if scale:
                scale = _printed_scale(scale, field, payload)
            png = viewer.capture_png_bytes(plain=True)
        except Exception:
            logger.debug("Could not take the picture %s.", title, exc_info=True)
            return
        if png:
            mode_shape = modal or _is_mode(field)
            deformed = "" if mode_shape else _deformation_text(getattr(viewer, "_shown_deformation_scale", None))
            figures.append(Figure(title, png, dotted(*captions, deformed), scale))

    if payload.get("type") == "cfd":
        scene = viewer.flow_scene()
        if scene is None or not scene.is_result:
            return []
        before = scene.view.values()
        try:
            for title, caption, settings in scene.pictures():
                take(lambda settings=settings: scene.apply({**before, **settings}), title, caption)
        finally:
            scene.apply(before)
        return figures

    if payload.get("type") == "crash" and frames:
        viewer.player.pause()
        field = str((getattr(viewer, "_crash_base_data", None) or {}).get("visualization_mode") or "Von Mises Stress")
        name = shown_field(field if field in CRASH_FIELDS else "Von Mises Stress")
        for index in _frames_to_show(len(frames)):
            take(lambda index=index: viewer._render_crash_frame(index), _frame_title(name, frames, index))
        return figures

    baseline = _mapping(payload.get("_baseline_contour"))
    if payload.get("shape_opt") and baseline.get("stress") is not None and payload.get("stress") is not None:
        largest = max(float(np.nanmax(baseline["stress"])), float(np.nanmax(payload["stress"])), 1e-12)
        for design, title in (
            (baseline, tr("Baseline design: von Mises stress")),
            (payload, tr("Selected design: von Mises stress")),
        ):
            shown = dict(
                design, type="fea", visualization_mode="Von Mises Stress", deformation_scale=0.0,
                _scale_choice="Undeformed", _scalar_range=(0.0, largest), _reset_camera=False,
            )
            take(lambda shown=shown: viewer.render_simulation(shown), title, tr("The same color scale for both designs"))
        viewer.render_simulation(dict(payload, _reset_camera=False))
        available = available_result_fields(dict(payload))
        for field, title in (
            (SHAPE_CHANGE_FIELD, tr("Selected design: shape change")),
            ("Displacement", tr("Selected design: displacement")),
        ):
            if field in available:
                take(lambda field=field: viewer.set_result_field(field), title)
        return figures

    data = dict(payload)
    available = available_result_fields(data)
    titles = _field_titles(data)
    moment = shown_increment(data)
    note = tr("Fields at {moment}", moment=tr_message(moment)) if moment else ""
    if not active or (available and active not in available):
        active = str(payload.get("visualization_mode") or analysis_label(data))
    if data.get("active_increment") != viewer.shown_increment():
        viewer.render_simulation(dict(data, visualization_mode=active, _reset_camera=False))
    take(lambda: None, titles.get(active, shown_field(active)), "" if _is_mode(active) else note, field=active)
    most = _MOST_MODES if _is_mode(active) else _MOST_PICTURES
    for field in _fields_to_show(data, available):
        if field != active and len(figures) < most:
            take(lambda field=field: viewer.set_result_field(field), titles.get(field, shown_field(field)),
                 "" if _is_mode(field) else note, field=field)
    return figures


# ---- Without a window ----


def _build_viridis_like_lut(lo: float, hi: float) -> Any:
    """Return the color scale of the pictures."""
    import vtk

    lut = vtk.vtkLookupTable()
    lut.SetNumberOfTableValues(256)
    stops = [
        (0.00, (0.19, 0.27, 0.72)),
        (0.25, (0.12, 0.62, 0.85)),
        (0.50, (0.20, 0.78, 0.45)),
        (0.75, (0.96, 0.76, 0.14)),
        (1.00, (0.84, 0.16, 0.16)),
    ]
    for i in range(256):
        t = i / 255.0
        for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
            if t <= t1:
                u = (t - t0) / max(t1 - t0, 1e-12)
                r = c0[0] + u * (c1[0] - c0[0])
                g = c0[1] + u * (c1[1] - c0[1])
                b = c0[2] + u * (c1[2] - c0[2])
                lut.SetTableValue(i, r, g, b, 1.0)
                break
    if hi <= lo:
        hi = lo + 1.0
    lut.SetRange(lo, hi)
    lut.Build()
    return lut


def _whole_range(values: Any) -> tuple[float, float] | None:
    """The lowest and the highest value, also of the nodes inside, which a surface does not have."""
    known = np.asarray(values, dtype=float)
    known = known[np.isfinite(known)]
    return (float(known.min()), float(known.max())) if known.size else None


def _draw_surface(polydata: Any, *, scalar_title: str = "", scalar_range: tuple[float, float] | None = None,
                  width: int = 1600, height: int = 1040) -> tuple[bytes, ColorScale | None]:
    """Draw a surface on white, and the legend of its values."""
    import vtk

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(width, height)
    window.SetMultiSamples(4)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    window.AddRenderer(renderer)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(polydata)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    look = actor.GetProperty()
    scale = None
    values = polydata.GetPointData().GetScalars()
    if values is None:
        mapper.ScalarVisibilityOff()
        look.SetColor(0.32, 0.50, 0.72)
    else:
        low, high = map(float, scalar_range or values.GetRange())
        lut = _build_viridis_like_lut(low, high)
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(*lut.GetRange())
        scale = color_scale(shown_field(scalar_title), *lut.GetRange(), lut)
    look.SetAmbient(0.18)
    look.SetDiffuse(0.75)
    look.SetSpecular(0.15)
    look.SetSpecularPower(20.0)
    renderer.AddActor(actor)

    camera = renderer.GetActiveCamera()
    camera.SetPosition(1.0, -1.25, 0.85)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(0.0, 0.0, 1.0)
    renderer.ResetCamera()
    window.Render()

    picture = vtk.vtkWindowToImageFilter()
    picture.SetInput(window)
    picture.SetInputBufferTypeToRGB()
    writer = vtk.vtkPNGWriter()
    writer.SetInputConnection(picture.GetOutputPort())
    writer.WriteToMemoryOn()
    writer.Write()
    raw = writer.GetResult()
    window.Finalize()
    return (bytes(memoryview(raw)) if raw is not None and raw.GetNumberOfTuples() else b""), scale


def _skfem_mesh_to_surface_polydata(
    mesh: Any,
    *,
    scalars: np.ndarray | None = None,
    displacement: np.ndarray | None = None,
    disp_scale: float = 0.0,
) -> Any | None:
    """Convert a scikit-fem mesh (tet/tri/quad/hex/line) into a VTK surface ``vtkPolyData``."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    if mesh is None or not hasattr(mesh, "p") or not hasattr(mesh, "t"):
        return None
    pts = np.asarray(mesh.p.T, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return None
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(len(pts))])

    if displacement is not None and disp_scale != 0.0:
        disp = np.asarray(displacement, dtype=float)
        if disp.ndim == 1 and disp.size == 3 * len(pts):
            disp = disp.reshape(len(pts), 3)
        elif disp.ndim == 2 and disp.shape[0] == len(pts) and disp.shape[1] >= 3:
            disp = disp[:, :3]
        else:
            disp = None
        if disp is not None:
            pts = pts + float(disp_scale) * disp

    cells = np.asarray(mesh.t.T, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[0] == 0:
        return None

    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(np.ascontiguousarray(pts, dtype=np.float64), deep=True))

    n_cells, k = cells.shape
    cell_type_map = {
        2: vtk.VTK_LINE,
        3: vtk.VTK_TRIANGLE,
        4: vtk.VTK_TETRA,
        8: vtk.VTK_HEXAHEDRON,
    }
    vtk_type = cell_type_map.get(k)
    if vtk_type is None:
        return None

    ugrid = vtk.vtkUnstructuredGrid()
    ugrid.SetPoints(vtk_pts)
    packed = np.hstack([np.full((n_cells, 1), k, dtype=np.int64), cells]).ravel()
    vtk_cells = vtk.vtkCellArray()
    vtk_cells.SetCells(n_cells, numpy_to_vtkIdTypeArray(np.ascontiguousarray(packed), deep=True))
    ugrid.SetCells(vtk_type, vtk_cells)

    if scalars is not None:
        arr = np.asarray(scalars, dtype=np.float64).reshape(-1)
        if arr.size == len(pts):
            vtk_arr = numpy_to_vtk(np.ascontiguousarray(arr), deep=True)
            vtk_arr.SetName("Field")
            ugrid.GetPointData().SetScalars(vtk_arr)

    surf = vtk.vtkDataSetSurfaceFilter()
    surf.SetInputData(ugrid)
    surf.Update()
    return surf.GetOutput()


def _vertices_faces_to_polydata(vertices: Any, faces: Any) -> Any | None:
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] < 3 or len(tris) == 0:
        return None
    poly = vtk.vtkPolyData()
    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(np.ascontiguousarray(verts), deep=True))
    poly.SetPoints(vtk_pts)
    k = tris.shape[1]
    packed = np.hstack([np.full((len(tris), 1), k, dtype=np.int64), tris]).ravel()
    vtk_cells = vtk.vtkCellArray()
    vtk_cells.SetCells(len(tris), numpy_to_vtkIdTypeArray(np.ascontiguousarray(packed), deep=True))
    poly.SetPolys(vtk_cells)
    return poly


def _auto_disp_scale(mesh: Any, displacement: np.ndarray | None) -> float:
    if mesh is None or displacement is None:
        return 0.0
    try:
        pts = np.asarray(mesh.p.T, dtype=float)
        disp = np.asarray(displacement, dtype=float)
        if disp.ndim == 1 and disp.size == 3 * len(pts):
            disp = disp.reshape(len(pts), 3)
        elif disp.ndim != 2 or disp.shape[0] != len(pts):
            return 0.0
        max_d = float(np.nanmax(np.linalg.norm(disp[:, :3], axis=1)))
        bbox = float(np.linalg.norm(np.ptp(pts, axis=0)))
        if max_d <= 1e-12 or bbox <= 1e-12:
            return 0.0
        return float(min(max(0.08 * bbox / max_d, 1.0), 200.0))
    except Exception:
        return 0.0


def _surface_of_density(payload: Mapping[str, Any]) -> Any | None:
    """The surface where the density of a topology result reaches the cutoff."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    density = np.asarray(payload["density"], dtype=np.float32)
    if density.ndim != 3 or not density.size or float(np.nanmax(density)) <= 0.0:
        return None
    padded = np.pad(np.nan_to_num(density, nan=0.0), 1, mode="constant", constant_values=0.0)
    image = vtk.vtkImageData()
    image.SetDimensions(*padded.shape)
    bounds = payload.get("bounds")
    if isinstance(bounds, (list, tuple)) and len(bounds) == 6:
        image.SetSpacing(*(
            max((float(bounds[2 * axis + 1]) - float(bounds[2 * axis])) / max(density.shape[axis], 1), 1e-6)
            for axis in range(3)
        ))
    values = numpy_to_vtk(np.ascontiguousarray(padded.ravel(order="F")), deep=True)
    values.SetName("Density")
    image.GetPointData().SetScalars(values)
    contour = vtk.vtkContourFilter()
    contour.SetInputData(image)
    cutoff = float(payload.get("density_cutoff") or 0.3)
    contour.SetValue(0, max(0.05, min(cutoff, float(np.nanmax(density)) * 0.95)))
    contour.Update()
    surface = contour.GetOutput()
    if surface is None or not surface.GetNumberOfCells():
        return None
    surface.GetPointData().SetScalars(None)
    return surface


def _magnitude(displacement: Any, points: int) -> np.ndarray | None:
    values = np.asarray(displacement, dtype=float)
    if values.size != 3 * points:
        return None
    return np.linalg.norm(values.reshape(points, 3), axis=1)


def render_offscreen_snapshots(payload: Mapping[str, Any]) -> list[Figure]:
    """Draw the pictures of a report without the viewer."""
    figures: list[Figure] = []

    def add(title: str, surface: Any, caption: str = "", **look: Any) -> None:
        if surface is not None and len(figures) < _MOST_PICTURES:
            png, scale = _draw_surface(surface, **look)
            if png:
                figures.extend(_without_margins([Figure(title, png, caption, scale)]))

    try:
        _draw_views(payload, add)
    except Exception:
        logger.debug("Could not draw the pictures without a window.", exc_info=True)
    return figures


def _draw_views(payload: Mapping[str, Any], add: Callable[..., None]) -> None:
    kind = str(payload.get("type") or "").lower()
    mesh = payload.get("mesh")
    stress_title = "Von Mises Stress (MPa)"

    if kind == "topopt_voxel":
        surface = _mapping(payload.get("recovered_shape"))
        if surface.get("vertices") is not None and surface.get("faces") is not None:
            title = tr("Lattice") if payload.get("study_kind") == "lattice_infill" else tr("Recovered surface")
            add(title, _vertices_faces_to_polydata(surface["vertices"], surface["faces"]))
        elif payload.get("density") is not None:
            cutoff = float(payload.get("density_cutoff") or 0.3)
            add(tr("Optimized design"), _surface_of_density(payload), tr("Surface at a density of {cutoff:.2f}",
                cutoff=cutoff))
        check = fea_result(dict(payload))
        if check.get("mesh") is not None and check.get("stress") is not None:
            scale = _auto_disp_scale(check["mesh"], check.get("displacement"))
            add(tr("Verification FEA: von Mises stress"), _skfem_mesh_to_surface_polydata(
                check["mesh"], scalars=check["stress"], displacement=check.get("displacement"), disp_scale=scale,
            ), _deformation_text(scale), scalar_title=stress_title, scalar_range=_whole_range(check["stress"]))
        return
    if mesh is None:
        return

    frames = payload.get("frames") or []
    if kind == "crash" and frames:
        for index in _frames_to_show(len(frames)):
            frame = _mapping(frames[index])
            plastic = frame.get("eps_p") is not None
            add(_frame_title(tr("Plastic strain") if plastic else tr("Von Mises stress"), frames, index),
                _skfem_mesh_to_surface_polydata(
                    mesh, scalars=frame.get("eps_p") if plastic else frame.get("stress_vm"),
                    displacement=frame.get("displacement"), disp_scale=1.0,
                ), _deformation_text(1.0), scalar_title=PLASTIC_STRAIN_FIELD if plastic else stress_title)
        return

    baseline = _mapping(payload.get("_baseline_contour"))
    compared = bool(payload.get("shape_opt")) and all(
        body.get(name) is not None for body in (baseline, payload) for name in ("mesh", "stress")
    )
    if compared:
        largest = max(float(np.nanmax(baseline["stress"])), float(np.nanmax(payload["stress"])), 1e-12)
        for design, title in (
            (baseline, tr("Baseline design: von Mises stress")),
            (payload, tr("Selected design: von Mises stress")),
        ):
            add(title, _skfem_mesh_to_surface_polydata(design["mesh"], scalars=design["stress"]),
                dotted(tr("The same color scale for both designs"), _deformation_text(0.0)),
                scalar_title=stress_title, scalar_range=(0.0, largest))

    displacement = payload.get("displacement")
    mode_shape = kind == "modal" or payload.get("active_mode") is not None
    if payload.get("is_envelope"):
        scale = 0.0
    elif mode_shape:
        # The size of a mode shape has no meaning; its largest movement is drawn as 1.
        payload = dict(payload)
        activate_modal_mode(payload, f"Mode {payload.get('active_mode') or 1}")
        displacement = payload.get("displacement")
        scale = float(payload.get("auto_deformation_scale") or 0.0)
    else:
        scale = _auto_disp_scale(mesh, displacement)
    drawn = "" if mode_shape else _deformation_text(scale)
    points = int(np.asarray(mesh.p).shape[1])
    fields: list[tuple[str, Any, str]] = []
    if not compared:
        fields.append((tr("Von Mises stress"), payload.get("stress"), stress_title))
    if displacement is not None:
        fields.append((
            tr("Mode shape") if mode_shape else tr("Displacement"), _magnitude(displacement, points),
            tr("Relative displacement") if mode_shape else tr("Displacement (mm)"),
        ))
    fields += [
        (tr("Temperature"), payload.get("temperature"), tr("Temperature (°C)")),
        (tr("Heat flux"), payload.get("heat_flux_mag"), tr("Heat flux (kW/m²)")),
    ]
    for title, values, legend in fields:
        if values is not None:
            add(title, _skfem_mesh_to_surface_polydata(
                mesh, scalars=values, displacement=displacement, disp_scale=scale,
            ), drawn if displacement is not None else "", scalar_title=legend, scalar_range=_whole_range(values))
    if payload.get("shape_change_mm") is not None:
        add(tr("Shape change"), _skfem_mesh_to_surface_polydata(mesh, scalars=payload["shape_change_mm"]),
            scalar_title=tr("Shape change (mm)"), scalar_range=_whole_range(payload["shape_change_mm"]))
