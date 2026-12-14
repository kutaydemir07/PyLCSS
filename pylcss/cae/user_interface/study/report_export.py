# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Comprehensive PDF engineering report generator for all PyLCSS CAE studies.

Supports every CAE analysis type — Static FEA, Modal Analysis, Crash / Impact,
Topology Optimization, Shape Optimization, Size Optimization, and Lattice Infill.
Reports include:

* Executive summary, key KPI cards, run status, warnings and notices.
* 3-D visualization snapshots captured from the active VTK viewer (with an
  offscreen VTK renderer fallback for headless / batch execution).
* Complete model setup: parts, geometry, materials, mesh, supports, loads,
  load cases, impact conditions, assembly connections, and design variables.
* All quantitative result tables (metrics, multi-case comparison, components,
  support reactions, modal frequencies & effective mass, mesh quality, crash
  KPIs & numerical gates, optimization constraints & trial history, verification).
* High-DPI Matplotlib trend & diagnostic charts.
* Clean A4 pagination with running headers, footers and page numbers via Qt.
"""

from __future__ import annotations

import html
import io
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pylcss.cae.user_interface.cad.result_fields import (
    PLASTIC_STRAIN_FIELD,
    SHAPE_CHANGE_FIELD,
    available_result_fields,
)
from pylcss.cae.user_interface.cad.result_presentation import (
    analysis_label,
    crash_check_percent,
    fea_result,
    format_number,
    metric_value,
    result_metric_sections,
    result_notices,
    result_state_rows,
    run_status,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ReportFigure",
    "build_report_html",
    "capture_viewer_snapshots",
    "export_simulation_report_pdf",
    "render_html_to_pdf",
    "render_offscreen_snapshots",
    "render_report_charts",
]


@dataclass
class ReportFigure:
    """One embedded PNG image (3-D render or 2-D plot) inside a PDF report."""

    title: str
    png_bytes: bytes
    caption: str = ""
    kind: str = "3d"  # "3d" | "chart"


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _fmt(val: Any, unit: str = "", scale: float = 1.0) -> str:
    return metric_value(val, unit, scale)


def _mapping(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _peak_array_value(data: Mapping[str, Any], key: str, *scalar_keys: str, vector: bool = False) -> float | None:
    for name in scalar_keys:
        if data.get(name) is not None:
            try:
                v = float(data[name])
                if np.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
    raw = data.get(key)
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=float)
        if vector and arr.size:
            arr = np.linalg.norm(arr.reshape(-1, 3), axis=1)
        arr = arr[np.isfinite(arr)]
        return float(np.max(arr)) if arr.size else None
    except Exception:
        return None


# ============================================================================
# 1. 3-D Snapshot Capture (Live Viewer + Offscreen VTK Fallback)
# ============================================================================

def _save_camera_pose(viewer: Any) -> dict[str, Any] | None:
    try:
        cam = viewer.renderer.GetActiveCamera()
        return {
            "position": cam.GetPosition(),
            "focal_point": cam.GetFocalPoint(),
            "view_up": cam.GetViewUp(),
            "clipping_range": cam.GetClippingRange(),
            "parallel_scale": cam.GetParallelScale(),
        }
    except Exception:
        return None


def _restore_camera_pose(viewer: Any, pose: dict[str, Any] | None) -> None:
    if not pose:
        return
    try:
        cam = viewer.renderer.GetActiveCamera()
        cam.SetPosition(*pose["position"])
        cam.SetFocalPoint(*pose["focal_point"])
        cam.SetViewUp(*pose["view_up"])
        cam.SetClippingRange(*pose["clipping_range"])
        cam.SetParallelScale(pose["parallel_scale"])
        viewer.renderer.ResetCameraClippingRange()
    except Exception:
        pass


def capture_viewer_snapshots(
    viewer: Any,
    payload: Mapping[str, Any],
    *,
    study: Any = None,
    max_snapshots: int = 4,
) -> list[ReportFigure]:
    """Capture print-ready 3-D screenshots from a live ``CQ3DViewer`` on the GUI thread.

    Temporarily switches the viewer to a light theme and steps through key result
    fields (or crash frames / baseline vs. selected stress), then restores the
    user's exact viewer state in ``finally``.
    """
    if viewer is None or not hasattr(viewer, "capture_png_bytes"):
        return []
    vtk_widget = getattr(viewer, "vtkWidget", None)
    if vtk_widget is None or getattr(vtk_widget, "_closed", False):
        return []
    if not vtk_widget.isVisible() or vtk_widget.width() <= 0 or vtk_widget.height() <= 0:
        return []

    snapshots: list[ReportFigure] = []
    previous_light = bool(getattr(viewer, "_light_mode", False))
    previous_mode = getattr(viewer, "_active_result_mode", None)
    previous_last_data = getattr(viewer, "_last_result_data", None)
    previous_camera = _save_camera_pose(viewer)
    crash_frames = getattr(viewer, "_crash_frames", None) or []
    previous_crash_idx = getattr(viewer, "_crash_frame_idx", 0)
    previous_crash_playing = bool(getattr(viewer, "_crash_playing", False))

    def _grab(title: str, caption: str = "") -> bool:
        if len(snapshots) >= max_snapshots:
            return False
        png = viewer.capture_png_bytes(light_background=False)
        if png:
            snapshots.append(ReportFigure(title=title, png_bytes=png, caption=caption, kind="3d"))
            return True
        return False

    try:
        if not previous_light:
            viewer.apply_theme("light")

        rtype = str(payload.get("type") or "").lower()
        shape_opt = _mapping(payload.get("shape_opt"))

        # ── Crash / Impact multi-frame snapshots ──────────────────────────
        if rtype == "crash" and crash_frames:
            try:
                if previous_crash_playing and hasattr(viewer, "_crash_timer"):
                    viewer._crash_timer.stop()
                    viewer._crash_playing = False
            except Exception:
                pass
            n_frames = len(crash_frames)
            indices = [0]
            if n_frames > 2 and 0 < previous_crash_idx < n_frames - 1:
                indices.append(int(previous_crash_idx))
            elif n_frames > 2:
                indices.append(n_frames // 2)
            if n_frames > 1:
                indices.append(n_frames - 1)
            for idx in indices[:max_snapshots]:
                try:
                    viewer._render_crash_frame(idx)
                    fr = crash_frames[idx]
                    t_ms = fr.get("time_ms") if isinstance(fr, dict) else None
                    if idx == 0:
                        label = "Initial Configuration"
                    elif idx == n_frames - 1:
                        label = "Final / Peak Deformation"
                    else:
                        label = f"Intermediate Frame ({idx + 1}/{n_frames})"
                    cap = f"t = {float(t_ms):.2f} ms" if t_ms is not None else f"Frame {idx + 1} / {n_frames}"
                    _grab(label, cap)
                except Exception:
                    logger.debug("Could not capture crash frame %d.", idx, exc_info=True)
            return snapshots

        # ── Shape / Size Optimization: shared-scale Baseline vs Selected ──
        baseline_contour = _mapping(payload.get("_baseline_contour"))
        if shape_opt and baseline_contour.get("stress") is not None and payload.get("stress") is not None:
            try:
                base_max = float(np.nanmax(baseline_contour["stress"]))
                opt_max = float(np.nanmax(payload["stress"]))
                shared_max = max(base_max, opt_max, 1e-12)
                for is_base, title in (
                    (True, "Baseline Design — von Mises Stress"),
                    (False, "Selected Design — von Mises Stress"),
                ):
                    comp = dict(baseline_contour if is_base else payload)
                    comp.update(
                        type="fea",
                        visualization_mode="Von Mises Stress",
                        deformation_scale=0.0,
                        _scale_choice="Undeformed",
                        _scalar_range=(0.0, shared_max),
                        _reset_camera=False,
                    )
                    viewer.render_simulation(comp)
                    _restore_camera_pose(viewer, previous_camera)
                    _grab(title, f"Shared scale: 0 – {format_number(shared_max)} MPa (undeformed)")
            except Exception:
                logger.debug("Could not capture baseline vs. selected stress snapshots.", exc_info=True)

            # Restore selected payload so additional fields (Displacement, Shape Change) can be captured.
            try:
                restored = dict(payload)
                restored["_reset_camera"] = False
                viewer.render_simulation(restored)
                _restore_camera_pose(viewer, previous_camera)
            except Exception:
                pass

            avail = list(available_result_fields(payload))
            for field in (SHAPE_CHANGE_FIELD, "Displacement"):
                if len(snapshots) >= max_snapshots:
                    break
                if field in avail:
                    try:
                        viewer.set_result_field(field)
                        _restore_camera_pose(viewer, previous_camera)
                        _grab(f"Selected Design — {field}")
                    except Exception:
                        logger.debug("Could not capture field %s.", field, exc_info=True)
            return snapshots

        # ── General FEA / Modal / TopOpt / Lattice ────────────────────────
        active_label = str(previous_mode or payload.get("visualization_mode") or analysis_label(dict(payload)))
        _grab(active_label, "Active 3-D viewport")

        avail = list(available_result_fields(payload))
        if rtype == "topopt_voxel":
            if payload.get("study_kind") == "lattice_infill":
                priority: list[str] = []
            else:
                priority = [
                    "Recovered Surface",
                    "Density",
                    "FEA Von Mises Stress",
                    "FEA Displacement",
                    "FEA Solid Von Mises Stress",
                    "FEA Lattice Von Mises Stress",
                ]
        elif rtype == "modal":
            priority = ["Mode Shape"]
        else:
            priority = [
                "Von Mises Stress",
                "Displacement",
                "Factor of Safety",
                PLASTIC_STRAIN_FIELD,
            ]

        captured_modes = {active_label}
        for field in priority:
            if len(snapshots) >= max_snapshots:
                break
            if field in captured_modes or field not in avail:
                continue
            try:
                viewer.set_result_field(field)
                _restore_camera_pose(viewer, previous_camera)
                if _grab(field):
                    captured_modes.add(field)
            except Exception:
                logger.debug("Could not capture field %s.", field, exc_info=True)

        return snapshots
    finally:
        # Always restore the viewer to the user's exact previous state.
        try:
            if crash_frames:
                viewer._render_crash_frame(previous_crash_idx)
                if previous_crash_playing and hasattr(viewer, "_toggle_crash_play"):
                    if not getattr(viewer, "_crash_playing", False):
                        viewer._toggle_crash_play()
            else:
                if previous_last_data is not None:
                    restore_payload = dict(previous_last_data)
                    if previous_mode:
                        restore_payload["visualization_mode"] = previous_mode
                    restore_payload["_reset_camera"] = False
                    viewer.render_simulation(restore_payload)
                elif previous_mode:
                    viewer.set_result_field(previous_mode)
        except Exception:
            logger.debug("Could not restore viewer result state.", exc_info=True)
        _restore_camera_pose(viewer, previous_camera)
        if not previous_light:
            try:
                viewer.apply_theme("dark")
            except Exception:
                pass


def _build_viridis_like_lut(lo: float, hi: float) -> Any:
    """Return a clean high-contrast engineering rainbow/turbo LUT for offscreen VTK renders."""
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


def _vtk_render_polydata_to_png(
    polydata: Any,
    *,
    scalar_title: str = "",
    scalar_range: tuple[float, float] | None = None,
    width: int = 1200,
    height: int = 780,
) -> bytes | None:
    """Render one VTK polydata offscreen with light studio lighting and optional scalar bar."""
    import vtk

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(width, height)
    rw.SetMultiSamples(4)

    ren = vtk.vtkRenderer()
    ren.SetBackground(0.97, 0.98, 0.99)
    ren.SetBackground2(0.88, 0.91, 0.95)
    ren.GradientBackgroundOn()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(polydata)
    has_scalars = polydata.GetPointData().GetScalars() is not None
    if has_scalars:
        lo, hi = scalar_range if scalar_range is not None else polydata.GetPointData().GetScalars().GetRange()
        lut = _build_viridis_like_lut(float(lo), float(hi))
        mapper.SetScalarVisibility(1)
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(float(lo), float(hi))
    else:
        mapper.SetScalarVisibility(0)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    if not has_scalars:
        prop.SetColor(0.32, 0.50, 0.72)
    prop.SetAmbient(0.18)
    prop.SetDiffuse(0.75)
    prop.SetSpecular(0.15)
    prop.SetSpecularPower(20.0)
    ren.AddActor(actor)

    if has_scalars and scalar_title:
        bar = vtk.vtkScalarBarActor()
        bar.SetLookupTable(mapper.GetLookupTable())
        bar.SetTitle(scalar_title)
        bar.SetNumberOfLabels(6)
        bar.SetWidth(0.13)
        bar.SetHeight(0.64)
        bar.SetPosition(0.84, 0.16)
        bar.SetVerticalTitleSeparation(14)
        bar.SetTitleRatio(0.07)
        bar.UnconstrainedFontSizeOn()
        title_prop = bar.GetTitleTextProperty()
        label_prop = bar.GetLabelTextProperty()
        for text_prop in (title_prop, label_prop):
            text_prop.SetColor(0.12, 0.16, 0.22)
            text_prop.ItalicOff()
            text_prop.ShadowOff()
            text_prop.SetFontFamilyToArial()
        title_prop.BoldOn()
        title_prop.SetFontSize(16)
        label_prop.BoldOff()
        label_prop.SetFontSize(15)
        bar.SetLabelFormat("%.3g")
        ren.AddActor2D(bar)

    cam = ren.GetActiveCamera()
    cam.SetPosition(1.0, -1.25, 0.85)
    cam.SetFocalPoint(0.0, 0.0, 0.0)
    cam.SetViewUp(0.0, 0.0, 1.0)
    ren.ResetCamera()
    cam.Zoom(1.08)
    ren.ResetCameraClippingRange()

    rw.AddRenderer(ren)
    rw.Render()

    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.Update()

    writer = vtk.vtkPNGWriter()
    writer.SetInputConnection(w2i.GetOutputPort())
    writer.WriteToMemoryOn()
    writer.Write()
    raw = writer.GetResult()
    rw.Finalize()
    if raw is None or raw.GetNumberOfTuples() == 0:
        return None
    return bytes(memoryview(raw))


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


def render_offscreen_snapshots(
    payload: Mapping[str, Any],
    *,
    study: Any = None,
    max_snapshots: int = 4,
) -> list[ReportFigure]:
    """Render 3-D report snapshots offscreen using VTK (no live GUI viewer required)."""
    snapshots: list[ReportFigure] = []
    try:
        import vtk  # noqa: F401
    except Exception:
        return snapshots

    rtype = str(payload.get("type") or "").lower()
    mesh = payload.get("mesh")

    def _add(title: str, png: bytes | None, caption: str = "") -> None:
        if png and len(snapshots) < max_snapshots:
            snapshots.append(ReportFigure(title=title, png_bytes=png, caption=caption, kind="3d"))

    try:
        # ── TopOpt / Lattice surface + optional FEA verification ──────────
        if rtype == "topopt_voxel":
            rec = _mapping(payload.get("recovered_shape"))
            if rec.get("vertices") is not None and rec.get("faces") is not None:
                poly = _vertices_faces_to_polydata(rec["vertices"], rec["faces"])
                if poly is not None:
                    title = "Generated Lattice Geometry" if payload.get("study_kind") == "lattice_infill" else "Recovered Topology Surface"
                    _add(title, _vtk_render_polydata_to_png(poly))
            elif payload.get("density") is not None:
                density = np.asarray(payload["density"], dtype=np.float32)
                if density.ndim == 3 and density.size > 0 and float(np.nanmax(density)) > 0.0:
                    from vtk.util.numpy_support import numpy_to_vtk

                    padded = np.pad(np.nan_to_num(density, nan=0.0), 1, mode="constant", constant_values=0.0)
                    img_data = vtk.vtkImageData()
                    img_data.SetDimensions(*padded.shape)
                    bounds = payload.get("bounds")
                    if isinstance(bounds, (list, tuple)) and len(bounds) == 6:
                        dx = max((float(bounds[1]) - float(bounds[0])) / max(density.shape[0], 1), 1e-6)
                        dy = max((float(bounds[3]) - float(bounds[2])) / max(density.shape[1], 1), 1e-6)
                        dz = max((float(bounds[5]) - float(bounds[4])) / max(density.shape[2], 1), 1e-6)
                        img_data.SetSpacing(dx, dy, dz)
                    vtk_rho = numpy_to_vtk(np.ascontiguousarray(padded.ravel(order="F")), deep=True)
                    vtk_rho.SetName("Density")
                    img_data.GetPointData().SetScalars(vtk_rho)
                    contour = vtk.vtkContourFilter()
                    contour.SetInputData(img_data)
                    cutoff = float(payload.get("density_cutoff") or 0.3)
                    contour.SetValue(0, max(0.05, min(cutoff, float(np.nanmax(density)) * 0.95)))
                    contour.Update()
                    poly = contour.GetOutput()
                    if poly is not None and poly.GetNumberOfCells() > 0:
                        poly.GetPointData().SetScalars(None)
                        _add("Optimized Density Isosurface", _vtk_render_polydata_to_png(poly), f"Density cutoff = {cutoff:.2f}")
            val_fea = fea_result(dict(payload))
            if val_fea and val_fea.get("mesh") is not None and val_fea.get("stress") is not None:
                vmesh = val_fea["mesh"]
                vdisp = val_fea.get("displacement")
                poly = _skfem_mesh_to_surface_polydata(
                    vmesh, scalars=val_fea["stress"], displacement=vdisp,
                    disp_scale=_auto_disp_scale(vmesh, vdisp),
                )
                if poly is not None:
                    _add("FEA Verification — von Mises Stress", _vtk_render_polydata_to_png(
                        poly, scalar_title="Von Mises Stress (MPa)"
                    ))
            return snapshots

        # ── Crash frames ──────────────────────────────────────────────────
        if rtype == "crash" and mesh is not None:
            frames = payload.get("frames") or []
            if frames:
                pick = [0] + ([len(frames) - 1] if len(frames) > 1 else [])
                for idx in pick:
                    fr = frames[idx] if isinstance(frames[idx], dict) else {}
                    disp = fr.get("displacement")
                    scalars = fr.get("eps_p") if fr.get("eps_p") is not None else fr.get("stress_vm")
                    s_title = "Equivalent Plastic Strain" if fr.get("eps_p") is not None else "Von Mises Stress (MPa)"
                    poly = _skfem_mesh_to_surface_polydata(mesh, scalars=scalars, displacement=disp, disp_scale=1.0)
                    if poly is not None:
                        t_ms = fr.get("time_ms")
                        cap = f"t = {float(t_ms):.2f} ms" if t_ms is not None else ""
                        title = "Initial Configuration" if idx == 0 else "Final / Peak Deformation"
                        _add(title, _vtk_render_polydata_to_png(poly, scalar_title=s_title), cap)
                if snapshots:
                    return snapshots

        # ── Shape / Size Opt: baseline vs selected on shared scale ────────
        shape_opt = _mapping(payload.get("shape_opt"))
        base_c = _mapping(payload.get("_baseline_contour"))
        if shape_opt and base_c.get("mesh") is not None and base_c.get("stress") is not None and mesh is not None and payload.get("stress") is not None:
            shared_max = max(float(np.nanmax(base_c["stress"])), float(np.nanmax(payload["stress"])), 1e-12)
            for m_obj, s_arr, title in (
                (base_c["mesh"], base_c["stress"], "Baseline Design — von Mises Stress"),
                (mesh, payload["stress"], "Selected Design — von Mises Stress"),
            ):
                poly = _skfem_mesh_to_surface_polydata(m_obj, scalars=s_arr, disp_scale=0.0)
                if poly is not None:
                    _add(
                        title,
                        _vtk_render_polydata_to_png(poly, scalar_title="Von Mises Stress (MPa)", scalar_range=(0.0, shared_max)),
                        f"Shared scale: 0 – {format_number(shared_max)} MPa (undeformed)",
                    )

        # ── Standard FEA / Modal / Shape / Size fields ────────────────────
        if mesh is not None:
            disp = payload.get("displacement")
            dscale = 0.0 if payload.get("is_envelope") else _auto_disp_scale(mesh, disp)
            if payload.get("stress") is not None and not (shape_opt and len(snapshots) >= 2):
                poly = _skfem_mesh_to_surface_polydata(mesh, scalars=payload["stress"], displacement=disp, disp_scale=dscale)
                if poly is not None:
                    _add("Von Mises Stress", _vtk_render_polydata_to_png(poly, scalar_title="Von Mises Stress (MPa)"))
            if disp is not None:
                n_pts = int(np.asarray(mesh.p).shape[1])
                d_arr = np.asarray(disp, dtype=float)
                if d_arr.ndim == 1 and d_arr.size == 3 * n_pts:
                    d_mag = np.linalg.norm(d_arr.reshape(n_pts, 3), axis=1)
                elif d_arr.ndim == 2 and d_arr.shape[0] == n_pts:
                    d_mag = np.linalg.norm(d_arr[:, :3], axis=1)
                else:
                    d_mag = None
                if d_mag is not None:
                    poly = _skfem_mesh_to_surface_polydata(mesh, scalars=d_mag, displacement=disp, disp_scale=dscale)
                    if poly is not None:
                        title = "Mode Shape" if rtype == "modal" else "Displacement Magnitude"
                        stitle = "Relative Amplitude" if rtype == "modal" else "Displacement (mm)"
                        _add(title, _vtk_render_polydata_to_png(poly, scalar_title=stitle))
            if payload.get("shape_change_mm") is not None:
                poly = _skfem_mesh_to_surface_polydata(mesh, scalars=payload["shape_change_mm"], disp_scale=0.0)
                if poly is not None:
                    _add("Shape Change", _vtk_render_polydata_to_png(poly, scalar_title="Shape Change (mm)"))
    except Exception:
        logger.debug("Offscreen 3-D snapshot rendering failed.", exc_info=True)
    return snapshots


# ============================================================================
# 2. High-DPI Matplotlib Trend & Diagnostic Charts
# ============================================================================

def _figure_to_png(fig: Any, dpi: int = 180) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#ffffff")
    return buf.getvalue()


def _new_chart(figsize: tuple[float, float] = (5.4, 3.2)):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, facecolor="#ffffff")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(colors="#334155", labelsize=8)
    return fig, ax


def render_report_charts(payload: Mapping[str, Any], *, study: Any = None) -> list[ReportFigure]:
    """Render high-DPI print-friendly Matplotlib charts for all applicable trends."""
    charts: list[ReportFigure] = []
    data = dict(payload)
    rtype = str(data.get("type") or "").lower()
    shape_opt = _mapping(data.get("shape_opt"))

    try:
        # ── 1. Shape / Size Optimization charts ───────────────────────────
        trials = shape_opt.get("history") or []
        analysed = [row for row in trials if isinstance(row, dict) and row.get("mass_kg") is not None]
        selected_eval = shape_opt.get("selected_evaluation")

        if len(analysed) >= 2:
            objective_name = str(shape_opt.get("objective") or "Minimize Mass")
            obj_label, obj_unit = {
                "Minimize Mass": ("Mass", "kg"),
                "Minimize Peak Stress": ("Stress metric", "MPa"),
                "Minimize Compliance": ("Compliance", "N·mm"),
                "Minimize Displacement": ("Displacement", "mm"),
            }.get(objective_name, ("Objective", ""))
            best_x, best_y, best = [], [], None
            for row in analysed:
                val = row.get("objective")
                if row.get("feasible") and val is not None and np.isfinite(val):
                    best = val if best is None else min(best, val)
                if best is not None:
                    best_x.append(row["eval"])
                    best_y.append(best)
            if best_x:
                fig, ax = _new_chart()
                ax.plot(best_x, best_y, color="#2563eb", linewidth=2.0, marker="o", markersize=4.5, label="Best feasible")
                ax.set_xlabel("Trial", fontsize=8.5, color="#334155")
                ax.set_ylabel(f"Best feasible {obj_label.lower()} ({obj_unit})" if obj_unit else obj_label, fontsize=8.5, color="#334155")
                ax.set_title("Optimization Convergence", fontsize=9.5, fontweight="bold", color="#0f172a")
                ax.legend(fontsize=7.5, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                charts.append(ReportFigure("Optimization Convergence", _figure_to_png(fig), kind="chart"))

            for key, title, unit, limit in (
                ("metric_stress_mpa", "Stress Metric vs. Trial", "MPa",
                 shape_opt.get("stress_design_limit_mpa", shape_opt.get("stress_limit_mpa"))),
                ("mass_kg", "Mass vs. Trial", "kg", shape_opt.get("mass_limit_kg")),
                ("peak_displacement_mm", "Displacement vs. Trial", "mm", shape_opt.get("displacement_limit_mm")),
            ):
                pts = [
                    (row["eval"], float(row[key]), bool(row.get("feasible")))
                    for row in trials
                    if isinstance(row, dict) and row.get(key) is not None and np.isfinite(row[key])
                ]
                if len(pts) < 2:
                    continue
                xs, ys, feas = zip(*pts)
                fig, ax = _new_chart()
                ax.plot(xs, ys, color="#93c5fd", linewidth=1.0, linestyle=":")
                ok_x = [x for x, f in zip(xs, feas) if f]
                ok_y = [y for y, f in zip(ys, feas) if f]
                bad_x = [x for x, f in zip(xs, feas) if not f]
                bad_y = [y for y, f in zip(ys, feas) if not f]
                if ok_x:
                    ax.scatter(ok_x, ok_y, color="#16a34a", s=28, zorder=3, label="Feasible")
                if bad_x:
                    ax.scatter(bad_x, bad_y, color="#64748b", s=24, zorder=3, label="Infeasible")
                chosen = [(x, y) for x, y in zip(xs, ys) if x == selected_eval]
                if chosen:
                    ax.scatter([chosen[0][0]], [chosen[0][1]], color="#d97706", marker="*", s=130, zorder=5, label="Selected")
                if limit:
                    ax.axhline(float(limit), color="#dc2626", linestyle="--", linewidth=1.2, label=f"Limit ({format_number(float(limit))} {unit})")
                ax.set_xlabel("Trial", fontsize=8.5, color="#334155")
                ax.set_ylabel(f"{title.split(' vs.')[0]} ({unit})", fontsize=8.5, color="#334155")
                ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a")
                ax.legend(fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                charts.append(ReportFigure(title, _figure_to_png(fig), kind="chart"))

            variables = shape_opt.get("best_variables") or []
            rows_with_vals = [r for r in trials if isinstance(r, dict) and len(r.get("values") or []) == len(variables)]
            if variables and len(rows_with_vals) >= 2:
                fig, ax = _new_chart()
                palette = ("#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed", "#0891b2", "#ea580c", "#4f46e5")
                tx = [r["eval"] for r in rows_with_vals]
                for i, var in enumerate(variables):
                    lo, hi = float(var.get("min", 0.0)), float(var.get("max", 1.0))
                    span = hi - lo if hi > lo else 1.0
                    vals = [(float(r["values"][i]) - lo) / span for r in rows_with_vals]
                    ax.plot(tx, vals, color=palette[i % len(palette)], linewidth=1.6, marker="o", markersize=3.5,
                            label=str(var.get("name") or f"Var {i + 1}"))
                ax.set_ylim(-0.05, 1.05)
                ax.set_xlabel("Trial", fontsize=8.5, color="#334155")
                ax.set_ylabel("Normalized range (0 = lower, 1 = upper)", fontsize=8.5, color="#334155")
                ax.set_title("Design Variable History", fontsize=9.5, fontweight="bold", color="#0f172a")
                ax.legend(fontsize=7.0, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                charts.append(ReportFigure("Design Variable History", _figure_to_png(fig), kind="chart"))

        # ── 2. Topology Optimization history charts ───────────────────────
        optimization = _mapping(data.get("topology_source")) or data
        if rtype == "topopt_voxel" and data.get("study_kind") != "lattice_infill":
            for key, title, axis, color in (
                ("objective_history", "Objective History", "Objective value", "#2563eb"),
                ("compliance_history", "Compliance History", "Structural compliance (N·mm)", "#16a34a"),
                ("change_history", "Design Change History", "Mean density change", "#d97706"),
                ("stress_history", "Stress Constraint History", "Aggregated stress (MPa)", "#dc2626"),
            ):
                if key == "objective_history" and optimization.get("objective_mode") == "compliance":
                    continue
                raw_vals = optimization.get(key)
                if raw_vals is None:
                    continue
                vals = np.asarray(raw_vals, dtype=float).reshape(-1)
                if vals.size < 2 or np.count_nonzero(np.isfinite(vals)) < 2:
                    continue
                fig, ax = _new_chart()
                ax.plot(np.arange(1, vals.size + 1), vals, color=color, linewidth=1.8)
                if key == "stress_history":
                    allow = float(_mapping(optimization.get("stress_aggregation")).get("allowable_stress") or 0.0)
                    if allow > 0:
                        ax.axhline(allow, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Allowable ({format_number(allow)} MPa)")
                        ax.legend(fontsize=7.5, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                ax.set_xlabel("Optimization iteration", fontsize=8.5, color="#334155")
                ax.set_ylabel(axis, fontsize=8.5, color="#334155")
                ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a")
                charts.append(ReportFigure(title, _figure_to_png(fig), kind="chart"))

        # ── 3. Crash time-history curves ──────────────────────────────────
        if rtype == "crash":
            histories = _mapping(data.get("histories"))
            processed = _mapping(histories.get("processed"))
            raw = _mapping(histories.get("raw"))
            t_raw = processed.get("time_ms")
            if t_raw is None:
                t_raw = raw.get("time_ms")

            crush_mm = processed.get("crush_displacement_mm")
            force_kn = processed.get("rigid_wall_force_kN")
            if crush_mm is not None and force_kn is not None:
                c_arr = np.asarray(crush_mm, dtype=float)
                f_arr = np.asarray(force_kn, dtype=float)
                cnt = min(c_arr.size, f_arr.size)
                if cnt >= 2:
                    fig, ax = _new_chart()
                    raw_f = raw.get("rigid_wall_force_kN")
                    if raw_f is not None:
                        rf = np.asarray(raw_f, dtype=float)
                        if rf.size >= cnt:
                            ax.plot(c_arr[:cnt], rf[:cnt], color="#94a3b8", linewidth=0.9, label="Raw")
                    ax.plot(c_arr[:cnt], f_arr[:cnt], color="#2563eb", linewidth=1.8, label="CFC Filtered")
                    mean_f = _mapping(histories.get("metrics")).get("mean_crushing_force_kN") or data.get("mean_force")
                    if mean_f:
                        ax.axhline(float(mean_f), color="#d97706", linestyle="--", linewidth=1.2, label=f"Mean ({format_number(float(mean_f))} kN)")
                    ax.set_xlabel("Crush Displacement (mm)", fontsize=8.5, color="#334155")
                    ax.set_ylabel("Rigid Wall Force (kN)", fontsize=8.5, color="#334155")
                    ax.set_title("Force vs. Crush Displacement (F-d)", fontsize=9.5, fontweight="bold", color="#0f172a")
                    ax.legend(fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                    charts.append(ReportFigure("Force vs. Crush Displacement (F-d)", _figure_to_png(fig), kind="chart"))

            if t_raw is not None:
                t_arr = np.asarray(t_raw, dtype=float)
                if t_arr.size >= 2:
                    # Energy balance
                    fig, ax = _new_chart()
                    drawn = 0
                    for ch_key, ch_name, color in (
                        ("kinetic_energy_kj", "Kinetic Energy", "#2563eb"),
                        ("internal_energy_kj", "Internal (Absorbed)", "#16a34a"),
                        ("total_energy_kj", "Total Energy", "#0f172a"),
                        ("contact_energy_kj", "Contact Energy", "#d97706"),
                        ("hourglass_energy_kj", "Hourglass Energy", "#dc2626"),
                    ):
                        ch_val = processed.get(ch_key)
                        if ch_val is None:
                            ch_val = raw.get(ch_key)
                        if ch_val is None and ch_key == "total_energy_kj":
                            ke_v = raw.get("kinetic_energy_kj")
                            ie_v = raw.get("internal_energy_kj")
                            if ke_v is not None and ie_v is not None:
                                ke_a = np.asarray(ke_v, dtype=float)
                                ie_a = np.asarray(ie_v, dtype=float)
                                nt = min(ke_a.size, ie_a.size)
                                if nt >= 2:
                                    tot_a = ke_a[:nt] + ie_a[:nt]
                                    rke_v = raw.get("rotational_kinetic_energy_kj")
                                    if rke_v is not None and np.asarray(rke_v).size >= nt:
                                        tot_a = tot_a + np.asarray(rke_v, dtype=float)[:nt]
                                    ch_val = tot_a
                        if ch_val is not None:
                            v_arr = np.asarray(ch_val, dtype=float)
                            k_cnt = min(t_arr.size, v_arr.size)
                            if k_cnt >= 2:
                                ax.plot(t_arr[:k_cnt], v_arr[:k_cnt], color=color, linewidth=1.6, label=ch_name)
                                drawn += 1
                    if drawn:
                        ax.set_xlabel("Time (ms)", fontsize=8.5, color="#334155")
                        ax.set_ylabel("Energy (kJ)", fontsize=8.5, color="#334155")
                        ax.set_title("Energy Balance vs. Time", fontsize=9.5, fontweight="bold", color="#0f172a")
                        ax.legend(fontsize=7.0, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                        charts.append(ReportFigure("Energy Balance vs. Time", _figure_to_png(fig), kind="chart"))

                    # Deceleration (a-t)
                    acc_val = processed.get("acceleration_g")
                    if acc_val is None:
                        acc_val = raw.get("acceleration_g")
                    if acc_val is not None:
                        a_arr = np.asarray(acc_val, dtype=float)
                        k_cnt = min(t_arr.size, a_arr.size)
                        if k_cnt >= 2:
                            fig, ax = _new_chart()
                            raw_a = raw.get("acceleration_g")
                            if raw_a is not None and np.asarray(raw_a).size >= k_cnt:
                                ax.plot(t_arr[:k_cnt], np.asarray(raw_a, dtype=float)[:k_cnt], color="#94a3b8", linewidth=0.9, label="Raw")
                            ax.plot(t_arr[:k_cnt], a_arr[:k_cnt], color="#dc2626", linewidth=1.7, label="Filtered Pulse")
                            ax.set_xlabel("Time (ms)", fontsize=8.5, color="#334155")
                            ax.set_ylabel("Deceleration (g)", fontsize=8.5, color="#334155")
                            ax.set_title("Deceleration Pulse (a-t)", fontsize=9.5, fontweight="bold", color="#0f172a")
                            ax.legend(fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                            charts.append(ReportFigure("Deceleration Pulse (a-t)", _figure_to_png(fig), kind="chart"))

                    # Velocity (v-t)
                    meas_meta = _mapping(histories.get("measurement"))
                    if str(meas_meta.get("scenario") or "") == "moving_body_fixed_wall":
                        vel_val = raw.get("moving_body_velocity_m_s")
                        vel_lbl = "Body CoM Velocity (m/s)"
                    else:
                        vel_val = raw.get("rigid_wall_velocity_m_s")
                        if vel_val is None:
                            vel_val = raw.get("moving_body_velocity_m_s")
                        vel_lbl = "Rigid Wall Velocity (m/s)"
                    if vel_val is not None:
                        v_arr = np.asarray(vel_val, dtype=float)
                        k_cnt = min(t_arr.size, v_arr.size)
                        if k_cnt >= 2:
                            fig, ax = _new_chart()
                            ax.plot(t_arr[:k_cnt], v_arr[:k_cnt], color="#2563eb", linewidth=1.8)
                            ax.set_xlabel("Time (ms)", fontsize=8.5, color="#334155")
                            ax.set_ylabel(vel_lbl, fontsize=8.5, color="#334155")
                            ax.set_title("Velocity vs. Time (v-t)", fontsize=9.5, fontweight="bold", color="#0f172a")
                            charts.append(ReportFigure("Velocity vs. Time (v-t)", _figure_to_png(fig), kind="chart"))

        # ── 4. Modal frequency spectrum & cumulative effective mass ───────
        if rtype == "modal" and data.get("modes"):
            modes = data["modes"]
            m_nums = [m["mode"] for m in modes]
            freqs = [float(m.get("frequency_hz") or 0.0) for m in modes]
            fig, ax = _new_chart()
            bars = ax.bar(m_nums, freqs, color="#2563eb", width=0.58)
            ax.set_xticks(m_nums)
            ax.set_xlabel("Mode", fontsize=8.5, color="#334155")
            ax.set_ylabel("Natural Frequency (Hz)", fontsize=8.5, color="#334155")
            ax.set_title("Natural Frequency Spectrum", fontsize=9.5, fontweight="bold", color="#0f172a")
            for bar, fval in zip(bars, freqs):
                ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), format_number(fval),
                        ha="center", va="bottom", fontsize=7.0, color="#1e293b")
            charts.append(ReportFigure("Natural Frequency Spectrum", _figure_to_png(fig), kind="chart"))

            if any(m.get("effective_mass_pct") for m in modes):
                fig, ax = _new_chart()
                for idx, (axis, color) in enumerate((("X", "#2563eb"), ("Y", "#16a34a"), ("Z", "#d97706"))):
                    cum = np.cumsum([float((m.get("effective_mass_pct") or [0.0] * 6)[idx]) for m in modes])
                    ax.plot(m_nums, cum, color=color, linewidth=1.8, marker="o", markersize=4.5, label=f"Translation {axis}")
                ax.axhline(90.0, color="#64748b", linestyle="--", linewidth=1.0, label="90% target")
                ax.set_xticks(m_nums)
                ax.set_ylim(0.0, 105.0)
                ax.set_xlabel("Mode", fontsize=8.5, color="#334155")
                ax.set_ylabel("Cumulative Effective Mass (%)", fontsize=8.5, color="#334155")
                ax.set_title("Cumulative Effective Modal Mass", fontsize=9.5, fontweight="bold", color="#0f172a")
                ax.legend(fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
                charts.append(ReportFigure("Cumulative Effective Modal Mass", _figure_to_png(fig), kind="chart"))

        # ── 5. Multi-body FEA component peak stress bar chart ─────────────
        analysis = fea_result(data)
        detail_data = analysis or data
        components = detail_data.get("components")
        if isinstance(components, list) and len(components) >= 2:
            names = [str(c.get("name", f"P{i + 1}")) for i, c in enumerate(components)]
            stresses = [float(c.get("peak_stress_mpa") or 0.0) for c in components]
            if any(s > 0 for s in stresses):
                fig, ax = _new_chart()
                x = np.arange(len(stresses))
                bars = ax.bar(x, stresses, color="#2563eb", width=0.56)
                ax.set_xticks(x)
                ax.set_xticklabels(names, rotation=20 if len(names) > 4 else 0, ha="right" if len(names) > 4 else "center")
                ax.set_ylabel("Peak von Mises Stress (MPa)", fontsize=8.5, color="#334155")
                ax.set_title("Component Peak Stress Comparison", fontsize=9.5, fontweight="bold", color="#0f172a")
                for bar, sval in zip(bars, stresses):
                    ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), format_number(sval),
                            ha="center", va="bottom", fontsize=7.0, color="#1e293b")
                charts.append(ReportFigure("Component Peak Stress Comparison", _figure_to_png(fig), kind="chart"))

        # ── 6. FEA Mesh Convergence charts ────────────────────────────────
        conv_levels = _mapping(analysis.get("convergence_study")).get("levels") or []
        solved_levels = [
            lv for lv in conv_levels
            if isinstance(lv, dict) and lv.get("solved")
            and lv.get("n_elements") is not None and lv.get("compliance") is not None
        ]
        if len(solved_levels) >= 2:
            fig, ax = _new_chart()
            ax.plot([lv["n_elements"] for lv in solved_levels], [lv["compliance"] for lv in solved_levels],
                    color="#2563eb", linewidth=1.8, marker="o", markersize=5)
            ax.set_xlabel("FEA Elements", fontsize=8.5, color="#334155")
            ax.set_ylabel("Structural Compliance (N·mm)", fontsize=8.5, color="#334155")
            ax.set_title("FEA Mesh Convergence", fontsize=9.5, fontweight="bold", color="#0f172a")
            charts.append(ReportFigure("FEA Mesh Convergence", _figure_to_png(fig), kind="chart"))

        mesh_conv = _mapping(data.get("mesh_convergence"))
        if mesh_conv.get("levels") and len(mesh_conv["levels"]) >= 2:
            levels = mesh_conv["levels"]
            fig, ax = _new_chart()
            ax.plot([float(lv["size_mm"]) for lv in levels], [float(lv["value"]) for lv in levels],
                    color="#2563eb", linewidth=1.8, marker="o", markersize=5)
            ax.invert_xaxis()
            ax.set_xlabel("Element Size (mm) — finer →", fontsize=8.5, color="#334155")
            ax.set_ylabel(f"{mesh_conv.get('response', 'Response')} ({mesh_conv.get('unit', '')})", fontsize=8.5, color="#334155")
            ax.set_title("Mesh Convergence Study", fontsize=9.5, fontweight="bold", color="#0f172a")
            charts.append(ReportFigure("Mesh Convergence Study", _figure_to_png(fig), kind="chart"))
    except Exception:
        logger.debug("Could not render one or more report charts.", exc_info=True)

    return charts


# ============================================================================
# 3. Model Setup & Quantitative Results Extraction
# ============================================================================

def _describe_geometry(geom: Any) -> str:
    source = str(geom.get_property("source") or "Box")
    if source == "Box":
        lx = geom.get_property("length_x")
        wy = geom.get_property("width_y")
        hz = geom.get_property("height_z")
        return f"Box ({_fmt(lx)} × {_fmt(wy)} × {_fmt(hz)} mm)"
    if source == "Cylinder":
        d = geom.get_property("diameter")
        ln = geom.get_property("length")
        ax = geom.get_property("axis") or "Z"
        return f"Cylinder (Ø{_fmt(d)} × {_fmt(ln)} mm, axis {ax})"
    if source in {"CAD File", "Mesh File", "FreeCAD Part"}:
        fp = str(geom.get_property("filepath") or "")
        fname = Path(fp).name if fp else "—"
        return f"{source} ({fname})"
    return source


def _describe_selection(selection: Any) -> str:
    if selection is None:
        return "—"
    part = str(selection.get_property("part") or "").strip()
    sel_type = str(selection.get_property("selector_type") or "").strip()
    if sel_type == "Direction":
        detail = str(selection.get_property("direction") or "")
    elif sel_type == "Picked":
        picked = selection.picked_entities() if hasattr(selection, "picked_entities") else []
        entity = str(selection.get_property("entity_type") or "Face")
        detail = f"{len(picked)} picked {entity.lower()}(s)"
    elif sel_type == "Coordinate Range":
        detail = str(selection.get_property("range_expr") or "")
    elif sel_type == "Mesh Condition":
        detail = str(selection.get_property("condition") or "")
    else:
        detail = sel_type or "All"
    return f"{part}: {detail}" if part else detail


def _describe_support(sup: Any) -> str:
    stype = str(sup.get_property("support_type") or "Fixed")
    if stype == "Cylindrical":
        axes = [
            lbl for key, lbl in (
                ("cylindrical_radial_fixed", "R"),
                ("cylindrical_axial_fixed", "A"),
                ("cylindrical_tangential_fixed", "T"),
            ) if sup.get_property(key)
        ]
        return f"Cylindrical (fixed: {', '.join(axes) or 'none'})"
    if stype == "Elastic Support":
        return f"Elastic ({_fmt(sup.get_property('foundation_stiffness'), 'N/mm³')})"
    if stype == "Displacement":
        parts = [
            f"u{ax}={_fmt(sup.get_property(f'displacement_{ax}'))}"
            for ax in "xyz" if sup.get_property(f"displacement_{ax}_enabled")
        ]
        return f"Displacement ({', '.join(parts) or 'free'} mm)"
    return stype


def _describe_load(load: Any) -> str:
    ltype = str(load.get_property("load_type") or "Force")
    if ltype == "Force":
        if str(load.get_property("force_definition") or "") == "Magnitude & Direction":
            return f"Force {_fmt(load.get_property('force_magnitude'), 'N')} ({load.get_property('force_direction')})"
        fx, fy, fz = load.get_property("force_x"), load.get_property("force_y"), load.get_property("force_z")
        return f"Force ({_fmt(fx)}, {_fmt(fy)}, {_fmt(fz)}) N"
    if ltype == "Pressure":
        return f"Pressure {_fmt(load.get_property('pressure'), 'MPa')} ({load.get_property('direction')})"
    if ltype == "Moment":
        mx, my, mz = load.get_property("moment_x"), load.get_property("moment_y"), load.get_property("moment_z")
        return f"Moment ({_fmt(mx)}, {_fmt(my)}, {_fmt(mz)}) N·mm"
    if ltype == "Gravity":
        return f"Gravity {_fmt(load.get_property('gravity_accel'), 'mm/s²')} ({load.get_property('gravity_direction')})"
    if ltype == "Rotational Velocity":
        return f"Rotation {_fmt(load.get_property('rotational_speed_rpm'), 'RPM')} about {load.get_property('rotation_axis')}"
    return ltype


def _build_setup_tables(study: Any, payload: Mapping[str, Any]) -> list[tuple[str, list[str], list[list[str]]]]:
    """Extract Parts/Materials, Mesh/Solver, Boundary Conditions, and Optimization setup tables."""
    if study is None:
        return []
    tables: list[tuple[str, list[str], list[list[str]]]] = []
    kind = str(getattr(study, "kind", "") or "")

    # 1. Parts & Materials
    parts = getattr(study, "parts", None) or []
    if parts:
        rows = []
        for part in parts:
            mat = part.material
            preset = str(mat.get_property("preset") or "Custom")
            e_mpa = _fmt(mat.get_property("youngs_modulus"), "MPa")
            nu = _fmt(mat.get_property("poissons_ratio"))
            rho_raw = mat.get_property("density")
            rho = _fmt(float(rho_raw) * 1e12, "kg/m³") if rho_raw is not None else "—"
            ys = mat.get_property("yield_strength")
            strength = _fmt(ys, "MPa") if ys and float(ys) > 0 else "—"
            plasticity = str(mat.get_property("plasticity") or "Linear Elastic")
            rows.append([part.name, _describe_geometry(part.geometry), preset, e_mpa, nu, rho, strength, plasticity])
        tables.append((
            "Parts & Materials",
            ["Part", "Geometry", "Material", "E", "ν", "Density", "Yield", "Model"],
            rows,
        ))

    # 2. Mesh & Solver Configuration
    config_rows: list[list[str]] = []
    mesh_settings = getattr(study, "mesh", None)
    if mesh_settings is not None and kind not in {"topopt", "lattice"}:
        mtype = str(mesh_settings.get_property("mesh_type") or "Tet")
        esize = mesh_settings.get_property("element_size")
        order = mesh_settings.get_property("element_order")
        alg = mesh_settings.get_property("mesh_algorithm")
        config_rows.append(["Mesh Type", mtype])
        if esize is not None:
            config_rows.append(["Target Element Size", _fmt(esize, "mm")])
        if order:
            config_rows.append(["Element Order", str(order)])
        if alg and mtype == "Tet":
            config_rows.append(["Volume Mesher", str(alg)])
    mesh_obj = (fea_result(dict(payload)) or payload).get("mesh")
    if mesh_obj is not None and hasattr(mesh_obj, "p") and hasattr(mesh_obj, "t"):
        n_nodes = int(np.asarray(mesh_obj.p).shape[1])
        n_elems = int(np.asarray(mesh_obj.t).shape[1])
        config_rows.append(["Solved Mesh Size", f"{n_nodes:,} nodes · {n_elems:,} elements"])

    solver = getattr(study, "solver", None)
    if solver is not None:
        if kind == "fea":
            atype = str(solver.get_property("analysis_type") or "Static Structural")
            config_rows.append(["Analysis Type", atype])
            if atype == "Modal":
                config_rows.append(["Requested Modes", str(solver.get_property("num_modes") or 6)])
                if solver.get_property("prestressed_modal"):
                    config_rows.append(["Prestressed Modal", "Enabled"])
            else:
                config_rows.append(["Geometric Nonlinearity (NLGEOM)", "Enabled" if solver.get_property("large_deflection") else "Linear"])
            if len(parts) > 1:
                config_rows.append(["Assembly Connection", str(solver.get_property("assembly_connection") or "Automatic Bonded")])
        elif kind == "crash":
            config_rows.append(["End Time", _fmt(solver.get_property("end_time"), "ms")])
            config_rows.append(["Acceleration / Force Filter", f"CFC {solver.get_property('acceleration_cfc')} / CFC {solver.get_property('force_cfc')}"])
            config_rows.append(["Time-Step Scale Factor", _fmt(solver.get_property("time_step_scale"))])
            if solver.get_property("enable_mass_scaling"):
                config_rows.append(["Mass Scaling", f"Enabled (target dt: {_fmt(solver.get_property('mass_scaling_target_dt'), 'ms')})"])
        elif kind in {"shape_opt", "size_opt"}:
            opt = _mapping(payload.get("shape_opt"))
            config_rows.append(["Optimizer", str(opt.get("optimizer") or "COBYLA (SciPy)")])
            config_rows.append(["Objective", str(solver.get_property("objective") or "Minimize Mass")])
            config_rows.append(["Trial Budget", str(solver.get_property("budget") or 24)])
            if float(solver.get_property("stress_limit_mpa") or 0) > 0:
                config_rows.append(["von Mises Stress Limit", _fmt(solver.get_property("stress_limit_mpa"), "MPa")])
            if float(solver.get_property("displacement_limit_mm") or 0) > 0:
                config_rows.append(["Displacement Limit", _fmt(solver.get_property("displacement_limit_mm"), "mm")])
            if float(solver.get_property("mass_limit_kg") or 0) > 0:
                config_rows.append(["Mass Limit", _fmt(solver.get_property("mass_limit_kg"), "kg")])
        elif kind == "topopt":
            for prop, label, unit, scale in (
                ("volfrac", "Target Volume Fraction", "%", 100.0),
                ("resolution", "Voxel Resolution", "", 1.0),
                ("optimizer", "Density Optimizer", "", 1.0),
                ("design_goal", "Design Goal", "", 1.0),
                ("max_iterations", "Max Iterations", "", 1.0),
            ):
                val = solver.get_property(prop)
                if val is not None and str(val) != "":
                    config_rows.append([label, _fmt(val, unit, scale) if unit else str(val)])
        elif kind == "lattice":
            for prop, label, unit, scale in (
                ("pattern", "Unit Cell Pattern", "", 1.0),
                ("cell_size", "Cell Size", "mm", 1.0),
                ("relative_density", "Target Relative Density", "%", 100.0),
                ("skin_thickness", "Outer Shell Thickness", "mm", 1.0),
            ):
                val = solver.get_property(prop)
                if val is not None and str(val) != "":
                    config_rows.append([label, _fmt(val, unit, scale) if unit else str(val)])

    if config_rows:
        tables.append(("Mesh & Solver Configuration", ["Setting", "Value"], config_rows))

    # 3. Supports, Loads & Impact Conditions
    bc_rows: list[list[str]] = []
    for sup in getattr(study, "supports", None) or []:
        if sup.get_property("enabled") is False:
            continue
        bc_rows.append(["Support", sup.name(), _describe_support(sup), _describe_selection(getattr(sup, "selection", None))])
    for load in getattr(study, "loads", None) or []:
        if load.get_property("enabled") is False:
            continue
        bc_rows.append(["Load", load.name(), _describe_load(load), _describe_selection(getattr(load, "selection", None))])
    impact = getattr(study, "impact", None)
    if kind == "crash" and impact is not None:
        vx, vy, vz = impact.get_property("velocity_x"), impact.get_property("velocity_y"), impact.get_property("velocity_z")
        speed = float(np.linalg.norm([float(vx or 0), float(vy or 0), float(vz or 0)]))
        desc = (
            f"{impact.get_property('application_scope')} · {impact.get_property('impactor_shape')} · "
            f"v = ({_fmt(vx)}, {_fmt(vy)}, {_fmt(vz)}) m/s (|v| = {_fmt(speed)} m/s) · "
            f"m = {_fmt(impact.get_property('impactor_mass_kg'), 'kg')}"
        )
        bc_rows.append(["Impact", impact.name(), desc, _describe_selection(getattr(impact, "selection", None))])
    if bc_rows:
        tables.append(("Boundary Conditions & Loading", ["Category", "Name", "Specification", "Scope"], bc_rows))

    # 4. Load Cases (when multiple)
    load_cases = getattr(study, "load_cases", None) or []
    if len(load_cases) > 1:
        lc_rows = []
        for lc in load_cases:
            items = ", ".join(
                f"{ln} (×{lc.factor_for(ln):g})" if abs(lc.factor_for(ln) - 1.0) > 1e-9 else ln
                for ln in lc.loads
            ) or "—"
            lc_rows.append([lc.name, items, _fmt(lc.weight)])
        tables.append(("Load Cases", ["Load Case", "Included Loads", "Weight"], lc_rows))

    # 5. Shape / Size Design Variables
    shape_opt = _mapping(payload.get("shape_opt"))
    best_vars = shape_opt.get("best_variables") or []
    if best_vars:
        dv_rows = []
        for bv in best_vars:
            unit = f" {bv['unit']}" if bv.get("unit") else ""
            rng = f"[{_fmt(bv.get('min'))}, {_fmt(bv.get('max'))}]{unit}"
            init_v = f"{_fmt(bv.get('initial'))}{unit}"
            opt_v = f"{_fmt(bv.get('optimal'))}{unit}"
            allowed = ", ".join(_fmt(v) for v in bv.get("allowed_values") or []) or "Continuous"
            dv_rows.append([str(bv.get("name") or ""), str(bv.get("part") or "—"), rng, init_v, opt_v, allowed])
        tables.append((
            "Optimized Design Variables",
            ["Variable", "Part", "Bounds", "Initial", "Selected Optimal", "Domain"],
            dv_rows,
        ))

    return tables


def _build_result_tables(
    payload: Mapping[str, Any],
    *,
    study_result: Any = None,
    measurements: Sequence[tuple[str, str]] | None = None,
) -> list[tuple[str, list[str], list[list[str]]]]:
    """Extract all quantitative result tables matching PyLCSS Detailed Results."""
    data = dict(payload)
    rtype = str(data.get("type") or "").lower()
    tables: list[tuple[str, list[str], list[list[str]]]] = []
    shape_opt = _mapping(data.get("shape_opt"))

    # 1. Core outcome metric sections (skip summary-only "Support reactions" when full reaction matrix exists)
    analysis = fea_result(data)
    detail = analysis or data
    has_full_reactions = detail.get("reaction_force") is not None
    for title, rows in result_metric_sections(data):
        if has_full_reactions and title.lower() == "support reactions":
            continue
        tables.append((title, ["Metric", "Value", "Description"], [[r[0], r[1], r[2]] for r in rows]))

    # 2. Multi-load-case comparison
    cases = data.get("case_comparison") or []
    if not cases and study_result is not None and len(getattr(study_result, "results", {}) or {}) > 1:
        cases = []
        for cname, cpayload in study_result.results.items():
            if not isinstance(cpayload, dict) or cpayload.get("is_envelope"):
                continue
            cases.append({
                "name": cname,
                "peak_stress_mpa": _peak_array_value(cpayload, "stress", "peak_stress_nodal"),
                "peak_displacement_mm": _peak_array_value(cpayload, "displacement", "peak_displacement", vector=True),
                "min_safety_factor": cpayload.get("min_safety_factor"),
            })
    if len(cases) > 1:
        rows = [
            [
                str(c.get("name", "")),
                _fmt(c.get("peak_stress_mpa"), "MPa"),
                _fmt(c.get("peak_displacement_mm"), "mm"),
                _fmt(c.get("min_safety_factor")),
            ]
            for c in cases
        ]
        tables.append(("Load Case Comparison", ["Load Case", "Peak Stress", "Peak Displacement", "Min Yield SF"], rows))

    # 3. Modal Natural Frequencies & Effective Mass
    if rtype == "modal" and data.get("modes"):
        modes = data["modes"]
        with_mass = any(m.get("effective_mass_pct") for m in modes)
        cols = ["Mode", "Frequency (Hz)", "ω (rad/s)", "Period (s)"]
        if with_mass:
            cols += ["Eff. X (%)", "Eff. Y (%)", "Eff. Z (%)", "Cum. X (%)", "Cum. Y (%)", "Cum. Z (%)"]
        rows = []
        cum = [0.0, 0.0, 0.0]
        for m in modes:
            row = [str(m["mode"]), _fmt(m.get("frequency_hz")), _fmt(m.get("frequency_rad_s")), _fmt(m.get("period_s"))]
            if with_mass:
                pct = list(m.get("effective_mass_pct") or [0.0] * 6)[:3]
                cum = [c + float(p) for c, p in zip(cum, pct)]
                row += [_fmt(p) for p in pct] + [_fmt(c) for c in cum]
            rows.append(row)
        tables.append(("Natural Frequencies & Effective Modal Mass", cols, rows))

    # 4. Shape / Size Optimization Constraints, Verification & Trials
    if shape_opt:
        metrics = _mapping(shape_opt.get("optimized"))
        c_rows = []
        for name, mkey, lim, unit in (
            ("Stress Metric", "metric_stress_mpa", shape_opt.get("stress_design_limit_mpa", shape_opt.get("stress_limit_mpa")), "MPa"),
            ("Displacement", "peak_displacement_mm", shape_opt.get("displacement_limit_mm"), "mm"),
            ("Mass", "mass_kg", shape_opt.get("mass_limit_kg"), "kg"),
        ):
            if not lim:
                continue
            val = metrics.get(mkey)
            margin = _fmt(float(lim) - float(val), unit) if val is not None else "—"
            state = (
                "Violated" if float(val) > float(lim) * 1.000001
                else "Active (within 2%)" if float(val) >= 0.98 * float(lim)
                else "Satisfied"
            ) if val is not None else "—"
            c_rows.append([name, _fmt(val, unit), _fmt(lim, unit), margin, state])
        if c_rows:
            tables.append(("Optimization Constraints", ["Constraint", "Selected Value", "Upper Limit", "Margin", "State"], c_rows))

    verification = _mapping(data.get("cad_verification") or shape_opt.get("verification"))
    scoped_responses = verification.get("scoped_responses") or data.get("scoped_responses") or []
    if scoped_responses:
        rows = [
            [
                str(r.get("case", "")), str(r.get("scope", "")), str(r.get("response", "")),
                _fmt(r.get("value"), str(r.get("unit", ""))),
                _fmt(r.get("limit"), str(r.get("unit", ""))),
                _fmt(float(r["limit"]) - float(r["value"]), str(r.get("unit", ""))),
            ]
            for r in scoped_responses if isinstance(r, dict)
        ]
        if rows:
            tables.append(("Regional Response Limits", ["Case", "Selection", "Response", "Value", "Limit", "Margin"], rows))

    if verification.get("results"):
        rows = [
            [
                str(r.get("case", "")), _fmt(r.get("stress_mpa"), "MPa"), _fmt(r.get("peak_stress_mpa"), "MPa"),
                _fmt(r.get("displacement_mm"), "mm"), _fmt(r.get("mass_kg"), "kg"), str(r.get("untied_nodes", 0)),
            ]
            for r in verification["results"] if isinstance(r, dict)
        ]
        if rows:
            tables.append(("Independent STEP Verification FEA", ["Case", "Stress Metric", "Peak Stress", "Displacement", "Mass", "Untied Nodes"], rows))

    # 5. Components, Assembly Interfaces, Reactions, Mesh Quality
    components = detail.get("components")
    if isinstance(components, list) and components:
        rows = [
            [
                str(c.get("name", "Part")),
                str(c.get("material", "—")),
                f"{int(c['elements']):,}" if c.get("elements") is not None else "—",
                _fmt(c.get("peak_stress_mpa"), "MPa"),
                _fmt(c.get("yield_safety_factor")),
            ]
            for c in components if isinstance(c, dict)
        ]
        if rows:
            tables.append(("Assembly Components", ["Component", "Material", "Elements", "Peak Stress", "Yield FoS"], rows))

    connections = detail.get("connections")
    if isinstance(connections, list) and connections:
        rows = [
            [
                f"{c.get('component_a', '?')} ↔ {c.get('component_b', '?')}",
                str(c.get("label") or "Bonded"),
                _fmt(c.get("search_tolerance_mm"), "mm"),
                _fmt(c.get("bounding_box_gap_mm"), "mm"),
                "User defined" if c.get("review_status") == "user_defined" else "Automatic",
            ]
            for c in connections if isinstance(c, dict)
        ]
        if rows:
            tables.append(("Assembly Interfaces", ["Part Pair", "Type", "Tolerance", "Gap", "Definition"], rows))

    rx = detail.get("reaction_force")
    if rx is not None:
        try:
            rx_arr = np.asarray(rx, dtype=float).reshape(-1)
            if rx_arr.size >= 3:
                mx_arr = np.asarray(detail.get("reaction_moment", [np.nan] * 3), dtype=float).reshape(-1)

                def _nums(vals):
                    return ["—" if v is None or not np.isfinite(v) else format_number(float(v)) for v in vals]

                r_rows = []
                for reaction in detail.get("support_reactions") or []:
                    if not isinstance(reaction, dict):
                        continue
                    force = [reaction.get("fx"), reaction.get("fy"), reaction.get("fz"), reaction.get("resultant_n")]
                    moment = [
                        reaction.get("mx_centroid"), reaction.get("my_centroid"),
                        reaction.get("mz_centroid"), reaction.get("resultant_moment_centroid_nmm"),
                    ]
                    name = str(reaction.get("name") or "Support") + (" *" if reaction.get("shared_dofs") else "")
                    r_rows.append([name] + _nums(force) + _nums(moment))
                tot_m = list(mx_arr[:3]) + [float(np.linalg.norm(mx_arr[:3]))] if mx_arr.size >= 3 else [None] * 4
                r_rows.append(["Total"] + _nums(list(rx_arr[:3]) + [float(np.linalg.norm(rx_arr[:3]))]) + _nums(tot_m))
                tables.append((
                    "Support Reactions",
                    ["Support", "FX (N)", "FY (N)", "FZ (N)", "|F| (N)", "MX (N·mm)", "MY (N·mm)", "MZ (N·mm)", "|M| (N·mm)"],
                    r_rows,
                ))
        except Exception:
            logger.debug("Could not build reactions table for PDF report.", exc_info=True)

    # 6. TopOpt multi-case & FEA verification checks
    opt_src = _mapping(data.get("topology_source")) or data
    struct_cases = [c for c in opt_src.get("structural_cases") or [] if isinstance(c, dict)]
    if len(struct_cases) > 1:
        tables.append((
            "Topology Optimization Load Cases",
            ["Case", "Compliance", "Peak Displacement"],
            [[str(c.get("name", "Case")), _fmt(c.get("compliance"), "N·mm"), _fmt(c.get("maximum_displacement"), "mm")] for c in struct_cases],
        ))
    case_checks = analysis.get("case_checks") or []
    if case_checks:
        tables.append((
            "Independent FEA Load Cases",
            ["Load Case", "Peak Stress", "Peak Displacement", "Compliance", "Mesh Convergence", "Force Balance"],
            [
                [
                    str(e.get("name", "")), _fmt(e.get("peak_stress"), "MPa"),
                    _fmt(e.get("peak_displacement"), "mm"), _fmt(e.get("compliance"), "N·mm"),
                    {True: "Passed", False: "Failed"}.get(e.get("converged"), "Not assessed"),
                    {True: "Passed", False: "Failed"}.get(e.get("equilibrium_balanced"), "Not assessed"),
                ]
                for e in case_checks if isinstance(e, dict)
            ],
        ))

    # 7. Mesh Quality & Mesh Convergence
    quality = detail.get("mesh_quality")
    mesh_obj = detail.get("mesh")
    if quality is None and mesh_obj is not None:
        quality = getattr(mesh_obj, "quality_report", None)
    if isinstance(quality, dict):
        split = " (Triangle Split)" if quality.get("shell_quad_count") else ""
        q_rows = [
            [f"Minimum Mean-Ratio{split}", _fmt(quality.get("min_mean_ratio"))],
            [f"5th Percentile Mean-Ratio{split}", _fmt(quality.get("p05_mean_ratio"))],
            [f"Average Mean-Ratio{split}", _fmt(quality.get("mean_mean_ratio"))],
            ["Maximum Edge Ratio", _fmt(quality.get("max_edge_ratio"))],
            ["Collapsed Elements", _fmt(quality.get("degenerate_element_count", quality.get("degenerate_elements")))],
        ]
        if "min_jacobian_ratio_bound" in quality:
            q_rows.append(["Min Tet10 Jacobian Ratio", _fmt(quality["min_jacobian_ratio_bound"])])
            q_rows.append(["Tet10 Invalid Jacobian Count", str(quality["invalid_jacobian_count"])])
        if quality.get("shell_quad_count"):
            q_rows.append(["Quadrilateral / Triangular Shells", f"{quality['shell_quad_count']} / {quality.get('shell_triangle_count', 0)}"])
            q_rows.append(["Min Quad Jacobian Ratio", _fmt(quality.get("min_quad_jacobian_ratio"))])
            q_rows.append(["Max Quad Warpage (deg)", _fmt(quality.get("max_quad_warpage_deg"))])
        tables.append(("Mesh Quality Metrics", ["Metric", "Value"], q_rows))

    mesh_conv = _mapping(data.get("mesh_convergence"))
    if mesh_conv.get("levels"):
        tables.append((
            "Mesh Convergence",
            ["Element Size (mm)", f"{mesh_conv.get('response', 'Response')} ({mesh_conv.get('unit', '')})", "Change (%)"],
            [[_fmt(lv.get("size_mm")), _fmt(lv.get("value")), _fmt(lv.get("change_pct"))] for lv in mesh_conv["levels"]],
        ))
    ref_comp = _mapping(detail.get("mesh_comparison"))
    if ref_comp and isinstance(ref_comp.get("baseline"), dict):
        tables.append((
            "Fixed-Point Mesh Comparison",
            ["Mesh", "Elements", "Nearest-Node Stress", "Peak Displacement", "Offset (mm)"],
            [
                [lbl, str(s.get("elements", "—")), _fmt(s.get("stress_mpa"), "MPa"),
                 _fmt(s.get("peak_displacement_mm"), "mm"), _fmt(s.get("distance_mm"), "mm")]
                for lbl, s in (("Reference mesh", ref_comp["baseline"]), ("Refined mesh", ref_comp))
            ],
        ))

    # 8. Crash KPIs, Parts, Spot Welds, Numerical Quality Gates & Physical Validation
    if rtype == "crash" or str(data.get("backend") or "").lower() == "opencourant":
        kpi_rows = []
        for k, lbl, u, sc in (
            ("peak_force", "Peak Crushing Force", "kN", 1.0),
            ("mean_force", "Mean Crushing Force", "kN", 1.0),
            ("crush_force_efficiency", "Crush-Force Efficiency (CFE, filtered)", "%", 100.0),
            ("raw_crush_force_efficiency", "Crush-Force Efficiency (CFE, raw)", "%", 100.0),
            ("specific_energy_absorption", "Specific Energy Absorption (SEA)", "kJ/kg", 1.0),
            ("structural_mass_kg", "Deformable Structure Mass", "kg", 1.0),
            ("crush_distance", "Useful Crush Distance", "mm", 1.0),
            ("peak_acceleration_g", "Peak Deceleration Pulse", "g", 1.0),
            ("contact_duration_ms", "Contact Duration", "ms", 1.0),
            ("delta_v", "Velocity Change (Δv)", "m/s", 1.0),
            ("absorbed_energy_kj", "Internal Energy at End", "kJ", 1.0),
            ("peak_thinning_percent", "Peak Shell Thinning", "%", 1.0),
            ("min_shell_thickness_mm", "Minimum Shell Thickness", "mm", 1.0),
            ("n_failed", "Eroded Elements", "elements", 1.0),
            ("spot_weld_count", "Spot Welds", "welds", 1.0),
            ("failed_spot_welds", "Broken Spot Welds", "welds", 1.0),
        ):
            if data.get(k) is not None:
                kpi_rows.append([lbl, _fmt(float(data[k]) * sc), u])
        if kpi_rows:
            tables.append(("Crash Performance KPIs", ["Metric", "Value", "Unit"], kpi_rows))

        part_rows = [
            [
                str(p.get("name", "")), _fmt(p.get("mass_kg"), "kg"),
                _fmt(p.get("absorbed_energy_kj"), "kJ"), _fmt(p.get("peak_plastic_strain")),
                str(int(p.get("failed_elements") or 0)),
            ]
            for p in data.get("part_results") or [] if isinstance(p, dict)
        ]
        if part_rows:
            tables.append(("Crash Part Breakdown", ["Part", "Mass", "Absorbed Energy", "Peak Plastic Strain", "Eroded"], part_rows))

        weld_rows = []
        for w in data.get("spot_welds") or []:
            if not isinstance(w, dict):
                continue
            pos = ", ".join(f"{float(v):.1f}" for v in w.get("position") or [])
            broke = w.get("failure_time_ms")
            state = (f"Broken at {float(broke):.3g} ms" if w.get("failed") and broke is not None
                     else "Broken" if w.get("failed") else "Intact")
            weld_rows.append([" – ".join(str(n) for n in w.get("parts") or []), f"({pos})", state])
        if weld_rows:
            tables.append(("Spot Welds", ["Parts", "Position (mm)", "State"], weld_rows))

        c_quality = _mapping(data.get("quality"))
        checks = {c.get("id"): c for c in c_quality.get("checks", []) if isinstance(c, dict)}
        gate_rows = []
        eb_val = crash_check_percent(data, "energy_balance", "energy_balance_max_error")
        if eb_val is not None:
            gate_rows.append(["Energy Balance Error", f"{eb_val:.2f}%", str(checks.get("energy_balance", {}).get("status") or "—").replace("_", " ").title()])
        hg_chk = checks.get("hourglass_energy", {})
        if hg_chk:
            hg_v = hg_chk.get("value")
            val_txt = str(hg_v) if isinstance(hg_v, str) else (f"{float(hg_v):.2f}%" if hg_v is not None else "—")
            gate_rows.append(["Hourglass Energy Ratio", val_txt, str(hg_chk.get("status") or "—").replace("_", " ").title()])
        am_val = crash_check_percent(data, "added_mass", "mass_balance_max_error")
        if am_val is not None:
            gate_rows.append(["Added Mass", f"{am_val:.2f}%", str(checks.get("added_mass", {}).get("status") or "—").replace("_", " ").title()])
        for cid, label in (
            ("hourglass_plus_contact_energy", "Hourglass + Contact Energy"),
            ("work_energy_consistency", "Work-Energy Consistency Error"),
            ("impulse_momentum_consistency", "Impulse-Momentum Error"),
            ("time_step_evolution", "Min / Initial Time Step"),
            ("event_completion", "Closing Speed at End Time"),
            ("normal_termination", "Engine Termination"),
            ("solver_model_check", "Starter & Engine Diagnostics"),
            ("analysis_duration", "Requested Time Reached"),
        ):
            chk = checks.get(cid)
            if not chk:
                continue
            val = chk.get("value")
            if val is None:
                vstr = "—"
            elif isinstance(val, (int, float)):
                vstr = f"{float(val):.2f}%" if "energy" in cid or "consistency" in cid or "completion" in cid else f"{float(val):.3f}"
            else:
                vstr = str(val)
            gate_rows.append([label, vstr, str(chk.get("status") or "—").replace("_", " ").title()])
        if gate_rows:
            tables.append(("Crash Numerical Quality Checks", ["Check", "Measured", "Status"], gate_rows))

        pval_rows = [
            [title, str(checks[cid].get("status", "")).replace("_", " ").title(), str(checks[cid].get("message", ""))]
            for cid, title in (("material_validation", "Material Traceability"), ("physical_benchmark", "Physical Benchmark"))
            if cid in checks
        ]
        if pval_rows:
            tables.append(("Physical Validation", ["Check", "Status", "Details"], pval_rows))

    # 9. Shape / Size Optimization Trial History (at the end of tables since it can be long)
    trials = shape_opt.get("history") or []
    if trials:
        sel = shape_opt.get("selected_evaluation")
        t_rows = []
        for tr in trials:
            if not isinstance(tr, dict):
                continue
            tag = "Baseline" if tr.get("eval") == 0 else str(tr.get("eval"))
            mark = "★ Selected" if tr.get("eval") == sel else ""
            status_txt = str(tr.get("status") or "")
            if tr.get("repaired_from"):
                status_txt += " (pulled back)"
            t_rows.append([
                tag, mark, _fmt(tr.get("mass_kg"), "kg"), _fmt(tr.get("metric_stress_mpa"), "MPa"),
                _fmt(tr.get("peak_displacement_mm"), "mm"),
                ", ".join(_fmt(v) for v in tr.get("values") or []),
                status_txt,
            ])
        tables.append((
            "Optimization Trial History",
            ["Trial", "Pick", "Mass", "Stress", "Disp.", "Variables", "Status"],
            t_rows,
        ))

    # 10. Custom Measurements
    if measurements:
        tables.append(("Measurements", ["Quantity", "Value"], [[str(k), str(v)] for k, v in measurements]))

    return tables


def _headline_kpis(payload: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Return 3–4 top-level executive KPI cards ``(label, value, subtext)``."""
    data = dict(payload)
    rtype = str(data.get("type") or "").lower()
    shape_opt = _mapping(data.get("shape_opt"))

    if shape_opt:
        opt = _mapping(shape_opt.get("optimized"))
        mass_chg = shape_opt.get("mass_change_pct")
        stress_chg = shape_opt.get("stress_change_pct")
        return [
            ("Status", str(shape_opt.get("status") or "Completed"), f"{shape_opt.get('valid_evaluations', 0)}/{shape_opt.get('evaluations', 0)} valid trials"),
            ("Selected Mass", _fmt(opt.get("mass_kg"), "kg"), f"{float(mass_chg):+.1f}% vs. baseline" if mass_chg is not None else ""),
            ("Selected Stress", _fmt(opt.get("metric_stress_mpa"), "MPa"), f"{float(stress_chg):+.1f}% vs. baseline" if stress_chg is not None else ""),
            ("Peak Displacement", _fmt(opt.get("peak_displacement_mm"), "mm"), str(shape_opt.get("optimizer") or "COBYLA (SciPy)")),
        ]

    if rtype == "crash" or str(data.get("backend") or "").lower() == "opencourant":
        return [
            ("Peak Crushing Force", _fmt(data.get("peak_force"), "kN"), "Filtered rigid wall peak"),
            ("Mean Crushing Force", _fmt(data.get("mean_force"), "kN"), f"CFE: {_fmt(data.get('crush_force_efficiency'), '%', 100)}" if data.get("crush_force_efficiency") is not None else ""),
            ("Absorbed Energy", _fmt(data.get("absorbed_energy_kj"), "kJ"), f"SEA: {_fmt(data.get('specific_energy_absorption'), 'kJ/kg')}" if data.get("specific_energy_absorption") is not None else ""),
            ("Peak Deceleration", _fmt(data.get("peak_acceleration_g"), "g"), f"Stroke: {_fmt(data.get('crush_distance'), 'mm')}" if data.get("crush_distance") is not None else ""),
        ]

    if rtype == "modal":
        modes = data.get("modes") or []
        f1 = modes[0].get("frequency_hz") if modes else None
        fmax = modes[-1].get("frequency_hz") if modes else None
        return [
            ("Mode 1 Frequency", _fmt(f1, "Hz"), "Fundamental natural frequency"),
            ("Highest Computed", _fmt(fmax, "Hz"), f"{len(modes)} modes solved"),
            ("Mass", _fmt(data.get("mass"), "kg", 1000.0), "Total structural mass"),
            ("Status", run_status(data), "CalculiX Modal"),
        ]

    if rtype == "topopt_voxel":
        if data.get("study_kind") == "lattice_infill":
            infill = _mapping(data.get("lattice_infill"))
            return [
                ("Unit Cell", str(infill.get("pattern") or "—"), f"Cell size: {_fmt(infill.get('cell_size'), 'mm')}"),
                ("Relative Density", _fmt(infill.get("achieved_relative_density"), "%", 100.0), f"Target: {_fmt(infill.get('requested_relative_density'), '%', 100.0)}"),
                ("Solid Volume", _fmt(_mapping(data.get("recovered_shape")).get("volume", infill.get("solid_volume")), "mm³"), ""),
                ("Watertight Mesh", "Yes" if infill.get("watertight") else "Check", run_status(data)),
            ]
        val_fea = fea_result(data)
        return [
            ("Material Retained", _fmt(data.get("final_vol_frac"), "%", 100.0), f"Target: {_fmt(data.get('target_vol_frac'), '%', 100.0)}"),
            ("Compliance", _fmt(data.get("compliance"), "N·mm"), f"{data.get('iterations', '—')} iterations"),
            ("Mass", _fmt(data.get("recovered_design_mass", data.get("mass")), "kg", 1000.0), "Recovered / density model"),
            ("FEA Peak Stress", _fmt(_peak_array_value(val_fea, "stress", "peak_stress_nodal"), "MPa") if val_fea else "Not run", "Independent FEA"),
        ]

    # Default: Structural FEA
    stress = _peak_array_value(data, "stress", "peak_stress_nodal", "max_stress_gauss")
    disp = _peak_array_value(data, "displacement", "peak_displacement", vector=True)
    sf = data.get("minimum_yield_safety_factor", data.get("min_safety_factor"))
    return [
        ("Peak von Mises Stress", _fmt(stress, "MPa"), str(data.get("load_case") or "")),
        ("Peak Displacement", _fmt(disp, "mm"), "Maximum nodal magnitude"),
        ("Min Safety Factor", _fmt(sf), str(data.get("safety_factor_basis") or "Yield basis")),
        ("Structural Mass", _fmt(data.get("mass"), "kg", 1000.0), f"Compliance: {_fmt(data.get('compliance'), 'N·mm')}" if data.get("compliance") is not None else ""),
    ]


# ============================================================================
# 4. HTML Construction & 300-DPI Paginated Qt PDF Output
# ============================================================================

_REPORT_CSS = """
body {
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    font-size: 8.5pt;
    color: #1e293b;
    margin: 0;
    padding: 0;
}
.banner-tbl {
    width: 100%;
    border-collapse: collapse;
    background-color: #0f172a;
    border-bottom: 4px solid #2563eb;
    margin-bottom: 12px;
}
.banner-tbl td {
    padding: 12px 16px;
    background-color: #0f172a;
    color: #f8fafc;
}
.banner-kicker {
    font-size: 7.5pt;
    color: #93c5fd;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}
.banner-title {
    font-size: 15.5pt;
    font-weight: 700;
    color: #ffffff;
    margin-top: 3px;
    margin-bottom: 4px;
}
.banner-meta {
    font-size: 8pt;
    color: #cbd5e1;
}
.kpi-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 6px 0;
    margin: 0 -6px 12px -6px;
}
.kpi-card {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #2563eb;
    padding: 8px 10px;
    vertical-align: top;
}
.kpi-label {
    font-size: 7.2pt;
    color: #64748b;
    font-weight: 700;
    text-transform: uppercase;
}
.kpi-value {
    font-size: 12.5pt;
    font-weight: 700;
    color: #0f172a;
    margin-top: 3px;
}
.kpi-sub {
    font-size: 7.2pt;
    color: #475569;
    margin-top: 2px;
}
h2 {
    font-size: 11pt;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 1.5px solid #2563eb;
    padding-bottom: 3px;
    margin-top: 14px;
    margin-bottom: 7px;
    page-break-after: avoid;
}
h3 {
    font-size: 9.2pt;
    font-weight: 700;
    color: #1e3a8a;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
}
.notice-box {
    background-color: #fffbeb;
    border: 1px solid #f59e0b;
    border-left: 4px solid #d97706;
    padding: 8px 12px;
    margin-bottom: 10px;
    font-size: 8pt;
    color: #78350f;
}
.notice-title {
    font-weight: 700;
    margin-bottom: 3px;
    color: #92400e;
}
table.data {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 10px;
    font-size: 7.8pt;
}
table.data th.sub-head {
    background-color: #eff6ff;
    color: #1e3a8a;
    font-size: 8.6pt;
    font-weight: 700;
    text-align: left;
    padding: 5px 7px;
    border: 1px solid #bfdbfe;
}
table.data th {
    background-color: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
    text-align: left;
    padding: 4px 6px;
    border: 1px solid #cbd5e1;
}
table.data td {
    padding: 4px 6px;
    border: 1px solid #e2e8f0;
    vertical-align: top;
}
table.data tr.alt td {
    background-color: #f8fafc;
}
table.fig-grid {
    width: 100%;
    border-collapse: separate;
    border-spacing: 8px 8px;
    margin: 0 -8px 8px -8px;
}
.fig-cell {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    padding: 6px;
    text-align: center;
    vertical-align: top;
}
.fig-title {
    font-size: 8.2pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 4px;
    text-align: left;
}
.fig-caption {
    font-size: 7.3pt;
    color: #475569;
    margin-top: 4px;
    text-align: left;
}
"""


def _render_table_html(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    title: str = "",
) -> str:
    title_row = (
        f'<tr><th class="sub-head" colspan="{len(headers)}">{_esc(title)}</th></tr>'
        if title
        else ""
    )
    th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = []
    for idx, row in enumerate(rows):
        cls = ' class="alt"' if idx % 2 == 1 else ""
        tds = "".join(f"<td>{_esc(cell)}</td>" for cell in row)
        body.append(f"<tr{cls}>{tds}</tr>")
    keep = ' style="page-break-inside: avoid;"' if len(rows) <= 10 else ""
    return f'<table class="data" width="100%"{keep}><thead>{title_row}<tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def _render_figures_html(
    figures: Sequence[ReportFigure],
    image_resources: dict[str, bytes],
    *,
    prefix: str,
) -> str:
    if not figures:
        return ""
    blocks: list[str] = []
    # Pair figures side-by-side (2-up, 305 logical px each) when >= 2; lone tail figure centered.
    i = 0
    n = len(figures)
    while i < n:
        remaining = n - i
        if remaining >= 2:
            pair = figures[i:i + 2]
            cells = []
            for offset, fig in enumerate(pair):
                url = f"img://{prefix}_{i + offset}.png"
                image_resources[url] = fig.png_bytes
                # Matplotlib charts already carry an internal bold title; 3-D views show a header label.
                title_html = f'<div class="fig-title">{_esc(fig.title)}</div>' if fig.kind != "chart" else ""
                cap = f'<div class="fig-caption">{_esc(fig.caption)}</div>' if fig.caption else ""
                cells.append(
                    f'<td class="fig-cell" width="50%">'
                    f'{title_html}<img src="{url}" width="305"/>{cap}</td>'
                )
            blocks.append(f'<table class="fig-grid" style="page-break-inside: avoid;"><tr>{"".join(cells)}</tr></table>')
            i += 2
        else:
            fig = figures[i]
            url = f"img://{prefix}_{i}.png"
            image_resources[url] = fig.png_bytes
            title_html = f'<div class="fig-title">{_esc(fig.title)}</div>' if fig.kind != "chart" else ""
            cap = f'<div class="fig-caption">{_esc(fig.caption)}</div>' if fig.caption else ""
            lone_width = 460 if fig.kind == "chart" else 560
            blocks.append(
                f'<table class="fig-grid" style="page-break-inside: avoid;"><tr><td class="fig-cell" width="100%">'
                f'{title_html}<img src="{url}" width="{lone_width}"/>{cap}</td></tr></table>'
            )
            i += 1
    return "".join(blocks)


def build_report_html(
    study: Any,
    payload: Mapping[str, Any],
    *,
    study_result: Any = None,
    active_case: str = "",
    measurements: Sequence[tuple[str, str]] | None = None,
    snapshots: Sequence[ReportFigure] | None = None,
    charts: Sequence[ReportFigure] | None = None,
    generated_at: datetime | None = None,
) -> tuple[str, dict[str, bytes]]:
    """Build print-ready HTML and embedded PNG resources for a CAE simulation report."""
    data = dict(payload)
    now = generated_at or datetime.now()
    study_name = str(getattr(study, "name", "") or data.get("study_name") or "PyLCSS Simulation")
    kind_label = analysis_label(data)
    if getattr(study, "kind", "") == "shape_opt":
        kind_label = "Shape Optimization"
    elif getattr(study, "kind", "") == "size_opt":
        kind_label = "Size Optimization"

    elapsed = getattr(study_result, "elapsed_s", None)
    meta_bits = [f"Analysis: {kind_label}", f"Generated: {now.strftime('%Y-%m-%d %H:%M')}"]
    if active_case:
        meta_bits.append(f"Load Case: {active_case}")
    if elapsed is not None:
        meta_bits.append(f"Solve Time: {float(elapsed):.1f} s")

    image_resources: dict[str, bytes] = {}
    parts_html: list[str] = [
        f'<html><head><meta charset="utf-8"/><style>{_REPORT_CSS}</style></head><body>',
        '<table class="banner-tbl" width="100%" cellspacing="0" cellpadding="0"><tr><td width="100%">',
        '<div class="banner-kicker">PyLCSS CAE Engineering Simulation Report</div>',
        f'<div class="banner-title">{_esc(study_name)}</div>',
        f'<div class="banner-meta">{" &nbsp;|&nbsp; ".join(_esc(b) for b in meta_bits)}</div>',
        "</td></tr></table>",
    ]

    # Headline KPI strip
    kpis = _headline_kpis(data)
    if kpis:
        cards = []
        pct = f"{100 // len(kpis)}%"
        for lbl, val, sub in kpis:
            sub_html = f'<div class="kpi-sub">{_esc(sub)}</div>' if sub else ""
            cards.append(
                f'<td class="kpi-card" width="{pct}">'
                f'<div class="kpi-label">{_esc(lbl)}</div>'
                f'<div class="kpi-value">{_esc(val)}</div>{sub_html}</td>'
            )
        parts_html.append(f'<table class="kpi-table"><tr>{"".join(cards)}</tr></table>')

    # Notices & Warnings
    notices = list(result_notices(data))
    for w in getattr(study_result, "warnings", None) or []:
        ws = str(w)
        if ws and ws not in notices:
            notices.append(ws)
    for note in _mapping(data.get("shape_opt")).get("notes") or []:
        ns = str(note)
        if ns and ns not in notices:
            notices.append(ns)
    if notices:
        items = "".join(f"<div>• {_esc(n)}</div>" for n in notices)
        parts_html.append(
            f'<div class="notice-box"><div class="notice-title">Engineering Notices &amp; Warnings</div>{items}</div>'
        )

    # Run Status Summary
    state_rows = result_state_rows(data)
    if state_rows:
        parts_html.append("<h2>Run Summary &amp; Status</h2>")
        parts_html.append(_render_table_html(["Item", "Status / Value"], state_rows))

    # Section 1: 3-D Visualization Snapshots
    if snapshots:
        parts_html.append("<h2>3-D Visualization</h2>")
        parts_html.append(_render_figures_html(snapshots, image_resources, prefix="view3d"))

    # Section 2: Model Setup & Boundary Conditions
    setup_tables = _build_setup_tables(study, data)
    if setup_tables:
        page_break = ' style="page-break-before: always;"' if snapshots and len(snapshots) >= 2 else ""
        parts_html.append(f"<h2{page_break}>Model Setup &amp; Boundary Conditions</h2>")
        for title, headers, rows in setup_tables:
            parts_html.append(_render_table_html(headers, rows, title=title))

    # Section 3: Quantitative Results & Verification
    result_tables = _build_result_tables(data, study_result=study_result, measurements=measurements)
    if result_tables:
        parts_html.append("<h2>Quantitative Results &amp; Verification</h2>")
        for title, headers, rows in result_tables:
            parts_html.append(_render_table_html(headers, rows, title=title))

    # Section 4: Trends & Diagnostic Charts
    if charts:
        parts_html.append('<h2 style="page-break-before: always;">Trends &amp; Diagnostic Charts</h2>')
        parts_html.append(_render_figures_html(charts, image_resources, prefix="chart"))

    parts_html.append("</body></html>")
    return "".join(parts_html), image_resources


def render_html_to_pdf(
    pdf_path: str | Path,
    html_text: str,
    image_resources: Mapping[str, bytes] | None = None,
    *,
    header_left: str = "PyLCSS CAE Simulation Report",
    header_right: str = "",
    footer_left: str = "",
) -> Path:
    """Render HTML + embedded PNG resources to a paginated 300-DPI A4 PDF (GUI thread)."""
    from PySide6 import QtCore, QtGui
    from PySide6.QtPrintSupport import QPrinter

    out_path = Path(pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setResolution(300)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(str(out_path))
    printer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.PageSizeId.A4))
    printer.setPageMargins(QtCore.QMarginsF(14.0, 14.0, 14.0, 14.0), QtGui.QPageLayout.Unit.Millimeter)

    dpi = float(printer.resolution())
    paint_rect = printer.pageLayout().paintRectPixels(int(dpi))
    page_w = float(paint_rect.width())
    page_h = float(paint_rect.height())
    header_h = dpi * (8.5 / 25.4)
    footer_h = dpi * (8.0 / 25.4)
    body_h = max(page_h - header_h - footer_h, dpi * 2.0)

    doc = QtGui.QTextDocument()
    doc.documentLayout().setPaintDevice(printer)
    for url, raw_bytes in (image_resources or {}).items():
        img = QtGui.QImage.fromData(raw_bytes, "PNG")
        if not img.isNull():
            doc.addResource(QtGui.QTextDocument.ResourceType.ImageResource, QtCore.QUrl(url), img)
    doc.setHtml(html_text)
    doc.setPageSize(QtCore.QSizeF(page_w, body_h))

    n_pages = max(1, doc.pageCount())
    painter = QtGui.QPainter()
    if not painter.begin(printer):
        raise RuntimeError(f"Could not open PDF printer for {out_path}.")
    try:
        layout = doc.documentLayout()
        rule_pen = QtGui.QPen(QtGui.QColor("#cbd5e1"), max(1.0, dpi / 180.0))
        meta_font = QtGui.QFont("Segoe UI", 8)
        meta_color = QtGui.QColor("#64748b")
        left_footer = footer_left or f"Generated by PyLCSS · {datetime.now().strftime('%Y-%m-%d %H:%M')}"

        for page_idx in range(n_pages):
            if page_idx > 0:
                printer.newPage()

            # Running header (skip clutter on page 1 where the title banner already sits)
            if page_idx > 0:
                painter.save()
                painter.setPen(meta_color)
                painter.setFont(meta_font)
                h_rect = QtCore.QRectF(0.0, 0.0, page_w, header_h - 10.0)
                painter.drawText(h_rect, QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter, header_left)
                if header_right:
                    painter.drawText(h_rect, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter, header_right)
                painter.setPen(rule_pen)
                painter.drawLine(QtCore.QPointF(0.0, header_h - 6.0), QtCore.QPointF(page_w, header_h - 6.0))
                painter.restore()

            # Paginated HTML body
            top_offset = 0.0 if page_idx == 0 else header_h
            painter.save()
            painter.translate(0.0, top_offset - page_idx * body_h)
            clip = QtCore.QRectF(0.0, page_idx * body_h, page_w, body_h)
            painter.setClipRect(clip)
            ctx = QtGui.QAbstractTextDocumentLayout.PaintContext()
            ctx.clip = clip
            layout.draw(painter, ctx)
            painter.restore()

            # Running footer
            painter.save()
            y_foot = page_h - footer_h
            painter.setPen(rule_pen)
            painter.drawLine(QtCore.QPointF(0.0, y_foot + 4.0), QtCore.QPointF(page_w, y_foot + 4.0))
            painter.setPen(meta_color)
            painter.setFont(meta_font)
            f_rect = QtCore.QRectF(0.0, y_foot + 8.0, page_w, footer_h - 8.0)
            painter.drawText(f_rect, QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter, left_footer)
            painter.drawText(f_rect, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter, f"Page {page_idx + 1} of {n_pages}")
            painter.restore()
    finally:
        painter.end()

    return out_path


def export_simulation_report_pdf(
    pdf_path: str | Path,
    study: Any,
    payload: Mapping[str, Any],
    *,
    study_result: Any = None,
    active_case: str = "",
    measurements: Sequence[tuple[str, str]] | None = None,
    viewer: Any = None,
    snapshots: Sequence[ReportFigure] | None = None,
) -> Path:
    """Export a complete CAE simulation report (3-D images, setup, tables, charts) to PDF."""
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("No solved simulation result is available to export.")

    snaps = list(snapshots) if snapshots is not None else capture_viewer_snapshots(viewer, payload, study=study)
    if not snaps:
        snaps = render_offscreen_snapshots(payload, study=study)
    charts = render_report_charts(payload, study=study)
    now = datetime.now()
    html_text, image_resources = build_report_html(
        study,
        payload,
        study_result=study_result,
        active_case=active_case,
        measurements=measurements,
        snapshots=snaps,
        charts=charts,
        generated_at=now,
    )
    study_name = str(getattr(study, "name", "") or payload.get("study_name") or "PyLCSS Simulation")
    kind_label = analysis_label(dict(payload))
    if getattr(study, "kind", "") == "shape_opt":
        kind_label = "Shape Optimization"
    elif getattr(study, "kind", "") == "size_opt":
        kind_label = "Size Optimization"
    return render_html_to_pdf(
        pdf_path,
        html_text,
        image_resources,
        header_left=study_name,
        header_right=kind_label,
        footer_left=f"PyLCSS CAE Engineering Report · {now.strftime('%Y-%m-%d %H:%M')}",
    )
