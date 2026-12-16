# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Verify exported STEP topology and repair only transfer-induced trim defects."""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import tempfile

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.ShapeFix import ShapeFix_Shape
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer


def export_cad_model(workplane_or_shape, layouts=(), export_path=None, export_format="STEP", *, verify=True,
                     product_name="Recovered design", require_solid=True):
    """Export native CAD geometry; check STEP by reimporting the result.

    ``layouts`` is retained for callers of the previous public signature.
    Passing the destination as the second argument is also supported.
    Diagnostic surface checkpoints explicitly use ``require_solid=False``.
    """
    if export_path is None:
        export_path = layouts
    path = Path(export_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = workplane_or_shape.val() if hasattr(workplane_or_shape, 'val') else workplane_or_shape
    kind = str(export_format).upper()
    if kind in {'STEP', 'STP'}:
        if require_solid and (not shape.isValid() or not _closed(shape)):
            raise RuntimeError('STEP export requires a valid closed CAD solid; the current result contains incomplete surfaces or invalid topology')
        from cadquery.occ_impl.exporters.assembly import exportAssembly
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        # A compound's members belong to one named material part. XCAF carries
        # this grouping to CAD consumers instead of importing anonymous solids.
        assembly = cq.Assembly(name=str(product_name or 'Recovered design'))
        # STEP transfer can update edge tolerances and pcurves on its input.
        # Keep both topology and geometry private so exporting cannot change
        # the native model that the caller subsequently validates or displays.
        export_shape = cq.Shape.cast(BRepBuilderAPI_Copy(shape.wrapped, True, False).Shape())
        assembly.add(export_shape, name='Material')
        STEPControl_Writer()
        names = ('write.surfacecurve.mode', 'write.precision.mode', 'write.stepcaf.subshapes.name')
        previous = {name: Interface_Static.IVal_s(name) for name in names}
        try:
            # Preserve the body's existing worst edge uncertainty. Averaging
            # mixed Boolean edge tolerances can make STEP reimport rebuild
            # otherwise unchanged pcurves at an incompatible precision.
            # OCCT mode 1 is Greatest; it leaves native entity tolerances intact.
            if not exportAssembly(assembly, str(path), mode='default', precision_mode=1):
                raise RuntimeError(f'STEP export failed: {path}')
        finally:
            for name, value in previous.items():
                Interface_Static.SetIVal_s(name, value)
        if verify:
            # Diagnostic surface checkpoints remain readable independently;
            # user solid exports must also survive the closed-solid round trip.
            verify_step_roundtrip(path, require_solid=require_solid)
    elif kind in {'IGES', 'IGS'}:
        from OCP.IGESControl import IGESControl_Writer
        writer = IGESControl_Writer()
        if not writer.AddShape(shape.wrapped) or not writer.Write(str(path)):
            raise RuntimeError(f'IGES export failed: {path}')
    else:
        raise ValueError(f'Unsupported CAD export format: {export_format}; use STEP or IGES')
    return path


def faceted_solid(vertices, faces):
    """A closed CAD body whose faces are the given triangles, with shared edges.

    The mesh's own topology is kept: one vertex and one edge per mesh vertex
    and edge, so no tolerance-based sewing can merge or tear anything. Each
    separate body becomes one solid, with the cavity shells it contains; several
    bodies are returned as a compound of solids. Raises ``ValueError`` when the
    triangles do not enclose a consistently oriented volume or a solid fails
    validation.
    """
    import trimesh
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeVertex,
    )
    from OCP.BRepLib import BRepLib
    from OCP.TopoDS import TopoDS_Shell, TopoDS_Wire
    from OCP.gp import gp_Pnt

    points = np.asarray(vertices, dtype=float).reshape((-1, 3))
    triangles = np.asarray(faces, dtype=np.int64).reshape((-1, 3))
    skin = trimesh.Trimesh(vertices=points, faces=triangles, process=False)
    if not skin.is_volume:
        raise ValueError("The triangles do not enclose a consistently oriented volume.")
    groups = [np.asarray(group, dtype=np.int64) for group in
              trimesh.graph.connected_components(skin.face_adjacency, nodes=np.arange(len(triangles)))]
    pieces = [trimesh.Trimesh(points, triangles[group], process=False) for group in groups]
    volumes = [float(piece.volume) for piece in pieces]
    outers = [i for i, volume in enumerate(volumes) if volume > 0.0]
    if not outers:
        raise ValueError("The triangles enclose no positive volume.")
    # A cavity belongs to the smallest outer shell around it.
    members = {i: [i] for i in outers}
    for i, volume in enumerate(volumes):
        if volume > 0.0:
            continue
        probe = points[triangles[groups[i][0], 0]][None, :]
        around = [j for j in sorted(outers, key=lambda j: volumes[j]) if pieces[j].contains(probe)[0]]
        if not around:
            raise ValueError("A cavity shell lies outside every body.")
        members[around[0]].append(i)

    occ_vertices = {int(i): BRepBuilderAPI_MakeVertex(gp_Pnt(*points[i])).Vertex() for i in np.unique(triangles)}
    edges = {}
    topology = BRep_Builder()

    def shell_of(group):
        shell = TopoDS_Shell()
        topology.MakeShell(shell)
        for i, j, k in triangles[group].tolist():
            wire = TopoDS_Wire()
            topology.MakeWire(wire)
            for first, last in ((i, j), (j, k), (k, i)):
                a, b = min(first, last), max(first, last)
                edge = edges.get((a, b))
                if edge is None:
                    edge = edges[a, b] = BRepBuilderAPI_MakeEdge(occ_vertices[a], occ_vertices[b]).Edge()
                topology.Add(wire, edge if first == a else edge.Reversed())
            wire.Closed(True)
            topology.Add(shell, BRepBuilderAPI_MakeFace(wire, True).Face())
        shell.Closed(True)
        return shell

    solids = []
    for outer, shells in members.items():
        builder = BRepBuilderAPI_MakeSolid()
        for index in shells:
            builder.Add(shell_of(groups[index]))
        if not builder.IsDone():
            raise ValueError("Could not build a solid from the triangles.")
        solid = builder.Solid()
        BRepLib.OrientClosedSolid_s(solid)
        body = cq.Shape.cast(solid)
        expected = sum(volumes[index] for index in shells)
        if not body.isValid():
            raise ValueError("A faceted solid failed the CAD geometry check.")
        if not np.isclose(body.Volume(), expected, rtol=1e-5, atol=1e-6):
            raise ValueError(f"A faceted solid encloses {body.Volume():.6g} mm³, not its mesh's {expected:.6g} mm³.")
        solids.append(body)
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _closed(shape):
    solids = shape.Solids()
    return (bool(solids) and len(shape.Faces()) == sum(len(solid.Faces()) for solid in solids)
            and all(BRep_Tool.IsClosed_s(shell.wrapped) for shell in shape.Shells()))


def _surface_signature(face):
    surface = BRep_Tool.Surface_s(face.wrapped)
    if face.geomType() != "BSPLINE":
        return face.geomType(), None
    values = [surface.UDegree(), surface.VDegree(), surface.NbUPoles(), surface.NbVPoles(),
              surface.NbUKnots(), surface.NbVKnots()]
    for i in range(1, surface.NbUPoles() + 1):
        for j in range(1, surface.NbVPoles() + 1):
            point = surface.Pole(i, j)
            values.extend((point.X(), point.Y(), point.Z(), surface.Weight(i, j)))
    for direction in ("U", "V"):
        for i in range(1, getattr(surface, f"Nb{direction}Knots")() + 1):
            values.extend((getattr(surface, f"{direction}Knot")(i), getattr(surface, f"{direction}Multiplicity")(i)))
    return "BSPLINE", np.asarray(values)


def _same_spline_surfaces(before, after):
    first, second = before.Faces(), after.Faces()
    if len(first) != len(second):
        return False
    for left, right in zip(first, second):
        kind_left, signature_left = _surface_signature(left)
        kind_right, signature_right = _surface_signature(right)
        if kind_left != kind_right:
            return False
        if kind_left != "BSPLINE":
            # Repairing analytic or mixed STEP shapes needs a separate contract.
            return False
        if signature_left.shape != signature_right.shape or not np.allclose(
                signature_left, signature_right, rtol=1e-10, atol=1e-9):
            return False
    return True


def _geometry_signature(face, linear_tolerance):
    """Compare surface geometry independently of face order and axis direction."""
    kind, values = _surface_signature(face)
    if kind == "BSPLINE":
        tolerances = np.full(len(values), 1e-10)
        pole_count = int(values[2] * values[3])
        for coordinate in range(3):
            tolerances[6 + coordinate:6 + 4 * pole_count:4] = linear_tolerance
        return kind, values, tolerances

    adaptor = BRepAdaptor_Surface(face.wrapped)

    def point(p):
        return np.array((p.X(), p.Y(), p.Z()))

    def direction(d):
        axis = np.array((d.X(), d.Y(), d.Z()))
        significant = np.flatnonzero(np.abs(axis) > 1e-12)
        return axis if axis[significant[0]] > 0 else -axis

    if kind == "PLANE":
        plane = adaptor.Plane()
        normal = direction(plane.Axis().Direction())
        values = np.r_[normal, normal @ point(plane.Location())]
        tolerances = np.r_[np.full(3, 1e-10), linear_tolerance]
    elif kind == "CYLINDER":
        cylinder = adaptor.Cylinder()
        axis = direction(cylinder.Axis().Direction())
        location = point(cylinder.Location())
        origin = location - (location @ axis) * axis
        values = np.r_[axis, origin, cylinder.Radius()]
        tolerances = np.r_[np.full(3, 1e-10), np.full(4, linear_tolerance)]
    elif kind == "SPHERE":
        sphere = adaptor.Sphere()
        values = np.r_[point(sphere.Location()), sphere.Radius()]
        tolerances = np.full(4, linear_tolerance)
    elif kind == "CONE":
        cone = adaptor.Cone()
        values = np.r_[direction(cone.Axis().Direction()), point(cone.Apex()), abs(cone.SemiAngle())]
        tolerances = np.r_[np.full(3, 1e-10), np.full(3, linear_tolerance), 1e-10]
    elif kind == "TORUS":
        torus = adaptor.Torus()
        values = np.r_[direction(torus.Axis().Direction()), point(torus.Location()),
                       torus.MajorRadius(), torus.MinorRadius()]
        tolerances = np.r_[np.full(3, 1e-10), np.full(5, linear_tolerance)]
    elif kind == "EXTRUSION":
        from OCP.Geom import Geom_BSplineCurve
        surface = BRep_Tool.Surface_s(face.wrapped)
        curve = surface.BasisCurve()
        if not isinstance(curve, Geom_BSplineCurve):
            raise RuntimeError("STEP extrusion verification requires a B-spline basis curve")
        axis = direction(surface.Direction())
        # Translation of the basis along the extrusion axis describes the
        # same unbounded surface. Compare its perpendicular control points.
        values = [*axis, curve.Degree(), curve.NbPoles(), curve.NbKnots(),
                  int(curve.IsPeriodic())]
        tolerances = [1e-10] * len(values)
        for i in range(1, curve.NbPoles() + 1):
            pole = point(curve.Pole(i))
            values.extend((*(pole - (pole @ axis) * axis), curve.Weight(i)))
            tolerances.extend((linear_tolerance, linear_tolerance, linear_tolerance, 1e-10))
        for i in range(1, curve.NbKnots() + 1):
            values.extend((curve.Knot(i), curve.Multiplicity(i)))
            tolerances.extend((1e-10, 1e-10))
        values, tolerances = np.asarray(values), np.asarray(tolerances)
    else:
        raise RuntimeError(f"STEP surface geometry verification does not support {kind}")
    return kind, values, tolerances


def _assert_matching_surface_geometry(before, after):
    """Verify the exact surface multiset independently of material integration."""
    bounds = before.BoundingBox()
    scale = np.linalg.norm((bounds.xlen, bounds.ylen, bounds.zlen))
    tolerance = max(1e-8, float(scale) * 1e-9)
    unmatched = [_geometry_signature(face, tolerance) for face in after.Faces()]
    if len(unmatched) != len(before.Faces()):
        raise RuntimeError("STEP canonicalization changed the number of CAD surfaces")
    for face in before.Faces():
        kind, values, tolerances = _geometry_signature(face, tolerance)
        for index, (candidate_kind, candidate, _) in enumerate(unmatched):
            if (candidate_kind == kind and candidate.shape == values.shape
                    and np.all(np.abs(values - candidate) <= tolerances + 1e-11 * np.abs(values))):
                unmatched.pop(index)
                break
        else:
            raise RuntimeError(f"STEP canonicalization changed {kind} surface geometry")
    return {"unchanged_surface_geometry": True, "surface_count": len(before.Faces()),
            "geometry_linear_tolerance": tolerance}


def assert_unchanged_surface_geometry(before, after):
    """Reject transferred geometry changes while allowing trim/pcurve repairs."""
    report = _assert_matching_surface_geometry(before, after)
    volume_before = abs(before.Volume(tol=1e-7))
    volume_after = abs(after.Volume(tol=1e-7))
    volume_delta = abs(volume_after - volume_before) / max(volume_before, 1e-15)
    if volume_delta > 1e-6:
        raise RuntimeError("STEP canonicalization changed the enclosed CAD volume")
    return {**report, "relative_volume_delta": volume_delta}


def verify_step_roundtrip(path, *, allow_trim_repair=True, return_shape=False, require_solid=True):
    """Reimport a STEP file, keeping any failed candidate available for diagnosis.

    A guarded repair preserves each spline's poles, weights and knots and each
    analytic surface's defining geometry. It may adjust wire/pcurve topology
    damaged during transfer; it cannot refit a face.
    When requested, return the verified imported shape alongside its report.
    """
    path = Path(path)
    source = cq.importers.importStep(str(path)).val()
    report = {"valid": bool(source.isValid()), "is_solid": _closed(source),
              "face_count": len(source.Faces()), "trim_repair": False}
    if not require_solid:
        if not report['face_count']:
            raise RuntimeError(f'STEP round-trip contains no CAD surfaces: {path.name}')
        report['validation_scope'] = 'Readable CAD surfaces; solid closure is not required'
        return (source, report) if return_shape else report
    if report["valid"] and report["is_solid"]:
        return (source, report) if return_shape else report
    if not allow_trim_repair or not report["is_solid"]:
        raise RuntimeError(f"STEP round-trip did not produce a valid closed solid: {path.name}")
    original_volume = abs(source.Volume(tol=1e-5))
    for precision in (1e-9, 1e-7):
        fixer = ShapeFix_Shape(source.copy().wrapped)
        fixer.SetPrecision(precision)
        fixer.SetMinTolerance(precision)
        fixer.SetMaxTolerance(precision)
        fixer.Perform()
        candidate = cq.Shape.cast(fixer.Shape())
        try:
            _assert_matching_surface_geometry(source, candidate)
        except RuntimeError:
            continue
        descriptor, candidate_path = tempfile.mkstemp(prefix=".step_trim_", suffix=".step", dir=path.parent)
        os.close(descriptor)
        previous_mode = Interface_Static.IVal_s("write.precision.mode")
        previous_precision = Interface_Static.RVal_s("write.precision.val")
        try:
            Interface_Static.SetIVal_s("write.precision.mode", 1)
            Interface_Static.SetRVal_s("write.precision.val", precision)
            writer = STEPControl_Writer()
            if writer.Transfer(candidate.wrapped, STEPControl_AsIs) != IFSelect_RetDone:
                continue
            if writer.Write(candidate_path) != IFSelect_RetDone:
                continue
            restored = cq.importers.importStep(candidate_path).val()
            if not restored.isValid() or not _closed(restored):
                continue
            try:
                _assert_matching_surface_geometry(source, restored)
            except RuntimeError:
                continue
            volume_delta = abs(abs(restored.Volume(tol=1e-5)) - original_volume) / original_volume
            if volume_delta > 1e-3:
                continue
            raw = path.with_name(path.stem + "_before_trim_repair.step")
            shutil.copyfile(path, raw)
            os.replace(candidate_path, path)
            report.update(valid=True, is_solid=True, trim_repair=True,
                          repair_precision=precision, unchanged_spline_surfaces=True,
                          unchanged_surface_geometry=True,
                          repair_relative_volume_delta=volume_delta, original_checkpoint=raw.name)
            return (restored, report) if return_shape else report
        finally:
            Interface_Static.SetIVal_s("write.precision.mode", previous_mode)
            Interface_Static.SetRVal_s("write.precision.val", previous_precision)
            if os.path.isfile(candidate_path):
                os.remove(candidate_path)
    raise RuntimeError(f"STEP round-trip remains invalid after guarded trim repair: {path.name}")
