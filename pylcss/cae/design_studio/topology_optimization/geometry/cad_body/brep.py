# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""CAD solids from the poles of their faces."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.Geom import Geom_BSplineSurface
from OCP.GeomAbs import GeomAbs_SurfaceOfExtrusion
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Pnt
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_SHELL, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Face, TopoDS_Shape, TopoDS_Shell, TopoDS_Solid

# Neighboring faces have the same border curve, so sewing only has to allow for rounding.
SEWING_TOLERANCE = 1e-6
# Relative error of the volume of an extruded profile
PROFILE_ACCURACY = 1e-5


def solid_volume(shape: TopoDS_Shape, accuracy: float = 1e-7) -> float:
    """Volume of a solid.

    The usual rule is not accurate for large B-spline faces, so the adaptive one is used. That one is up to
    5 % wrong for a profile with many curves, which needs the Gauss-Kronrod rule.
    """
    properties = GProp_GProps()
    if _has_extruded_curves(shape):
        BRepGProp.VolumePropertiesGK_s(shape, properties, PROFILE_ACCURACY, False, False, False, False)
    else:
        BRepGProp.VolumeProperties_s(shape, properties, accuracy)
    return float(properties.Mass())


def _has_extruded_curves(shape: TopoDS_Shape) -> bool:
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        if BRepAdaptor_Surface(TopoDS.Face_s(faces.Current())).GetType() == GeomAbs_SurfaceOfExtrusion:
            return True
        faces.Next()
    return False


def spline_face(poles: np.ndarray, tolerance: float) -> TopoDS_Face:
    """A cubic B-spline face from its poles ``[u, v]``, with a knot at every patch."""
    count_u, count_v = poles.shape[:2]
    points = TColgp_Array2OfPnt(1, count_u, 1, count_v)
    for u in range(count_u):
        for v in range(count_v):
            points.SetValue(u + 1, v + 1, gp_Pnt(*map(float, poles[u, v])))

    def knots(spans: int) -> tuple[TColStd_Array1OfReal, TColStd_Array1OfInteger]:
        values, counts = TColStd_Array1OfReal(1, spans + 1), TColStd_Array1OfInteger(1, spans + 1)
        for knot in range(spans + 1):
            values.SetValue(knot + 1, float(knot))
            counts.SetValue(knot + 1, 4 if knot in (0, spans) else 1)
        return values, counts

    (values_u, counts_u), (values_v, counts_v) = knots(count_u - 3), knots(count_v - 3)
    surface = Geom_BSplineSurface(points, values_u, values_v, counts_u, counts_v, 3, 3)
    return BRepBuilderAPI_MakeFace(surface, tolerance).Face()


def closed_solids(faces: Sequence[TopoDS_Face], tolerance: float) -> TopoDS_Shape:
    """Sew the faces to one solid, or to a compound of several, with their cavities."""
    sewing = BRepBuilderAPI_Sewing(tolerance)
    for face in faces:
        sewing.Add(face)
    sewing.Perform()
    shells = [TopoDS.Shell_s(shell) for shell in _shapes(sewing.SewedShape(), TopAbs_SHELL)]
    if sewing.NbFreeEdges() or not shells or not all(BRep_Tool.IsClosed_s(shell) for shell in shells):
        raise RuntimeError("The smooth faces do not close to a solid.")
    solids = _with_cavities([_outward_solid(shell) for shell in shells], tolerance)
    if len(solids) == 1:
        return solids[0]
    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    for solid in solids:
        builder.Add(compound, solid)
    return compound


def _shapes(shape: TopoDS_Shape, kind) -> list[TopoDS_Shape]:
    explorer, found = TopExp_Explorer(shape, kind), []
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


def _outward_solid(shell: TopoDS_Shell) -> TopoDS_Solid:
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    BRepLib.OrientClosedSolid_s(solid)
    return solid


def _with_cavities(regions: list[TopoDS_Solid], tolerance: float) -> list[TopoDS_Solid]:
    """Separate the closed shells into bodies and their cavities.

    A shell inside an odd number of others is a cavity in the smallest of them.
    """
    if len(regions) == 1:
        return regions
    volumes = [solid_volume(region) for region in regions]
    around = []
    for region in regions:
        vertex = TopoDS.Vertex_s(TopExp_Explorer(region, TopAbs_VERTEX).Current())
        point = BRep_Tool.Pnt_s(vertex)
        around.append([other for other, solid in enumerate(regions) if solid is not region
                       and BRepClass3d_SolidClassifier(solid, point, tolerance).State() == TopAbs_IN])
    solids = []
    for number, region in enumerate(regions):
        if len(around[number]) % 2:
            continue
        cavities = [other for other, containers in enumerate(around)
                    if len(containers) % 2 and min(containers, key=volumes.__getitem__) == number]
        builder = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(_shapes(region, TopAbs_SHELL)[0]))
        for cavity in cavities:
            builder.Add(TopoDS.Shell_s(_shapes(regions[cavity], TopAbs_SHELL)[0].Reversed()))
        solids.append(builder.Solid())
    return solids
