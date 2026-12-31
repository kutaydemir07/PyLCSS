# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Build the CAD body of an optimized design."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from functools import partial
from itertools import chain, islice
from time import perf_counter
from typing import Any

import cadquery as cq
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..non_design import design_domain_shape
from ..surface_recovery import SurfaceRecovery
from .bicubic import common_tangent_planes, patch_matrix, sample_matrix
from .brep import closed_solids, solid_volume, spline_face, SEWING_TOLERANCE
from .extruded_profile import extruded_solid
from .face_layout import rectangles
from .face_network import FaceNetwork
from .net_choice import aligned_nets, nets_of_surface
from .part_faces import with_part_faces
from .patch_triangles import patches_cross
from .quad_net import QuadNet
from .surface_fit import SAMPLES_PER_SIDE, SurfaceTarget, fit_surface
from .tangent_planes import border_angles, tangent_plane_term

SMOOTH_FACES, EXTRUDED_PROFILE = "Smooth B-spline faces", "Extruded profile"
# Nets of a grid that are tried before the build gives up
ATTEMPTS = 5
# Largest distance in voxels between the recovered surface and faces on quads along the members. A tip
# between two such quads can be missing, and the finer quads of a grid come closer there.
MAXIMUM_DISTANCE = 0.75
# Largest difference between the volumes of the CAD body and of the recovered surface
MAXIMUM_VOLUME_ERROR = 0.10
# The faces follow waves of the surface from this many voxels on. A stiffer fit takes material off the
# ends and the corners of the members.
SHORTEST_WAVE = 3.0
# The surface of a design with members of their own volume has no waves of the voxels any more. A stiffer fit makes
# the narrow places between two holes thinner: 1.6 instead of 3.2 mm in a cantilever with voxels of 2.5 mm.
SHORTEST_WAVE_OF_SMOOTH = 2.0


class CadBuildError(RuntimeError):
    """The CAD body could not be built."""


def build_cad_body(
    result: Mapping[str, Any], stage: Callable[[str], None] = lambda label: None,
    recovery: SurfaceRecovery | None = None,
) -> tuple[cq.Shape, dict[str, Any]]:
    """The CAD body of a topology result, and a report about it.

    The optimized faces are a smooth surface through the density field, or an extruded profile if
    the design is constant along an axis. The faces of the part are the original CAD faces.
    """
    started = perf_counter()
    recovery, level, part, layers = _recovered_field(result, recovery)
    shells = recovery.shells(level)
    wanted = sum(shell.volume() for shell in shells)
    cavities = [shell.bounding_box() for shell in shells if shell.volume() < 0.0]
    reason: Exception | None = None
    waves = SHORTEST_WAVE_OF_SMOOTH if result.get("keeps_member_volume") else SHORTEST_WAVE
    for label, method, make_solid, lost_holes in _attempts(recovery, level, waves):
        try:
            stage(label)
            smooth, quality = make_solid()
            stage("Adding the faces of the part")
            body = with_part_faces(smooth, part, layers, recovery.smallest_shell, cavities)
            volume = solid_volume(body.wrapped)
            if not body.isValid():
                raise RuntimeError("OpenCASCADE found errors in the CAD body.")
            if abs(volume / wanted - 1.0) > MAXIMUM_VOLUME_ERROR:
                raise RuntimeError(
                    f"The volume of the CAD body differs by {100.0 * (volume / wanted - 1.0):+.1f}% from "
                    "that of the recovered surface.")
        except (RuntimeError, ValueError) as error:
            reason = error
            continue
        warnings = [] if not lost_holes else [
            f"{lost_holes} hole(s) of the recovered surface are narrower than a voxel. They are closed in "
            "the CAD body."]
        return body, {
            "method": method, "valid": True, "is_solid": True, "export_ready": True,
            "validation_status": "passed", "cad_volume": volume, "cad_face_count": len(body.Faces()),
            "warnings": warnings, **quality, "elapsed_seconds": perf_counter() - started,
        }
    raise CadBuildError(f"The CAD body could not be built. {reason}") from reason


def _attempts(recovery: SurfaceRecovery, level: float,
              shortest_wave: float) -> Iterator[tuple[str, str, Callable, int]]:
    """Ways to a solid with the optimized faces, best first: a label, the method, the function that makes
    the solid and its quality, and the number of holes that it lacks. *shortest_wave* is in voxels."""
    if recovery.constant_axis is not None:
        yield "Fitting the profile", EXTRUDED_PROFILE, lambda: extruded_solid(recovery), 0
    target = SurfaceTarget(*recovery.contour(level))
    voxel = float(np.max(recovery.spacing))
    nets = chain(((net, points, 0, MAXIMUM_DISTANCE * voxel) for net, points in aligned_nets(recovery, level)),
                 ((*net, np.inf) for net in islice(nets_of_surface(recovery, level), ATTEMPTS)))
    for number, (net, points, lost_holes, farthest) in enumerate(nets, start=1):
        label = f"Fitting smooth faces (attempt {number})" if number > 1 else "Fitting smooth faces"
        yield label, SMOOTH_FACES, partial(_smooth_solid, net, points, target, shortest_wave * voxel, farthest), lost_holes


def _smooth_solid(net: QuadNet, points: np.ndarray, target: SurfaceTarget, shortest_wave: float,
                  farthest: float) -> tuple[cq.Shape, dict[str, float]]:
    grids, quality = _smooth_faces(net, points, target, shortest_wave)
    if quality["maximum_deviation"] > farthest:
        raise RuntimeError("The smooth faces are too far from the recovered surface.")
    tolerance = SEWING_TOLERANCE * float(np.linalg.norm(np.ptp(target.points, axis=0)))
    return cq.Shape.cast(closed_solids([spline_face(grid, tolerance) for grid in grids], tolerance)), quality


def _recovered_field(
    result: Mapping[str, Any], recovery: SurfaceRecovery | None,
) -> tuple[SurfaceRecovery, float, cq.Shape, list[cq.Shape]]:
    """The smooth field of the result, its level, the part and the non-design layers that are not in the field."""
    needed = ("recovery_density", "recovery_cutoff", "design_domain", "bounds", "source_cad_shape")
    if any(result.get(key) is None for key in needed):
        raise CadBuildError("This result has no density field for a CAD body. Run the study again.")
    regions = result.get("passive_regions") or {}
    layers = list(regions.get("explicit_solid_shapes") or ())
    if recovery is None:
        part = design_domain_shape(result["source_cad_shape"])
        design_space = np.asarray(result["design_domain"], dtype=bool)
        if result.get("passive_solid_mask") is not None:
            design_space = design_space & ~np.asarray(result["passive_solid_mask"], dtype=bool)
        bounds = result["bounds"]
        recovery = SurfaceRecovery(result["recovery_density"], design_space, (bounds["min"], bounds["max"]), part,
                                   layers, regions.get("sharp_faces"),
                                   result["density"] if result.get("keeps_member_volume") else None)
        recovery = recovery.smoothed(float(result["recovery_cutoff"]))
    # The smoothed surface can have a part with round edges, and contains the layers.
    return recovery, 0.0, recovery.boundary.shape, layers if recovery.boundary.layers else []


def _smooth_faces(net: QuadNet, points: np.ndarray, target: SurfaceTarget,
                  shortest_wave: float) -> tuple[list[np.ndarray], dict[str, float]]:
    """The poles of all smooth faces, and how well they follow the target.

    The net first gets smooth patches of its own. They are the start for the faces, which join many
    patches to one B-spline.
    """
    of_net = patch_matrix(net)
    fitted = fit_surface(of_net, points, target, shortest_wave)
    patches = common_tangent_planes((of_net @ fitted).reshape(-1, 16, 3), net)

    network = FaceNetwork(net, rectangles(net))
    of_faces = network.patch_points
    unknowns = fit_surface(of_faces, _closest(of_faces, patches.reshape(-1, 3)), target, shortest_wave,
                           tangent_plane_term(network, shortest_wave))
    patches = (of_faces @ unknowns).reshape(-1, 16, 3)
    if patches_cross(net, patches):
        # A tip that is much narrower than a quad can fold. Another net has other quads there.
        raise RuntimeError("The smooth faces cross each other.")
    distance = np.abs(target.distances(sample_matrix(of_faces, SAMPLES_PER_SIDE) @ unknowns)[0])
    angles = border_angles(network, patches)
    return network.pole_grids(unknowns), {
        "mean_deviation": float(distance.mean()), "maximum_deviation": float(distance.max()),
        "largest_angle_between_smooth_faces": float(angles.max(initial=0.0)),
    }


def _closest(matrix: sparse.csr_matrix, values: np.ndarray) -> np.ndarray:
    """The unknowns whose points are closest to *values*."""
    normal = (matrix.T @ matrix).tocsc()
    small = 1e-12 * float(normal.diagonal().mean())
    return splu((normal + small * sparse.identity(normal.shape[0])).tocsc()).solve(matrix.T @ values)
