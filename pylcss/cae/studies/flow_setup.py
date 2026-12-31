# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""From the settings of a CFD study to the mesh sizes and the boundary conditions that OpenFOAM gets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from pylcss.cae.solver_backends.openfoam import case as physics
from pylcss.cae.solver_backends.openfoam.dictionary import word
from pylcss.cae.solver_backends.openfoam.fluids import Fluid, skin_friction
from pylcss.cae.solver_backends.openfoam.mesh import FRONT_BACK, SIDES, MeshPlan, cell_estimate, layers_for
from pylcss.cae.solver_backends.openfoam.surface import MM, FlowSurface, cad_surface, stl_surface

from .conditions import AXIS_DIRECTIONS
from .settings import StudyError

if TYPE_CHECKING:
    from .geometry_cache import GeometryCache
    from .model import Study

__all__ = ["FlowSetup", "flow_setup"]

GRAVITY = 9.80665
WALLS = "walls"  # all faces without a boundary condition of their own
BODY = "body"
_KARMAN_LENGTH = 0.07  # mixing length of a developed pipe flow, as a share of the diameter
# Cells across the hydraulic diameter, and along the body, for each fineness.
_CELLS_ACROSS = {"Coarse": 14, "Medium": 22, "Fine": 34}
_CELLS_ACROSS_2D = {"Coarse": 24, "Medium": 40, "Fine": 64}
_CELLS_ALONG = {"Coarse": 50, "Medium": 90, "Fine": 150}
_CELLS_ALONG_2D = {"Coarse": 120, "Medium": 200, "Fine": 320}
_CELLS_PAST = {"Coarse": 24, "Medium": 40, "Fine": 64}  # in the direction of the stream, as over the chord of a wing
# Behind a blunt body in two-dimensional flow, over its height: with fewer cells the vortices fade too early.
_CELLS_IN_WAKE = {"Coarse": 18, "Medium": 28, "Fine": 40}
_CELLS_AROUND = {"Coarse": 20, "Medium": 32, "Fine": 48}  # a full turn of a round face
_MOST_HALVINGS = 2  # of the cells at the wall, on faces with a small radius
_CELLS_PER_ROOT_RE = {"Coarse": 6.0, "Medium": 9.0, "Fine": 13.0}  # along a body in laminar flow
_FEWEST_CELLS_ALONG = 40
FINENESS = ("Coarse", "Medium", "Fine", "Custom")
# Upstream, downstream and beside the body, in body lengths; for 3D and 2D. In two dimensions a wing disturbs the
# flow far away: with sides at 12 lengths the drag of a NACA 0012 at 10 degrees was 6 % higher.
_ROOM = {False: (3.0, 8.0, 3.0), True: (200.0, 200.0, 200.0)}
_CORE = {False: (3.0, 8.0, 3.0), True: (1.0, 4.0, 1.0)}  # the part of it with cubes of one size


@dataclass
class FlowSetup:
    """What a run needs, and the numbers that say whether the setup makes sense."""

    surface: FlowSurface
    plan: MeshPlan
    boundaries: list[physics.Boundary]
    fluid: Fluid
    speed: float  # m/s, that the Reynolds number is formed with
    length: float  # m
    friction_velocity: float
    layer_height: float  # m, of the first cell at the wall
    meshed: tuple[float, float]  # m³ of the mesh and m² of its walls; one cell deep in a two-dimensional flow
    volume: float  # m³ of the flow region
    reference: dict[str, Any] = field(default_factory=dict)  # of a body in a stream
    low: np.ndarray = field(default_factory=lambda: np.zeros(3))  # corners of the region in m
    high: np.ndarray = field(default_factory=lambda: np.zeros(3))
    natural: bool = False  # only warmth moves the fluid, so the speed is an estimate
    notes: list[str] = field(default_factory=list)

    @property
    def cells(self) -> int:
        """Roughly how many cells the mesh gets."""
        return cell_estimate(*self.meshed, self.plan)

    @property
    def reynolds(self) -> float:
        return self.speed * self.length / self.fluid.nu

    def mach(self, celsius: float) -> float:
        return self.speed / self.fluid.sound_speed(celsius)


def flow_setup(study: Study, cache: GeometryCache, *, estimate: bool = False) -> FlowSetup:
    """Prepare a study. *estimate* leaves out what takes long and only a run needs."""
    solver = study.solver
    fluid = solver.fluid()
    outside, flat = solver.is_external, solver.flat_axis()
    faces, items = _assigned_faces(study, cache)
    surface = _surface(study, cache, faces, estimate=estimate)
    boundaries = [_boundary(solver, item, patch, surface) for patch, item in items.items() if patch in surface.patches]
    if rest := next((name for name in (WALLS, BODY) if name in surface.patches), None):
        boundaries.append(physics.Boundary("Body" if rest == BODY else "Walls", rest, "wall"))
    for boundary in boundaries:
        boundary.area = surface.area(boundary.patch)
    if flat is not None:
        _check_flat(surface, flat)
    build = _external if outside else _internal
    setup = build(study, surface, boundaries, fluid, flat)
    rough = next((item for item in boundaries if item.roughness > 0.0), None)
    if rough and solver.resolves_walls(setup.friction_velocity, fluid, setup.plan.wall_cell):
        raise StudyError(f"{rough.name}: a rough wall needs wall functions, and this flow is too slow for them. Set the "
                         "roughness to 0.")
    _add_local_sizes(study, cache, setup)
    if flat is not None:
        low, high = surface.bounds
        setup.reference["depths"] = float((high - low)[flat]) / setup.plan.cell
        setup.boundaries += [physics.Boundary(name.capitalize(), name, "empty") for name in FRONT_BACK]
    if not estimate:
        _inside_point(setup, outside)
    return setup


# -- surface and conditions ----------------------------------------------------------------
def _assigned_faces(study: Study, cache: GeometryCache) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """The faces of each patch by index, and the condition behind each patch."""
    part = study.part()
    items = [item for item in study.boundaries if item.is_enabled()]
    if part.geometry.is_mesh_source():
        if items:
            raise StudyError("Boundary conditions need CAD faces. The STL body is one wall.")
        return {}, {}
    shape = _solid(cache.shape(part))
    every = shape.Faces()
    taken: dict[int, str] = {}
    groups: dict[str, list[int]] = {}
    named: dict[str, Any] = {}
    for item in items:
        patch = study.unique_name(word(item.name(), "boundary"), [*groups, WALLS, BODY, *FRONT_BACK])
        patch = patch.replace(" ", "_")
        if item.selection.lacks_picks():
            raise StudyError(f"{item.name()}: select at least one face.")
        rows = []
        for face in item.selection.resolve(shape)["entities"]:
            row = next((number for number, other in enumerate(every) if other.isSame(face)), None)
            if row is None:
                raise StudyError(f"{item.name()}: a selected face no longer exists. Pick the faces again.")
            if row in taken:
                raise StudyError(f"{item.name()} and {taken[row]} use the same face. Each face takes one condition.")
            taken[row] = item.name()
            rows.append(row)
        if not rows:
            raise StudyError(f"{item.name()}: the selection finds no faces.")
        groups[patch], named[patch] = rows, item
    rest = [number for number in range(len(every)) if number not in taken]
    if rest:
        groups[BODY if study.solver.is_external else WALLS] = rest
    return groups, named


def _solid(shape: Any) -> Any:
    """One CadQuery shape with all faces of the part."""
    if not hasattr(shape, "vals"):
        return shape
    import cadquery as cq

    values = shape.vals()
    return values[0] if len(values) == 1 else cq.Compound.makeCompound(values)


def _surface(study: Study, cache: GeometryCache, faces: dict[str, list[int]], *, estimate: bool) -> FlowSurface:
    part, solver = study.part(), study.solver
    if part.geometry.is_mesh_source():
        path = part.geometry.resolved_path()
        if path is None or path.suffix.lower() != ".stl":
            raise StudyError("Choose an STL file or a CAD solid.")
        scale = {"mm": MM, "cm": 1e-2, "m": 1.0}[solver.get_property("stl_unit")]
        return stl_surface(path, scale, BODY)
    shape = _solid(cache.shape(part))
    if not shape.Solids():
        raise StudyError("The flow region needs a CAD solid.")
    box = shape.BoundingBox()
    size = max(box.xlen, box.ylen, box.zlen)
    # Triangulated on a copy, because the picture of the part keeps its triangles in the shape.
    return cad_surface(shape.copy(), faces, tolerance_mm=(1e-3 if estimate else 1e-4) * size,
                       angle_rad=0.3 if estimate else 0.08)


def _boundary(solver: Any, item: Any, patch: str, surface: FlowSurface) -> physics.Boundary:
    values = item.solver_values(heat=solver.has_heat)
    boundary = physics.Boundary(item.name(), patch, **values)
    if boundary.motion == "moving" and surface.is_flat(patch):
        normal = surface.normal(patch)
        across = abs(float(normal @ np.asarray(boundary.vector))) / np.linalg.norm(boundary.vector)
        if across > 0.02:
            raise StudyError(f"{item.name()}: a wall can only move along itself. Remove the velocity through the wall.")
    if boundary.kind == "inlet" and boundary.by == "vector":
        if float(surface.normal(patch) @ np.asarray(boundary.vector)) >= 0.0:
            raise StudyError(f"{item.name()}: the velocity points out of the flow region.")
    return boundary


def _check_flat(surface: FlowSurface, axis: int) -> None:
    """A two-dimensional flow needs a part that is the same along the axis across it."""
    seen = np.abs(surface.area_vectors()[:, axis])  # what each triangle covers, seen along the axis
    heights = surface.points[surface.triangles][:, :, axis]
    reach = 1e-4 * float(np.ptp(surface.points, axis=0).max())
    ends = (np.abs(heights - heights.min()) < reach).all(axis=1) | (np.abs(heights - heights.max()) < reach).all(axis=1)
    # The triangles on a curved side lean a little, because their corners lie on the curve.
    if float(seen[~ends].sum()) > 0.02 * float(seen.sum()):
        raise StudyError(f"Two-dimensional flow: the part must have the same cross section all along {'XYZ'[axis]}.")


def _perimeter(surface: FlowSurface, patch: str, flat: int | None) -> float:
    """Length of the edge of an opening. The two ends of a two-dimensional region are no walls."""
    rows = surface.triangles[surface.patches[patch]]
    edges = np.sort(rows[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    single, counts = np.unique(edges, axis=0, return_counts=True)
    along = np.diff(surface.points[single[counts == 1]], axis=1)[:, 0]
    lengths = np.linalg.norm(along, axis=1)
    if flat is not None:
        lengths = np.abs(along[:, flat])
    return float(lengths.sum())


def _hydraulic(surface: FlowSurface, patch: str, flat: int | None) -> float:
    edge = _perimeter(surface, patch, flat)
    return 4.0 * surface.area(patch) / edge if edge > 0.0 else math.sqrt(surface.area(patch))


# -- flow inside a region ------------------------------------------------------------------
def _internal(study, surface, boundaries, fluid, flat) -> FlowSetup:
    solver = study.solver
    open_edges = surface.open_edges()
    if open_edges:
        raise StudyError(f"The flow region is not closed: {open_edges} open edges. Repair the CAD geometry.")
    low, high = surface.bounds
    volume, walls = abs(surface.volume), sum(
        surface.area(item.patch) for item in boundaries if not item.is_open and item.kind != "symmetry")
    if flat is not None:  # the ends are no walls
        vectors = np.abs(surface.area_vectors()[:, flat]).sum()
        walls = max(walls - vectors, 1e-12)
    across = 4.0 * volume / max(walls, 1e-12)
    openings = {item.patch: _hydraulic(surface, item.patch, flat) for item in boundaries if item.is_open}
    speed, length = _typical_flow(solver, boundaries, openings, fluid, across, high - low)
    for item in boundaries:
        if item.is_open and item.eddy_length <= 0.0:
            item.eddy_length = _KARMAN_LENGTH * openings[item.patch]
        if item.kind == "inlet" and not item.speed:
            item.speed = _mean_speed(item, fluid) or speed
    cells = (_CELLS_ACROSS if flat is None else _CELLS_ACROSS_2D).get(solver.get_property("fineness"))
    wall_cell, level = solver.sizes(across / cells if cells else 0.0, 1 if flat is None else 0)
    friction = _friction_velocity(speed, length, fluid, inside=True)
    plan = MeshPlan(low, high, wall_cell * 2 ** level, level, 0.5 * (low + high), flat_axis=flat)
    _set_outer_faces(plan, flat, None)
    height = _add_layers(solver, plan, boundaries, friction, fluid, room=0.12 * across)
    # A small opening needs cells of its own size, also when the region behind it is large.
    for patch, diameter in openings.items():
        finer = math.ceil(math.log2(max(plan.wall_cell * (cells or 20) * 0.5 / diameter, 1e-9)))
        if finer > 0:
            rows = surface.patches[patch]
            piece = FlowSurface(surface.points, surface.triangles[rows], {patch: np.arange(len(rows))})
            plan.local.append((piece, diameter, min(level + finer, 9)))
    setup = FlowSetup(surface, plan, boundaries, fluid, speed, length, friction, height,
                      (volume, walls) if flat is None else (
                          volume / (high - low)[flat] * plan.cell, walls / (high - low)[flat] * plan.cell),
                      volume, low=low, high=high)
    setup.natural = not any(_mean_speed(item, fluid) or item.pressure or item.motion in {"moving", "rotating"}
                            for item in boundaries)
    return setup


def _mean_speed(item: physics.Boundary, fluid: Fluid) -> float:
    if item.by in {"velocity", "vector"}:
        return item.speed
    if item.by == "volume":
        return item.flow / max(item.area, 1e-12)
    if item.by == "mass":
        return item.flow / fluid.rho / max(item.area, 1e-12)
    return 0.0


def _typical_flow(solver, boundaries, openings, fluid, across, size) -> tuple[float, float]:
    """A speed and a length that the flow is about as fast and as wide as."""
    given = [(_mean_speed(item, fluid), openings[item.patch]) for item in boundaries if item.is_open]
    fastest = max(given, default=(0.0, across))
    if fastest[0] > 0.0:
        return fastest
    pressures = [item.pressure for item in boundaries if item.sets_pressure]
    if pressures and max(pressures) > min(pressures):
        # A quarter of the pressure difference in motion is a fair guess between friction and none.
        return 0.5 * math.sqrt(2.0 * (max(pressures) - min(pressures)) / fluid.rho), min(openings.values())
    moving = [float(np.linalg.norm(item.vector)) for item in boundaries if item.motion == "moving"]
    moving += [abs(item.omega) * 0.5 * float(size.min()) for item in boundaries if item.motion == "rotating"]
    if moving:
        return max(moving), across
    if solver.has_heat:
        warm = [item.kelvin for item in boundaries if item.is_open or item.heat in {"temperature", "convection"}]
        difference = max(max(warm, default=0.0) - min(warm, default=0.0), 5.0)
        height = float(np.abs(np.asarray(solver.gravity())) @ size) / GRAVITY or across
        return math.sqrt(GRAVITY * fluid.expansion * difference * height), height
    raise StudyError("Nothing moves the fluid. Add an inlet, a pressure difference or a moving wall.")


# -- flow around a body --------------------------------------------------------------------
def _external(study, surface, boundaries, fluid, flat) -> FlowSetup:
    solver = study.solver
    stream = solver.stream()
    speed = float(np.linalg.norm(stream))
    along = stream / speed
    if flat is not None and abs(along[flat]) > 1e-6:
        raise StudyError("Two-dimensional flow: the freestream must run in the plane of the flow.")
    for item in boundaries:
        if item.kind != "wall":
            raise StudyError(f"{item.name}: a part in a freestream only has walls. Set the freestream under Flow region.")
    low, high = surface.bounds
    size = high - low
    if flat is not None:
        size = np.where(np.arange(3) == flat, 0.0, size)
    length = float(size.max())
    main = int(np.argmax(np.abs(along)))
    rooms = [float(solver.get_property(name)) * MM or factor * length
             for name, factor in zip(("room_ahead", "room_behind", "room_beside"), _ROOM[flat is not None])]
    outer_low, outer_high, sides = _stream_box(solver, low, high, along, main, rooms, flat)
    core_low, core_high = _around(low, high, along, main, [factor * length for factor in _CORE[flat is not None]], flat)
    travelled = float(np.abs(size @ np.abs(along)))
    fineness = solver.get_property("fineness")
    cells = (_CELLS_ALONG if flat is None else _CELLS_ALONG_2D).get(fineness)
    if cells and flat is not None and solver.get_property("turbulence") == physics.LAMINAR:
        # A slow flow has a thick boundary layer, which needs no smaller cells.
        enough = _CELLS_PER_ROOT_RE[fineness] * math.sqrt(speed * travelled / fluid.nu)
        cells = min(cells, max(enough, _FEWEST_CELLS_ALONG))
    frontal = surface.frontal_area(along)
    # What the stream sees of the part: a wing is much wider than long, a plate across the stream has no length.
    scale = length if flat is not None else min(max(travelled, math.sqrt(frontal)), length)
    size_of_cells, level = length / cells if cells else 0.0, 4 if flat is None else 5
    if cells and flat is None and scale / _CELLS_PAST[fineness] < size_of_cells:
        level += round(math.log2(size_of_cells * _CELLS_PAST[fineness] / scale))  # cells far away stay as they are
        size_of_cells = scale / _CELLS_PAST[fineness]
    wall_cell, level = solver.sizes(size_of_cells, level)
    plan = MeshPlan(outer_low, outer_high, wall_cell * 2 ** level, level, outer_low, encloses=False, flat_axis=flat,
                    core=(np.maximum(core_low, outer_low), np.minimum(core_high, outer_high)))
    names = _stream_boundaries(solver, plan, sides, boundaries, along, main, speed, fluid)
    _set_outer_faces(plan, flat, names)
    friction = _friction_velocity(speed, max(travelled, 0.1 * length), fluid, inside=False)
    # The layers only have to cover the boundary layer, which is thin on a small part.
    thickness = 0.37 * travelled * (speed * travelled / fluid.nu) ** -0.2 if solver.is_turbulent and travelled else math.inf
    height = _add_layers(solver, plan, boundaries, friction, fluid, room=min(0.05 * length, 1.5 * thickness),
                         thickness=thickness)
    across = float(size @ np.abs(np.cross(np.eye(3)[flat], along))) if flat is not None else 0.0
    across = across if across > 0.5 * travelled else 0.0  # an airfoil sheds no large vortices
    _refine_around(plan, low, high, scale, along, main, solver.get_property("refine_wake"), flat, across,
                   _CELLS_IN_WAKE.get(fineness, _CELLS_IN_WAKE["Medium"]))
    lift = _lift_direction(solver, along, flat)
    depth = float((high - low)[flat]) if flat is not None else 0.0
    plan_view = surface.frontal_area(lift)
    # A plane through the middle leaves half of the body in the region.
    halved = str(solver.get_property("symmetry")).startswith("Through")
    mirror = AXIS_DIRECTIONS[str(solver.get_property("symmetry_side")).upper()] if halved else None
    chosen = str(solver.get_property("reference_area_by"))
    area = {"Frontal area": frontal, "Planform area": plan_view}.get(
        chosen, 1e-6 * float(solver.get_property("reference_area")))
    box = np.where(np.arange(3) == flat, plan.cell, outer_high - outer_low)
    volume = float(np.prod(box))
    cubes = float(np.prod(plan.block()[2])) * plan.cell ** 3  # as if none of them were stretched
    wetted = surface.area() if flat is None else (
        surface.area() - float(np.abs(surface.area_vectors()[:, flat]).sum())) * plan.cell / depth
    across = float(np.prod(np.where(np.arange(3) == main, 1.0, box)))
    blocked = frontal * (0.5 if halved else 1.0) * (plan.cell / depth if flat is not None else 1.0) / across
    centre = 0.5 * (low + high)
    setup = FlowSetup(surface, plan, boundaries, fluid, speed, travelled or length, friction, height,
                      (cubes, wetted), volume, {
                          "stream": along.tolist(), "lift": lift.tolist(), "area": area, "area_by": chosen,
                          "frontal_area": frontal, "blockage": blocked, "speed": speed, "centre": centre.tolist(),
                          "depth": depth, "mirror": list(mirror) if halved else None}, outer_low, outer_high)
    if blocked > 0.05:
        setup.notes.append(f"The body blocks {100 * blocked:.1f} % of the region. Above 5 % the sides disturb the "
                           "flow; make the region wider.")
    return setup


def _around(low, high, along, main, rooms, flat):
    """Corners of a box with *rooms* upstream, downstream and beside the body."""
    ahead, behind, beside = rooms
    outer_low, outer_high = low.copy(), high.copy()
    for axis in range(3):
        if axis == flat:
            continue
        if axis == main:
            before, after = (ahead, behind) if along[axis] > 0 else (behind, ahead)
        else:
            before = after = beside
        outer_low[axis] -= before
        outer_high[axis] += after
    return outer_low, outer_high


def _stream_box(solver, low, high, along, main, rooms, flat):
    """Corners of the flow region around the body, and which sides are a ground or a symmetry plane."""
    outer_low, outer_high = _around(low, high, along, main, rooms, flat)
    sides: dict[str, str] = {}
    for name in ("ground", "symmetry"):
        kind, side = str(solver.get_property(name)), str(solver.get_property(f"{name}_side")).lower()
        if kind == "None":
            continue
        axis = "xyz".index(side[1])
        if axis == main or axis == flat:
            raise StudyError(f"The {name} must lie beside the freestream, not across it.")
        if side in sides:
            raise StudyError("Ground and symmetry plane are on the same side.")
        gap = float(solver.get_property("ground_clearance")) * MM if name == "ground" else 0.0
        middle = kind.startswith("Through")
        if side[0] == "-":
            outer_low[axis] = 0.5 * (low + high)[axis] if middle else low[axis] - gap
        else:
            outer_high[axis] = 0.5 * (low + high)[axis] if middle else high[axis] + gap
        sides[side] = kind if name == "ground" else "Symmetry"
    return outer_low, outer_high, sides


def _stream_boundaries(solver, plan, sides, boundaries, along, main, speed, fluid) -> dict[str, str]:
    """Conditions on the sides of the box: the stream enters, leaves, or slides along."""
    intensity = 0.01 * float(solver.get_property("stream_intensity"))
    ratio = float(solver.get_property("stream_viscosity_ratio"))
    k = max(1.5 * (intensity * speed) ** 2, 1e-12)
    length = ratio * fluid.nu / (0.09 ** 0.25 * math.sqrt(k))
    kelvin = solver.kelvin()
    common = {"kelvin": kelvin, "intensity": intensity, "eddy_length": length, "outer": True}
    names: dict[str, str] = {}
    made: dict[str, physics.Boundary] = {}
    for side in SIDES:
        axis, sign = "xyz".index(side[1]), 1.0 if side[0] == "+" else -1.0
        if axis == plan.flat_axis:
            continue
        kind = sides.get(side)
        through = sign * along[axis]
        vector = tuple(float(part) for part in speed * along)
        if kind == "Symmetry":
            boundary = physics.Boundary("Symmetry plane", "symmetry_plane", "symmetry", outer=True)
        elif kind == "Moving with the freestream":
            boundary = physics.Boundary("Ground", "ground", "wall", motion="moving", vector=vector, outer=True)
        elif kind == "Stationary":
            boundary = physics.Boundary("Ground", "ground", "wall", outer=True)
        elif through < -1e-6:
            boundary = physics.Boundary("Freestream inlet", "stream_in", "inlet", by="vector", vector=vector, speed=speed, **common)
        elif through > 1e-6:
            boundary = physics.Boundary("Freestream outlet", "stream_out", "outlet", by="pressure", **common)
        else:
            boundary = physics.Boundary("Far field", "far_sides", "wall", motion="slip", outer=True)
        names[side] = boundary.patch
        made.setdefault(boundary.patch, boundary)
        if boundary.kind != "wall":
            plan.patch_kinds[boundary.patch] = "symmetry" if boundary.kind == "symmetry" else "patch"
        else:
            plan.patch_kinds[boundary.patch] = "wall" if boundary.motion != "slip" else "patch"
    boundaries.extend(made.values())
    return names


def _lift_direction(solver, along, flat) -> np.ndarray:
    if flat is not None:
        up = np.cross(np.eye(3)[flat], along)
        return up / np.linalg.norm(up)
    side = str(solver.get_property("ground_side")) if solver.get_property("ground") != "None" else "-Z"
    up = -np.asarray(AXIS_DIRECTIONS[side.upper()])
    if abs(float(up @ along)) > 0.9:
        up = np.array([0.0, 1.0, 0.0])
    up = up - (up @ along) * along
    return up / np.linalg.norm(up)


def _refine_around(plan, low, high, length, along, main, wake, flat, across, count) -> None:
    """Cells that grow with the distance from the body, and finer ones in its wake.

    A blunt body in two-dimensional flow is *across* high, and right behind it *count* cells cover that height.
    """
    level = plan.wall_level
    for step, distance in ((1, 0.04), (2, 0.12), (3, 0.35), *(((4, 1.0),) if flat is None else ())):
        if level - step > 0:
            plan.shells.append((distance * length, level - step))
    if not wake or level < 3:
        return
    size = high - low
    for reach, room, step, share in ((1.0, 0.15, 2, 1.0), (3.0, 0.3, 3, 2.0)):
        if across > 0.0:
            step = min(step, int(math.log2(max(share * across / count / plan.wall_cell, 1.0))))
        if level - step <= 0:
            continue
        beside = max(room * length, 0.45 * (1.0 + share) * across - 0.3 * across)
        box_low, box_high = low - beside, high + beside
        shift = reach * length * along
        box_low, box_high = np.minimum(box_low, box_low + shift), np.maximum(box_high, box_high + shift)
        if along[main] > 0:
            box_low[main] = low[main] + 0.3 * size[main]
        else:
            box_high[main] = high[main] - 0.3 * size[main]
        if flat is not None:
            box_low[flat], box_high[flat] = low[flat] - length, high[flat] + length
        plan.boxes.append((box_low, box_high, level - step))


# -- mesh at the walls ---------------------------------------------------------------------
def _friction_velocity(speed: float, length: float, fluid: Fluid, *, inside: bool) -> float:
    reynolds = speed * length / fluid.nu
    if inside:
        friction = 16.0 / max(reynolds, 1.0) if reynolds < 2300.0 else 0.0791 / reynolds ** 0.25
    else:
        friction = skin_friction(reynolds)
    return speed * math.sqrt(0.5 * friction)


def _add_layers(solver, plan: MeshPlan, boundaries, friction: float, fluid: Fluid, *, room: float,
                thickness: float = math.inf) -> float:
    """Layers on all walls with friction. Returns the height of the cells at the wall.

    They get no thicker than *room* together; *thickness* is that of the boundary layer.
    """
    for item in boundaries:
        if item.patch not in plan.patch_kinds:
            plan.patch_kinds[item.patch] = {"wall": "wall", "symmetry": "symmetry"}.get(item.kind, "patch")
    growth = float(solver.get_property("layer_growth"))
    if not solver.get_property("wall_layers"):
        return plan.wall_cell
    first = solver.first_layer(friction, fluid, plan.wall_cell, thickness)
    layers = layers_for(first, growth, plan.wall_cell, room)
    if layers is None:
        return plan.wall_cell
    for item in boundaries:
        if item.kind == "wall" and item.motion != "slip":
            plan.layers[item.patch] = layers
    return layers.first


def _set_outer_faces(plan: MeshPlan, flat: int | None, names: dict[str, str] | None) -> None:
    plan.outer = dict(names or {})
    if flat is not None:
        plan.outer.update({f"-{'xyz'[flat]}": FRONT_BACK[0], f"+{'xyz'[flat]}": FRONT_BACK[1]})


def _add_local_sizes(study: Study, cache: GeometryCache, setup: FlowSetup) -> None:
    """Smaller cells where the walls have a small radius, and the face sizes of the user."""
    if study.solver.get_property("refine_curved"):
        _refine_curved(study, setup)
    if not study.mesh_controls:
        return
    if study.part().geometry.is_mesh_source():
        raise StudyError("Local cell sizes need CAD faces.")
    shape = _solid(cache.shape(study.part()))
    every = shape.Faces()
    for faces, size in cache.face_sizes(shape, study.mesh_controls):
        rows = [row for row, other in enumerate(every) if any(other.isSame(face) for face in faces)]
        _refine(setup, np.isin(setup.surface.faces, rows), size * MM)


def _refine_curved(study: Study, setup: FlowSetup) -> None:
    """Enough cells around every bend of the walls, however small it is beside the rest of the part."""
    around = _CELLS_AROUND.get(str(study.solver.get_property("fineness")), _CELLS_AROUND["Medium"])
    size = setup.plan.wall_cell
    wanted = np.log2(np.maximum(size * around * setup.surface.curvature() / (2.0 * math.pi), 1e-9))
    halvings = np.clip(np.ceil(wanted - 0.1), 0, _MOST_HALVINGS)
    walls = np.zeros(len(halvings), bool)
    for item in setup.boundaries:
        if item.kind == "wall" and item.motion != "slip" and item.patch in setup.surface.patches:
            walls[setup.surface.patches[item.patch]] = True
    for count in range(1, _MOST_HALVINGS + 1):
        _refine(setup, walls & (halvings == count), size / 2 ** count)


def _refine(setup: FlowSetup, chosen: np.ndarray, size: float) -> None:
    """Cells of *size* in m, or a little smaller, near these triangles."""
    triangles = np.flatnonzero(chosen)
    if triangles.size:
        level = max(math.ceil(math.log2(max(setup.plan.cell / size, 1e-9)) - 1e-9), 0)
        piece = FlowSurface(setup.surface.points, setup.surface.triangles[triangles], {
            "local": np.arange(triangles.size)})
        setup.plan.local.append((piece, 3.0 * size, min(level, 9)))


def _inside_point(setup: FlowSetup, outside: bool) -> None:
    plan, finest = setup.plan, setup.plan.wall_cell
    if outside:  # a corner of the box, which no body reaches
        low, high, _counts = plan.block()
        corner = low + np.array([0.137, 0.213, 0.171]) * plan.cell
        if plan.flat_axis is not None:
            corner[plan.flat_axis] = 0.5 * (low + high)[plan.flat_axis] + 0.037 * finest
        plan.inside = corner
        return
    plan.inside = setup.surface.inside_point(0.3 * finest)
    if plan.flat_axis is not None:
        plan.inside[plan.flat_axis] = 0.5 * (plan.low + plan.high)[plan.flat_axis] + 0.037 * finest
