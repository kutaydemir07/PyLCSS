# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX beams and trusses: elements, section cards, moments, and stresses from the section forces.

CalculiX (2.23) expands a beam into 20-node bricks and a truss into an 8-node
one. The section forces of the bricks are right, but their nodal stresses are
not those of a beam: a load or support at one node squeezes its brick, which
adds stresses across the beam and uneven ones along it. So a beam is solved as
the rectangle with its stiffness, and its stresses are computed from the
section forces.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.beam_sections import BeamSection
from pylcss.cae.solver_backends.calculix_materials import emit_orientation_card
from pylcss.cae.solver_backends.mesh import id_lines

# CalculiX (gen3dnor.f) gives beams that meet at a node one section if their directions differ by
# less than 20 degrees. Otherwise the node becomes a rigid knot.
_ONE_SECTION = 0.939693

# Corners -y-z, +y-z, +y+z, -y+z of the brick at the first end, the middle and the second end.
_BEAM_CORNERS = np.array([(3, 7, 4, 0), (10, 14, 12, 8), (2, 6, 5, 1)])
_TRUSS_CORNERS = np.array([(0, 3, 7, 4), (1, 2, 6, 5)])


def beam_cells(mesh: Any, points: np.ndarray, beam_section: dict[str, Any]) -> tuple[str, np.ndarray]:
    """CalculiX type and connectivity, from end to end, of the beams or trusses of *mesh*."""
    cells = np.asarray(mesh.t, dtype=int).T
    if cells.shape[1] == 3:
        cells = cells[:, [0, 2, 1]]  # Gmsh writes both ends before the middle node.
    if beam_section["truss"]:
        return "T3D2", cells
    check_beam_direction(points, cells, beam_section["direction"])
    return "B32R", cells


def check_beam_direction(points: np.ndarray, cells: np.ndarray, direction: tuple[float, ...]) -> None:
    """Refuse a section direction along a beam element, whose cells run from end to end."""
    tangent = points[cells[:, -1]] - points[cells[:, 0]]
    across = np.linalg.norm(np.cross(tangent, np.asarray(direction, dtype=float)), axis=1)
    if np.any(across <= 1e-8 * np.linalg.norm(tangent, axis=1)):
        raise SolverBackendError("The beam section direction is parallel to an element. Choose a transverse axis.")


def beam_nodal_volume(points: np.ndarray, cells: np.ndarray, area: float) -> np.ndarray:
    """Volume of the beam or truss that belongs to each node."""
    lengths = np.linalg.norm(points[cells[:, -1]] - points[cells[:, 0]], axis=1)
    shares = [0.5, 0.5] if cells.shape[1] == 2 else [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0]
    total = np.zeros(len(points))
    np.add.at(total, cells, np.outer(lengths * area, shares))
    return total


def is_elastic_beam(material: dict[str, Any]) -> bool:
    """Whether a beam can be computed with :attr:`BeamSection.equivalent_rectangle`."""
    return (
        str(material.get("elasticity_model") or "Isotropic") == "Isotropic"
        and not material.get("plastic")
        and not material.get("orientation")
    )


def beam_fill(material: dict[str, Any], beam_section: dict[str, Any]) -> float:
    """Area of the section over that of the one CalculiX computes."""
    if beam_section["truss"] or not is_elastic_beam(material):
        return 1.0
    return BeamSection.from_payload(beam_section).equivalent_rectangle[2]


def beam_material(material: dict[str, Any], beam_section: dict[str, Any]) -> dict[str, Any]:
    """The material to write for a beam: that of its equivalent rectangle.

    Its Poisson's ratio is 0. The section of a beam contracts freely, but a
    support or a joint keeps the brick from it, which would stiffen the
    elements there.
    """
    if beam_section["truss"] or not is_elastic_beam(material):
        return material
    section, fill = BeamSection.from_payload(beam_section), beam_fill(material, beam_section)
    rows = []
    for row in material.get("elastic_table") or [(material["E"], material["nu"])]:
        modulus, poisson, *temperature = (float(value) for value in row)
        modulus *= fill
        shear = modulus / (2.0 * (1.0 + poisson))
        along = shear * section.shear_reduction
        rows.append([modulus] * 3 + [0.0] * 3 + [along, along, shear, *temperature])
    written = {**material, "elasticity_model": "Engineering Constants", "elastic_table": rows}
    for name in ("rho", "density", "thermal_conductivity"):
        if material.get(name) is not None:
            written[name] = (np.asarray(material[name], dtype=float) * fill).tolist()
    if material.get("conductivity_table"):
        # The temperature of a row stays.
        written["conductivity_table"] = [[value * fill for value in row[:-1]] + [row[-1]] if len(row) > 1 else
                                         [row[0] * fill] for row in material["conductivity_table"]]
    return written


def beam_section_cards(
    points: np.ndarray, cells: np.ndarray, material: dict[str, Any], beam_section: dict[str, Any],
    *, elset: str, material_name: str, first_element: int,
) -> list[str]:
    """Section cards of one beam or truss part; *material* is the one :func:`beam_material` was given."""
    section = BeamSection.from_payload(beam_section)
    own_axes = f", ORIENTATION=OR_{material_name}" if material.get("orientation") else ""
    if beam_section["truss"]:
        return [f"*SOLID SECTION, ELSET={elset}, MATERIAL={material_name}{own_axes}", f"{section.area:.12g}"]

    def cards(target: str, name: str, sizes: list[float], orientation: str) -> list[str]:
        return [
            f"*BEAM SECTION, ELSET={target}, MATERIAL={material_name}, SECTION={name}{orientation}",
            ", ".join(f"{size:.12g}" for size in sizes),
            ", ".join(f"{part:.12g}" for part in beam_section["direction"]),
        ]

    if not is_elastic_beam(material):
        return cards(elset, *section.solver_sizes, own_axes)

    # The shear moduli belong to the beam axis, so each direction gets an orientation of its own.
    along = points[cells[:, -1]] - points[cells[:, 0]]
    along /= np.linalg.norm(along, axis=1)[:, None]
    directions, member = np.unique(np.round(along, 6) + 0.0, axis=0, return_inverse=True)
    lines: list[str] = []
    for number, direction in enumerate(directions, start=1):
        name = f"AXIS_{elset}_{number}"
        lines.extend(emit_orientation_card({"axis_a": direction, "axis_b": beam_section["direction"]}, name))
        target = elset
        if len(directions) > 1:
            target = f"{elset}_DIR{number}"
            lines.append(f"*ELSET, ELSET={target}")
            lines.extend(id_lines(np.flatnonzero(member.reshape(-1) == number - 1) + first_element))
        lines.extend(cards(target, "RECT", list(section.equivalent_rectangle[:2]), f", ORIENTATION={name}"))
    return lines


class BeamMoments:
    """The moments to write at the nodes of a beam so that CalculiX applies those wanted.

    CalculiX (usermpc.f, MEANROT) turns a moment about a global axis into
    forces on the four corners of the section, each across its own distance
    from that axis. If the axis is not one of the section, these forces also
    have a moment about the other axes: 21 % of the given one at a 10 x 8
    section 34 degrees off. The moments of all three axes are therefore
    chosen together. A knot takes a moment as it is.
    """

    def __init__(self, points: np.ndarray, cells: np.ndarray, beam_section: dict[str, Any], *,
                 elastic: bool, knots: bool) -> None:
        self._points, self._cells = points, cells
        self._direction = np.asarray(beam_section["direction"], dtype=float)
        section = BeamSection.from_payload(beam_section)
        width, height = section.equivalent_rectangle[:2]
        if not elastic:
            width, height = [2.0 * section.radius] * 2 if section.is_round else (section.width, section.height)
        self._corners = 0.5 * np.array([(-width, -height), (width, -height), (width, height), (-width, height)])
        self._knots = knots

    def _frame(self, node: int) -> np.ndarray | None:
        """Directions y and z of the section at a node, or None at a knot."""
        elements, places = np.nonzero(self._cells == node)
        ends = self._points[self._cells[elements]]
        xi = np.array([-1.0, 0.0, 1.0])[places][:, None]
        tangents = (xi - 0.5) * ends[:, 0] - 2.0 * xi * ends[:, 1] + (xi + 0.5) * ends[:, 2]
        tangents /= np.linalg.norm(tangents, axis=1)[:, None]
        heights = np.cross(tangents, self._direction)
        heights /= np.linalg.norm(heights, axis=1)[:, None]
        if np.any(tangents @ tangents[0] <= _ONE_SECTION) or np.any(heights @ heights[0] <= _ONE_SECTION):
            return None
        tangent = tangents.sum(axis=0) / np.linalg.norm(tangents.sum(axis=0))
        height = heights.sum(axis=0)
        height -= (height @ tangent) * tangent
        height /= np.linalg.norm(height)
        return np.stack((np.cross(height, tangent), height))

    def _transfer(self, node: int) -> np.ndarray | None:
        """Moment vector CalculiX applies per unit moment about each global axis, as columns."""
        frame = None if self._knots else self._frame(node)
        if frame is None:
            return None
        arms = self._corners @ frame
        square = np.sum(arms**2, axis=1)
        turned = square[:, None, None] * np.eye(3) - arms[:, :, None] * arms[:, None, :]
        return np.mean(turned / (square[:, None] - arms**2)[:, None, :], axis=0)

    def written_moment(self, node: int, moment: np.ndarray) -> np.ndarray:
        """The three moments to write at zero-based *node* for the wanted *moment*."""
        transfer = self._transfer(node)
        return moment if transfer is None else np.linalg.solve(transfer, moment)

    def written_rotation(self, node: int, rotation: np.ndarray) -> np.ndarray:
        """The three rotations to write at *node* so that the section turns by *rotation*."""
        transfer = self._transfer(node)
        return rotation if transfer is None else rotation @ transfer


def check_truss_is_stiff(points: np.ndarray, cells: np.ndarray, held: set[tuple[int, int]]) -> None:
    """Refuse a truss whose joints can move without straining a member.

    *held* are the zero-based ``(node, direction)`` of the supports. CalculiX
    solves such a mechanism without an error and returns arbitrary
    displacements in the free direction.
    """
    ends = cells[:, [0, -1]]
    vectors = points[ends[:, 1]] - points[ends[:, 0]]
    units = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    members = np.arange(len(cells))[:, None]
    stretch = np.zeros((len(cells), len(points), 3))
    stretch[members, ends[:, :1]] = -units[:, None]
    stretch[members, ends[:, 1:]] = units[:, None]
    free = np.array([[(node, axis) not in held for axis in range(3)] for node in range(len(points))])
    active = stretch[:, free]
    if not active.shape[1]:
        return
    values, shapes = np.linalg.eigh(active.T @ active)
    if values[0] > 1e-9 * values[-1]:
        return
    motion = np.zeros((len(points), 3))
    motion[free] = shapes[:, 0]
    joint, axis = np.unravel_index(np.argmax(np.abs(motion)), motion.shape)
    where = ", ".join(f"{value:g}" for value in points[joint])
    raise SolverBackendError(
        f"The truss is a mechanism: the joint at ({where}) mm can move along {'XYZ'[axis]} without "
        "straining a member. Hold this direction with a Displacement support (a flat truss needs one "
        "across its plane at every joint), add a member, or use beam elements, which carry bending."
    )


class BeamResults:
    """Shape, section forces and stresses of the beams or trusses of one part.

    *bricks* are the expanded elements of the part in the FRD file, and
    *nodes* their undeformed coordinates. The bricks are rectangles; the part
    is shown with its true section. Every element has points of its own,
    because the section forces jump where a load acts.
    """

    def __init__(self, nodes: np.ndarray, bricks: np.ndarray, beam_section: dict[str, Any]) -> None:
        from scipy.sparse import csr_matrix

        self.section = section = BeamSection.from_payload(beam_section)
        order = _BEAM_CORNERS if bricks.shape[1] == 20 else _TRUSS_CORNERS
        self._corners = bricks[:, order]  # (elements, stations, 4)
        corners = nodes[self._corners]
        across = corners[..., 1, :] - corners[..., 0, :] + corners[..., 2, :] - corners[..., 3, :]
        up = corners[..., 3, :] - corners[..., 0, :] + corners[..., 2, :] - corners[..., 1, :]
        self._size = np.stack((np.linalg.norm(across, axis=-1), np.linalg.norm(up, axis=-1)), axis=-1) / 2.0
        across = across / np.linalg.norm(across, axis=-1)[..., None]
        up = up - np.sum(up * across, axis=-1)[..., None] * across
        up /= np.linalg.norm(up, axis=-1)[..., None]
        self.frames = np.stack((np.cross(across, up), across, up), axis=-2)  # Rows: along, y, z.

        elements, stations = self._corners.shape[:2]
        points = section.points
        centres = corners.mean(axis=2)
        self.points = (centres[:, :, None] + np.einsum("pa,esac->espc", points, self.frames[:, :, 1:])).reshape(-1, 3)
        # A plane section: every field at a point follows from the four corners.
        sides = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=float)
        weights = 0.25 * (1.0 + 2.0 * np.einsum("pa,esa,ca->espc", points, 1.0 / self._size, sides))
        rows = np.repeat(np.arange(len(self.points)), 4)
        columns = np.repeat(self._corners[:, :, None], len(points), axis=2)
        self._spread = csr_matrix((weights.ravel(), (rows, columns.ravel())), shape=(len(self.points), len(nodes)))
        self._share = self._shared_ends()

        starts = (np.arange(elements)[:, None] * stations + np.arange(stations - 1)).ravel() * len(points)
        near = starts[:, None, None] + section.facets
        cells = np.concatenate((near, near + len(points)), axis=2).reshape(-1, 2 * section.facets.shape[1])
        self.cells = ("wedge" if section.facets.shape[1] == 3 else "hexahedron", cells)

    def _shared_ends(self) -> tuple[Any, np.ndarray, np.ndarray] | None:
        """What :meth:`_element_ends` needs to undo the averaging between elements."""
        from scipy.sparse import coo_matrix, identity
        from scipy.sparse.linalg import splu

        if self._corners.shape[1] == 2:
            return None  # Trusses share no nodes.
        count = len(self._corners)
        faces, member = np.unique(self._corners[:, [0, 2], 0].T.ravel(), return_inverse=True)
        sharers = np.bincount(member)
        if sharers.max() == 1:
            return None
        elements = np.tile(np.arange(count), 2)
        sign = np.repeat([-1.0, 1.0], count)
        ends = coo_matrix((sign / sharers[member], (member, elements)), shape=(len(faces), count)).tocsr()
        return splu((ends.T @ ends + 1e-12 * identity(count)).tocsc()), ends, member

    def _element_ends(self, tensor: np.ndarray) -> np.ndarray:
        """``(elements, stations, 4, 6)`` of a nodal tensor, as it was in each element.

        CalculiX averages the stresses of the elements at a node. Within an
        element they vary linearly between both ends, and the middle belongs
        to one element only, so the change along each element follows from the
        averages.
        """
        values = tensor[self._corners]
        if self._share is None:
            return values
        solve, ends, member = self._share
        count = len(values)
        averages = np.zeros((ends.shape[0], 24))
        averages[member] = values[:, [0, 2]].swapaxes(0, 1).reshape(-1, 24)
        middle = values[:, 1].reshape(count, 24)
        change = solve.solve(ends.T @ (averages - abs(ends) @ middle)).reshape(count, 4, 6)
        return np.stack((values[:, 1] - change, values[:, 1], values[:, 1] + change), axis=1)

    def _plane(self, tensor: np.ndarray) -> np.ndarray:
        """``(elements, stations, 3, 3)``: mean, slope in y and slope in z of the traction x, y, z."""
        corners = self._element_ends(tensor)
        full = corners[..., [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(*corners.shape[:-1], 3, 3)
        traction = np.einsum("escij,esj,esai->esca", full, self.frames[:, :, 0], self.frames)
        first, second, third, fourth = np.moveaxis(traction, 2, 0)
        mean = 0.25 * (first + second + third + fourth)
        over_y = 0.5 * (second + third - first - fourth) / self._size[..., :1]
        over_z = 0.5 * (third + fourth - first - second) / self._size[..., 1:]
        return np.stack((mean, over_y, over_z), axis=2)

    def section_forces(self, stress: np.ndarray) -> np.ndarray:
        """``(elements, stations, 6)``: N, Vy, Vz, T, My and Mz from a nodal stress field."""
        plane = self._plane(stress)
        width, height = self._size[..., 0], self._size[..., 1]
        area = width * height
        around_y, around_z = area * height**2 / 12.0, area * width**2 / 12.0
        forces = np.empty((*plane.shape[:2], 6))
        forces[..., :3] = area[..., None] * plane[..., 0, :]
        forces[..., 3] = around_z * plane[..., 1, 2] - around_y * plane[..., 2, 1]
        forces[..., 4] = around_y * plane[..., 2, 0]
        forces[..., 5] = -around_z * plane[..., 1, 0]
        if plane.shape[1] == 2:  # A truss only carries the axial force.
            forces[..., 1:] = 0.0
        # The result file has six digits: a section force below them is none.
        reach = np.maximum(width, height)[..., None]
        size = np.abs(stress[self._corners]).max(initial=0.0) * area[..., None]
        noise = 2e-5 * np.concatenate((np.repeat(size, 3, axis=-1), np.repeat(size * reach, 3, axis=-1)), axis=-1)
        forces[..., np.all(np.abs(forces) <= noise, axis=(0, 1))] = 0.0
        return forces

    def stress(self, forces: np.ndarray) -> np.ndarray:
        """Stress tensor (xx, yy, zz, xy, yz, zx) at :attr:`points` under the section forces."""
        local = np.einsum("pcf,esf->espc", self.section.unit_stress, forces)
        return self._global(local, np.zeros(local.shape[:-1]))

    def strain(self, forces: np.ndarray, strain: np.ndarray, modulus: float, poisson: float) -> np.ndarray:
        """Total strain tensor at :attr:`points`; the thermal part comes from the nodal *strain*."""
        local = np.einsum("pcf,esf->espc", self.section.unit_stress, forces)
        plane = self._plane(strain)[..., 0]
        points = np.column_stack((np.ones(len(self.section.points)), self.section.points))
        along = np.einsum("esk,pk->esp", plane, points)
        elastic = local[..., 0] / modulus
        shear = local[..., 1:] * (1.0 + poisson) / modulus
        return self._global(np.concatenate((along[..., None], shear), axis=-1), along - (1.0 + poisson) * elastic)

    def _global(self, along: np.ndarray, across: np.ndarray) -> np.ndarray:
        """Global tensor from its xx, xy, xz and the equal values yy = zz of the section axes."""
        axis, side, up = (self.frames[:, :, row][:, :, None] for row in range(3))
        vector = 0.5 * (along[..., :1] - across[..., None]) * axis + along[..., 1:2] * side + along[..., 2:] * up
        tensor = axis[..., :, None] * vector[..., None, :]
        tensor = tensor + np.swapaxes(tensor, -1, -2) + across[..., None, None] * np.eye(3)
        return tensor[..., [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]].reshape(-1, 6)

    def spread(self, field: np.ndarray) -> np.ndarray:
        """Any nodal field at :attr:`points`."""
        return self._spread @ field

    def per_point(self, values: np.ndarray) -> np.ndarray:
        """``(elements, stations, ...)`` values repeated at the points of each section."""
        return np.repeat(values.reshape(-1, *values.shape[2:]), len(self.section.points), axis=0)


__all__ = [
    "BeamMoments",
    "BeamResults",
    "beam_cells",
    "beam_material",
    "beam_nodal_volume",
    "beam_section_cards",
    "check_beam_direction",
    "check_truss_is_stiff",
    "is_elastic_beam",
]
