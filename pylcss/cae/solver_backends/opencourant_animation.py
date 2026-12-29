# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Read the animation (A files) of an OpenCourant run on the mesh of the study.

Every output time has its own big-endian file, ``<job>A001`` onwards. It holds the nodes and
shells, then the solids, then the beams and springs, each with their connectivity and fields.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.mesh import element_shell_thickness, is_shell_mesh, spread_quad_cell_values
from pylcss.process_utils import windows_io_path

Frame: TypeAlias = dict[str, Any]
Array: TypeAlias = NDArray[Any]
_MAGIC = 0x542C
# tonne/(mm ms²) in MPa
_STRESS_TO_MPA = 1.0e6


class _AnimationFile:
    """Nodes, shells and solids of one output time, with the names that the Engine gives the fields."""

    def __init__(self, path: Path) -> None:
        self._data = windows_io_path(path).read_bytes()
        self._position = 0
        self._path = path
        if self._integers(1)[0] != _MAGIC:
            raise SolverBackendError(f"{path.name} is not an animation file of OpenCourant.")
        self.time = float(self._floats(1)[0])
        self._names(3, 81)
        has_mass, _, has_solids, _, has_parts, *_ = self._integers(10).tolist()

        nodes, shells, parts, node_fields, shell_fields, vectors, tensors, axes = self._integers(8).tolist()
        self._skip(12 * axes + 12 * nodes)
        self.shells = self._integers(4 * shells).reshape(-1, 4)
        self.shell_active = self._take("u1", shells) > 0
        self._skip((4 + 50) * parts + 6 * nodes)
        names = self._names(node_fields + shell_fields, 81)
        self.node_fields = dict(zip(names, self._floats(node_fields * nodes).reshape(node_fields, nodes)))
        self.shell_fields = dict(zip(names[node_fields:], self._floats(shell_fields * shells).reshape(shell_fields, shells)))
        self.vectors = dict(zip(self._names(vectors, 81), self._floats(3 * vectors * nodes).reshape(vectors, nodes, 3)))
        self.shell_tensors = dict(
            zip(self._names(tensors, 81), self._floats(3 * tensors * shells).reshape(tensors, shells, 3)))
        self._skip(4 * (shells + nodes) if has_mass else 0)
        self.node_ids = self._integers(nodes)
        self.shell_ids = self._integers(shells)
        self._skip(12 * parts if has_parts else 0)

        solids, parts, fields, tensors = self._integers(4).tolist() if has_solids else (0, 0, 0, 0)
        self.solids = self._integers(8 * solids).reshape(-1, 8)
        self.solid_active = self._take("u1", solids) > 0
        self._skip((4 + 50) * parts)
        self.solid_fields = dict(zip(self._names(fields, 81), self._floats(fields * solids).reshape(fields, solids)))
        self._names(tensors, 81)
        self._skip(24 * tensors * solids + (4 * solids if has_mass else 0))
        self.solid_ids = self._integers(solids)

    def _take(self, kind: str, count: int) -> Array:
        size = np.dtype(kind).itemsize * count
        if self._position + size > len(self._data):
            raise SolverBackendError(f"The animation file {self._path.name} is incomplete.")
        values = np.frombuffer(self._data, kind, count, self._position)
        self._position += size
        return values

    def _skip(self, size: int) -> None:
        self._position += size

    def _integers(self, count: int) -> Array:
        return self._take(">i4", count)

    def _floats(self, count: int) -> Array:
        return self._take(">f4", count)

    def _names(self, count: int, width: int) -> list[str]:
        return [bytes(name).split(b"\0")[0].decode("latin-1").strip() for name in self._take(f"S{width}", count)]


def animation_files(work_dir: str | Path, job_name: str) -> list[Path]:
    """The animation files of a run in the order of their time; the number has three or more digits."""
    pattern = re.compile(re.escape(job_name) + r"A(\d{3,})")
    found = [(int(match[1]), Path(work_dir) / path.name) for path in windows_io_path(Path(work_dir)).iterdir()
             if (match := pattern.fullmatch(path.name))]
    return [path for _, path in sorted(found)]


def nominal_thickness(mesh: Any) -> Array | None:
    """Section thickness of each display triangle; None for solids."""
    return element_shell_thickness(mesh, np.asarray(mesh.t, dtype=int)[0]) if is_shell_mesh(mesh) else None


def _shell_stress(file: _AnimationFile) -> Array:
    """Largest von Mises stress of the middle layer and the two surfaces."""
    stress = file.shell_fields["Von Mises"]
    for name in ("Stress (upper)", "Stress (lower)"):
        if name in file.shell_tensors:
            xx, yy, xy = file.shell_tensors[name].astype(float).T
            stress = np.maximum(stress, np.sqrt(xx**2 - xx * yy + yy**2 + 3.0 * xy**2))
    return stress


def _shell_plastic_strain(file: _AnimationFile) -> Array:
    """Largest plastic strain of the middle layer and the two surfaces."""
    return np.max([values for name, values in file.shell_fields.items() if name.startswith("Plastic Strain")], axis=0)


class _MeshFields:
    """Bring the fields of an animation file, which has its own order, to the mesh of the study."""

    def __init__(self, mesh: Any, file: _AnimationFile) -> None:
        self._mesh = mesh
        self.points = int(np.asarray(mesh.p).shape[1])
        cells = int(np.asarray(mesh.t).shape[1])
        shell = is_shell_mesh(mesh)
        element_ids, corners = (file.shell_ids, file.shells) if shell else (file.solid_ids, file.solids)
        # Id 0 belongs to the drawn rigid wall, a higher node id to its reference node.
        self._nodes = np.flatnonzero((file.node_ids >= 1) & (file.node_ids <= self.points))
        self._node_rows = file.node_ids[self._nodes] - 1
        self._elements = np.flatnonzero((element_ids >= 1) & (element_ids <= cells))
        self._element_rows = element_ids[self._elements] - 1
        self._cells = cells
        nodes = file.node_ids[corners[self._elements]].astype(int) - 1
        # A triangle repeats a corner of the quadrilateral and a tetrahedron the corners of the brick.
        nodes.sort(axis=1)
        first = np.ones(nodes.shape, dtype=bool)
        first[:, 1:] = nodes[:, 1:] != nodes[:, :-1]
        self._owner, column = np.nonzero(first)
        self._corner = nodes[self._owner, column]

    def node_values(self, values: Array) -> Array:
        result = np.zeros((self.points, *values.shape[1:]), dtype=np.float32)
        result[self._node_rows] = values[self._nodes]
        return result

    def cell_values(self, values: Array) -> Array:
        result = np.zeros(self._cells, dtype=np.float32)
        result[self._element_rows] = values[self._elements]
        # A four-node shell carries the id of its first display triangle.
        return spread_quad_cell_values(self._mesh, result)

    def mean_at_nodes(self, values: Array, active: Array) -> Array:
        """Mean over the elements around each node that are not deleted."""
        weight = active[self._elements][self._owner].astype(float)
        total = np.bincount(self._corner, values[self._elements][self._owner] * weight, self.points)
        count = np.bincount(self._corner, weight, self.points)
        return np.divide(total, count, out=np.zeros(self.points), where=count > 0).astype(np.float32)

    def maximum_at_nodes(self, values: Array) -> Array:
        result = np.zeros(self.points, dtype=np.float32)
        np.maximum.at(result, self._corner, values[self._elements][self._owner].astype(np.float32))
        return result


def _wall_reference(file: _AnimationFile, points: int) -> dict[str, Any] | None:
    """Motion of the reference node of the rigid wall, which has the highest node id."""
    last = int(np.argmax(file.node_ids))
    if file.node_ids[last] <= points:
        return None
    return {"node_id": int(file.node_ids[last]),
            **{name.lower(): file.vectors[name][last].astype(float).tolist()
               for name in ("Displacement", "Velocity")}}


def _frame(mesh: Any, file: _AnimationFile) -> Frame:
    fields = _MeshFields(mesh, file)
    if is_shell_mesh(mesh):
        element, active = file.shell_fields, file.shell_active
        stress, strain = _shell_stress(file), _shell_plastic_strain(file)
    else:
        element, active = file.solid_fields, file.solid_active
        stress, strain = element["Von Mises"], element["Plastic Strain"]
    stress = stress * _STRESS_TO_MPA
    failed = (~active).astype(np.float32)
    frame: Frame = {
        "time": file.time,
        "displacement": fields.node_values(file.vectors["Displacement"]).reshape(-1),
        "velocity": fields.node_values(file.vectors["Velocity"]),
        "stress_vm": fields.mean_at_nodes(stress, active),
        "stress_vm_cell": fields.cell_values(stress),
        "eps_p": fields.maximum_at_nodes(strain),
        "eps_p_cell": fields.cell_values(strain),
        "failed": fields.maximum_at_nodes(failed),
        "failed_cell": fields.cell_values(failed),
        "rigid_wall_reference": _wall_reference(file, fields.points),
    }
    nominal = nominal_thickness(mesh)
    if nominal is not None:
        thickness = element["Thickness"]
        frame["shell_thickness_cell"] = fields.cell_values(thickness)
        original = np.zeros(len(thickness))
        original[fields._elements] = nominal[fields._element_rows]
        thinning = 100.0 * (1.0 - np.divide(thickness, original, out=np.ones(len(thickness)), where=original > 0.0))
        frame["thinning"] = fields.mean_at_nodes(thinning, active)
    # Mass that mass scaling adds to a node, as a ratio of its own mass.
    if "Mass Change" in file.node_fields:
        frame["added_mass_ratio"] = fields.node_values(file.node_fields["Mass Change"])
    broken = [name for name, values in frame.items() if isinstance(values, np.ndarray) and not np.isfinite(values).all()]
    if broken:
        raise SolverBackendError(
            f"The solution diverged: the animation has no finite values at {file.time:g} ms. "
            "Lower the time-step safety factor, or check the mesh and contacts.")
    return frame


def read_animation(work_dir: str | Path, job_name: str, mesh: Any) -> list[Frame]:
    """One dictionary of fields per output time, on the nodes and elements of *mesh*. Stresses in MPa."""
    files = animation_files(work_dir, job_name)
    if not files:
        raise SolverBackendError(f"OpenCourant wrote no animation files. Solver files: {work_dir}")
    try:
        return [_frame(mesh, _AnimationFile(path)) for path in files]
    except KeyError as exc:
        raise SolverBackendError(f"The OpenCourant animation has no field {exc}.") from exc
