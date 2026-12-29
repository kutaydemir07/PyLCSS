# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Numerical homogenization of a periodic lattice unit cell.

An FEA that resolves every wall is expensive for a part with many small cells. The homogenized
stiffness replaces the cells by a uniform material. Stresses at the joints and at the part surface
still need an FEA of the cells. For a periodic voxel cell this module solves the six
unit-macroscopic-strain boundary-value problems and assembles the homogenized elasticity tensor

    C^H_ij = 1/|V| * sum_e (u0_i - chi_i)_e^T k_e (u0_j - chi_j)_e

following the standard energy-based formulation (Andreassen & Andreasen,
*How to determine composite material properties using numerical
homogenization*, Comput. Mater. Sci. 83, 2014).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse.linalg as spla

__all__ = [
    "CubicElasticity",
    "OrthotropicElasticity",
    "extract_orthotropic_constants",
    "homogenize_cell",
    "hex8_stiffness_matrix",
    "isotropic_elasticity_matrix",
]

# Void has a small stiffness. With zero the system would be singular if the cell breaks into pieces
# on the grid, which happens at low density.
VOID_STIFFNESS_RATIO = 1e-6

# Relative residual of the cell solves. The constants are energies, so their
# error is about its square.
CELL_SOLVE_TOLERANCE = 1e-6

_GAUSS_POINTS = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))

# Corner ordering of the trilinear hexahedron, as (di, dj, dk) offsets.
_HEX_CORNERS = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ],
    dtype=int,
)

# Natural coordinates of those corners, in the same order.
_HEX_NATURAL = 2.0 * _HEX_CORNERS.astype(float) - 1.0


@dataclass(frozen=True)
class CubicElasticity:
    """Effective constants of a cell with cubic symmetry.

    TPMS and strut families used here are cubic, so the 6x6 tensor collapses
    to three independent constants. ``young_isotropic`` and
    ``poisson_isotropic`` are the Voigt-Reuss-Hill average, used where an
    isotropic law is enough (a gyroid sheet is close to isotropic by design).
    """

    relative_density: float
    c11: float
    c12: float
    c44: float
    young_isotropic: float
    poisson_isotropic: float
    # The full tensor, to measure how far the cell is from cubic symmetry
    tensor: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), dtype=float))

    @property
    def cubic_symmetry_residual(self) -> float:
        """Deviation from cubic symmetry: the Frobenius norm of ``tensor`` minus its best cubic fit,
        divided by the norm of ``tensor``. It is large for a cell that is clipped or poorly
        resolved.
        """
        tensor = np.asarray(self.tensor, dtype=float)
        norm = float(np.linalg.norm(tensor))
        if norm <= 0.0:
            return 0.0
        cubic = np.zeros((6, 6), dtype=float)
        cubic[:3, :3] = self.c12
        for index in range(3):
            cubic[index, index] = self.c11
            cubic[3 + index, 3 + index] = self.c44
        return float(np.linalg.norm(tensor - cubic) / norm)

    def engineering_constants(self) -> "OrthotropicElasticity":
        """Extract full orthotropic engineering constants (Ex, Ey, Ez, G, nu) from the 6x6 tensor."""
        return extract_orthotropic_constants(self.tensor, self.relative_density)


@dataclass(frozen=True)
class OrthotropicElasticity:
    """General orthotropic / anisotropic effective engineering moduli from a 6x6 Voigt tensor."""

    relative_density: float
    ex: float
    ey: float
    ez: float
    gxy: float
    gyz: float
    gzx: float
    nu_xy: float
    nu_yz: float
    nu_zx: float
    universal_anisotropy: float
    tensor: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), dtype=float))
    compliance: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), dtype=float))


def isotropic_elasticity_matrix(young: float, poisson: float) -> np.ndarray:
    """Return the 6x6 isotropic constitutive matrix in Voigt notation."""
    factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    lame = factor * poisson
    shear = young / (2.0 * (1.0 + poisson))
    matrix = np.zeros((6, 6), dtype=float)
    matrix[:3, :3] = lame
    matrix[0, 0] = matrix[1, 1] = matrix[2, 2] = factor * (1.0 - poisson)
    matrix[3, 3] = matrix[4, 4] = matrix[5, 5] = shear
    return matrix


def _shape_derivatives(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Return dN/d(natural) for the eight corners, shape (8, 3)."""
    natural = _HEX_NATURAL
    signs_xi, signs_eta, signs_zeta = natural[:, 0], natural[:, 1], natural[:, 2]
    d_xi = 0.125 * signs_xi * (1.0 + signs_eta * eta) * (1.0 + signs_zeta * zeta)
    d_eta = 0.125 * (1.0 + signs_xi * xi) * signs_eta * (1.0 + signs_zeta * zeta)
    d_zeta = 0.125 * (1.0 + signs_xi * xi) * (1.0 + signs_eta * eta) * signs_zeta
    return np.column_stack([d_xi, d_eta, d_zeta])


def _strain_displacement(derivatives: np.ndarray) -> np.ndarray:
    """Assemble the 6x24 Voigt strain-displacement matrix."""
    b_matrix = np.zeros((6, 24), dtype=float)
    for corner in range(8):
        dx, dy, dz = derivatives[corner]
        column = 3 * corner
        b_matrix[0, column + 0] = dx
        b_matrix[1, column + 1] = dy
        b_matrix[2, column + 2] = dz
        b_matrix[3, column + 0] = dy
        b_matrix[3, column + 1] = dx
        b_matrix[4, column + 1] = dz
        b_matrix[4, column + 2] = dy
        b_matrix[5, column + 0] = dz
        b_matrix[5, column + 2] = dx
    return b_matrix


def hex8_stiffness_matrix(
    young: float = 1.0,
    poisson: float = 0.3,
    size: float = 1.0,
) -> np.ndarray:
    """Return the 24x24 stiffness of a cubic trilinear hexahedron.

    All voxels are the same cube, so it is calculated once.
    """
    constitutive = isotropic_elasticity_matrix(young, poisson)
    # A cube of edge `size` maps from natural coordinates with a constant
    # diagonal Jacobian, so the inverse and determinant are scalars.
    jacobian = 0.5 * float(size)
    det_jacobian = jacobian**3
    stiffness = np.zeros((24, 24), dtype=float)
    for xi in _GAUSS_POINTS:
        for eta in _GAUSS_POINTS:
            for zeta in _GAUSS_POINTS:
                derivatives = _shape_derivatives(xi, eta, zeta) / jacobian
                b_matrix = _strain_displacement(derivatives)
                stiffness += (b_matrix.T @ constitutive @ b_matrix) * det_jacobian
    return stiffness


def _periodic_node_ids(shape: tuple[int, int, int]) -> np.ndarray:
    """Return element connectivity for a fully periodic voxel grid.

    Opposite faces share their nodes, so no constraint equations are needed.
    """
    nx, ny, nz = shape
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    # Element fields elsewhere in the homogenizer use Fortran ordering
    # (x-index fastest), matching the node-number formula below. The coordinates need the same
    # order, which matters for asymmetric cells.
    i, j, k = (
        i.ravel(order="F"),
        j.ravel(order="F"),
        k.ravel(order="F"),
    )
    connectivity = np.empty((i.size, 8), dtype=np.int64)
    for corner, (di, dj, dk) in enumerate(_HEX_CORNERS):
        connectivity[:, corner] = (
            ((i + di) % nx) + ((j + dj) % ny) * nx + ((k + dk) % nz) * nx * ny
        )
    return connectivity


def _unit_strain_displacements(size: float) -> np.ndarray:
    """Corner displacements u0 = eps0 . x of one element, one row per unit strain.

    Elements differ by a rigid translation only, which their stiffness annihilates.
    """
    strains = np.zeros((6, 3, 3), dtype=float)
    strains[0, 0, 0] = 1.0
    strains[1, 1, 1] = 1.0
    strains[2, 2, 2] = 1.0
    # Engineering shear: gamma = 1 split evenly over the symmetric pair.
    strains[3, 0, 1] = strains[3, 1, 0] = 0.5
    strains[4, 1, 2] = strains[4, 2, 1] = 0.5
    strains[5, 0, 2] = strains[5, 2, 0] = 0.5
    corners = _HEX_CORNERS.astype(float) * float(size)
    return np.stack([(corners @ strain).ravel() for strain in strains])


def homogenize_cell(
    occupancy: np.ndarray,
    *,
    young: float = 1.0,
    poisson: float = 0.3,
    void_ratio: float = VOID_STIFFNESS_RATIO,
    cubic: bool = False,
    cancel_callback: Callable[[], bool] | None = None,
) -> CubicElasticity:
    """Return the effective elasticity of one periodic voxel cell.

    ``occupancy`` is a 3D array in [0, 1]; 1 is solid, 0 is void. It is used
    directly as a stiffness scale, so a partially filled voxel contributes
    proportionally. That is an upper bound: a member only a few voxels thick
    comes out too stiff.

    ``cubic`` solves one axial and one shear strain and fills the tensor by
    symmetry, for cells whose geometry is known to be cubic.
    """
    from ..optimization.grid_kernels import kernel_threads, reflection_blocks, stiffness_product

    field = np.clip(np.asarray(occupancy, dtype=float), 0.0, 1.0)
    if field.ndim != 3:
        raise ValueError("A unit cell must be a 3D occupancy array.")
    shape = tuple(int(n) for n in field.shape)
    if min(shape) < 2:
        raise ValueError("A unit cell must span at least two voxels per axis.")

    size = 1.0 / float(max(shape))
    element_stiffness = hex8_stiffness_matrix(young, poisson, size)
    connectivity = _periodic_node_ids(shape)
    n_nodes = int(np.prod(shape))
    n_dofs = 3 * n_nodes
    adjacent = np.empty((n_nodes, 8), dtype=np.int64)
    for corner in range(8):
        adjacent[connectivity[:, corner], corner] = np.arange(n_nodes)

    scale = np.maximum(field.ravel(order="F"), float(void_ratio))
    blocks = reflection_blocks(element_stiffness[None], _HEX_CORNERS)

    def multiply(vector: np.ndarray) -> np.ndarray:
        # The grid with its last nodes on every axis, which are the first ones again
        by_component = np.reshape(vector, (*shape[::-1], 3)).transpose(3, 0, 1, 2)
        full = np.pad(by_component, ((0, 0), (0, 1), (0, 1), (0, 1)), mode="wrap")
        forces = np.empty(full.size)
        stiffness_product(shape, blocks, scale[None], full.ravel(), forces)
        forces = forces.reshape(full.shape)
        forces[:, 0] += forces[:, -1]
        forces[:, :, 0] += forces[:, :, -1]
        forces[:, :, :, 0] += forces[:, :, :, -1]
        return forces[:, :-1, :-1, :-1].transpose(1, 2, 3, 0).ravel()

    def gather(element_vector: np.ndarray) -> np.ndarray:
        """Assemble one element vector, scaled by each element's stiffness."""
        result = np.zeros((n_nodes, 3), dtype=float)
        for corner in range(8):
            result += scale[adjacent[:, corner], None] * element_vector[3 * corner : 3 * corner + 3]
        return result.ravel()

    # Periodicity leaves rigid translation free. The loads have no component
    # along it, so conjugate gradients solve the singular system as it is.
    inverse_diagonal = 1.0 / gather(np.diag(element_stiffness))
    operator = spla.LinearOperator((n_dofs, n_dofs), matvec=multiply, dtype=float)
    preconditioner = spla.LinearOperator(
        (n_dofs, n_dofs), matvec=lambda vector: np.ravel(vector) * inverse_diagonal, dtype=float
    )

    def check_cancelled(_solution: np.ndarray) -> None:
        if cancel_callback is not None and cancel_callback():
            raise InterruptedError("Unit-cell homogenization cancelled.")

    macro = _unit_strain_displacements(size)
    macro_forces = macro @ element_stiffness
    cases = (0, 3) if cubic else range(6)
    loads: dict[int, np.ndarray] = {}
    solutions: dict[int, np.ndarray] = {}
    reactions: dict[int, np.ndarray] = {}
    with kernel_threads():
        for case in cases:
            loads[case] = gather(macro_forces[case])
            # A cell that is uniform along the strain has no load but round-off.
            roundoff = 1e-12 * float(np.linalg.norm(gather(np.abs(macro_forces[case]))))
            solution, info = spla.cg(
                operator,
                loads[case],
                rtol=CELL_SOLVE_TOLERANCE,
                atol=roundoff,
                maxiter=20_000,
                M=preconditioner,
                callback=check_cancelled,
            )
            if info != 0 or not np.isfinite(solution).all():
                raise RuntimeError(
                    f"Unit-cell homogenization did not converge (case {case}, "
                    f"info={info}). The cell may be disconnected at this density."
                )
            solutions[case] = solution
            reactions[case] = multiply(solution)
        if cubic:
            loads[1] = gather(macro_forces[1])

    # sum_e scale_e (u0_a - chi_a)^T k_e (u0_b - chi_b), expanded.
    volume = float(np.prod(np.asarray(shape, dtype=float) * size))
    uniform = float(scale.sum()) * (macro_forces @ macro.T)
    tensor = np.zeros((6, 6), dtype=float)
    for a in cases:
        for b in cases:
            if b >= a:
                value = uniform[a, b] - loads[a] @ solutions[b] - loads[b] @ solutions[a]
                tensor[a, b] = tensor[b, a] = (value + solutions[a] @ reactions[b]) / volume
    if cubic:
        axial, shear = tensor[0, 0], tensor[3, 3]
        tensor[:3, :3] = (uniform[0, 1] - loads[1] @ solutions[0]) / volume
        tensor[np.arange(6), np.arange(6)] = [axial] * 3 + [shear] * 3

    return _cubic_constants(tensor, float(field.mean()))


def cubic_elasticity(c11: float, c12: float, c44: float, relative_density: float) -> CubicElasticity:
    """Return the elasticity of a cubic cell from its three constants."""
    tensor = np.diag([c11 - c12] * 3 + [c44] * 3)
    tensor[:3, :3] += c12
    return _cubic_constants(tensor, relative_density)


def _cubic_constants(
    tensor: np.ndarray,
    relative_density: float,
) -> CubicElasticity:
    """Reduce a homogenized tensor to cubic constants and isotropic moduli."""
    c11 = float(np.mean([tensor[0, 0], tensor[1, 1], tensor[2, 2]]))
    c12 = float(np.mean([tensor[0, 1], tensor[0, 2], tensor[1, 2]]))
    c44 = float(np.mean([tensor[3, 3], tensor[4, 4], tensor[5, 5]]))

    # Voigt-Reuss-Hill average of the cubic constants.
    bulk = (c11 + 2.0 * c12) / 3.0
    shear_voigt = (c11 - c12 + 3.0 * c44) / 5.0
    denominator = 4.0 * c44 + 3.0 * (c11 - c12)
    shear_reuss = (
        5.0 * c44 * (c11 - c12) / denominator if abs(denominator) > 1e-30 else 0.0
    )
    shear = 0.5 * (shear_voigt + max(shear_reuss, 0.0))
    if bulk <= 0.0 or shear <= 0.0:
        young, poisson = 0.0, 0.0
    else:
        young = 9.0 * bulk * shear / (3.0 * bulk + shear)
        poisson = (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear))
    return CubicElasticity(
        relative_density=float(relative_density),
        c11=c11,
        c12=c12,
        c44=c44,
        young_isotropic=float(young),
        poisson_isotropic=float(poisson),
        tensor=np.asarray(tensor, dtype=float),
    )


def _compliance(stiffness: np.ndarray) -> np.ndarray:
    """Invert a homogenized stiffness; engineering constants need all six modes stiff."""
    values = np.linalg.eigvalsh(stiffness)
    if not np.all(np.isfinite(values)) or values[0] <= 1e-12 * values[-1]:
        raise ValueError(
            "The homogenized cell has no stiffness in at least one loading direction, "
            "so its engineering constants do not exist. Use a denser or connected cell."
        )
    return np.linalg.inv(stiffness)


def extract_orthotropic_constants(
    tensor: np.ndarray,
    relative_density: float,
) -> OrthotropicElasticity:
    """Invert a 6x6 homogenized elasticity tensor to extract 9 orthotropic engineering constants.

    Also computes the Ranganathan-Ostoja-Starzewski universal elastic
    anisotropy index ``A^U = 5*(G_V/G_R) + (K_V/K_R) - 6`` (0 for isotropic).
    """
    c = 0.5 * (np.asarray(tensor, dtype=float) + np.asarray(tensor, dtype=float).T)
    s = _compliance(c)

    def _inv(val: float) -> float:
        return float(1.0 / val) if val > 1e-30 else 0.0

    ex, ey, ez = _inv(s[0, 0]), _inv(s[1, 1]), _inv(s[2, 2])
    gxy, gyz, gzx = _inv(s[3, 3]), _inv(s[4, 4]), _inv(s[5, 5])
    nu_xy = float(-s[0, 1] * ex) if ex > 0.0 else 0.0
    nu_yz = float(-s[1, 2] * ey) if ey > 0.0 else 0.0
    nu_zx = float(-s[2, 0] * ez) if ez > 0.0 else 0.0

    # Voigt and Reuss bulk & shear averages for universal anisotropy index A^U
    kv = float(
        (c[0, 0] + c[1, 1] + c[2, 2] + 2.0 * (c[0, 1] + c[1, 2] + c[2, 0])) / 9.0
    )
    gv = float(
        (
            (c[0, 0] + c[1, 1] + c[2, 2])
            - (c[0, 1] + c[1, 2] + c[2, 0])
            + 3.0 * (c[3, 3] + c[4, 4] + c[5, 5])
        )
        / 15.0
    )
    s_bulk = float(s[0, 0] + s[1, 1] + s[2, 2] + 2.0 * (s[0, 1] + s[1, 2] + s[2, 0]))
    s_shear = float(
        4.0 * (s[0, 0] + s[1, 1] + s[2, 2])
        - 4.0 * (s[0, 1] + s[1, 2] + s[2, 0])
        + 3.0 * (s[3, 3] + s[4, 4] + s[5, 5])
    )
    kr = 1.0 / s_bulk if s_bulk > 1e-30 else kv
    gr = 15.0 / s_shear if s_shear > 1e-30 else gv
    a_u = max(0.0, 5.0 * (gv / max(gr, 1e-30)) + (kv / max(kr, 1e-30)) - 6.0)

    return OrthotropicElasticity(
        relative_density=float(relative_density),
        ex=ex,
        ey=ey,
        ez=ez,
        gxy=gxy,
        gyz=gyz,
        gzx=gzx,
        nu_xy=nu_xy,
        nu_yz=nu_yz,
        nu_zx=nu_zx,
        universal_anisotropy=float(a_u),
        tensor=c,
        compliance=s,
    )
