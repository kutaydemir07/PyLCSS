# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Numerical homogenization of a periodic lattice unit cell.

Resolving every wall can be expensive for parts containing many small cells.
This module supplies a periodic effective continuum for preliminary sizing.
Resolved material analysis is still needed for individual-cell boundaries,
junction stresses and the final generated geometry.

This module computes that effective continuum. For a periodic voxel cell it
solves the six unit-macroscopic-strain boundary-value problems and assembles
the homogenized elasticity tensor

    C^H_ij = 1/|V| * sum_e (u0_i - chi_i)_e^T k_e (u0_j - chi_j)_e

following the standard energy-based formulation (Andreassen & Andreasen,
*How to determine composite material properties using numerical
homogenization*, Comput. Mater. Sci. 83, 2014).

The cells themselves come from :mod:`.structures`, so the properties describe
exactly the geometry PyLCSS goes on to generate rather than an idealized
textbook cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

__all__ = [
    "CubicElasticity",
    "OrthotropicElasticity",
    "ThermalConductivityResult",
    "directional_youngs_modulus",
    "extract_orthotropic_constants",
    "homogenize_cell",
    "homogenize_cell_orthotropic",
    "homogenize_thermal_conductivity",
    "hex8_conductivity_matrix",
    "hex8_stiffness_matrix",
    "isotropic_elasticity_matrix",
]

# Void is given a small but finite stiffness. A true zero makes the periodic
# system singular whenever the solid phase is disconnected by rasterization,
# which happens at the low-density end of every cell family.
VOID_STIFFNESS_RATIO = 1e-6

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
    # The full tensor before the cubic reduction. Kept so callers can measure
    # how far a cell actually is from cubic symmetry instead of assuming it.
    tensor: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), dtype=float))

    @property
    def zener_ratio(self) -> float:
        """Anisotropy measure; 1.0 is perfectly isotropic."""
        denominator = self.c11 - self.c12
        if abs(denominator) < 1e-30:
            return float("inf")
        return float(2.0 * self.c44 / denominator)

    @property
    def cubic_symmetry_residual(self) -> float:
        """Relative norm of everything the cubic reduction discards.

        A voxelized cell is only cubic to within its rasterization, and a
        clipped or badly resolved cell may not be cubic at all. This is the
        number that says whether the three-constant law is trustworthy: it is
        the Frobenius norm of ``tensor`` minus its best cubic fit, divided by
        the norm of ``tensor``.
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

    def youngs_modulus_along(self, directions: np.ndarray) -> np.ndarray:
        """Evaluate effective uniaxial Young's modulus along one or more 3-D direction vectors."""
        return directional_youngs_modulus(self.tensor, directions)


@dataclass(frozen=True)
class ThermalConductivityResult:
    """Effective 3x3 thermal conductivity tensor from periodic heat-conduction homogenization."""

    relative_density: float
    kxx: float
    kyy: float
    kzz: float
    k_isotropic: float
    tensor: np.ndarray = field(default_factory=lambda: np.zeros((3, 3), dtype=float))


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

    Every voxel in a structured grid is the same cube, so this is built once
    and reused for the whole cell.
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

    Wrapping the corner indices makes the opposite faces share nodes, which
    imposes periodicity directly instead of through constraint equations.
    """
    nx, ny, nz = shape
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    # Element fields elsewhere in the homogenizer use Fortran ordering
    # (x-index fastest), matching the node-number formula below. Keeping the
    # coordinate enumeration in that same order is essential for asymmetric
    # or directionally graded custom cells.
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


def _macroscopic_displacements(
    shape: tuple[int, int, int],
    connectivity: np.ndarray,
    size: float,
) -> np.ndarray:
    """Nodal displacement fields u0 = eps0 . x for the six unit strains.

    Returned per element, shape (6, n_elements, 24), because the periodic
    wrap makes a node's position ambiguous — an element's own corner offsets
    give the unambiguous local coordinates.
    """
    nx, ny, nz = shape
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    base = np.column_stack(
        [
            i.ravel(order="F"),
            j.ravel(order="F"),
            k.ravel(order="F"),
        ]
    ).astype(float)
    n_elements = base.shape[0]

    # Absolute corner coordinates, ignoring the wrap (local element frame).
    corner_coords = (base[:, None, :] + _HEX_CORNERS[None, :, :].astype(float)) * float(
        size
    )

    strains = np.zeros((6, 3, 3), dtype=float)
    strains[0, 0, 0] = 1.0
    strains[1, 1, 1] = 1.0
    strains[2, 2, 2] = 1.0
    # Engineering shear: gamma = 1 split evenly over the symmetric pair.
    strains[3, 0, 1] = strains[3, 1, 0] = 0.5
    strains[4, 1, 2] = strains[4, 2, 1] = 0.5
    strains[5, 0, 2] = strains[5, 2, 0] = 0.5

    fields = np.zeros((6, n_elements, 24), dtype=float)
    for case in range(6):
        displacement = corner_coords @ strains[case].T  # (nel, 8, 3)
        fields[case] = displacement.reshape(n_elements, 24)
    _ = connectivity
    return fields


#: Largest periodic system solved directly: a 32^3 cell has 98,304 DOF.
DIRECT_SOLVE_MAX_DOFS = 100_000


def _solve_periodic_cases(stiffness, forces: np.ndarray) -> np.ndarray:
    """Solve the unit-strain load cases at once.

    Up to about a 32^3 cell a direct sparse solve (PARDISO, when installed)
    is 1.6-2.4x faster than Jacobi-preconditioned CG, whose convergence the
    near-void voxels slow down; measured on a 20 % gyroid sheet: 9 s against
    15 s at 24^3, 29 s against 70 s at 32^3. At 40^3 the periodic fill-in
    makes it 3x slower, so larger cells keep CG. A direct solution whose
    residual is not small also falls back to CG.
    """
    try:
        import pypardiso
    except ImportError:
        pypardiso = None
    if pypardiso is not None and stiffness.shape[0] <= DIRECT_SOLVE_MAX_DOFS:
        try:
            solution = np.asarray(pypardiso.spsolve(stiffness.tocsr(), np.asfortranarray(forces)), dtype=float)
            solution = solution.reshape(forces.shape)
            residual = np.linalg.norm(stiffness @ solution - forces) / max(np.linalg.norm(forces), 1e-300)
            if np.isfinite(residual) and residual < 1e-6:
                return solution
        except Exception:  # fall back to the iterative solver
            pass
    inverse_diagonal = 1.0 / stiffness.diagonal()
    n_dofs = stiffness.shape[0]
    preconditioner = spla.LinearOperator(
        (n_dofs, n_dofs),
        matvec=lambda vector: vector * inverse_diagonal,
    )
    fluctuation = np.zeros(forces.shape, dtype=float)
    for case in range(forces.shape[1]):
        solution, info = spla.cg(
            stiffness,
            forces[:, case],
            rtol=1e-10,
            maxiter=20_000,
            M=preconditioner,
        )
        if info != 0:
            raise RuntimeError(
                f"Unit-cell homogenization did not converge (case {case}, "
                f"info={info}). The cell may be disconnected at this density."
            )
        fluctuation[:, case] = solution
    return fluctuation


def homogenize_cell(
    occupancy: np.ndarray,
    *,
    young: float = 1.0,
    poisson: float = 0.3,
    void_ratio: float = VOID_STIFFNESS_RATIO,
) -> CubicElasticity:
    """Return the effective elasticity of one periodic voxel cell.

    ``occupancy`` is a 3-D array in [0, 1]; 1 is solid, 0 is void. It is used
    directly as a stiffness scale, so a partially filled voxel contributes
    proportionally.
    """
    field = np.clip(np.asarray(occupancy, dtype=float), 0.0, 1.0)
    if field.ndim != 3:
        raise ValueError("A unit cell must be a 3-D occupancy array.")
    shape = tuple(int(n) for n in field.shape)
    if min(shape) < 2:
        raise ValueError("A unit cell must span at least two voxels per axis.")

    size = 1.0 / float(max(shape))
    element_stiffness = hex8_stiffness_matrix(young, poisson, size)
    connectivity = _periodic_node_ids(shape)
    n_nodes = int(np.prod(shape))
    n_dofs = 3 * n_nodes

    dofs = np.repeat(connectivity, 3, axis=1) * 3
    dofs[:, 0::3] += 0
    dofs[:, 1::3] += 1
    dofs[:, 2::3] += 2

    scale = np.maximum(field.ravel(order="F"), float(void_ratio))
    # Assemble sum_e scale_e * k_e into one sparse operator.
    rows = np.repeat(dofs, 24, axis=1).ravel()
    cols = np.tile(dofs, (1, 24)).ravel()
    values = (scale[:, None] * element_stiffness.ravel()[None, :]).ravel()

    # Periodicity leaves a rigid-translation nullspace. A soft diagonal pin on
    # one node removes it without any sparse fancy-indexing, which dominated
    # the runtime. The pin cannot bias the result: the energy form below is
    # built from element stiffnesses, which annihilate rigid translation.
    penalty = float(np.abs(element_stiffness).max()) * 1e3
    rows = np.concatenate([rows, np.arange(3)])
    cols = np.concatenate([cols, np.arange(3)])
    values = np.concatenate([values, np.full(3, penalty)])
    stiffness = sps.coo_matrix((values, (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()

    macro = _macroscopic_displacements(shape, connectivity, size)

    forces = np.zeros((n_dofs, 6), dtype=float)
    flat_dofs = dofs.ravel()
    for case in range(6):
        element_forces = scale[:, None] * (macro[case] @ element_stiffness.T)
        # bincount scatter-adds an order of magnitude faster than np.add.at.
        forces[:, case] = np.bincount(
            flat_dofs, weights=element_forces.ravel(), minlength=n_dofs
        )

    fluctuation = _solve_periodic_cases(stiffness, forces)

    volume = float(np.prod(np.asarray(shape, dtype=float) * size))
    tensor = np.zeros((6, 6), dtype=float)
    difference = np.empty((6, dofs.shape[0], 24), dtype=float)
    for case in range(6):
        difference[case] = macro[case] - fluctuation[:, case][dofs]
    for a in range(6):
        weighted = (difference[a] @ element_stiffness) * scale[:, None]
        for b in range(a, 6):
            value = float(np.einsum("ij,ij->", weighted, difference[b]))
            tensor[a, b] = tensor[b, a] = value / volume

    return _cubic_constants(tensor, float(field.mean()))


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


def extract_orthotropic_constants(
    tensor: np.ndarray,
    relative_density: float,
) -> OrthotropicElasticity:
    """Invert a 6x6 homogenized elasticity tensor to extract 9 orthotropic engineering constants.

    Also computes the Ranganathan-Ostoja-Starzewski universal elastic
    anisotropy index ``A^U = 5*(G_V/G_R) + (K_V/K_R) - 6`` (0 for isotropic).
    """
    c = 0.5 * (np.asarray(tensor, dtype=float) + np.asarray(tensor, dtype=float).T)
    try:
        s = np.linalg.inv(c)
    except np.linalg.LinAlgError:
        s = np.linalg.pinv(c)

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


def directional_youngs_modulus(
    tensor: np.ndarray,
    directions: np.ndarray,
) -> np.ndarray:
    """Compute uniaxial Young's modulus ``E(n) = 1 / (q(n)^T S q(n))`` along unit vectors ``n``."""
    c = 0.5 * (np.asarray(tensor, dtype=float) + np.asarray(tensor, dtype=float).T)
    try:
        s = np.linalg.inv(c)
    except np.linalg.LinAlgError:
        s = np.linalg.pinv(c)
    d = np.asarray(directions, dtype=float)
    single = d.ndim == 1
    d = d.reshape((-1, 3))
    norms = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    n = d / norms
    # Voigt stress vector q for uniaxial stress along n (consistent with [xx, yy, zz, xy, yz, xz])
    q = np.column_stack(
        [
            n[:, 0] ** 2,
            n[:, 1] ** 2,
            n[:, 2] ** 2,
            n[:, 0] * n[:, 1],
            n[:, 1] * n[:, 2],
            n[:, 0] * n[:, 2],
        ]
    )
    denom = np.einsum("ij,jk,ik->i", q, s, q)
    moduli = np.where(denom > 1e-30, 1.0 / np.maximum(denom, 1e-30), 0.0)
    return float(moduli[0]) if single else moduli


def homogenize_cell_orthotropic(
    occupancy: np.ndarray,
    *,
    young: float = 1.0,
    poisson: float = 0.3,
    void_ratio: float = VOID_STIFFNESS_RATIO,
) -> OrthotropicElasticity:
    """Homogenize any periodic cell (cubic, orthotropic, prismatic, spinodoid) into 9 engineering constants."""
    cubic = homogenize_cell(occupancy, young=young, poisson=poisson, void_ratio=void_ratio)
    return extract_orthotropic_constants(cubic.tensor, cubic.relative_density)


def hex8_conductivity_matrix(
    conductivity: float = 1.0,
    size: float = 1.0,
) -> np.ndarray:
    """Return the 8x8 steady-state thermal conductivity matrix of a cubic hex8 element."""
    jacobian = 0.5 * float(size)
    det_jacobian = jacobian**3
    k_mat = np.zeros((8, 8), dtype=float)
    for xi in _GAUSS_POINTS:
        for eta in _GAUSS_POINTS:
            for zeta in _GAUSS_POINTS:
                grads = _shape_derivatives(xi, eta, zeta) / jacobian  # (8, 3)
                k_mat += float(conductivity) * (grads @ grads.T) * det_jacobian
    return k_mat


def homogenize_thermal_conductivity(
    occupancy: np.ndarray,
    *,
    conductivity: float = 1.0,
    void_ratio: float = VOID_STIFFNESS_RATIO,
) -> ThermalConductivityResult:
    """Compute the effective 3x3 thermal conductivity tensor of one periodic voxel cell.

    Solves the three periodic unit-temperature-gradient steady-state conduction
    problems ``K chi_m = f_m`` (1 DOF per node) and evaluates:
    ``k^H_ab = (1/|V|) * sum_e scale_e * (T0_a - chi_a)_e^T k_e (T0_b - chi_b)_e``.
    """
    field = np.clip(np.asarray(occupancy, dtype=float), 0.0, 1.0)
    if field.ndim != 3:
        raise ValueError("Thermal homogenization requires a 3-D occupancy array.")
    shape = tuple(int(n) for n in field.shape)
    if min(shape) < 2:
        raise ValueError("Thermal homogenization requires at least 2 voxels per axis.")

    size = 1.0 / float(max(shape))
    k_elem = hex8_conductivity_matrix(float(conductivity), size)
    conn = _periodic_node_ids(shape)
    n_nodes = int(np.prod(shape))
    scale = np.maximum(field.ravel(order="F"), float(void_ratio))

    rows = np.repeat(conn, 8, axis=1).ravel()
    cols = np.tile(conn, (1, 8)).ravel()
    vals = (scale[:, None] * k_elem.ravel()[None, :]).ravel()

    penalty = float(np.abs(k_elem).max()) * 1e3
    rows = np.concatenate([rows, np.array([0], dtype=np.int64)])
    cols = np.concatenate([cols, np.array([0], dtype=np.int64)])
    vals = np.concatenate([vals, np.array([penalty], dtype=float)])
    k_global = sps.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsc()

    # Macroscopic linear temperature fields T0_m = x_m at element corners
    nx, ny, nz = shape
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    base = np.column_stack([ii.ravel(order="F"), jj.ravel(order="F"), kk.ravel(order="F")]).astype(float)
    corner_coords = (base[:, None, :] + _HEX_CORNERS[None, :, :].astype(float)) * float(size)  # (nel, 8, 3)

    forces = np.zeros((n_nodes, 3), dtype=float)
    flat_conn = conn.ravel()
    for axis in range(3):
        t0 = corner_coords[:, :, axis]  # (nel, 8)
        ef = scale[:, None] * (t0 @ k_elem.T)
        forces[:, axis] = np.bincount(flat_conn, weights=ef.ravel(), minlength=n_nodes)

    inv_diag = 1.0 / np.maximum(k_global.diagonal(), 1e-30)
    precond = spla.LinearOperator((n_nodes, n_nodes), matvec=lambda v: v * inv_diag)
    chi = np.zeros((n_nodes, 3), dtype=float)
    for axis in range(3):
        sol, info = spla.cg(k_global, forces[:, axis], rtol=1e-10, maxiter=15_000, M=precond)
        if info != 0:
            raise RuntimeError(f"Thermal homogenization failed to converge along axis {axis} (info={info}).")
        chi[:, axis] = sol

    volume = float(np.prod(np.asarray(shape, dtype=float) * size))
    k_eff = np.zeros((3, 3), dtype=float)
    diffs = [corner_coords[:, :, axis] - chi[:, axis][conn] for axis in range(3)]
    for a in range(3):
        weighted = (diffs[a] @ k_elem) * scale[:, None]
        for b in range(a, 3):
            val = float(np.einsum("ij,ij->", weighted, diffs[b])) / volume
            k_eff[a, b] = k_eff[b, a] = val

    return ThermalConductivityResult(
        relative_density=float(field.mean()),
        kxx=float(k_eff[0, 0]),
        kyy=float(k_eff[1, 1]),
        kzz=float(k_eff[2, 2]),
        k_isotropic=float(np.trace(k_eff) / 3.0),
        tensor=k_eff,
    )
