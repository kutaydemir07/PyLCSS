# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Compiled loops over a regular grid of 8-node hexahedra.

A nodal vector holds the x values of all nodes, then the y and the z values. A material is an array
[term, element]. Nodes and elements have x as the fastest index. The stiffness of an element is the
sum of its terms times one constant matrix per term.

The constant matrices are applied to sums and differences of the corner values instead of the
values themselves. A box element is symmetric about its three middle planes, and in these
reflection modes its 24 x 24 matrix consists of eight 3 x 3 blocks: mode q couples component c of
the corner pattern ``q ^ (1 << c)`` for the three components. The transformation is a sum
factorization, as in Kronbichler and Kormann (2012), https://doi.org/10.1016/j.compfluid.2012.04.012.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

# NaN and infinity must still reach the checks, so not all of "fast math".
_CONTRACT = {"contract", "nsz"}
_REDUCTION = {"contract", "nsz", "reassoc"}


@contextmanager
def kernel_threads() -> Iterator[None]:
    """Limit the number of threads of Numba and BLAS.

    One core stays free: a loop is as slow as its last thread, which waits when another program has
    its core. With one busy core, four threads on four cores took three times as long as three.
    The vectors are too short for more than one BLAS thread.
    """
    previous = get_num_threads()
    set_num_threads(max(1, min(previous, 8, (os.cpu_count() or 1) - 1)))
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            yield
    finally:
        set_num_threads(previous)


def reflection_blocks(matrices: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The blocks [term, mode, 3, 3] of element matrices in the reflection modes.

    *corners* holds the position of every corner of the element as 0 or 1 per axis.
    """
    bits = corners @ (1, 2, 4)
    signs = np.array([[(-1) ** bin(mode & ~corner).count("1") for corner in bits] for mode in range(8)])
    transform = np.kron(signs, np.eye(3)) / 8.0
    modal = transform @ np.asarray(matrices, dtype=float) @ transform.T
    picks = [[3 * (mode ^ (1 << axis)) + axis for axis in range(3)] for mode in range(8)]
    return np.array([[matrix[np.ix_(pick, pick)] for pick in picks] for matrix in modal])


@njit(cache=True, fastmath=_CONTRACT)
def _add_row_forces(shape, blocks, scales, j, k, vector, result, lines, modes):
    """Add the nodal forces of the row of elements (j, k). *lines* and *modes* are work arrays."""
    nx, ny, nz = shape
    line = nx + 1
    plane = line * (ny + 1)
    for component in range(3):
        start = component * plane * (nz + 1) + k * plane + j * line
        # The four node lines around the row, as sums and differences over y and z
        v0, v1 = vector[start:start + line], vector[start + line:start + 2 * line]
        v2, v3 = vector[start + plane:start + plane + line], vector[start + plane + line:start + plane + 2 * line]
        l0, l1, l2, l3 = lines[0], lines[1], lines[2], lines[3]
        for i in range(line):
            low_sum, low_difference = v1[i] + v0[i], v1[i] - v0[i]
            high_sum, high_difference = v3[i] + v2[i], v3[i] - v2[i]
            l0[i], l1[i] = high_sum + low_sum, high_difference + low_difference
            l2[i], l3[i] = high_sum - low_sum, high_difference - low_difference
        # Sums and differences over x
        for pair in range(4):
            values, even, odd = lines[pair], modes[component, 2 * pair], modes[component, 2 * pair + 1]
            for i in range(nx):
                even[i] = values[i + 1] + values[i]
            for i in range(nx):
                odd[i] = values[i + 1] - values[i]

    first = (k * ny + j) * nx
    if len(scales) == 1:
        scale = scales[0, first:first + nx]
        for mode in range(8):
            p = blocks[0, mode]
            p00, p01, p02, p11, p12, p22 = p[0, 0], p[0, 1], p[0, 2], p[1, 1], p[1, 2], p[2, 2]
            x, y, z = modes[0, mode ^ 1], modes[1, mode ^ 2], modes[2, mode ^ 4]
            for i in range(nx):
                a, b, c = scale[i] * x[i], scale[i] * y[i], scale[i] * z[i]
                x[i] = p00 * a + p01 * b + p02 * c
                y[i] = p01 * a + p11 * b + p12 * c
                z[i] = p02 * a + p12 * b + p22 * c
    else:
        s0, s1, s2 = scales[0, first:first + nx], scales[1, first:first + nx], scales[2, first:first + nx]
        for mode in range(8):
            p, q, r = blocks[0, mode], blocks[1, mode], blocks[2, mode]
            p00, p01, p02, p11, p12, p22 = p[0, 0], p[0, 1], p[0, 2], p[1, 1], p[1, 2], p[2, 2]
            q00, q01, q02, q11, q12, q22 = q[0, 0], q[0, 1], q[0, 2], q[1, 1], q[1, 2], q[2, 2]
            r00, r01, r02, r11, r12, r22 = r[0, 0], r[0, 1], r[0, 2], r[1, 1], r[1, 2], r[2, 2]
            x, y, z = modes[0, mode ^ 1], modes[1, mode ^ 2], modes[2, mode ^ 4]
            for i in range(nx):
                a, b, c, f, g, h = x[i], y[i], z[i], s0[i], s1[i], s2[i]
                k01 = f * p01 + g * q01 + h * r01
                k02 = f * p02 + g * q02 + h * r02
                k12 = f * p12 + g * q12 + h * r12
                x[i] = (f * p00 + g * q00 + h * r00) * a + k01 * b + k02 * c
                y[i] = k01 * a + (f * p11 + g * q11 + h * r11) * b + k12 * c
                z[i] = k02 * a + k12 * b + (f * p22 + g * q22 + h * r22) * c

    # The transpose of the first part
    for component in range(3):
        for pair in range(4):
            values, even, odd = lines[pair], modes[component, 2 * pair], modes[component, 2 * pair + 1]
            values[0] = even[0] - odd[0]
            values[nx] = even[nx - 1] + odd[nx - 1]
            for i in range(1, nx):
                values[i] = (even[i] - odd[i]) + (even[i - 1] + odd[i - 1])
        start = component * plane * (nz + 1) + k * plane + j * line
        v0, v1 = result[start:start + line], result[start + line:start + 2 * line]
        v2, v3 = result[start + plane:start + plane + line], result[start + plane + line:start + plane + 2 * line]
        l0, l1, l2, l3 = lines[0], lines[1], lines[2], lines[3]
        for i in range(line):
            low_sum, low_difference = l0[i] - l2[i], l1[i] - l3[i]
            high_sum, high_difference = l0[i] + l2[i], l1[i] + l3[i]
            v0[i] += low_sum - low_difference
            v1[i] += low_sum + low_difference
            v2[i] += high_sum - high_difference
            v3[i] += high_sum + high_difference


@njit(cache=True, parallel=True, nogil=True)
def stiffness_product(shape, blocks, scales, vector, result):
    """Write the product of the stiffness matrix and *vector* to *result*."""
    nx, ny, nz = shape
    for i in prange(result.size):
        result[i] = 0
    # Rows of one colour have no node in common, so the threads add to different nodes.
    for colour in range(4):
        first_j, first_k = colour & 1, colour >> 1
        rows_j, rows_k = (ny - first_j + 1) // 2, (nz - first_k + 1) // 2
        for row in prange(rows_j * rows_k):
            _add_row_forces(
                shape, blocks, scales, 2 * (row % rows_j) + first_j, 2 * (row // rows_j) + first_k,
                vector, result, np.empty((4, nx + 1), vector.dtype), np.empty((3, 8, nx), vector.dtype))


@njit(cache=True)
def _element_modes(vector, first, line, plane, nodes, modes):
    """The corner values of one element in the reflection modes, as an array [component, mode]."""
    for component in range(3):
        start = component * nodes + first
        for corner in range(8):
            modes[component, corner] = vector[
                start + (corner & 1) + (corner >> 1 & 1) * line + (corner >> 2) * plane]
        for bit in (1, 2, 4):
            for low in range(8):
                if not low & bit:
                    a, b = modes[component, low], modes[component, low + bit]
                    modes[component, low], modes[component, low + bit] = b + a, b - a


@njit(cache=True, parallel=True, nogil=True)
def strain_energy_products(shape, blocks, left, right):
    """left' K right of every element and term, for a scale of one."""
    nx, ny, nz = shape
    line, plane = nx + 1, (nx + 1) * (ny + 1)
    result = np.zeros((len(blocks), nx * ny * nz))
    for row in prange(ny * nz):
        u, v = np.empty((3, 8)), np.empty((3, 8))
        for i in range(nx):
            first = row // ny * plane + row % ny * line + i
            _element_modes(left, first, line, plane, plane * (nz + 1), u)
            _element_modes(right, first, line, plane, plane * (nz + 1), v)
            for term in range(len(blocks)):
                energy = 0.0
                for mode in range(8):
                    for a in range(3):
                        for b in range(3):
                            energy += u[a, mode ^ (1 << a)] * blocks[term, mode, a, b] * v[b, mode ^ (1 << b)]
                result[term, row * nx + i] = energy
    return result


def diagonal_bound(shape, blocks, scales):
    """A diagonal matrix, as a nodal vector, that is not smaller than the stiffness matrix.

    Not smaller means that the difference has no negative eigenvalue. In the reflection modes the
    absolute row sums of the 3 x 3 blocks bound the matrix of one element (Gershgorin). The largest
    one over the modes is the same for all corners, and the sum over the elements keeps the bound.
    """
    result = np.zeros((3, *(count + 1 for count in shape[::-1])))
    for component in range(3):
        rows = blocks[:, :, component]
        if len(blocks) == 1:
            bound = np.abs(rows[0]).sum(axis=1).max() * scales[0]
        else:
            bound = np.max([
                sum(np.abs(rows[:, mode, other] @ scales) for other in range(3)) for mode in range(8)], axis=0)
        bound = 8.0 * bound.reshape(shape[::-1])
        for z, y, x in np.ndindex(2, 2, 2):
            result[component, z:shape[2] + z, y:shape[1] + y, x:shape[0] + x] += bound
    return result.ravel()


@njit(cache=True)
def _add_scaled(target, factor, values):
    for i in range(len(target)):
        target[i] += factor * values[i]


@njit(cache=True, parallel=True, nogil=True)
def restrict(coarse_shape, fine_shape, nodes, weights, fine, coarse):
    """Transpose of the interpolation; *nodes* and *weights* list the fine nodes of a coarse one."""
    line, coarse_line = fine_shape[0] + 1, coarse_shape[0] + 1
    plane, coarse_rows = line * (fine_shape[1] + 1), (coarse_shape[1] + 1) * (coarse_shape[2] + 1)
    for row in prange(3 * coarse_rows):
        component, node_row = row // coarse_rows, row % coarse_rows
        j, k = node_row % (coarse_shape[1] + 1), node_row // (coarse_shape[1] + 1)
        total = np.zeros(line, fine.dtype)
        for a in range(weights.shape[2]):
            for b in range(weights.shape[2]):
                weight = weights[2, k, a] * weights[1, j, b]
                if weight != 0:
                    start = ((component * (fine_shape[2] + 1) + nodes[2, k, a]) * plane
                             + nodes[1, j, b] * line)
                    _add_scaled(total, weight, fine[start:start + line])
        for i in range(coarse_line):
            value = weights[0, i, 0] * total[nodes[0, i, 0]]
            for a in range(1, weights.shape[2]):
                value += weights[0, i, a] * total[nodes[0, i, a]]
            coarse[row * coarse_line + i] = value


@njit(cache=True, parallel=True, nogil=True)
def add_interpolated(coarse_shape, fine_shape, left, fraction, free, coarse, fine):
    """Add the coarse values, linear along every axis; *free* is zero at the supports, else one."""
    line, coarse_line = fine_shape[0] + 1, coarse_shape[0] + 1
    coarse_plane, rows = coarse_line * (coarse_shape[1] + 1), (fine_shape[1] + 1) * (fine_shape[2] + 1)
    one = coarse.dtype.type(1)
    for row in prange(3 * rows):
        component, node_row = row // rows, row % rows
        j, k = node_row % (fine_shape[1] + 1), node_row // (fine_shape[1] + 1)
        total = np.zeros(coarse_line, coarse.dtype)
        for a in range(2):
            for b in range(2):
                weight = ((fraction[2, k] if a else one - fraction[2, k])
                          * (fraction[1, j] if b else one - fraction[1, j]))
                if weight != 0:
                    start = ((component * (coarse_shape[2] + 1) + left[2, k] + a) * coarse_plane
                             + (left[1, j] + b) * coarse_line)
                    _add_scaled(total, weight, coarse[start:start + coarse_line])
        for i in range(line):
            node = left[0, i]
            fine[row * line + i] += free[row * line + i] * (
                (one - fraction[0, i]) * total[node] + fraction[0, i] * total[node + 1])


@njit(cache=True, parallel=True, nogil=True)
def start_smoothing(weight, scaling, load, step, solution):
    """The first Chebyshev step from a zero solution."""
    for i in prange(load.size):
        step[i] = weight * scaling[i] * load[i]
        solution[i] = step[i]


@njit(cache=True, parallel=True, nogil=True)
def smooth(momentum, weight, scaling, load, product, step, solution):
    """One Chebyshev step: step = momentum step + weight scaling (load - product)."""
    for i in prange(load.size):
        step[i] = momentum * step[i] + weight * scaling[i] * (load[i] - product[i])
        solution[i] += step[i]


@njit(cache=True, parallel=True, nogil=True)
def free_residual(free, load, product, residual):
    """load - product where *free* is one, and zero at the supports, where it is zero."""
    for i in prange(load.size):
        residual[i] = free[i] * (load[i] - product[i])


@njit(cache=True, parallel=True, nogil=True, fastmath=_REDUCTION)
def inner_products(vector, first, second):
    """vector . first and vector . second"""
    a = b = 0.0
    for i in prange(vector.size):
        a += vector[i] * first[i]
        b += vector[i] * second[i]
    return a, b


@njit(cache=True, parallel=True, nogil=True)
def advance(length, direction, product, solution, residual, single):
    """Move the solution along the direction and update the residual.

    *single* receives the residual in the precision of the preconditioner.
    """
    for i in prange(solution.size):
        solution[i] += length * direction[i]
        residual[i] -= length * product[i]
        single[i] = residual[i]


@njit(cache=True, parallel=True, nogil=True)
def turn(factor, preconditioned, direction):
    """direction = preconditioned + factor direction"""
    for i in prange(direction.size):
        direction[i] = preconditioned[i] + factor * direction[i]
