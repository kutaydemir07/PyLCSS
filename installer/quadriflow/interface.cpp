// Copyright (c) 2026 Kutay Demir.
// Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

// The functions of the QuadriFlow library that PyLCSS calls. The steps are those of main.cpp of QuadriFlow.

#include <cstdint>
#include <cstdio>
#include <exception>
#ifdef _WIN32
#include <stdlib.h>
#endif

#include "config.hpp"
#include "field-math.hpp"
#include "optimizer.hpp"
#include "parametrizer.hpp"

#ifdef _WIN32
#define EXPORTED extern "C" __declspec(dllexport)
#else
#define EXPORTED extern "C" __attribute__((visibility("default")))
#endif

// Cover the closed surface of the triangles with about `wanted` quads. Returns null if that failed.
EXPORTED void* quads_of_surface(const double* points, int64_t point_count, const int32_t* triangles,
                                int64_t triangle_count, int32_t wanted, int32_t seed) {
#ifdef _WIN32
    // A failed assertion ends the process without a message window.
    _set_error_mode(_OUT_TO_STDERR);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
    auto* field = new qflow::Parametrizer();
    try {
        field->hierarchy.rng_seed = seed;
        field->flag_minimum_cost_flow = 1;
        field->V = Eigen::Map<const Eigen::Matrix3Xd>(points, 3, point_count);
        field->F = Eigen::Map<const Eigen::Matrix<int32_t, 3, Eigen::Dynamic>>(triangles, 3, triangle_count);
        field->NormalizeMesh();
        field->Initialize(wanted);
        qflow::Optimizer::optimize_orientations(field->hierarchy);
        field->ComputeOrientationSingularities();
        qflow::Optimizer::optimize_scale(field->hierarchy, field->rho, field->flag_adaptive_scale);
        field->flag_adaptive_scale = 1;
        qflow::Optimizer::optimize_positions(field->hierarchy, field->flag_adaptive_scale);
        field->ComputePositionSingularities();
        field->ComputeIndexMap();
        return field;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        delete field;
        return nullptr;
    }
}

EXPORTED int64_t point_count(const void* result) {
    return static_cast<const qflow::Parametrizer*>(result)->O_compact.size();
}

EXPORTED int64_t quad_count(const void* result) {
    return static_cast<const qflow::Parametrizer*>(result)->F_compact.size();
}

// Copy the result into arrays of three numbers for each point and four for each quad.
EXPORTED void copy_quads(const void* result, double* points, int32_t* quads) {
    const auto* field = static_cast<const qflow::Parametrizer*>(result);
    for (const auto& point : field->O_compact) {
        const Eigen::Vector3d placed = point * field->normalize_scale + field->normalize_offset;
        for (int axis = 0; axis < 3; ++axis) *points++ = placed[axis];
    }
    for (const auto& quad : field->F_compact)
        for (int corner = 0; corner < 4; ++corner) *quads++ = quad[corner];
}

EXPORTED void delete_quads(void* result) { delete static_cast<qflow::Parametrizer*>(result); }
