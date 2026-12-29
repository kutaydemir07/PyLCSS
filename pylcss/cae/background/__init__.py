# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Long calculations that run in a separate process, so that the window stays responsive.

``cad_jobs``           CAD bodies: import, build from a topology result, display meshes
``optimization_jobs``  topology, shape and size optimization, lattices
``export_jobs``        STEP, STL, 3MF and CalculiX files of a topology result
``runner``             starts a job, passes on its progress and returns its result

A ``run_…`` function belongs to the program: it starts the process and waits for the result.
The other functions run in the process.
"""
