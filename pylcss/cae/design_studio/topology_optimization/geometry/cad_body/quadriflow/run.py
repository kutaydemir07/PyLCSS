# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Run the QuadriFlow library on the files of a folder: ``python run.py LIBRARY FOLDER QUADS SEED``.

The library can end its process or need very long on an unusual surface, so it has a process of its own.
This program starts quickly because it only needs the standard library.
"""

import ctypes
from pathlib import Path
import sys


def main(library: str, folder: Path, wanted: int, seed: int) -> int:
    points = (folder / "points").read_bytes()
    triangles = (folder / "triangles").read_bytes()
    quadriflow = ctypes.CDLL(library)
    quadriflow.quads_of_surface.argtypes = [
        ctypes.c_char_p, ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
    quadriflow.quads_of_surface.restype = ctypes.c_void_p
    for function in (quadriflow.point_count, quadriflow.quad_count):
        function.argtypes, function.restype = [ctypes.c_void_p], ctypes.c_int64
    quadriflow.copy_quads.argtypes, quadriflow.copy_quads.restype = 3 * [ctypes.c_void_p], None

    result = quadriflow.quads_of_surface(points, len(points) // 24, triangles, len(triangles) // 12, wanted, seed)
    if not result:
        return 1
    new_points = (ctypes.c_double * (3 * quadriflow.point_count(result)))()
    quads = (ctypes.c_int32 * (4 * quadriflow.quad_count(result)))()
    quadriflow.copy_quads(result, new_points, quads)
    (folder / "new_points").write_bytes(new_points)
    (folder / "quads").write_bytes(quads)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])))
