# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Cover a surface with quads that run along its members."""

from __future__ import annotations

from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

from pylcss.process_utils import headless_subprocess_kwargs

_FOLDER = Path(__file__).with_name("quadriflow")
_LIBRARIES = {
    ("Windows", "AMD64"): "quadriflow-windows-x86_64.dll",
    ("Linux", "x86_64"): "quadriflow-linux-x86_64.so",
    ("Darwin", "arm64"): "quadriflow-macos-arm64.dylib",
}
# At the thinnest places a few quads can be missing. Openings with up to this many edges are closed, and a strand is
# joined again over up to this many edges.
LONGEST_OPENING, LONGEST_STRAND = 10, 4.0


def aligned_quads(points: np.ndarray, triangles: np.ndarray, wanted: int, seed: int,
                  seconds: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Points and about *wanted* quads around the closed surface of the *triangles*.

    None if there is no library for this system, or if it failed or needed more than *seconds*.

    The quads follow a smooth direction field on the surface, so that most of their corners are regular.
    Huang et al., "QuadriFlow: a scalable and robust method for quadrangulation", Computer Graphics
    Forum 37(5), 2018.
    """
    name = _LIBRARIES.get((platform.system(), platform.machine()))
    if name is None or not (_FOLDER / name).is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="pylcss_quads_", ignore_cleanup_errors=True) as folder:
        np.ascontiguousarray(points, dtype=np.float64).tofile(Path(folder) / "points")
        np.ascontiguousarray(triangles, dtype=np.int32).tofile(Path(folder) / "triangles")
        # The python.exe of a virtual environment on Windows starts another one, which would outlive a timeout.
        python = getattr(sys, "_base_executable", None) or sys.executable
        try:
            done = subprocess.run(
                [python, "-I", str(_FOLDER / "run.py"), str(_FOLDER / name), folder, str(wanted), str(seed)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=seconds, check=False, **headless_subprocess_kwargs())
        except (OSError, subprocess.TimeoutExpired):
            return None
        if done.returncode != 0 or not (Path(folder) / "quads").is_file():
            return None
        return without_openings(
            np.fromfile(Path(folder) / "new_points", dtype=np.float64).reshape(-1, 3),
            np.fromfile(Path(folder) / "quads", dtype=np.int32).reshape(-1, 4).astype(np.int64))


def without_openings(points: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The net with its small openings closed.

    Where a thin strand is missing, its two ends have the same number of edges, and quads join them again. Any
    other opening gets quads around a new point in its middle, or stays open if its number of edges is odd.
    """
    openings = [one for one in _openings(quads) if len(one) <= LONGEST_OPENING]
    middles = [points[one].mean(axis=0) for one in openings]
    joined, new = set(), []
    for number, one in enumerate(openings):
        reach = LONGEST_STRAND * np.linalg.norm(points[one] - points[np.roll(one, 1)], axis=1).mean()
        others = [(float(np.linalg.norm(middles[number] - middles[at])), at) for at in range(number + 1, len(openings))
                  if len(openings[at]) == len(one) and at not in joined]
        if number in joined or not others or min(others)[0] > reach:
            continue
        other = min(others)[1]
        joined |= {number, other}
        # The two ends run around the strand in opposite directions.
        turned = openings[other][::-1]
        turned = min((np.roll(turned, turn) for turn in range(len(one))),
                     key=lambda end: np.linalg.norm(points[one] - points[end], axis=1).sum())
        new.extend(np.stack([one, np.roll(one, -1), np.roll(turned, -1), turned], axis=1))
    centers = []
    for number, one in enumerate(openings):
        if number in joined or len(one) % 2:
            continue
        if len(one) == 4:
            new.append(one)
            continue
        new.extend(np.array([one[at - 1], one[at], one[at + 1], len(points) + len(centers)])
                   for at in range(0, len(one), 2))
        centers.append(middles[number])
    if not new:
        return points, quads
    return np.concatenate([points, np.reshape(centers, (-1, 3))]), np.concatenate([quads, new])


def _openings(quads: np.ndarray) -> list[np.ndarray]:
    """The points around each opening, in the direction of the quads that would close it."""
    edges = {(int(start), int(end)) for corner in range(4)
             for start, end in zip(quads[:, corner], quads[:, (corner + 1) % 4])}
    missing = [(end, start) for start, end in edges if (end, start) not in edges]
    following = dict(missing)
    if len(following) < len(missing):  # two openings share a point
        return []
    openings = []
    while following:
        first, end = following.popitem()
        opening = [first]
        while end != first and end in following:
            opening.append(end)
            end = following.pop(end)
        if end == first:
            openings.append(np.array(opening))
    return openings
