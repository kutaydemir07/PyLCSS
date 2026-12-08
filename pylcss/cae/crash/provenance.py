# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Shared run manifests for reproducible crash simulation results."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from pylcss.cae.crash_utils import json_safe as _json_safe, sha256_file
from pylcss.process_utils import windows_io_path


def mesh_fingerprint(mesh: Any) -> dict[str, object]:
    """Hash source coordinates/connectivity without embedding large arrays."""
    points = np.asarray(getattr(mesh, "p", []))
    connectivity = np.asarray(getattr(mesh, "t", []))
    # Quad pairs decide which triangles the deck writes as one four-node shell.
    quad_pairs = np.asarray(getattr(mesh, "shell_quad_triangles", np.empty((0, 2), dtype=int)))
    digest = hashlib.sha256()
    # Meshes without quads keep the fingerprints of earlier runs.
    for array in (points, connectivity, *((quad_pairs,) if quad_pairs.size else ())):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii", errors="replace"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    shell_thickness = getattr(mesh, "shell_thickness", None)
    shell_nip = getattr(mesh, "shell_nip", None)
    digest.update(repr(shell_thickness).encode("ascii", errors="replace"))
    digest.update(repr(shell_nip).encode("ascii", errors="replace"))
    return {
        "sha256": digest.hexdigest(),
        "point_count": int(points.shape[1]) if points.ndim == 2 else 0,
        "element_count": (int(connectivity.shape[1]) if connectivity.ndim == 2 else 0),
        "coordinate_shape": list(points.shape),
        "connectivity_shape": list(connectivity.shape),
        "shell_thickness_mm": (
            float(shell_thickness) if shell_thickness is not None else None
        ),
        "shell_integration_points": (int(shell_nip) if shell_nip is not None else None),
        "quad_shell_count": int(quad_pairs.shape[0]) if quad_pairs.ndim == 2 else 0,
    }


def build_crash_provenance(
    *,
    mesh: Any,
    material: Mapping[str, object],
    impact: Mapping[str, object],
    constraints: list[Mapping[str, object]],
    solver_settings: Mapping[str, object],
    deck_path: str | Path,
    engine_path: str | Path,
    starter_executable: str | None,
    engine_executable: str | None,
    time_history_converter: str | None,
    result_artifacts: Mapping[str, str | Path | None] | None = None,
) -> dict[str, object]:
    """Create a run manifest and a stable fingerprint of physics inputs."""
    physics_inputs = {
        "mesh": mesh_fingerprint(mesh),
        "material": _json_safe(material),
        "impact": _json_safe(impact),
        "constraints": _json_safe(constraints),
        "solver_settings": _json_safe(solver_settings),
    }
    canonical = json.dumps(
        physics_inputs,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    run_id = hashlib.sha256(canonical).hexdigest()
    artifacts = {
        "starter_deck": {
            "path": str(Path(deck_path).resolve()),
            "sha256": sha256_file(deck_path),
        },
        "engine_deck": {
            "path": str(Path(engine_path).resolve()),
            "sha256": sha256_file(engine_path),
        },
    }
    for name, artifact_path in (result_artifacts or {}).items():
        artifacts[str(name)] = {
            "path": (str(Path(artifact_path).resolve()) if artifact_path else None),
            "sha256": sha256_file(artifact_path),
        }
    return {
        "schema": "pylcss.crash.provenance",
        "schema_version": "1.0.0",
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "physics_inputs": physics_inputs,
        "artifacts": artifacts,
        "executables": {
            "starter": {
                "path": starter_executable,
                "sha256": sha256_file(starter_executable),
            },
            "engine": {
                "path": engine_executable,
                "sha256": sha256_file(engine_executable),
            },
            "th_to_csv": {
                "path": time_history_converter,
                "sha256": sha256_file(time_history_converter),
            },
        },
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
    }


def write_crash_manifest(
    work_dir: str | Path,
    provenance: Mapping[str, object],
    quality: Mapping[str, object],
    metrics: Mapping[str, object],
) -> Path:
    """Write the compact audit record atomically next to solver artifacts."""
    root = Path(work_dir)
    windows_io_path(root).mkdir(parents=True, exist_ok=True)
    target = root / "pylcss_crash_manifest.json"
    temporary = windows_io_path(target.with_suffix(".json.tmp"))
    payload = {
        "provenance": _json_safe(provenance),
        "quality": _json_safe(quality),
        "metrics": _json_safe(metrics),
    }
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(windows_io_path(target))
    return target
