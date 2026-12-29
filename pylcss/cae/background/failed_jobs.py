# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Keep the files of a job that failed, so that the error can be reproduced."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from pylcss import config

from .job_files import JobFolder

logger = logging.getLogger(__name__)


def keep_failed_job(
    job: JobFolder, function: Callable[..., Any], arguments: tuple[Any, ...], error: str,
) -> Path | None:
    """Copy the output, the CAD bodies and the files of a job to a new folder. None if that fails."""
    now = datetime.now(timezone.utc)
    kept = Path(config.USER_DATA_DIR) / "failed_jobs" / f"{now:%Y%m%dT%H%M%SZ}_{uuid4().hex[:12]}"
    try:
        kept.mkdir(parents=True)
        (kept / "failure.json").write_text(json.dumps({
            "job": function.__name__, "error": error, "last_status": job.last_status,
            "saved_at_utc": now.isoformat(),
        }, indent=2), encoding="utf-8")
        for source in (job.log, *job.path.glob("input_*.brep"), *_written_files(arguments)):
            if source.is_file():
                shutil.copyfile(source, kept / source.name)
        surface = _surface(arguments)
        if surface is not None:
            np.savez_compressed(kept / "surface.npz", vertices=np.asarray(surface["vertices"], dtype=float),
                                faces=np.asarray(surface["faces"], dtype=np.int64))
    except (OSError, TypeError, ValueError):
        logger.warning("The files of the failed job were not kept in %s", kept, exc_info=True)
        return None
    return kept


def _written_files(arguments: tuple[Any, ...]) -> list[Path]:
    """The files that the job had to write, such as a rejected STEP file."""
    return [Path(one) for one in arguments if isinstance(one, str) and Path(one).is_absolute()]


def _surface(arguments: tuple[Any, ...]) -> dict[str, Any] | None:
    """The surface of a topology result, from which its CAD body is made."""
    result = arguments[0] if arguments and isinstance(arguments[0], dict) else {}
    surface = result.get("recovered_shape")
    complete = isinstance(surface, dict) and surface.get("vertices") is not None and surface.get("faces") is not None
    return surface if complete else None
