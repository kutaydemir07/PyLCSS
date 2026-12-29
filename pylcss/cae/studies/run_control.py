# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How a running study says what it does, and how it is stopped."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[dict[str, Any], Any, int, int], None]
CancelCallback = Callable[[], bool]


class StudyCancelled(RuntimeError):
    """The user stopped the run."""


def stage(progress_callback: ProgressCallback | None, text: str, value: int = 0, total: int = 0) -> None:
    """Say what the run does now, with its progress when *total* is known."""
    if progress_callback is None:
        return
    try:
        progress_callback({"status_only": True, "stage": text}, None, value, total)
    except Exception:
        logger.debug("Progress callback failed.", exc_info=True)


def check_cancel(cancel_callback: CancelCallback | None) -> None:
    if cancel_callback is not None and cancel_callback():
        raise StudyCancelled()
