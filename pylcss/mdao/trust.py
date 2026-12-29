# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Remember which model files this user created or approved.

Trained surrogates are pickles, and unpickling runs code. A file is trusted when
its content was written by this installation or approved by the user; copying,
editing, or replacing it changes the digest and removes the trust.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

from pylcss.config import USER_DATA_DIR

logger = logging.getLogger(__name__)

_REGISTRY_NAME = "trusted_files.json"


class UntrustedModelError(RuntimeError):
    """Raised instead of loading a model file nobody on this PC has approved."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        super().__init__(
            f"{self.path.name} was trained on another computer. Opening it can run code from its "
            "author, so it needs your approval."
        )


def file_digest(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 digest of a file's content."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def is_trusted(path: str | os.PathLike[str]) -> bool:
    """Return whether this exact file content was created or approved here."""
    return file_digest(path) in _load()


def trust_file(path: str | os.PathLike[str]) -> None:
    """Record the current content of ``path`` as created or approved here."""
    digests = _load()
    digest = file_digest(path)
    if digest in digests:
        return
    from pylcss.io_manager.project_io import atomic_json_dump

    registry = _registry_path()
    registry.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_dump({"sha256": sorted(digests | {digest})}, registry)


def _registry_path() -> Path:
    return Path(USER_DATA_DIR) / _REGISTRY_NAME


def _load() -> set[str]:
    try:
        content = json.loads(_registry_path().read_text(encoding="utf-8"))
        return {str(item) for item in content["sha256"]}
    except FileNotFoundError:
        return set()
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("The list of trusted model files cannot be read.", exc_info=True)
        return set()


__all__ = ["UntrustedModelError", "file_digest", "is_trusted", "trust_file"]
