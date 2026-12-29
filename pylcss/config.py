# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""
Settings that all of PyLCSS uses.

It holds the folders PyLCSS writes to, the logging setup and the default values of the optimization pages.
"""

import logging
import os
import sys
from typing import Optional, TextIO


# ============================================================================
# FOLDERS
# ============================================================================

# The pylcss folder, where this file is
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _user_data_dir() -> str:
    """Folder for files PyLCSS writes itself: logs, runs and trained surrogates.

    It is outside the program folder, which an update replaces and which may
    be read-only.
    """
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local"
        )
    else:
        root = os.environ.get("XDG_DATA_HOME") or os.path.join(
            os.path.expanduser("~"), ".local", "share"
        )
    return os.path.join(root, "PyLCSS")


USER_DATA_DIR = _user_data_dir()

# Generated code must go to a folder that is writable after installation.
_CACHE_ROOT = (
    os.path.dirname(USER_DATA_DIR)
    if os.name == "nt"
    else os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
)
MODEL_CACHE_DIR = os.path.join(_CACHE_ROOT, "PyLCSS", "models")

# ============================================================================
# LOGGING
# ============================================================================

# DEBUG, INFO, WARNING, ERROR or CRITICAL
DEFAULT_LOG_LEVEL = logging.INFO

# Log format string
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# The Windows launcher names the same files when the application stops early.
LOG_DIR = os.path.join(USER_DATA_DIR, "logs")
LOG_FILE_PATH: Optional[str] = os.path.join(LOG_DIR, "pylcss.log")
CRASH_LOG_PATH = os.path.join(LOG_DIR, "pylcss_crash.log")
MAX_LOG_BYTES = 5 * 1024 * 1024


# ============================================================================
# LOGGING SETUP
# ============================================================================

def open_log_file(path: str) -> TextIO:
    """Open *path* for appending, and first set a large file aside as ``.1``.

    The size is checked only here. Rotating while the application runs fails
    on Windows when a second PyLCSS process has the same file open.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        if os.path.getsize(path) > MAX_LOG_BYTES:
            os.replace(path, f"{path}.1")
    except OSError:
        pass
    return open(path, "a", encoding="utf-8", errors="replace", buffering=1)


def setup_logging(level: int = DEFAULT_LOG_LEVEL, 
                  log_file: Optional[str] = LOG_FILE_PATH) -> None:
    """
    Set up logging for the whole application.
    
    Args:
        level: Logging level (logging.DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file
    """
    handlers = []
    
    # 1. Stream handler when a console is attached. ``pythonw.exe`` and
    # PyInstaller windowed applications have no stderr (it is None).
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    
    # 2. File Handler with UTF-8 support
    if log_file:
        try:
            handlers.append(logging.StreamHandler(open_log_file(log_file)))
        except OSError as e:
            if sys.stderr is not None:
                print(
                    f"The log file could not be opened: {e}",
                    file=sys.stderr,
                )
    
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=handlers,
        force=True  # Override any existing configuration
    )
    
    # Set specific loggers to appropriate levels
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('skfem').setLevel(logging.WARNING)
    logging.getLogger('skfem.assembly').setLevel(logging.WARNING)
    logging.getLogger('skfem.assembly.basis').setLevel(logging.WARNING)
    logging.getLogger('skfem.assembly.form').setLevel(logging.WARNING)
    logging.getLogger('skfem.utils').setLevel(logging.WARNING)
    logging.getLogger('ngsolve').setLevel(logging.WARNING)

    logger = logging.getLogger(__name__)
    logger.info(f"PyLCSS logging initialized at level: {logging.getLevelName(level)}")
