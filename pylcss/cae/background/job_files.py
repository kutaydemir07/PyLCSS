# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The files through which the program and the process of a job exchange their data."""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# A job reports {PREVIEW: data} for data that is too large for the status, such as a density field.
PREVIEW = "_preview_payload"

Update = tuple[dict[str, Any], int, int]


class JobFolder:
    """The folder of one job. The program writes the job and reads the rest; its process does the opposite."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.log = self.path / "output.log"
        self.last_status: dict[str, Any] = {}
        self._job = self.path / "job.pkl"
        self._result = self.path / "result.pkl"
        self._error = self.path / "error.json"
        self._status = self.path / "status.json"
        self._preview = self.path / "preview.pkl"
        self._finished = self.path / "finished"
        self._stop = self.path / "stop"
        self._read: dict[Path, tuple[int, int]] = {}

    # -- the job and its result ----------------------------------------------------------
    def write_job(self, function: Callable[..., Any], arguments: tuple[Any, ...]) -> None:
        with self._job.open("wb") as stream:
            _BodyPickler(stream, self.path, "input").dump((function, arguments))

    def read_job(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        """The function and its arguments. Loading the function imports its module."""
        return self._load(self._job)

    def write_result(self, result: Any) -> None:
        with self._result.open("wb") as stream:
            _BodyPickler(stream, self.path, "result").dump(result)

    def read_result(self) -> Any:
        return self._load(self._result)

    def write_error(self, error: BaseException) -> None:
        self._error.write_text(json.dumps(str(error) or type(error).__name__), encoding="utf-8")

    def read_error(self) -> str | None:
        """Why the function failed. None after a success, and if the process ended too early to say it."""
        return json.loads(self._error.read_text(encoding="utf-8")) if self._error.is_file() else None

    def mark_finished(self) -> None:
        """The result or the error is complete. A process can take long to end after that."""
        self._finished.touch()

    @property
    def finished(self) -> bool:
        return self._finished.is_file()

    # -- while the job runs --------------------------------------------------------------
    def ask_to_stop(self) -> None:
        self._stop.touch()

    def stop_asked(self) -> bool:
        return self._stop.exists()

    def report(self, payload: dict[str, Any], step: int, total: int) -> None:
        """Replace the last status or, for a ``PREVIEW``, the last preview."""
        if PREVIEW in payload:
            target, data = self._preview, pickle.dumps((payload[PREVIEW], step, total), pickle.HIGHEST_PROTOCOL)
        else:
            target, data = self._status, json.dumps([payload, step, total]).encode()
        temporary = target.with_suffix(".tmp")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, target)
        except OSError:
            # Windows refuses it while the program reads the last one; the next report comes soon.
            pass

    def updates(self) -> Iterator[Update]:
        """The status and the preview, each only if it is new since the last call."""
        status = self._new_content(self._status)
        if status is not None:
            payload, step, total = json.loads(status)
            self.last_status = payload
            yield payload, step, total
        preview = self._new_content(self._preview)
        if preview is not None:
            yield pickle.loads(preview)

    def _new_content(self, path: Path) -> bytes | None:
        try:
            information = path.stat()
            stamp = information.st_mtime_ns, information.st_ino
            if self._read.get(path) == stamp:
                return None
            content = path.read_bytes()
        except OSError:  # not written yet, or being replaced
            return None
        self._read[path] = stamp
        return content

    def _load(self, path: Path) -> Any:
        with path.open("rb") as stream:
            return _BodyUnpickler(stream, self.path).load()


@contextmanager
def temporary_folder(prefix: str) -> Iterator[Path]:
    """A folder that is deleted at the end."""
    folder = tempfile.TemporaryDirectory(prefix=prefix)
    try:
        yield Path(folder.name)
    finally:
        # Windows keeps the files of a process open for a moment after its end.
        for _attempt in range(20):
            try:
                folder.cleanup()
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            folder.cleanup()


# -- CAD bodies --------------------------------------------------------------------------
class _BodyPickler(pickle.Pickler):
    """Writes CAD bodies as BREP files without triangles, each body once.

    What CadQuery writes on its own cannot always be loaded again for large bodies.
    """

    def __init__(self, stream: Any, folder: Path, prefix: str) -> None:
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self._folder = folder
        self._prefix = prefix
        self._names: dict[int, str] = {}
        # Without CadQuery there are no bodies, and importing it takes seconds.
        cadquery = sys.modules.get("cadquery")
        self._kinds = (cadquery.Shape, cadquery.Workplane) if cadquery else ()

    def persistent_id(self, obj: Any) -> tuple[str, bool, bool] | None:
        if not isinstance(obj, self._kinds):
            return None
        from OCP.BRepTools import BRepTools
        from OCP.TopTools import TopTools_FormatVersion_VERSION_1

        shape = obj.val() if hasattr(obj, "val") else obj
        name = self._names.get(id(shape))
        if name is None:
            name = self._names[id(shape)] = f"{self._prefix}_{len(self._names)}.brep"
            if not BRepTools.Write_s(
                    shape.wrapped, str(self._folder / name), False, False, TopTools_FormatVersion_VERSION_1):
                raise RuntimeError("The CAD body could not be written for the calculation.")
        return name, shape is not obj, bool(shape.forConstruction)


class _BodyUnpickler(pickle.Unpickler):
    def __init__(self, stream: Any, folder: Path) -> None:
        super().__init__(stream)
        self._folder = folder
        self._shapes: dict[str, Any] = {}

    def persistent_load(self, reference: tuple[str, bool, bool]) -> Any:
        import cadquery as cq

        name, is_workplane, for_construction = reference
        if name not in self._shapes:
            self._shapes[name] = cq.Shape.importBrep(str(self._folder / name))
        shape = self._shapes[name]
        shape.forConstruction = for_construction
        return cq.Workplane(obj=shape) if is_workplane else shape
