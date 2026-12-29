# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""A system model that can be run, and loading it from its code."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
import hashlib
import importlib.util
import os
from pathlib import Path, PureWindowsPath
import re
import sys
from types import ModuleType
from typing import Any
from uuid import uuid4

from pylcss.config import MODEL_CACHE_DIR, USER_DATA_DIR
from pylcss.mdao.trust import UntrustedModelError, file_digest, is_trusted

from .types import CompiledModel, InputSpec, ModelCallable, OutputSpec

_GENERATED_FUNCTION = re.compile(r"system_function(?:_\d+)?")


class ModelSourceError(ValueError):
    """Raised when generated model source cannot provide one entry point."""


class SurrogateChangedError(RuntimeError):
    """Raised when a surrogate file is not the one the model was built with."""


class SystemModel:
    """A system model that can be called, with its inputs and outputs. :meth:`from_code_string` runs
    the code as normal Python without a sandbox, so it must come from a trusted source.
    """

    def __init__(
        self,
        name: str,
        system_function: ModelCallable,
        inputs: Sequence[Mapping[str, Any]],
        outputs: Sequence[Mapping[str, Any]],
        source_code: str | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Model name must be a non-empty string.")
        if not callable(system_function):
            raise TypeError("system_function must be callable.")

        self.name = name.strip()
        self.system_function = system_function
        self.inputs = _copy_specs(inputs, "input")
        self.outputs = _copy_specs(outputs, "output")
        self.source_code = source_code

    @classmethod
    def from_code_string(
        cls,
        name: str,
        code_string: str,
        inputs: Sequence[Mapping[str, Any]],
        outputs: Sequence[Mapping[str, Any]],
    ) -> SystemModel:
        """Import trusted code and create a model that worker processes can import too."""

        module = _load_source_module(code_string)
        system_function = _find_entry_point(module)
        return cls(name, system_function, inputs, outputs, code_string)

    @classmethod
    def from_models(
        cls,
        models: Sequence[CompiledModel],
        merged_name: str = "Merged",
        *,
        every_output: bool = False,
    ) -> SystemModel:
        """Create one executable model from one or more compiled models."""

        if not models:
            raise ValueError("There is no model to merge.")
        if len(models) == 1:
            model = models[0]
            return cls.from_code_string(
                model["name"],
                model["code"],
                model["inputs"],
                model["outputs"],
            )

        from .merge import create_merged_model

        merged = create_merged_model(models, every_output=every_output)
        return cls.from_code_string(
            merged_name,
            merged["code"],
            merged["inputs"],
            merged["outputs"],
        )

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        """Evaluate the model exactly once."""

        result = self.system_function(**kwargs)
        if not isinstance(result, Mapping):
            raise TypeError(
                f"Model {self.name!r} returned {type(result).__name__}; "
                "expected a mapping of names to values."
            )
        return dict(result)


def load_source_function(
    source: str, function_name: str | None = None
) -> Callable[..., Any]:
    """Import the code of a model from a file."""

    module = _load_source_module(source)
    if function_name is None:
        return _find_entry_point(module)
    function = getattr(module, function_name, None)
    if not callable(function):
        raise ModelSourceError(
            f"The model code does not define the function {function_name!r}."
        )
    return function


def surrogate_folder() -> Path:
    """Folder of all trained surrogates; setup moves older ones here too."""
    return Path(USER_DATA_DIR) / "data_surrogate"


def resolve_surrogate_path(path: str, base_dir: str | Path | None = None) -> Path:
    """Find a surrogate by its path, beside the model source, or by its name.

    Blocks made by older versions hold a full path into the program folder, so
    the file name decides once the file is no longer there.
    """
    candidates = [Path(path)]
    if base_dir is not None:
        candidates.append(Path(base_dir) / path)
    candidates.append(surrogate_folder() / PureWindowsPath(path).name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Surrogate model not found: {path}")


def load_surrogate(
    path: str,
    base_dir: str | Path,
    digest: str | None = None,
    ports: tuple[Sequence[str], Sequence[str]] | None = None,
) -> Any:
    """Load a surrogate that this user trained or approved.

    ``digest`` is the file content at build time. Models saved without one load
    whatever trusted file is at ``path``. ``ports`` are the input and output names
    of the block; a surrogate that knows its own must have been trained for them.
    """
    resolved = resolve_surrogate_path(path, base_dir)
    if digest is not None and file_digest(resolved) != digest:
        raise SurrogateChangedError(
            f"The surrogate file {resolved.name} has changed since the model was started. Start "
            "the model again to use the new file."
        )
    if not is_trusted(resolved):
        raise UntrustedModelError(resolved)
    import joblib

    model = joblib.load(resolved)
    domain = getattr(model, "domain", None)  # estimators from elsewhere have none
    if domain is not None and ports is not None:
        domain.require_ports(*ports)
    return model


def untrusted_surrogates(models: Sequence[Mapping[str, Any]]) -> list[Path]:
    """Return surrogate files that need approval before these models can run.

    Only the ``code`` of each model is read and nothing is executed, so this also
    works on the merged source stored in a project. Missing files are left out;
    loading the model reports them.
    """
    found: dict[Path, None] = {}
    for model in models:
        for path in _surrogate_paths(model["code"]):
            try:
                resolved = resolve_surrogate_path(path)
            except FileNotFoundError:
                continue
            if not is_trusted(resolved):
                found[resolved] = None
    return list(found)


def _surrogate_paths(source: str) -> list[str]:
    paths: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "load_surrogate"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            paths.append(str(node.args[0].value))
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_MODEL_SOURCES"
            for target in node.targets
        ):
            for part in ast.literal_eval(node.value):
                paths.extend(_surrogate_paths(part))
    return paths


def _load_source_module(source: str) -> ModuleType:
    if not isinstance(source, str) or not source.strip():
        raise ModelSourceError("Model source must be a non-empty string.")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:24]
    module_name = f"_pylcss_model_{digest}"
    model_dir = Path(MODEL_CACHE_DIR).resolve()
    model_path = model_dir / f"{module_name}.py"
    compile(source, str(model_path), "exec")
    model_dir.mkdir(parents=True, exist_ok=True)
    _write_source_once(model_path, source)
    if os.fspath(model_dir) not in sys.path:
        sys.path.insert(0, os.fspath(model_dir))
    return _load_module(module_name, model_path)


def _copy_specs(
    specs: Sequence[Mapping[str, Any]],
    kind: str,
) -> list[InputSpec] | list[OutputSpec]:
    copied: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            raise TypeError(f"Model {kind} {index} must be a mapping.")
        item = dict(spec)
        variable_name = item.get("name")
        if not isinstance(variable_name, str) or not variable_name:
            raise ValueError(f"Model {kind} {index} has no valid name.")
        if variable_name in names:
            raise ValueError(f"Duplicate model {kind} name: {variable_name!r}.")
        names.add(variable_name)
        copied.append(item)
    return copied  # type: ignore[return-value]


def _write_source_once(path: Path, source: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != source:
            raise ModelSourceError(f"Two different models use the same cache file {path}.")
        return

    temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary_path.write_text(source, encoding="utf-8", newline="\n")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _load_module(module_name: str, path: Path) -> ModuleType:
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ModelSourceError(f"Cannot create an import specification for {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _find_entry_point(module: ModuleType) -> ModelCallable:
    exact = getattr(module, "system_function", None)
    if callable(exact):
        return exact

    candidates: list[Callable[..., Any]] = [
        value
        for name, value in vars(module).items()
        if _GENERATED_FUNCTION.fullmatch(name) and callable(value)
    ]
    if len(candidates) != 1:
        raise ModelSourceError(
            "The model code must define 'system_function' or exactly one 'system_function_<number>'."
        )
    return candidates[0]


__all__ = [
    "ModelSourceError",
    "SurrogateChangedError",
    "SystemModel",
    "load_source_function",
    "load_surrogate",
    "resolve_surrogate_path",
    "untrusted_surrogates",
]
