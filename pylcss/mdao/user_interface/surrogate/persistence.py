# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Save and load the Surrogates page."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pylcss.io_manager.data_io import DataExporter
from pylcss.io_manager.project_io import atomic_json_dump, load_json_object
from pylcss.mdao.surrogate_modeling.storage import (
    PROJECT_FOLDER,
    copy_to_project,
    restore_from_project,
)
from pylcss.mdao.system_modeling.model import load_surrogate
from pylcss.mdao.trust import UntrustedModelError, trust_file
from pylcss.project.records import read_record, write_record
from pylcss.translation import tr, tr_message

from .node_binding import NodeBinding
from .samples import Samples

logger = logging.getLogger(__name__)

__all__ = ["SurrogatePersistenceMixin"]

_SETTINGS_FILE = "surrogate_settings.json"
_DATA_FILE = "surrogate_data.npz"
_MODEL_FILE = f"{PROJECT_FOLDER}/trained_model.joblib"  # trained, but no block uses it
_ARRAYS = ("X_train", "y_train", "X_test", "y_test")


class SurrogatePersistenceMixin:
    """What a project keeps of the page."""

    def project_data(self) -> dict[str, Any]:
        """Return the settings that belong to a saved project."""
        return {
            **self.settings_panel.project_data(),
            "custom_architecture": self.results.architecture(),
        }

    def save_to_folder(self, folder_path: str | Path) -> list[str]:
        """Save settings and attached models; returns one sentence per lost model."""
        missing = copy_to_project(
            (path for _node, path in self._attached_files()), folder_path
        )
        atomic_json_dump(self.project_data(), Path(folder_path) / _SETTINGS_FILE)
        return [
            tr("The surrogate file {path} is missing. Train that surrogate again.", path=path)
            for path in missing
        ]

    def load_from_folder(self, folder_path: str | Path) -> None:
        """Load the settings and attached models from a folder.

        The systems must have been loaded before. Model files are only copied;
        nothing in them runs until the system model is built.
        """
        for node, path in self._attached_files():
            node.set_property(
                "surrogate_model_path",
                restore_from_project(path, folder_path),
                push_undo=False,
            )
        self.refresh_nodes()
        path = Path(folder_path) / _SETTINGS_FILE
        if not path.exists():
            return
        data = load_json_object(path)
        self.settings_panel.show_project_data(data)
        self.results.set_architecture(data.get("custom_architecture") or {})

    def result_identity(self) -> tuple[Any, ...]:
        """What makes up the samples and the trained surrogate; empty without samples."""
        if self.samples is None:
            return ()
        return self.samples.X, self.samples.y, self.current_metrics, self._attached

    def save_result(self, folder_path: str | Path) -> None:
        """Save the samples and the surrogate trained with them."""
        samples = self.samples
        if samples is None:
            return
        binding = samples.binding
        block = next(
            (
                (index, node.name())
                for index, node in self._function_blocks()
                if node is binding.node
            ),
            None,
        )
        write_record(
            Path(folder_path) / _DATA_FILE,
            {
                "data": dict(
                    zip(_ARRAYS, (samples.X, samples.y, samples.X_test, samples.y_test))
                ),
                "block": block,
                "system": binding.system,
                "input_names": binding.input_names,
                "output_names": binding.output_names,
                "code": binding.code,
                "data_request": samples.runs,
                "failed_runs": samples.failed,
                "designs": samples.designs,
                "origin": samples.origin,
                "file_info": samples.file,
                "metrics": self.current_metrics,
                "losses": self.results.losses(),
                "attached": self._attached,
            },
        )
        if self.current_model is not None and not self._attached:
            path = Path(folder_path) / _MODEL_FILE
            path.parent.mkdir(exist_ok=True)
            DataExporter.to_pickle(path, self.current_model)
            trust_file(path)

    def load_result(self, folder_path: str | Path) -> list[str]:
        """Show the saved samples and surrogate; returns what could not be restored.

        A surrogate that was not trained or approved on this computer stays closed,
        because opening it can run code. Its scores are shown all the same.
        """
        path = Path(folder_path) / _DATA_FILE
        if not path.is_file():
            return []
        saved = read_record(path)
        node = next(
            (
                node
                for index, node in self._function_blocks()
                if (index, node.name()) == saved["block"]
            ),
            None,
        )
        if node is None:
            return [tr("The samples of the surrogate belong to a block that is missing.")]
        self.samples = Samples(
            NodeBinding(
                node, saved["system"], saved["input_names"], saved["output_names"], saved["code"]
            ),
            *(saved["data"][name] for name in _ARRAYS),
            failed=saved["failed_runs"],
            runs=saved["data_request"],
            # Earlier versions did not store these two.
            designs=saved.get("designs"),
            origin=saved.get("origin"),
            # They stored several lines, the first one with the name of the file.
            file=saved["file_info"].partition("\n")[0] if saved["data_request"] is None else "",
        )
        self.select_function(node)
        if saved["metrics"] is None:
            self._show_stopped()
            return []
        model, notes = self._open_surrogate(
            node.get_property("surrogate_model_path") if saved["attached"] else _MODEL_FILE,
            folder_path,
        )
        self.results.show_losses(saved["losses"])
        self._show_result(model, saved["metrics"])
        if saved["attached"] and model is not None:
            self._show_in_use()
        return notes

    def _open_surrogate(
        self, file: str | None, folder_path: str | Path
    ) -> tuple[Any | None, list[str]]:
        """Return the surrogate, or None and the reason."""
        try:
            return load_surrogate(str(file), folder_path), []
        except UntrustedModelError:
            return None, [
                tr("The trained surrogate was not made on this computer, so it stays closed.")
            ]
        except Exception as exc:
            logger.warning("The trained surrogate could not be opened", exc_info=True)
            return None, [tr("The trained surrogate could not be opened: {exc}", exc=tr_message(exc))]

    def _function_blocks(self) -> list[tuple[int, Any]]:
        """Every function block with the number of its system."""
        if self.modeling_widget is None:
            return []
        return [
            (index, node)
            for index, system in enumerate(self.modeling_widget.system_manager.systems)
            for node in system["graph"].all_nodes()
            if node.type_.startswith("com.pfd.custom_block")
        ]

    def _attached_files(self) -> list[tuple[Any, str]]:
        """Return every block with a surrogate file, in all systems."""
        return [
            (node, path)
            for _index, node in self._function_blocks()
            if (path := str(node.get_property("surrogate_model_path") or "").strip())
        ]
