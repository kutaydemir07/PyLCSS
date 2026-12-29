# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What can be done with a shape or size optimization result."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtWidgets

from pylcss.cae.studies.geometry import cad_solids
from pylcss.cae.studies.project import derive_study
from pylcss.cae.studies.settings import StudyError
from pylcss.translation import stored, tr, tr_message, tr_n
from pylcss.user_interface.common.file_saving import save_file, with_ending
from pylcss.user_interface.common.language import listed

from .sessions import StudySession


class ShapeResultMixin:
    """Takes over, exports and checks the optimized shape."""

    def export_shape_opt_stl(self) -> None:
        """Export the surface of a shape or size optimization as STL."""
        if self.study is None or self.study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        opt = (payload or {}).get("shape_opt") if isinstance(payload, dict) else None
        comp_meshes = (opt or {}).get("morphed_component_meshes") or []
        meshes = [entry["mesh"] for entry in comp_meshes if entry.get("mesh") is not None]
        if not meshes and isinstance(payload, dict) and payload.get("mesh") is not None:
            meshes = [payload["mesh"]]
        if not meshes:
            self.statusBar().showMessage(tr("There is no surface to export."), 8000)
            return
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.study.name).strip("_") or "optimized"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export the design as STL"), f"{safe}_optimized.stl", tr("STL files (*.stl)")
        )
        if not path:
            return
        from pylcss.cae.studies.shape_optimization import export_morphed_meshes_stl

        path = with_ending(path, ".stl")
        if save_file(self, path, lambda path: export_morphed_meshes_stl(meshes, path)):
            self.timeline.add_event(tr("Exported {path}", path=path))

    def apply_shape_opt_parameters(self) -> None:
        """Set the best CAD dimensions in the study."""
        if self.study is None or self.study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        opt = (payload or {}).get("shape_opt") if isinstance(payload, dict) else None
        from pylcss.cae.studies.shape_optimization import adopt_dimensions

        try:
            count = adopt_dimensions(self.study, (opt or {}).get("best_variables") or [])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, tr("Apply the dimensions to the study"), tr_message(exc))
            return
        self._set_modified()
        self.cache.clear()
        message = tr_n("Applied {count} dimension to the study.", "Applied {count} dimensions to the study.", count)
        self.statusBar().showMessage(message)
        self.timeline.add_event(message)

    def export_shape_opt_step(self) -> None:
        """Export the result of a shape or size optimization as STEP."""
        if self.study is None or self.study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case) if self.active_case else self.result.primary
        opt = (payload or {}).get("shape_opt") if isinstance(payload, dict) else None
        if not isinstance(opt, dict):
            self.statusBar().showMessage(tr("Run the study first."), 8000)
            return
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.study.name).strip("_") or "optimized"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export the design as STEP"), f"{safe}_optimized.step", tr("STEP files (*.step *.stp)")
        )
        if not path:
            return
        from pylcss.cae.studies.shape_optimization import export_optimized_study_step

        study = self.study

        details = {}

        def _do_export():
            return export_optimized_study_step(study, opt, path, details=details)

        def _done(saved: Path) -> None:
            faceted = details.get("faceted_parts") or []
            note = " " + tr("Faceted surfaces for {parts}.", parts=listed(faceted)) if faceted else ""
            message = tr("Exported {path}", path=saved) + note
            self.statusBar().showMessage(message, 10000)
            self.timeline.add_event(message)
            opt["step_export"] = dict(details)
            self.refresh_current_page()

        self._run_task(_do_export, _done, tr("Exporting the design"))

    def verify_shape_opt_step(self) -> None:
        """Create a static FEA study of the exported design."""
        study = self.study
        if study is None or study.kind not in {"shape_opt", "size_opt"} or self.result is None:
            return
        payload = self.result.case(self.active_case)
        opt = (payload or {}).get("shape_opt")
        if not isinstance(opt, dict):
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Export geometry for the verification FEA"),
            "verification.step", tr("STEP files (*.step *.stp)"),
        )
        if not path:
            return
        from pylcss.cae.studies.shape_optimization import (
            export_optimized_study_step,
            export_verification_signature,
            map_verification_selections,
        )

        case_names = list(self.result.results)
        model, notes = derive_study(study, "fea", name=stored("{name} (FEA verification)", name=study.name))
        model.description = stored(
            "FEA of the design exported from {name}. Optimization status: {status}.",
            name=study.name, status=opt.get("status") or "Completed")

        def prepare():
            import cadquery as cq

            exported = export_optimized_study_step(study, opt, path, details=details)
            solids = cad_solids(cq.importers.importStep(str(exported)))
            if len(model.parts) > 1 and len(solids) != len(model.parts):
                raise StudyError("Split the bodies into parts before you verify this assembly.")
            for index, part in enumerate(model.parts):
                part.geometry.update({
                    "source": "CAD File", "filepath": str(exported.resolve()),
                    "solid_index": index if len(model.parts) > 1 else -1,
                    "translate_x": 0.0, "translate_y": 0.0, "translate_z": 0.0,
                    "rotation_angle_deg": 0.0,
                })
            unmapped, gap = map_verification_selections(study, opt, model)
            reselect_geometry = bool(unmapped)
            if unmapped:
                notes.append(stored("Pick these faces again on the exported CAD before you run: {faces}.",
                                    faces=listed(unmapped)))
            else:
                notes.append(stored("Supports and loads were moved to the matching exported faces "
                                    "(largest gap {gap:.2g} mm).", gap=gap))
            if details.get("faceted_parts"):
                notes.append(stored("The STEP file has faceted faces on {parts}.",
                                    parts=listed(details["faceted_parts"])))
            for name, deviation in (details.get("surface_deviation") or {}).items():
                if name not in (details.get("faceted_parts") or []):
                    notes.append(stored(
                        "{name}: the smooth STEP surface lies within {max_gap:.2g} mm (mean {mean_gap:.2g} mm) "
                        "of the analyzed mesh.", name=name, max_gap=deviation["max_mm"],
                        mean_gap=deviation["mean_mm"]))
            model.info["optimization_verification"] = {
                **{key: opt.get(key) for key in ("stress_metric", "stress_limit_mpa",
                                               "displacement_limit_mm", "mass_limit_kg",
                                               "safety_factor_min", "frequency_min_hz", "buckling_factor_min",
                                               "response_limits", "bonded_pairs")},
                "cases": case_names,
                "faceted_parts": details.get("faceted_parts", []),
                "signature_includes_scopes": True,
                "manual_scope_review": reselect_geometry,
                "model_signature": export_verification_signature(model),
                "setup_signature": export_verification_signature(model, include_scopes=True),
            }
            return model

        details = {}

        def complete(verified_model):
            specification = verified_model.info["optimization_verification"]
            requires_review = specification["manual_scope_review"] or bool(verified_model.issues())
            report = {
                "status": (stored("Check the verification study") if requires_review
                           else stored("Not verified yet")),
                "study": verified_model.name,
                "faceted_parts": details.get("faceted_parts", []),
            }
            opt["verification"] = report
            opt["step_export"] = dict(details)
            self._add_session(StudySession(verified_model, modified=True, verification_report=report),
                              list(dict.fromkeys(notes)))
            if not requires_review:
                self.run_study()

        self._run_task(prepare, complete, tr("Preparing the verification FEA"))
