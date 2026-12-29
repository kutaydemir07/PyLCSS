# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Command line for CAE studies: run, check, export-inp, info."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence


def _summary_payload(study_result: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": study_result.kind,
        "elapsed_s": study_result.elapsed_s,
        "cases": {},
    }
    for cname, data in study_result.results.items():
        if not isinstance(data, dict):
            continue
        if data.get("type") == "crash":
            from pylcss.cae.crash.evaluation import crash_values

            out["cases"][cname] = {"status": data["external_status"], **crash_values(data),
                                   "work_dir": data["work_dir"], "warnings": data["warnings"]}
            continue
        out["cases"][cname] = {
            "status": data.get("external_status"),
            "peak_displacement": data.get("peak_displacement"),
            "peak_stress_nodal": data.get("peak_stress_nodal"),
            "min_safety_factor": data.get("min_safety_factor"),
            "min_temperature": data.get("min_temperature"),
            "max_temperature": data.get("max_temperature"),
            "modal_frequencies_hz": data.get("modal_frequencies_hz") or data.get("frequencies_hz"),
            "buckling_factors": data.get("buckling_factors"),
            "input_file": data.get("input_file"),
            "frd_file": data.get("frd_file"),
            "warnings": data.get("warnings", []),
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pylcss.cae.cli",
        description="PyLCSS headless CAE study runner, validator, and CalculiX deck exporter.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a .study file headlessly and print/save JSON summary.")
    p_run.add_argument("study", help="Path to .study file")
    p_run.add_argument("--work-dir", default="", help="Optional solver work directory")
    p_run.add_argument("--out-json", default="", help="Optional path to save summary JSON")

    p_check = sub.add_parser("check", help="Validate a .study file (and optionally check CalculiX deck).")
    p_check.add_argument("study", help="Path to .study file")

    p_exp = sub.add_parser("export-inp", help="Write CalculiX .inp deck(s) without running the solver.")
    p_exp.add_argument("study", help="Path to .study file")
    p_exp.add_argument("--out-dir", required=True, help="Output folder for .inp files")

    p_info = sub.add_parser("info", help="Print structured metadata for a .study file.")
    p_info.add_argument("study", help="Path to .study file")

    args = parser.parse_args(argv)
    from pylcss.cae.solver_backends.base import SolverBackendError
    from pylcss.cae.studies import StudyError

    try:
        return _run_command(args)
    except (OSError, StudyError, SolverBackendError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _run_command(args: argparse.Namespace) -> int:
    from pylcss.cae.studies import Study, run_study

    study_path = Path(args.study)
    study = Study.load(study_path)
    for note in study.load_notes:
        print(note, file=sys.stderr)

    if args.command == "info":
        info = {
            "name": study.name,
            "kind": study.kind,
            "elements": study.mesh.get_property("mesh_type"),
            "parts": [p.name for p in study.parts],
            "supports": [s.name() for s in study.supports],
            "loads": [l.name() for l in study.loads],
            "steps": len(study.steps),
            "analysis_type": study.solver.get_property("analysis_type") if study.solver.has_property("analysis_type") else None,
            "issues": study.issues(),
        }
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "check":
        issues = study.issues()
        print(json.dumps({"valid": not issues, "issues": issues}, indent=2))
        return 0 if not issues else 2

    if args.command == "export-inp":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res = run_study(study, input_file_dir=str(out_dir))
        summary = _summary_payload(res)
        print(json.dumps(summary, indent=2, default=str))
        return 0

    if args.command == "run":
        if args.work_dir and study.solver.has_property("external_work_dir"):
            study.solver.set_property("external_work_dir", str(Path(args.work_dir).resolve()))
        res = run_study(study)
        summary = _summary_payload(res)
        text = json.dumps(summary, indent=2, default=str)
        if args.out_json:
            Path(args.out_json).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
