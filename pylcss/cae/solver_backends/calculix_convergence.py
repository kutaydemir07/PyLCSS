# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Read from the .sta and .cvg files of CalculiX how far a run came."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pylcss.cae.solver_backends.calculix_increments import read_deck_steps


def _read_sta(sta_path: Path) -> list[dict[str, Any]]:
    """Read the increments from a ``.sta`` file."""
    if not sta_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in sta_path.read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = line.strip().split()
        if len(tokens) < 7 or not tokens[0].isdigit() or not tokens[1].isdigit():
            continue
        attempt_tok = tokens[2]
        converged = not attempt_tok.upper().endswith("U")
        try:
            rows.append(
                {
                    "step": int(tokens[0]),
                    "increment": int(tokens[1]),
                    "attempt": attempt_tok,
                    "converged": converged,
                    "iterations": int(tokens[3]),
                    "total_time": float(tokens[4].replace("D", "E").replace("d", "e")),
                    "step_time": float(tokens[5].replace("D", "E").replace("d", "e")),
                    "increment_size": float(tokens[6].replace("D", "E").replace("d", "e")),
                }
            )
        except ValueError:
            continue
    return rows


def _read_cvg(cvg_path: Path) -> list[dict[str, Any]]:
    """Read the iterations from a ``.cvg`` file."""
    if not cvg_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in cvg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = line.strip().split()
        if len(tokens) < 7 or not tokens[0].isdigit() or not tokens[1].isdigit():
            continue
        try:
            rows.append(
                {
                    "step": int(tokens[0]),
                    "increment": int(tokens[1]),
                    "attempt": int(tokens[2]),
                    "iteration": int(tokens[3]),
                    "contact_elements": int(tokens[4]),
                    "resid_force_pct": float(tokens[5].replace("D", "E").replace("d", "e")),
                    "corr_disp_pct": float(tokens[6].replace("D", "E").replace("d", "e")),
                }
            )
        except ValueError:
            continue
    return rows


def step_convergence(
    work_dir: Path, job_name: str, warnings: list[str], *, failed_returncode: int = 0
) -> dict[str, Any]:
    """Read the ``.sta`` and ``.cvg`` files and check that every step was finished."""
    sta_rows = _read_sta(work_dir / f"{job_name}.sta")
    cvg_rows = _read_cvg(work_dir / f"{job_name}.cvg")
    converged_rows = [r for r in sta_rows if r.get("converged")]
    if converged_rows:
        step_time: float | None = converged_rows[-1]["step_time"]
    elif sta_rows:
        step_time = 0.0
    else:
        step_time = None
    # The step of the last converged increment (of the first one if none converged)
    # is complete once it reaches the step time written in the input deck.
    inp_path = work_dir / f"{job_name}.inp"
    steps = read_deck_steps(inp_path.read_text(encoding="utf-8", errors="replace")) if inp_path.is_file() else []
    step_no = int((converged_rows or sta_rows)[-1].get("step") or 1) if sta_rows else 1
    period = (steps[step_no - 1].period if 1 <= step_no <= len(steps) else 0.0) or 1.0
    converged = failed_returncode == 0
    if step_time is not None and step_time < period * (1.0 - 1e-4):
        converged = False
        stop = (f"CalculiX stopped at step time {step_time:.4g} of {period:.4g} and did not apply the full load. "
                "Read the solver log, then use smaller increments or a smaller load.")
        warnings.append(f"Step {step_no}: {stop}" if len(steps) > 1 else stop)
    elif failed_returncode != 0:
        converged = False
        warnings.append(
            f"CalculiX exited with code {failed_returncode}; the results of the last written "
            "increment were loaded."
        )
    return {
        "converged": converged,
        "failed_with_results": bool(failed_returncode != 0),
        "step_time_reached": step_time if step_time is not None else (0.0 if failed_returncode else period),
        "step_summary": sta_rows,
        "convergence_history": cvg_rows,
    }
