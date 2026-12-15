# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Reproducible study command history: record, replay, serialize, and export to Python script."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class CommandRecord:
    """One recorded mutation against a ``Study``."""

    action: str
    params: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "params": dict(self.params), "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CommandRecord":
        return cls(
            action=str(data.get("action") or ""),
            params=dict(data.get("params") or {}),
            timestamp=str(data.get("timestamp") or ""),
        )


class StudyCommandHistory:
    """Ordered log of study construction commands supporting regeneration and Python export."""

    def __init__(self, records: list[CommandRecord] | None = None) -> None:
        self.records: list[CommandRecord] = list(records or [])

    def record(self, action: str, **params: Any) -> CommandRecord:
        entry = CommandRecord(action=str(action), params=dict(params))
        self.records.append(entry)
        return entry

    def clear(self) -> None:
        self.records.clear()

    def pop(self) -> CommandRecord | None:
        return self.records.pop() if self.records else None

    def to_list(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.records]

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.write_text(json.dumps(self.to_list(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "StudyCommandHistory":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([CommandRecord.from_dict(item) for item in raw])

    def regenerate(self, *, kind: str = "fea", name: str = "Regenerated Study") -> Any:
        """Rebuild a ``Study`` from scratch by replaying all recorded commands."""
        from pylcss.cae.studies.model import Study

        study = Study(kind, name)
        for rec in self.records:
            act = rec.action
            p = rec.params
            if act == "create_study":
                study = Study(str(p.get("kind", kind)), str(p.get("name", name)))
            elif act == "add_part":
                part = study.add_part(str(p.get("name", "Part")))
                if p.get("geometry"):
                    part.geometry.update(p["geometry"])
                if p.get("material"):
                    part.material.update(p["material"])
                if p.get("section"):
                    part.section.update(p["section"])
            elif act == "set_mesh":
                study.mesh.update(p)
            elif act == "set_solver":
                study.solver.update(p)
            elif act == "set_units":
                study.unit_system = str(p.get("unit_system", "mm-t-s-MPa-N"))
            elif act == "set_model_space":
                study.model_space = str(p.get("model_space", "3D"))
            elif act == "add_support":
                sup = study.add_support(str(p.get("name", "")), str(p.get("support_type", "Fixed")))
                if p.get("settings"):
                    sup.update(p["settings"])
                if p.get("selection"):
                    sup.selection.update(p["selection"])
            elif act == "add_load":
                ld = study.add_load(str(p.get("name", "")), str(p.get("load_type", "Force")))
                if p.get("settings"):
                    ld.update(p["settings"])
                if p.get("selection"):
                    ld.selection.update(p["selection"])
            elif act == "add_coordinate_system":
                study.add_coordinate_system(**p)
            elif act == "add_reference_point":
                study.add_reference_point(**p)
            elif act == "add_amplitude":
                study.add_amplitude(**p)
            elif act == "add_constraint":
                study.add_constraint(dict(p))
            elif act == "add_step":
                study.add_step(dict(p))
            elif act == "add_keyword_edit":
                study.keyword_edits.append(dict(p))
        return study

    def export_python_script(self) -> str:
        """Render the command history as a standalone executable Python script."""
        lines = [
            '"""Auto-generated PyLCSS parametric FEA automation script."""',
            "from pylcss.cae.studies import Study, run_study",
            "",
            'study = Study("fea", "Automated Study")',
        ]
        for rec in self.records:
            act = rec.action
            p = rec.params
            if act == "create_study":
                lines.append(f'study = Study({p.get("kind", "fea")!r}, {p.get("name", "Study")!r})')
            elif act == "add_part":
                lines.append(f'part = study.add_part({p.get("name", "Part")!r})')
                if p.get("geometry"):
                    lines.append(f"part.geometry.update({p['geometry']!r})")
                if p.get("material"):
                    lines.append(f"part.material.update({p['material']!r})")
                if p.get("section"):
                    lines.append(f"part.section.update({p['section']!r})")
            elif act == "set_mesh":
                lines.append(f"study.mesh.update({p!r})")
            elif act == "set_solver":
                lines.append(f"study.solver.update({p!r})")
            elif act == "set_units":
                lines.append(f'study.unit_system = {p.get("unit_system", "mm-t-s-MPa-N")!r}')
            elif act == "set_model_space":
                lines.append(f'study.model_space = {p.get("model_space", "3D")!r}')
            elif act == "add_support":
                lines.append(f'sup = study.add_support({p.get("name", "")!r}, {p.get("support_type", "Fixed")!r})')
                if p.get("settings"):
                    lines.append(f"sup.update({p['settings']!r})")
                if p.get("selection"):
                    lines.append(f"sup.selection.update({p['selection']!r})")
            elif act == "add_load":
                lines.append(f'ld = study.add_load({p.get("name", "")!r}, {p.get("load_type", "Force")!r})')
                if p.get("settings"):
                    lines.append(f"ld.update({p['settings']!r})")
                if p.get("selection"):
                    lines.append(f"ld.selection.update({p['selection']!r})")
            elif act == "add_amplitude":
                lines.append(f"study.add_amplitude(**{p!r})")
            elif act == "add_constraint":
                lines.append(f"study.add_constraint({p!r})")
            elif act == "add_step":
                lines.append(f"study.add_step({p!r})")
            elif act == "add_keyword_edit":
                lines.append(f"study.keyword_edits.append({p!r})")
        lines.extend([
            "",
            'if __name__ == "__main__":',
            "    result = run_study(study)",
            '    primary = result.primary or {}',
            '    print("Status:", primary.get("external_status"))',
            '    print("Peak displacement (mm):", primary.get("peak_displacement"))',
            '    print("Peak stress (MPa):", primary.get("peak_stress_nodal"))',
        ])
        return "\n".join(lines) + "\n"


__all__ = [
    "CommandRecord",
    "StudyCommandHistory",
]
