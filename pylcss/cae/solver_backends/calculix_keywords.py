# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Structured CalculiX .inp keyword tree parser, editor, validator, and round-trip renderer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class KeywordBlock:
    """One CalculiX keyword card and its associated data/comment lines."""

    index: int
    keyword: str
    header: str
    data_lines: list[str] = field(default_factory=list)
    disabled: bool = False
    step_index: int | None = None  # None for model-level cards; 0, 1, ... inside *STEP

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "keyword": self.keyword,
            "header": self.header,
            "data_lines": list(self.data_lines),
            "disabled": self.disabled,
            "step_index": self.step_index,
        }


def parse_calculix_deck(deck_text: str) -> list[KeywordBlock]:
    """Parse a CalculiX ``.inp`` text into an ordered list of ``KeywordBlock`` items."""
    blocks: list[KeywordBlock] = []
    current: KeywordBlock | None = None
    step_counter = -1
    in_step = False
    preamble: list[str] = []

    for raw in deck_text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("*") and not stripped.startswith("**"):
            kw = stripped.split(",", 1)[0].strip().upper()
            if kw == "*STEP":
                step_counter += 1
                in_step = True
            current = KeywordBlock(
                index=len(blocks),
                keyword=kw,
                header=raw,
                data_lines=[],
                disabled=False,
                step_index=step_counter if in_step else None,
            )
            blocks.append(current)
            if kw == "*END STEP":
                in_step = False
        else:
            if current is None:
                preamble.append(raw)
            else:
                current.data_lines.append(raw)

    if preamble:
        blocks.insert(
            0,
            KeywordBlock(
                index=0,
                keyword="**COMMENT",
                header=preamble[0],
                data_lines=preamble[1:],
                step_index=None,
            ),
        )
        for i, blk in enumerate(blocks):
            blk.index = i
    return blocks


def render_calculix_deck(blocks: list[KeywordBlock]) -> str:
    """Serialize ``KeywordBlock`` entries back into a CalculiX ``.inp`` deck."""
    out: list[str] = []
    for blk in blocks:
        if blk.disabled:
            out.append(f"** [DISABLED] {blk.header}")
            for line in blk.data_lines:
                out.append(f"** {line}" if not line.lstrip().startswith("**") else line)
        else:
            out.append(blk.header)
            out.extend(blk.data_lines)
    return "\n".join(out) + "\n"


def apply_keyword_edits(deck_text: str, edits: list[dict[str, Any]]) -> str:
    """Apply declarative keyword edits to a generated CalculiX deck.

    Supported edit dicts:
    - ``{"action": "disable", "index": i}`` or ``{"action": "disable", "keyword": "*DLOAD"}``
    - ``{"action": "replace", "index": i, "header": "...", "data_lines": [...]}``
    - ``{"action": "insert_after", "index": i, "text": "..."}``
    - ``{"action": "insert_before", "keyword": "*STEP", "text": "..."}``
    - ``{"action": "append_model", "text": "..."}`` (inserts right before the first ``*STEP``)
    - ``{"action": "append_step", "step_index": 0, "text": "..."}`` (inserts before ``*END STEP``)
    - ``{"action": "raw_replace", "old": "...", "new": "..."}``
    """
    if not edits:
        return deck_text

    text = deck_text
    for edit in edits:
        action = str(edit.get("action") or "").strip().lower()
        if action == "override_deck":
            override_text = str(edit.get("text") or "")
            if override_text.strip():
                text = override_text
            continue
        if action == "raw_replace":
            old = str(edit.get("old") or "")
            new = str(edit.get("new") or "")
            if old:
                text = text.replace(old, new)
            continue

        blocks = parse_calculix_deck(text)
        if action == "disable":
            if "index" in edit:
                idx = int(edit["index"])
                if 0 <= idx < len(blocks):
                    blocks[idx].disabled = True
            elif "keyword" in edit:
                target_kw = str(edit["keyword"]).strip().upper()
                for blk in blocks:
                    if blk.keyword == target_kw:
                        blk.disabled = True
        elif action == "replace":
            idx = int(edit.get("index", -1))
            if 0 <= idx < len(blocks):
                if "header" in edit:
                    blocks[idx].header = str(edit["header"])
                    blocks[idx].keyword = blocks[idx].header.split(",", 1)[0].strip().upper()
                if "data_lines" in edit:
                    blocks[idx].data_lines = [str(x) for x in edit["data_lines"]]
                if "text" in edit:
                    parsed = parse_calculix_deck(str(edit["text"]))
                    if parsed:
                        blocks[idx : idx + 1] = parsed
        elif action == "insert_after":
            idx = int(edit.get("index", len(blocks) - 1))
            inserted = parse_calculix_deck(str(edit.get("text") or ""))
            pos = max(0, min(idx + 1, len(blocks)))
            blocks[pos:pos] = inserted
        elif action == "insert_before":
            target_kw = str(edit.get("keyword") or "*STEP").strip().upper()
            inserted = parse_calculix_deck(str(edit.get("text") or ""))
            pos = next((i for i, b in enumerate(blocks) if b.keyword == target_kw), len(blocks))
            blocks[pos:pos] = inserted
        elif action == "append_model":
            inserted = parse_calculix_deck(str(edit.get("text") or ""))
            pos = next((i for i, b in enumerate(blocks) if b.keyword == "*STEP"), len(blocks))
            blocks[pos:pos] = inserted
        elif action == "append_step":
            target_step = int(edit.get("step_index", 0))
            inserted = parse_calculix_deck(str(edit.get("text") or ""))
            pos = next(
                (i for i, b in enumerate(blocks) if b.keyword == "*END STEP" and b.step_index == target_step),
                len(blocks),
            )
            blocks[pos:pos] = inserted

        for i, blk in enumerate(blocks):
            blk.index = i
        text = render_calculix_deck(blocks)
    return text


def validate_keyword_blocks(blocks: list[KeywordBlock]) -> list[str]:
    """Return a list of structural issues found in parsed CalculiX keyword blocks."""
    issues: list[str] = []
    step_depth = 0
    for blk in blocks:
        if blk.disabled:
            continue
        if blk.keyword == "*STEP":
            if step_depth > 0:
                issues.append(f"Block {blk.index}: nested *STEP without closing *END STEP.")
            step_depth += 1
        elif blk.keyword == "*END STEP":
            if step_depth == 0:
                issues.append(f"Block {blk.index}: *END STEP without matching *STEP.")
            else:
                step_depth -= 1
        elif blk.keyword == "*ELEMENT":
            for lno, line in enumerate(blk.data_lines, start=1):
                s = line.strip()
                if not s or s.startswith("**"):
                    continue
                entries = [tok for tok in s.rstrip(",").split(",") if tok.strip()]
                if len(entries) > 16:
                    issues.append(
                        f"Block {blk.index} line {lno}: *ELEMENT line has {len(entries)} entries (CalculiX max is 16 per line)."
                    )
    if step_depth != 0:
        issues.append("Unclosed *STEP block (missing *END STEP).")
    return issues


__all__ = [
    "KeywordBlock",
    "apply_keyword_edits",
    "parse_calculix_deck",
    "render_calculix_deck",
    "validate_keyword_blocks",
]
