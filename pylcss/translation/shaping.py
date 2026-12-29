# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Arabic text for programs that draw one letter after the other, from left to right.

Qt joins the letters and orders the words itself. VTK does not: it needs the joined
form of every letter, and the letters in the order in which they stand on the screen.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

__all__ = ["has_arabic", "visual_text"]

_ARABIC = "\u0600-\u06ff\u0750-\u077f"
_LETTERS = re.compile(f"[{_ARABIC}]")
# Text that keeps its direction from left to right: a number with its sign and unit, a formula, a Latin name.
_KEPT = re.compile(
    rf"(?:[+\-\u2212\u00b1](?=\w))?[^\W{_ARABIC}](?:[^{_ARABIC}\u2066-\u2069\n]*[^\W{_ARABIC}])?(?:(?<=\d)\s?[%\u00b0])?"
)
_ISOLATE = re.compile("[\u2066-\u2068]([^\u2066-\u2069]*)\u2069")
_MIRRORED = str.maketrans("()[]{}<>\u00ab\u00bb", ")(][}{><\u00bb\u00ab")
_TATWEEL = "\u0640"


def has_arabic(text: str) -> bool:
    return _LETTERS.search(text) is not None


@lru_cache(maxsize=1)
def _forms() -> dict[str, dict[str, str]]:
    """The joined forms of every letter, and of lam with alef, as Unicode lists them."""
    forms: dict[str, dict[str, str]] = {}
    for code in range(0xFE80, 0xFEFD):
        kind, *letters = unicodedata.decomposition(chr(code)).split()
        base = "".join(chr(int(letter, 16)) for letter in letters)
        forms.setdefault(base, {})[kind.strip("<>")] = chr(code)
    return forms


def _joins_next(letter: str) -> bool:
    return letter == _TATWEEL or "initial" in _forms().get(letter, ())


def _joins_previous(letter: str) -> bool:
    return letter == _TATWEEL or "final" in _forms().get(letter, ())


def _joined(text: str) -> str:
    """Every letter in its isolated, initial, medial or final form. Vowel marks are left out."""
    letters = [letter for letter in text if not unicodedata.combining(letter)]
    units: list[str] = []
    for letter in letters:
        if units and units[-1] == "\u0644" and units[-1] + letter in _forms():
            units[-1] += letter
        else:
            units.append(letter)
    shown = []
    for index, unit in enumerate(units):
        after = index > 0 and _joins_next(units[index - 1]) and _joins_previous(unit)
        before = index + 1 < len(units) and _joins_next(unit) and _joins_previous(units[index + 1])
        kind = {(True, True): "medial", (True, False): "final", (False, True): "initial"}.get((after, before), "isolated")
        shown.append(_forms().get(unit, {}).get(kind, unit))
    return "".join(shown)


def _visual_line(line: str) -> str:
    kept: list[str] = []

    def keep(text: str) -> str:
        """A character that stands for *text*, which is put back at the end."""
        kept.append(text)
        return chr(0xE000 + len(kept) - 1)

    line = _ISOLATE.sub(lambda part: keep(visual_text(part[1])), line)
    line = _KEPT.sub(lambda part: keep(part[0]), line)
    shown = _joined(line)[::-1].translate(_MIRRORED)
    return "".join(kept[ord(sign) - 0xE000] if 0 <= ord(sign) - 0xE000 < len(kept) else sign for sign in shown)


def visual_text(text: str) -> str:
    """*text* with joined Arabic letters, in the order of the screen. Other text stays as it is."""
    if not has_arabic(text):
        return re.sub("[\u2066-\u2069]", "", text)
    return "\n".join(_visual_line(line) for line in text.split("\n"))
