# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The language of the texts on screen.

The code is written in English. A text that is shown goes through :func:`tr`, which looks
it up in the catalog of the chosen language and returns the English text if it is missing.

* ``tr("{count} faces selected", count=3)`` for a text; never an f-string, because the
  catalog holds the text with its placeholders.
* ``tr_n("{count} face", "{count} faces", 3)`` when the text depends on a number.
* ``tr_c("verb", "Load")`` when one English word needs several translations.
* ``tr_name("Force 2")`` for a name that the program gave to an item. It is stored in English.
* ``mid_sentence(tr("Fixed support"))`` for a label inside a sentence.
* ``stored("Split {name}", name=name)`` for a text that goes into a project file.
* ``percentage("99%")`` for a percentage that stands alone.
* ``tr_message(str(error))`` for a text made by the calculation code. That code knows
  nothing of languages: its messages are stored in projects and log files, so they stay
  English and are translated when they are shown.

Whatever is saved, compared or used as a key stays English. A list box keeps the value as
the data of its entries, and :func:`english` gives the source of a translated text.

The language is read once at the start (:func:`start_language`), because many texts are
created when a module is loaded. ``scripts/translations.py`` updates the catalogs.
"""

from __future__ import annotations

import gettext
import logging
import re
import string
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

__all__ = [
    "LANGUAGES",
    "N_",
    "SOURCE_LANGUAGE",
    "Text",
    "current_language",
    "english",
    "in_english",
    "is_right_to_left",
    "mid_sentence",
    "percentage",
    "start_language",
    "stored",
    "tr",
    "tr_c",
    "tr_in",
    "tr_message",
    "tr_n",
    "tr_name",
]

logger = logging.getLogger(__name__)

CATALOGS = Path(__file__).with_name("catalogs")
MESSAGE_CONTEXT = "message"
NAME_CONTEXT = "name"
SOURCE_LANGUAGE = "en"

# Every language is listed by its own name, so that it is found whatever language is on.
LANGUAGES = {
    "en": "English",
    "de": "Deutsch",
    "es": "Español",
    "fr": "Français",
    "pt_BR": "Português (Brasil)",
    "tr": "Türkçe",
    "ar": "العربية",
    "zh_CN": "简体中文",
    "ja": "日本語",
    "ko": "한국어",
}
_RIGHT_TO_LEFT = {"ar"}

_ISOLATE_LTR, _ISOLATE_AUTO, _END_ISOLATE = "\u2066", "\u2068", "\u2069"
_UNITS = (
    r"(?:mm|cm|m|km|µm|ms|s|min|h|N|kN|MN|kg|g|t|tonne|MPa|GPa|kPa|Pa|bar|J|kJ|mJ|W|kW|Hz|kHz|rad|rpm|°C|K|°|%)"
    r"(?:[²³]|/[A-Za-z²³°]+|·[A-Za-z²³]+)*"
)
# A placeholder is matched whole, so that the "4g" of "{mass:.4g}" is not taken for grams.
_QUANTITY = re.compile(rf"(?:\{{[^{{}}]*\}}|\d[\d.,]*)(\s?(?:{_UNITS}(?![\w])|\{{unit\w*\}}))?")

# How a language writes a percentage that differs from "99%".
_PERCENT = {"tr": r"\1%\2", "de": "\\1\\2\u00a0%", "es": "\\1\\2\u00a0%", "fr": "\\1\\2\u00a0%"}
_PERCENTAGE = re.compile(r"([+\-−]?)([\d.,]+)%")

_SENTENCE_END = re.compile(r"(?<=[.!?]) (?=[A-Z])")

_language = SOURCE_LANGUAGE
_source_only: ContextVar[bool] = ContextVar("source_only", default=False)
_catalog: gettext.NullTranslations = gettext.NullTranslations()
_messages: _Messages | None = None


class Text(str):
    """A translated text that still knows its English source."""

    __slots__ = ("english",)

    def __new__(cls, shown: str, source: str) -> Text:
        text = super().__new__(cls, shown)
        text.english = source
        return text

    def __getnewargs__(self) -> tuple[str, str]:  # for copies
        return str(self), self.english

    def __add__(self, other: str) -> Text:
        return Text(str.__add__(self, other), self.english + english(other))

    def __radd__(self, other: str) -> Text:
        return Text(str.__add__(other, self), english(other) + self.english)


class _Formatter(string.Formatter):
    """Writes a percentage, such as "{share:.1%}", as the language does."""

    def format_field(self, value, format_spec: str) -> str:
        shown = super().format_field(value, format_spec)
        return percentage(shown) if format_spec.endswith("%") else shown


class _IsolatingFormatter(_Formatter):
    """Keeps names and numbers in one piece inside a text that runs from right to left."""

    def format_field(self, value, format_spec: str) -> str:
        shown = super().format_field(value, format_spec)
        return f"{_ISOLATE_AUTO}{shown}{_END_ISOLATE}" if shown else shown


_formatter, _isolating = _Formatter(), _IsolatingFormatter()


# -- choosing a language -------------------------------------------------------
def start_language(code: str) -> str:
    """Use *code* from now on and return the language in use.

    Call it before the modules of the interface are loaded.
    """
    global _language, _catalog, _messages
    catalog = _read_catalog(code)
    _language = code if catalog is not None else SOURCE_LANGUAGE
    _catalog, _messages = catalog or gettext.NullTranslations(), None
    return _language


def _read_catalog(code: str) -> gettext.NullTranslations | None:
    """The texts of a language; None for English and for a file that cannot be read."""
    if code == SOURCE_LANGUAGE or code not in LANGUAGES:
        return None
    try:
        with open(CATALOGS / f"{code}.mo", "rb") as file:
            return gettext.GNUTranslations(file)
    except (OSError, ValueError):
        logger.warning("The texts for %s cannot be read; English is used", code, exc_info=True)
        return None


def current_language() -> str:
    return SOURCE_LANGUAGE if _source_only.get() else _language


@contextmanager
def in_english() -> Iterator[None]:
    """Texts made in this block are English, for a file that must not depend on the language."""
    token = _source_only.set(True)
    try:
        yield
    finally:
        _source_only.reset(token)


def is_right_to_left(code: str | None = None) -> bool:
    """Whether *code*, or the current language, is written from right to left."""
    return (code or current_language()) in _RIGHT_TO_LEFT


# -- texts ---------------------------------------------------------------------
def tr(text: str, /, **values) -> str:
    """The text in the chosen language, with *values* in its placeholders."""
    if isinstance(text, Text) and not values:
        return text  # translated already
    if current_language() == SOURCE_LANGUAGE or not text:
        return text.format(**values) if values else text
    return _fill(_catalog.gettext(text), text, values)


def N_(text: str) -> str:  # noqa: N802 - the usual name of this marker
    """Mark a text for the catalog where it is written; :func:`tr` translates it where it is shown."""
    return text


def tr_c(context: str, text: str, /, **values) -> str:
    """As :func:`tr`; *context* tells apart uses of a word that are translated differently."""
    if current_language() == SOURCE_LANGUAGE or not text:
        return text.format(**values) if values else text
    return _fill(_catalog.pgettext(context, text), text, values)


def tr_n(one: str, many: str, count: int, /, **values) -> str:
    """The form of a text for *count* things; the texts may use ``{count}``."""
    source = one if count == 1 else many
    values = {"count": count, **values}
    if current_language() == SOURCE_LANGUAGE:
        return source.format(**values)
    return _fill(_catalog.ngettext(one, many, count), source, values)


def tr_name(name: object) -> str:
    """The name of an item; one that the program made up, such as "Force 2", is translated."""
    source = str(name)
    if current_language() == SOURCE_LANGUAGE or not source:
        return source
    base, _, number = source.rpartition(" ")
    if not number.isdigit():
        base, number = source, ""
    shown = _catalog.pgettext(NAME_CONTEXT, base)
    # A name without an entry is one that somebody typed.
    return Text(f"{shown} {number}".rstrip(), source) if shown != base else source


def mid_sentence(text: str) -> str:
    """A label as it is written inside a sentence: "fixed support", but "Festlager" and "FEA mesh"."""
    return Text(_lower_first(text, current_language()), _lower_first(english(text), SOURCE_LANGUAGE))


def _lower_first(text: str, language: str) -> str:
    # German nouns keep their capital, and so do abbreviations and names such as "FEA" and "CadQuery".
    if language == "de" or not text[1:2].islower() or not text.partition(" ")[0][1:].islower():
        return str(text)
    first = {"I": "\u0131", "\u0130": "i"}.get(text[0]) if language == "tr" else None
    return (first or text[0].lower()) + text[1:]


def tr_in(code: str, text: str, /) -> str:
    """A text in a language that is not in use yet."""
    catalog = _read_catalog(code)
    return text if catalog is None else catalog.gettext(text)


def english(text: str) -> str:
    """The source of a text that :func:`tr` returned, for files and logs."""
    return getattr(text, "english", text)


def _fill(shown: str, source: str, values: dict) -> Text:
    if is_right_to_left():
        shown = _QUANTITY.sub(
            lambda match: f"{_ISOLATE_LTR}{match[0]}{_END_ISOLATE}" if match[1] else match[0], shown
        )
    if not values:
        return Text(shown, source)
    formatter = _isolating if is_right_to_left() else _formatter
    originals = {name: english(value) for name, value in values.items()}
    values = {name: percentage(value) if isinstance(value, str) else value for name, value in values.items()}
    try:
        return Text(formatter.vformat(shown, (), values), source.format(**originals))
    except (KeyError, IndexError, ValueError):
        logger.warning("Wrong placeholders in the %s text for %r", _language, source)
        return Text(source.format(**values), source.format(**originals))


def percentage(text: str) -> str:
    """A value such as "99%" as the language writes it."""
    percent = _PERCENT.get(_language)
    if percent is None or _PERCENTAGE.fullmatch(text) is None:
        return text
    return Text(_PERCENTAGE.sub(percent, text), english(text))


# -- messages of the calculation code --------------------------------------------
def stored(text: str, /, **values) -> str:
    """An English text that is kept in a file; :func:`tr_message` translates it when it is shown."""
    return text.format(**{name: english(value) for name, value in values.items()})


def tr_message(text: object) -> str:
    """A message of the calculation code in the chosen language.

    The code has already put names and numbers into the message, so the catalog entry is
    found by comparing the text with the entries around their placeholders.
    """
    global _messages
    source = str(text)
    if current_language() == SOURCE_LANGUAGE or not source.strip():
        return source
    if isinstance(text, Text):
        return text
    if _messages is None:
        _messages = _Messages(_catalog)
    return Text(_messages.translate(source), source)


# Placeholders whose value is an entry of a list, such as the type of a load: "Rotational Velocity".
_OPTIONS = {
    "algorithm", "analysis", "analysis_type", "conn_mode", "connection", "connection_mode", "criterion", "elast_model",
    "elasticity_model", "entity", "failure_model", "kind", "law", "load_type", "ltype", "material", "mesh_type",
    "method", "profile", "shell_surface", "stype", "support_type", "title",
}


# How a message is put after the name of what it is about: "Load 1: pressure must be numeric."
_NAMED = "{name}: {message}"


class _Messages:
    """Finds the catalog entry of a finished message."""

    _DEEPEST = 4

    def __init__(self, catalog: gettext.NullTranslations) -> None:
        prefix = f"{MESSAGE_CONTEXT}\x04"
        self._exact: dict[str, str] = {}
        self._patterns: list[_Pattern] = []
        for key, shown in getattr(catalog, "_catalog", {}).items():
            if not isinstance(key, str):
                continue
            if not key.startswith(prefix):
                continue
            entry = key[len(prefix):]
            if entry == _NAMED:
                continue
            if "{" in entry:
                self._patterns.append(_Pattern(entry, shown))
            else:
                self._exact[entry] = shown
        # The entry with the most fixed text says most about the message.
        self._patterns.sort(key=lambda pattern: -pattern.weight)
        self._named = catalog.pgettext(MESSAGE_CONTEXT, _NAMED)

    def translate(self, source: str, depth: int = 0) -> str:
        # A list first: as a whole, "Plate (3 faces); Pin (2 faces)" fits the entry "{name} ({count} faces)" too.
        items = source.split("; ")
        shown = [self._find(item, depth) for item in items] if len(items) > 1 else [None]
        if None not in shown:
            return "; ".join(shown)
        found = self._find(source, depth)
        if found is not None:
            return found
        for separator in ("\n", "; "):
            if separator in source:
                parts = source.split(separator)
                return separator.join(self._part(part, depth) for part in parts)
        sentences = _SENTENCE_END.split(source)
        if len(sentences) == 1:
            return source
        # No space follows a full stop in Chinese and Japanese.
        return " ".join(self._paragraph(sentences, depth)).replace("。 ", "。")

    def _paragraph(self, sentences: list[str], depth: int) -> Iterator[str]:
        """Several messages in one paragraph; each can have more than one sentence."""
        start = 0
        while start < len(sentences):
            for end in range(len(sentences), start, -1):
                found = self._find(" ".join(sentences[start:end]), depth)
                if found is not None:
                    break
            yield sentences[start] if found is None else found
            start = end

    def _part(self, part: str, depth: int) -> str:
        bare = part.strip()
        found = self._find(bare, depth) if bare else None
        return part if found is None else part.replace(bare, found, 1)

    def _find(self, source: str, depth: int) -> str | None:
        found = self._entry(source, depth)
        if found is None:
            name, colon, rest = source.partition(": ")
            message = self._entry(rest, depth) if colon else None
            if message is not None:
                found = _fill(self._named, _NAMED, {"name": self._value("name", name, depth), "message": message})
        return found

    def _entry(self, source: str, depth: int) -> str | None:
        shown = self._exact.get(source)
        if shown is not None:
            return _fill(shown, source, {})
        for pattern in self._patterns:
            values = pattern.match(source)
            if values is None:
                continue
            if depth < self._DEEPEST:
                values = {name: self._value(name, value, depth) for name, value in values.items()}
            return _fill(pattern.shown, pattern.entry, values)
        return None

    def _value(self, name: str, value: str, depth: int) -> str:
        """A value can be a message itself, such as the reason of an error, or a name."""
        bare = value.strip()
        named = tr_name(bare)
        if not isinstance(named, Text):
            named = self.translate(bare, depth + 1)
        if named == bare and name in _OPTIONS:
            from pylcss.cae.studies.value_labels import value_label

            named = _catalog.gettext(value_label(bare))
        return value if named == bare else value.replace(bare, named, 1)


def _without_formats(text: str) -> str:
    """"{gap:.2g} mm" as "{gap} mm"."""
    if ":" not in text and "!" not in text:
        return text
    return "".join(
        literal.replace("{", "{{").replace("}", "}}") + ("" if name is None else f"{{{name}}}")
        for literal, name, _spec, _conversion in string.Formatter().parse(text)
    )


class _Pattern:
    """One entry with placeholders."""

    def __init__(self, entry: str, shown: str) -> None:
        # A value read back from a text has its format already.
        self.entry, self.shown = _without_formats(entry), _without_formats(shown)
        self._parts = [(literal, name) for literal, name, _spec, _conversion in string.Formatter().parse(entry)]
        literals = [literal for literal, _name in self._parts]
        self.weight = sum(map(len, literals))
        self._longest = max(literals, key=len)
        self._regex: re.Pattern | None = None

    def match(self, source: str) -> dict[str, str] | None:
        if self._longest not in source:
            return None
        if self._regex is None:
            seen: set[str] = set()
            pieces = []
            for literal, name in self._parts:
                pieces.append(re.escape(literal))
                if name is None:
                    continue
                pieces.append(f"(?P={name})" if name in seen else f"(?P<{name}>.+?)")
                seen.add(name)
            self._regex = re.compile("".join(pieces), re.DOTALL)
        found = self._regex.fullmatch(source)
        return None if found is None else found.groupdict()
