# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Keep the catalogs in pylcss/translation/catalogs in step with the code.

    python scripts/translations.py update    collect the texts, then write the .po and .mo files
    python scripts/translations.py check     report missing and faulty translations

Translate in the .po files and run ``update`` afterwards. A text that left the code is
dropped, and a new one is added without a translation; until it has one it is shown in
English. The .mo files are what the program reads, so commit both.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
import html
import importlib
import json
from pathlib import Path
import re
import string
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pylcss.translation import CATALOGS, LANGUAGES, MESSAGE_CONTEXT, NAME_CONTEXT, SOURCE_LANGUAGE  # noqa: E402

PLURALS = {
    "ar": (6, "n==0 ? 0 : n==1 ? 1 : n==2 ? 2 : n%100>=3 && n%100<=10 ? 3 : n%100>=11 ? 4 : 5"),
    "fr": (2, "n > 1"),
    "pt_BR": (2, "n > 1"),
    "ja": (1, "0"),
    "ko": (1, "0"),
    "zh_CN": (1, "0"),
}
_TWO_FORMS = (2, "n != 1")

Key = tuple[str, str]  # context, English text


@dataclass
class Entry:
    """One text of the catalog."""

    source: str
    context: str = ""
    many: str = ""  # the English plural
    places: list[str] = field(default_factory=list)
    shown: tuple[str, ...] = ()

    @property
    def key(self) -> Key:
        return self.context, self.source


# -- collecting ------------------------------------------------------------------
class Collector:
    """All texts of the program that can be shown."""

    def __init__(self) -> None:
        self.entries: dict[Key, Entry] = {}
        self.mixed: set[Key] = set()  # once with and once without a plural, which share one entry

    def add(self, source: str, place: str, context: str = "", many: str = "") -> None:
        if not source.strip():
            return
        entry = self.entries.setdefault((context, source), Entry(source, context))
        if entry.places and entry.many != many:
            self.mixed.add(entry.key)
        entry.many = entry.many or many
        if place not in entry.places:
            entry.places.append(place)


def collect() -> Collector:
    found = Collector()
    for path in sorted((ROOT / "pylcss").rglob("*.py")):
        place = path.relative_to(ROOT).as_posix()
        if place.startswith("pylcss/translation/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        _collect_marked(tree, place, found)
        if not place.endswith(_NOT_SHOWN):
            _MessageFinder(place, found).visit(tree)
    for text in _OTHER_MESSAGES:
        found.add(text, "scripts/translations.py", MESSAGE_CONTEXT)
    _collect_labels(found)
    _collect_examples(found)
    return found


def _collect_marked(tree: ast.AST, place: str, found: Collector) -> None:
    """The texts in ``tr("...")`` and its relatives."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = _called(node)
        texts = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
        if name in ("tr", "N_") and texts:
            found.add(texts[0], place)
        elif name == "tr_in" and texts:
            found.add(texts[-1], place)
        elif name == "tr_c" and len(texts) > 1:
            found.add(texts[1], place, texts[0])
        elif name == "tr_n" and len(texts) > 1:
            found.add(texts[0], place, many=texts[1])
        elif name == "stored" and texts:
            found.add(texts[0], place, MESSAGE_CONTEXT)
        elif name == "tr_name" and texts:
            found.add(texts[0], place, NAME_CONTEXT)


# -- messages of the calculation code ----------------------------------------------
# Checks inside the numerical kernels. They stop a run only when the program itself is
# wrong, and then the English text helps more in a report.
_NOT_SHOWN = tuple(
    f"/{name}.py"
    for name in (
        "cli", "_lazy_imports", "mod_installer", "param_writer",
        "boundary_mapping", "boundary_sampling", "brep_reader",
        "cad_gmsh_cli", "calculix_mesh", "cad_tessellation",
        "cell_material", "element_faces", "homogenization", "lattice_display",
        "lattice_stiffness", "matrix_free", "mma_optimizer",
        "spy_compiler", "surface_mesh/half_edges", "_mesh",
    )
)
# Files whose short texts are shown as well, such as the names of the checks of a crash run.
_ALL_SHOWN = (
    "cae/crash/quality.py", "studies/mesh_quality.py", "studies/model.py", "studies/runtime.py",
    "studies/study_checks.py", "studies/study_file.py", "studies/study_items.py", "studies/topology_checks.py",
    "system_modeling/validation.py", "system_modeling/units.py",
    "surrogate_modeling/metrics.py", "solution_space/outcome.py", "multiple_boxes/solver.py",
    "verification/fea_limits.py", "integration/execution.py", "integration/lattice_infill.py",
)
_PROGRESS_CALLS = {
    "_check", "_stage", "advise", "block", "callback", "emit", "failed_result", "progress", "progress_callback",
    "report", "set_error", "set_pending", "stage",
}
# The texts given to these name an input: "Young's modulus" in "Young's modulus must be positive."
_CHECKING_CALLS = {
    "_as_mapping", "_bounds", "_choice", "_finite_float", "_finite_tuple", "_length", "_nonnegative", "_number",
    "_positive",
    "_require_unique_names", "finite_float", "integer", "nonnegative_float", "number", "parse_boolean",
    "positive_float", "positive_int", "require_number",
}
_QUIET_CALLS = {
    "add_argument", "add_parser", "ArgumentParser", "compile", "create_property", "endswith", "filterwarnings",
    "find", "findall", "fullmatch", "getattr", "match", "print", "replace", "run", "search", "split", "startswith",
    "sub", "warn", "write", "_write_text",
}
# Short texts that nothing of the above finds.
_OTHER_MESSAGES = (
    "Permission denied.", "No space left on device.", "No such file or directory.", "Read-only file system.",
    "File name too long.", "Invalid argument.",
    "Starting", "Trained", "Not Trained", "Kriging", "Kriging (product kernel)", "Polynomial chaos",
    "{name} of the logarithm", "an unknown amount", "1 run", "{count} runs", "Dynamic", "Modal Dynamic",
    "Steady-State Dynamics", "Static",
    "lower bound", "upper bound", "lower limit", "upper limit", "input", "output", "inputs", "outputs",
    "an input", "an output", "an intermediate", "an input of {name}", "an output of {name}",
    "the input {name}", "the output {name}", "the intermediate {name}",
    "Young's modulus", "Poisson's ratio", "density", "yield strength", "tangent modulus", "flow curve", "fracture curve", "Added mass of {name}",
    "Stress", "Displacement", "Mass", "Safety factor", "Natural frequency", "Buckling factor",
    "natural frequency", "buckling factor",
    "Limits met", "Limits not met", "No better design found", "No design could be analyzed",
    "All trials used", "Converged", "Stopped", "Rejected: {reason}",
    "face", "faces", "edge", "edges", "vertex", "vertices", "mesh face", "mesh faces", "none found",
    "Fitting the profile", "Fitting smooth faces", "Fitting smooth faces (attempt {number})",
    "face sizing", "named selection", "support", "load", "Starter and Engine", "shell", "beam", "truss", "2D",
    "force", "moment",
    "an edge", "a vertex", "an edge or a vertex", "the edge of a support", "a sharp inner edge ({angle}° of material)",
    "body force", "edge load", "convection", "radiation",
    "Whole model", "Bonded interfaces", "Buckling load factor", "{stage} · {time} / {end} ms",
    "{name}: {message}", "{name} ({skipped} faces)",
    "A .npy density field must be an (N, 4) array of x, y, z, value.",
    "The NumPy array has the wrong number of dimensions: {ndim}",
    "The file has no arrays with one or two dimensions.",
    "minimum for {context}", "maximum for {context}", "Model input", "Output",
    "more", "less", "optimized shape", "optimized densities", "part", "non-design material",
    "gravity loads", "a minimum mass goal", "a stress limit", "a draw direction", "a lattice optimization",
    "The calculation process ended with exit code {exit_code}.",
)
_LOGGERS = {"logger", "logging"}
_MARKED = {"N_", "stored", "tr", "tr_c", "tr_in", "tr_message", "tr_n", "tr_name"}


def _called(node: ast.Call) -> str:
    return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")


class _MessageFinder(ast.NodeVisitor):
    """The messages that the code makes without marking them, because it knows no languages.

    An f-string becomes an entry with placeholders. What is taken: the text of an error, the
    name of a step, the name of an input, and otherwise whatever reads like a sentence.
    """

    def __init__(self, place: str, found: Collector) -> None:
        self._place = place
        self._found = found
        self._interface = "user_interface/" in place
        self._take = "short" if place.endswith(_ALL_SHOWN) else "sentence"

    def _visit_as(self, take: str, nodes: Iterable[ast.AST]) -> None:
        before, self._take = self._take, take
        for node in nodes:
            self.visit(node)
        self._take = before

    def visit_Expr(self, node: ast.Expr) -> None:
        if not isinstance(node.value, ast.Constant):  # a docstring
            self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        pass

    def visit_Raise(self, node: ast.Raise) -> None:
        self._visit_as("short", ast.iter_child_nodes(node))

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)

    def visit_Dict(self, node: ast.Dict) -> None:
        for value in node.values:
            self.visit(value)

    def visit_Call(self, node: ast.Call) -> None:
        name = _called(node)
        owner = getattr(node.func.value, "id", "") if isinstance(node.func, ast.Attribute) else ""
        if name in _MARKED or name in _QUIET_CALLS or owner in _LOGGERS:
            return
        inside = [*node.args, *(keyword.value for keyword in node.keywords)]
        if name in _PROGRESS_CALLS:
            self._visit_as("step", inside)
        elif name in _CHECKING_CALLS:
            self._visit_as("step", inside)
        else:
            self.visit(node.func)
            for part in inside:
                self.visit(part)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self._add(node.value.replace("{", "{{").replace("}", "}}"))

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self._add(_template(node))
        for part in node.values:
            if isinstance(part, ast.FormattedValue):
                self.visit(part.value)

    def _add(self, text: str) -> None:
        text = text.strip()
        take = self._take
        if self._interface and take not in ("short", "step"):
            return
        bare = re.sub(r"\{[^{}]*\}", "X", text)
        if take == "step" and re.fullmatch(r"[A-Z][a-z]+", bare):
            self._found.add(text, self._place, MESSAGE_CONTEXT)
            return
        if len(re.findall(r"[a-z]", bare)) < 4:  # hardly more than values, so it would fit any text
            return
        if not re.search(r"[A-Za-z]{2,}[,;:]? \(?['\"]?[A-Za-z]", bare) or re.match(r"[*/#<$,|]", bare):
            return
        # A name from the code speaks to a programmer.
        if re.search(r"[a-z]_[a-z]|\w\(\)|\bshape [(X]|\bmask\b|\b(?:dtype|arrays?|ndarray|callable|iterable|dict|tuple)\b", bare):
            return
        if take == "sentence" and not re.fullmatch(r"[A-Z0-9(].* .* .*(?:[.…:?!]|\. X)", bare, re.DOTALL):
            return
        self._found.add(text, self._place, MESSAGE_CONTEXT)


def _template(node: ast.JoinedStr) -> str:
    """The f-string as a text with a named placeholder for each value."""
    pieces, names = [], {}
    for part in node.values:
        if isinstance(part, ast.Constant):
            pieces.append(part.value.replace("{", "{{").replace("}", "}}"))
            continue
        source = ast.unparse(part.value)
        if source not in names:
            base, number = _value_name(part.value), 2
            name = base
            while name in names.values():
                name, number = f"{base}_{number}", number + 1
            names[source] = name
        pieces.append(f"{{{names[source]}}}")
    return "".join(pieces)


def _value_name(node: ast.AST) -> str:
    """A name that tells a translator what the value is."""
    if isinstance(node, ast.Call):
        name = _called(node)
        if name == "len":
            return "count"
        if name in ("get", "join", "name") or not node.args:
            inner = node.args[0] if node.args else node.func
            if name == "get" and isinstance(inner, ast.Constant):
                return _identifier(str(inner.value))
            if name == "join":
                return "names" if isinstance(inner, (ast.GeneratorExp, ast.ListComp)) else _value_name(inner)
            return "name" if name == "name" else _value_name(getattr(node.func, "value", node.func))
        return _value_name(node.args[0])
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return _identifier(node.slice.value)
    if isinstance(node, ast.Subscript):
        return _value_name(node.value)
    if isinstance(node, ast.Attribute):
        return _identifier(node.attr)
    if isinstance(node, ast.Name):
        return _identifier(node.id)
    for part in ast.iter_child_nodes(node):
        if isinstance(part, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)):
            return _value_name(part)
    return "value"


def _identifier(text: str) -> str:
    name = re.sub(r"\W+", "_", text).strip("_").lower()
    return name if name and not name[0].isdigit() and name != "self" else "value"


# -- labels, help pages and examples ---------------------------------------------------

# Tables whose values are shown, as module and names. Some values are shown in capitals too.
_LABEL_TABLES = (
    ("pylcss.cae.studies.value_labels", ("VALUE_LABELS", "MATERIAL_LABELS", "LATTICE_LABELS")),
    ("pylcss.cae.studies.conditions", ("SUPPORT_LABELS", "CRASH_SUPPORT_LABELS")),
    ("pylcss.cae.studies.model", ("STUDY_KINDS", "STUDY_SHORT_NAMES")),
    ("pylcss.cae.studies.shape_optimization", ("VARIABLE_KIND_LABELS",)),
    ("pylcss.cae.design_studio.topology_optimization.integration.lattice_sampling", ("LATTICE_QUALITY_LABELS",)),
)
_OPTION_TABLES = (
    ("pylcss.cae.studies.conditions", ("FEA_SUPPORT_TYPES", "SUPPORT_TYPES", "LOAD_TYPES", "FORCE_DIRECTIONS")),
    ("pylcss.cae.studies.shape_optimization.variables", ("AXES_OPTIONS", "DIRECTION_OPTIONS", "FFD_REGION_OPTIONS")),
    ("pylcss.cae.studies.shape_optimization.responses", ("RESPONSE_UNITS",)),
    ("pylcss.cae.studies.mesh_convergence", ("FOLLOWED_NAMES",)),
    ("pylcss.cae.studies.solvers", ("FEA_ANALYSIS_TYPES", "FEA_VISUALIZATIONS")),
    ("pylcss.cae.design_studio.topology_optimization.geometry.density_grading", ("GRADING_MODES",)),
    ("pylcss.cae.design_studio.topology_optimization.geometry.cell_size_field", ("CELL_SIZE_GRADING_MODES",)),
)
# Options that the lattice page lists itself.
_LATTICE_OPTIONS = ("Cartesian", "Cylindrical", "Spherical", "Radial", "Surface", "Mesh edges")
_RESULT_FIELDS = (
    "Von Mises Stress", "Displacement", "Safety Factor", "Density", "Recovered Surface", "CAD", "Lattice",
    "Deformed Shape", "Temperature",
)
_CAPTIONS = (
    "Revolute", "Spherical", "Cylindrical", "Prismatic", "Rigid", "Fixed", "Pinned",
    "Compression-only", "Submodel", "Support", "Load",
)
_NAMES = (
    "Part", "Design space", "Face sizing", "Load Case", "Envelope (Max)", "Impact", "Support", "Load", "Force",
    "System", "Product", "Study", "Function / Discipline", "Design Variable", "Quantity of Interest",
    "Intermediate Variable", "Whole model", "Mesh", "Solver", "Body", "Step",
    "Inlet", "Outlet", "Opening", "Wall", "Walls", "Symmetry", "Ground",
)


def _collect_labels(found: Collector) -> None:
    """Names of options, fields and items, which the code keeps in tables."""
    for module, names in _LABEL_TABLES:
        for table in _tables(module, names):
            for label in table.values():
                found.add(label, _file_of(module))
    from pylcss.cae.studies.value_labels import value_label

    for module, names in _OPTION_TABLES:
        for table in _tables(module, names):
            for value in table:
                _add_word(found, value_label(value), _file_of(module))
    for value in _LATTICE_OPTIONS:
        _add_word(found, value, "pylcss/cae/user_interface/lattice/infill_layout.py")
    for block in _settings_blocks():
        place = _file_of(block.__module__)
        _add_word(found, block.TITLE, place)
        for spec in block().specs().values():
            for value in spec.items:
                _add_word(found, value_label(value), place)
    for caption in _CAPTIONS:
        found.add(caption.upper(), "pylcss/cae/user_interface/cad/boundary_visuals.py")
    _collect_fields(found)
    _collect_descriptions(found)

    from pylcss.cae.studies.conditions import LOAD_TYPES, SUPPORT_DEFAULT_NAMES

    for name in (*SUPPORT_DEFAULT_NAMES.values(), *map(value_label, LOAD_TYPES), *_NAMES):
        found.add(name, "pylcss/cae/studies/model.py", NAME_CONTEXT)


def _collect_fields(found: Collector) -> None:
    from pylcss.cae.user_interface.cad import result_fields as fields

    place = _file_of(fields.__name__)
    names = [fields.PLASTIC_STRAIN_FIELD, fields.SHAPE_CHANGE_FIELD, fields.EQUIVALENT_STRAIN_FIELD]
    names += [fields.HARMONIC_AMPLITUDE_FIELD, *fields.HARMONIC_PHASE_FIELDS, *fields.DISPLACEMENT_COMPONENT_FIELDS]
    names += [*fields.STRESS_PRINCIPAL_FIELDS, *fields.STRAIN_PRINCIPAL_FIELDS, *_RESULT_FIELDS]
    for table in (fields.STRESS_COMPONENT_FIELDS, fields.STRAIN_COMPONENT_FIELDS, fields.CRASH_FIELDS):
        names += [*table, *(row[-1] for row in table.values())]
    forces = ((name, "", unit) for name, (_column, unit) in fields.BEAM_FORCE_FIELDS.items())
    for name, _key, unit in (*fields.CONTACT_FIELDS, *fields.THERMAL_AND_EXTRA_FIELDS, *forces):
        names += [name, f"{name} ({unit})" if unit else name]
    for name in names:
        found.add(fields.field_label(name), place)


def _collect_descriptions(found: Collector) -> None:
    from pylcss.user_interface.help.guide import SECTIONS, TEXT_BLOCK, TITLE_CONTEXT, page_file

    for section, titles in SECTIONS.items():
        found.add(section, "pylcss/user_interface/help/guide.py", TITLE_CONTEXT)
        for title in titles:
            path = page_file(title)
            place = path.relative_to(ROOT).as_posix()
            found.add(title, place, TITLE_CONTEXT)
            for block in TEXT_BLOCK.finditer(path.read_text(encoding="utf-8")):
                found.add(block[3], place, TITLE_CONTEXT if block[2] == "h1" else "")


def _collect_examples(found: Collector) -> None:
    """What the examples say about themselves."""
    for path in sorted((ROOT / "data").rglob("*")):
        if path.suffix not in (".study", ".json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        info = data.get("info") or {name[1:]: value for name, value in data.items() if name.startswith("_")}
        place = path.relative_to(ROOT).as_posix()
        if path.suffix == ".study" and data.get("kind") == "generative":
            # The results use the same names as the setup. Translate only the displayed
            # labels, leaving the identifiers in selections and load cases unchanged.
            found.add(data["name"], place, NAME_CONTEXT)
            for group in ("parts", "supports", "loads", "load_cases"):
                for item in data.get(group, []):
                    found.add(item["name"], place, NAME_CONTEXT)
        for name, value in info.items():
            if name in ("copyright", "license", "group"):
                continue
            for item in value if isinstance(value, list) else [value]:
                found.add(str(item["name"] if isinstance(item, dict) else item), place, MESSAGE_CONTEXT)


def _tables(module: str, names: Iterable[str]) -> list:
    return [getattr(importlib.import_module(module), name) for name in names]


def _file_of(module: str) -> str:
    return module.replace(".", "/") + ".py"


def _settings_blocks() -> Iterator[type]:
    import pylcss.cae.studies.cfd  # noqa: F401 - these three load every block
    import pylcss.cae.studies.model  # noqa: F401
    import pylcss.cae.user_interface.flow.view_settings  # noqa: F401
    from pylcss.cae.studies.settings import SettingsBlock

    waiting = [SettingsBlock]
    while waiting:
        for block in waiting.pop().__subclasses__():
            waiting.append(block)
            yield block


def _add_word(found: Collector, label: str, place: str) -> None:
    """Leaves out what is the same in every language: "C3D10", "+X", "MMA"."""
    if re.search(r"[A-Za-z][a-z]{2,}", label):
        found.add(label, place)


# -- catalogs ----------------------------------------------------------------------
Shown = dict[Key, tuple[str, ...]]
_FIELD = re.compile(r'^(msgctxt|msgid_plural|msgid|msgstr(?:\[\d\])?) "(.*)"$')
_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t"}


def read_catalog(path: Path) -> Shown:
    """The translations of a .po file."""
    shown: Shown = {}
    if not path.exists():
        return shown
    for entry in path.read_text(encoding="utf-8").split("\n\n"):
        fields: dict[str, str] = {}
        name = ""
        for line in entry.splitlines():
            start = _FIELD.match(line)
            if start is not None:
                name = start[1]
                fields[name] = _plain(start[2])
            elif line.startswith('"'):
                fields[name] += _plain(line[1:-1])
        texts = tuple(fields[name] for name in sorted(fields) if name.startswith("msgstr"))
        if fields.get("msgid") and any(texts):
            shown[fields.get("msgctxt", ""), fields["msgid"]] = texts
    return shown


def write_catalog(code: str, entries: Iterable[Entry], shown: Shown) -> None:
    blocks = [_block({"msgid": "", "msgstr": _header(code)})]
    for entry in entries:
        fields = {"msgctxt": entry.context} if entry.context else {}
        fields["msgid"] = entry.source
        texts = shown.get(entry.key, ())
        if entry.many:
            fields["msgid_plural"] = entry.many
            forms = _plural(code)[0]
            texts = texts if len(texts) == forms else ("",) * forms
            fields.update({f"msgstr[{index}]": text for index, text in enumerate(texts)})
        else:
            fields["msgstr"] = texts[0] if texts else ""
        blocks.append("\n".join([*(f"#: {place}" for place in entry.places), _block(fields)]))
    (CATALOGS / f"{code}.po").write_text("\n\n".join(blocks) + "\n", encoding="utf-8", newline="\n")


def compile_catalog(code: str, shown: Shown, many: dict[Key, str]) -> bytes:
    """The .mo file, which :mod:`gettext` reads."""
    texts = {"": _header(code)}
    for (context, source), forms in shown.items():
        key = f"{context}\x04{source}" if context else source
        if many.get((context, source)):
            key += f"\0{many[context, source]}"
        texts[key] = "\0".join(forms)
    rows = sorted((key.encode(), text.encode()) for key, text in texts.items())
    start = 28 + 16 * len(rows)
    tables: tuple[list[int], list[int]] = ([], [])
    data = b""
    for column, table in enumerate(tables):
        for row in rows:
            table += [len(row[column]), start + len(data)]
            data += row[column] + b"\0"
    head = (0x950412DE, 0, len(rows), 28, 28 + 8 * len(rows), 0, start)
    return struct.pack(f"<7I{4 * len(rows)}I", *head, *tables[0], *tables[1]) + data


def _plural(code: str) -> tuple[int, str]:
    return PLURALS.get(code, _TWO_FORMS)


def _header(code: str) -> str:
    forms, rule = _plural(code)
    return (
        "Project-Id-Version: PyLCSS\n"
        f"Language: {code}\n"
        "MIME-Version: 1.0\n"
        "Content-Type: text/plain; charset=UTF-8\n"
        "Content-Transfer-Encoding: 8bit\n"
        f"Plural-Forms: nplurals={forms}; plural=({rule});\n"
    )


def _block(fields: dict[str, str]) -> str:
    lines = []
    for name, text in fields.items():
        pieces = text.splitlines(keepends=True)
        if len(pieces) > 1:
            lines += [f'{name} ""', *(f'"{_escaped(piece)}"' for piece in pieces)]
        else:
            lines.append(f'{name} "{_escaped(text)}"')
    return "\n".join(lines)


def _escaped(text: str) -> str:
    return "".join(_ESCAPES.get(letter, letter) for letter in text)


def _plain(text: str) -> str:
    letters = {written[1]: letter for letter, written in _ESCAPES.items()}
    return re.sub(r"\\(.)", lambda match: letters.get(match[1], match[1]), text)


# -- checking ------------------------------------------------------------------------
def faults(entry: Entry, texts: tuple[str, ...]) -> Iterator[str]:
    """What would show wrongly in a translation."""
    for text in texts:
        if _values(text) - _values(entry.source) - _values(entry.many or entry.source):
            yield "a placeholder that the English text does not have"
        elif len(texts) == 1 and _values(text) != _values(entry.many or entry.source):
            yield "a placeholder is missing"
        if _tags(text) != _tags(entry.source):
            yield "other tags than in the English text"
        ends = [part.isspace() for part in (text[:1], entry.source[:1], text[-1:], entry.source[-1:])]
        if entry.context != "list" and (ends[0] != ends[1] or ends[2] != ends[3]):  # Chinese has no space there
            yield "a space at the start or the end is missing or too much"
        unit = _UNIT_AT_END.search(entry.source)
        if unit is not None and not text.rstrip("\u2069").endswith(unit[0]):
            yield f"the unit {unit[0]} has to stay at the end"


_UNIT_AT_END = re.compile(r" \((?:mm|MPa|GPa|N|kN|kg|g|t|s|ms|°C|°|%|Hz|J|kJ|m/s|mm/ms|mW|rad|rpm|MPa/mm|N/mm|t/mm³|kg/m³)\)$")


def _values(text: str) -> set[str]:
    try:
        # With the format: "{factor:.3g}" fails when the English "{factor}" gets a finished text.
        return {f"{name}:{form}" for _text, name, form, _conversion in string.Formatter().parse(text) if name is not None}
    except ValueError:
        return {"not readable"}


def _tags(text: str) -> list[str]:
    return sorted(re.findall(r"</?[a-z][a-z0-9]*", text))


def buttons_in_help(entries: dict[Key, Entry], shown: Shown) -> Iterator[tuple[str, str, str]]:
    """Bold names in the user guide that differ from the text on screen: English, guide, screen."""
    names: dict[str, set[str]] = {}
    for (context, source), texts in shown.items():
        if context != MESSAGE_CONTEXT:
            names.setdefault(source, set()).update((texts[0], texts[0].rstrip("\u2026")))
    for (context, source), texts in shown.items():
        if context or "<b>" not in source or (context, source) not in entries:
            continue
        guide = _bold(texts[0])
        for english in _bold(source):
            screen = names.get(english)
            if screen and not screen.intersection(guide):
                yield english, ", ".join(guide), min(screen)


def _bold(text: str) -> list[str]:
    return [html.unescape(name) for name in re.findall(r"<b>(.*?)</b>", text)]


# -- commands ------------------------------------------------------------------------
def update() -> int:
    found = collect()
    entries = sorted(found.entries.values(), key=lambda entry: (entry.context, entry.places[0]))
    many = {entry.key: entry.many for entry in entries}
    CATALOGS.mkdir(exist_ok=True)
    for code in LANGUAGES:
        if code == SOURCE_LANGUAGE:
            continue
        old = read_catalog(CATALOGS / f"{code}.po")
        shown = {entry.key: old[entry.key] for entry in entries if entry.key in old}
        write_catalog(code, entries, shown)
        (CATALOGS / f"{code}.mo").write_bytes(compile_catalog(code, shown, many))
        print(f"{code}: {len(shown)} of {len(entries)} texts, {len(old) - len(shown)} dropped")
    return 0


def check() -> int:
    found = collect()
    entries = found.entries
    many = {key: entry.many for key, entry in entries.items()}
    wrong = len(found.mixed)
    for _context, source in sorted(found.mixed):
        print(f"{source!r} is used with tr() and with tr_n(), so tr() can show a plural form")
    for code in LANGUAGES:
        if code == SOURCE_LANGUAGE:
            continue
        shown = read_catalog(CATALOGS / f"{code}.po")
        compiled = CATALOGS / f"{code}.mo"
        problems = [f"{key[1]!r}: {fault}" for key, texts in shown.items() if key in entries
                    for fault in faults(entries[key], texts)]
        problems += [f"the guide says {guide!r} for {source!r}, the screen {screen!r}"
                     for source, guide, screen in buttons_in_help(entries, shown)]
        if not compiled.exists() or compiled.read_bytes() != compile_catalog(code, shown, many):
            problems.append("the .mo file is old: run update")
        missing = len(entries.keys() - shown.keys())
        print(f"{code}: {missing} without a translation, {len(problems)} problems")
        for problem in problems:
            print(f"  {problem}")
        wrong += len(problems)
    return 1 if wrong else 0


if __name__ == "__main__":
    commands = {"update": update, "check": check}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    sys.exit(commands[sys.argv[1]]())
