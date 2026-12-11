"""Role-labeled documents in many structured formats, not just JSON.

Why this module exists
----------------------
The RC-QuantKV claim is about *schema-dense* text in general: structural syntax
(brackets, tags, pipes, separators) crowding out payload in an attention-ranked
KV cache. Testing that on JSON alone leaves an obvious objection -- "maybe it is
a JSON quirk" -- and prevents the most informative follow-up, a cross-format
study of whether role bias scales with delimiter density. So every format here
renders the *same logical content* and differs only in syntax, which makes the
format the controlled variable.

Content model
-------------
A document is a list of N records. Every record has an ``id`` field
(``rec_0007``) plus C shared field names (identical column set across records).
Cell values are varied scalars: identifiers, ints, floats, booleans, nulls,
short free text, and *punctuation-bearing payloads* (ISO timestamps, URLs,
ratios, braced ids, ``a=1, b=2``, and values carrying ``|``, ``"``, ``<``/``&``).
Those last ones are load-bearing: they put each format's own delimiter
characters *inside* values, so punctuation cannot be classified by a lexical
lookup table and the escape paths of every renderer get exercised.

Labeling, per format (roles from ``dataset_generator``: DELIMITER / KEY / VALUE)
-------------------------------------------------------------------------------
Across all formats: whitespace, newlines and indentation are DELIMITER; a field
name is KEY; the payload is VALUE. Characters that exist only to *escape* a
payload character (``\\"``, CSV ``""``, markdown ``\\|``, XML/HTML entities) are
VALUE -- they are part of the payload's encoding, and a policy that evicted them
would corrupt the value. Quote characters that merely *delimit* a literal are
DELIMITER, matching the JSON generator.

json / json_compact
    ``[ ] { } , :`` and string-delimiting quotes are DELIMITER; key text KEY;
    scalar text VALUE (``null``/``true`` included).
xml
    ``<``, ``>``, ``</`` are DELIMITER. **Field tag names are KEY in both the
    opening and the closing tag** -- the closing tag repeats the field's identity,
    and it is exactly the kind of redundant schema token the policy should be able
    to see. The *container* tag names ``records``/``record`` are DELIMITER: they
    carry no field identity and are the XML analogue of JSON's ``[``/``{`` (and of
    ``table``/``tr`` in ``html_table``), so labeling them KEY would inflate KEY
    with pure structure. Text content is VALUE (``&amp;`` etc. included).
yaml
    ``- ``, ``: ``, indentation, newlines and the double quotes around a quoted
    scalar are DELIMITER; keys KEY; scalars VALUE. Strings YAML would reinterpret
    (timestamps, ``12:34``, ``true``-like words, anything with ``: `` or ``#``)
    are double-quoted so the document round-trips through ``yaml.safe_load``.
csv
    Commas, newlines and RFC 4180 surrounding quotes are DELIMITER; header names
    KEY; cells VALUE (doubled inner quotes VALUE). Null is an empty cell.
markdown_table
    Pipes, padding spaces and the whole ``|---|`` separator row are DELIMITER;
    header names KEY; cells VALUE (``\\|`` escapes VALUE).
html_table
    Every tag (``<table>``, ``<tr>``, ``<th>``, ``<td>``, closers) is DELIMITER --
    there are no field names inside tags here; ``th`` text is KEY and ``td`` text
    VALUE (``html.escape`` entities VALUE).
logfmt
    ``=``, separating spaces, newlines and value-delimiting quotes are DELIMITER;
    keys KEY; values VALUE (backslash escapes VALUE).
json_nested
    Alias for the original ``generate_json_sample`` generator (nested objects,
    no record model), kept so existing experiments are reproducible by name.
"""

from __future__ import annotations

import html
import json
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable
from xml.sax.saxutils import escape as xml_escape

import torch
import yaml

from .dataset_generator import (
    DELIMITER,
    KEY,
    VALUE,
    ProbeDataset,
    RoleText,
    align_roles_to_tokens,
    generate_json_sample,
)

# --------------------------------------------------------------------------- #
# Random content
# --------------------------------------------------------------------------- #
_FIELD_POOL = (
    "status", "region_code", "owner_email", "created_at", "updated_at",
    "priority", "retry_count", "latency_ms", "is_active", "note", "endpoint",
    "ratio", "checksum", "tenant", "sku", "unit_price", "quantity", "category",
    "source_ip", "version", "label", "score", "zone", "parent_ref", "last_error",
    "batch_size", "owner_team", "description", "currency", "discount",
    "session_key", "trace_id", "build_tag", "shard", "cost_center", "deadline",
)
_TEXT_WORDS = ("alpha", "bravo", "delta", "echo", "sierra", "tango", "amber",
               "river", "stone", "copper", "maple", "orbit")
# Disjoint from _TEXT_WORDS so a planted answer cannot collide with free text.
_NEEDLE_WORDS = ("kilo", "zulu", "oscar", "lima", "yankee", "quebec", "juliet",
                 "victor", "hotel", "papa", "romeo", "whiskey")
_MAX_RECORD_IDS = 9000  # 4-digit ids; fixed width keeps ids substring-unique


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def _field_names(rng: random.Random, n_fields: int) -> list[str]:
    """``n_fields`` unique snake_case names, some with a random hex suffix.

    The suffix stops every field name from being a single frequent vocabulary
    token, which would make KEY detection a lookup rather than a contextual call.
    """
    if n_fields > len(_FIELD_POOL):
        raise ValueError(f"n_fields={n_fields} exceeds pool of {len(_FIELD_POOL)}")
    names = []
    for base in rng.sample(_FIELD_POOL, n_fields):
        names.append(f"{base}_{_hex(rng, 3)}" if rng.random() < 0.4 else base)
    return names


def _fresh_id(rng: random.Random, used: set[str]) -> str:
    if len(used) >= _MAX_RECORD_IDS:
        raise ValueError(f"more than {_MAX_RECORD_IDS} records requested")
    while True:
        rid = f"rec_{rng.randrange(10_000):04d}"
        if rid not in used:
            used.add(rid)
            return rid


def _punct_value(rng: random.Random) -> str:
    """A payload that embeds structural punctuation of *some* format."""
    kind = rng.choices(range(8), weights=(3, 3, 2, 2, 2, 1, 1, 1))[0]
    if kind == 0:
        return (f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T"
                f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:"
                f"{rng.randint(0, 59):02d}Z")
    if kind == 1:
        return f"https://api.example.com/v{rng.randint(1, 3)}/{_hex(rng, 6)}?q={_hex(rng, 4)}"
    if kind == 2:
        return f"{rng.randint(1, 99)}:{rng.randint(1, 99)}"
    if kind == 3:
        return f"{{{_hex(rng, 4)}}}"
    if kind == 4:
        return f"a={rng.randint(0, 9)}, b={rng.randint(0, 9)}"
    if kind == 5:  # markdown's delimiter inside a value
        return f"p={rng.randint(0, 9)}|q={rng.randint(0, 9)}"
    if kind == 6:  # quote chars inside a value: CSV/logfmt/YAML/JSON escapes
        return f'tag "{_hex(rng, 3)}"'
    return f"k<{rng.randint(1, 9)} & v>{rng.randint(1, 9)}"  # XML/HTML escapes


_KINDS = ("ident", "int", "float", "bool", "text", "punct")
_KIND_WEIGHTS = (3, 2, 2, 1, 2, 3)


def _column_kinds(rng: random.Random, fields: list[str]) -> dict[str, str]:
    """A dominant value kind per column.

    Real tables are (mostly) typed by column, and a column of timestamps looks
    different to a model than a salad of unrelated scalars. Cells still stray
    off-type (see ``_random_value``) so no column is a pure lexical giveaway.
    """
    return {name: rng.choices(_KINDS, weights=_KIND_WEIGHTS)[0] for name in fields}


def _value_of_kind(rng: random.Random, kind: str) -> object:
    if kind == "ident":
        return f"val_{_hex(rng, rng.choice((4, 6, 8)))}"
    if kind == "int":
        return rng.randint(0, 99_999)
    if kind == "float":
        return round(rng.uniform(-1000, 1000), rng.randint(1, 3))
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "text":
        return " ".join(rng.choice(_TEXT_WORDS) for _ in range(rng.randint(2, 5)))
    return _punct_value(rng)


def _random_value(rng: random.Random, kind: str) -> object:
    roll = rng.random()
    if roll < 0.05:
        return None
    if roll < 0.30:  # off-type cell
        kind = rng.choices(_KINDS, weights=_KIND_WEIGHTS)[0]
    return _value_of_kind(rng, kind)


def _make_record(
    rng: random.Random, rid: str, fields: list[str], kinds: dict[str, str]
) -> dict:
    rec: dict = {"id": rid}
    for name in fields:
        rec[name] = _random_value(rng, kinds[name])
    return rec


def _needle_answer(rng: random.Random) -> str:
    return f"{rng.choice(_NEEDLE_WORDS)}-{rng.randint(1000, 9999)}-{rng.choice(_NEEDLE_WORDS)}"


def text_scalar(value: object) -> str:
    """Canonical text of a scalar for untyped formats (CSV, XML, tables, logfmt)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _columns(records: list[dict]) -> list[str]:
    if not records:
        raise ValueError("a document needs at least one record")
    cols = list(records[0])
    assert all(list(r) == cols for r in records), "records must share one column set"
    return cols


# --------------------------------------------------------------------------- #
# Renderers: list[dict] -> RoleText
# --------------------------------------------------------------------------- #
def _emit_json_scalar(rt: RoleText, value: object) -> None:
    if isinstance(value, str):
        rt.add_quoted(json.dumps(value)[1:-1], VALUE)  # escape backslashes -> VALUE
    elif value is None:
        rt.add("null", VALUE)
    elif isinstance(value, bool):
        rt.add("true" if value else "false", VALUE)
    else:
        rt.add(json.dumps(value), VALUE)


def render_json(records: list[dict]) -> RoleText:
    cols = _columns(records)
    rt = RoleText()
    rt.add("[\n", DELIMITER)
    for i, rec in enumerate(records):
        rt.add("  {\n", DELIMITER)
        for j, name in enumerate(cols):
            rt.add("    ", DELIMITER)
            rt.add_quoted(name, KEY)
            rt.add(": ", DELIMITER)
            _emit_json_scalar(rt, rec[name])
            rt.add(",\n" if j < len(cols) - 1 else "\n", DELIMITER)
        rt.add("  }", DELIMITER)
        rt.add(",\n" if i < len(records) - 1 else "\n", DELIMITER)
    rt.add("]", DELIMITER)
    rt.validate()
    return rt


def render_json_compact(records: list[dict]) -> RoleText:
    cols = _columns(records)
    rt = RoleText()
    rt.add("[", DELIMITER)
    for i, rec in enumerate(records):
        if i:
            rt.add(",", DELIMITER)
        rt.add("{", DELIMITER)
        for j, name in enumerate(cols):
            if j:
                rt.add(",", DELIMITER)
            rt.add_quoted(name, KEY)
            rt.add(":", DELIMITER)
            _emit_json_scalar(rt, rec[name])
        rt.add("}", DELIMITER)
    rt.add("]", DELIMITER)
    rt.validate()
    return rt


def render_xml(records: list[dict]) -> RoleText:
    cols = _columns(records)
    rt = RoleText()
    rt.add("<records>\n", DELIMITER)  # container names: structure, not fields
    for rec in records:
        rt.add("  <record>\n", DELIMITER)
        for name in cols:
            rt.add("    <", DELIMITER)
            rt.add(name, KEY)
            rt.add(">", DELIMITER)
            rt.add(xml_escape(text_scalar(rec[name])), VALUE)
            rt.add("</", DELIMITER)
            rt.add(name, KEY)
            rt.add(">\n", DELIMITER)
        rt.add("  </record>\n", DELIMITER)
    rt.add("</records>", DELIMITER)
    rt.validate()
    return rt


_YAML_PLAIN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*(?: [A-Za-z0-9_\-]+)*")


@lru_cache(maxsize=65536)
def _yaml_plain_ok(s: str) -> bool:
    """True iff ``s`` can be emitted unquoted and still load back as ``s``.

    The regex is a conservative gate (letters first, no ``:``/``#``/brackets);
    the ``safe_load`` check catches YAML 1.1 resolver surprises such as
    ``yes``/``off`` becoming booleans.
    """
    if not _YAML_PLAIN.fullmatch(s):
        return False
    try:
        return yaml.safe_load(s) == s
    except yaml.YAMLError:
        return False


def _emit_yaml_scalar(rt: RoleText, value: object) -> None:
    if value is None:
        rt.add("null", VALUE)
    elif isinstance(value, bool):
        rt.add("true" if value else "false", VALUE)
    elif isinstance(value, (int, float)):
        rt.add(repr(value), VALUE)
    elif _yaml_plain_ok(value):
        rt.add(value, VALUE)
    else:
        rt.add_quoted(value.replace("\\", "\\\\").replace('"', '\\"'), VALUE)


def render_yaml(records: list[dict]) -> RoleText:
    cols = _columns(records)
    assert all(_yaml_plain_ok(c) for c in cols), "field names must be plain YAML"
    rt = RoleText()
    for rec in records:
        for j, name in enumerate(cols):
            rt.add("- " if j == 0 else "  ", DELIMITER)
            rt.add(name, KEY)
            rt.add(": ", DELIMITER)
            _emit_yaml_scalar(rt, rec[name])
            rt.add("\n", DELIMITER)
    rt.validate()
    return rt


def _emit_csv_cell(rt: RoleText, text: str, role: int) -> None:
    if any(c in text for c in ',"\n\r'):
        rt.add_quoted(text.replace('"', '""'), role)  # doubled quotes -> payload
    else:
        rt.add(text, role)


def render_csv(records: list[dict]) -> RoleText:
    cols = _columns(records)
    rt = RoleText()
    for j, name in enumerate(cols):
        if j:
            rt.add(",", DELIMITER)
        _emit_csv_cell(rt, name, KEY)
    for rec in records:
        rt.add("\n", DELIMITER)
        for j, name in enumerate(cols):
            if j:
                rt.add(",", DELIMITER)
            _emit_csv_cell(rt, text_scalar(rec[name]), VALUE)
    rt.add("\n", DELIMITER)
    rt.validate()
    return rt


def _md_row(rt: RoleText, cells: list[str], role: int) -> None:
    rt.add("| ", DELIMITER)
    for j, cell in enumerate(cells):
        if j:
            rt.add(" | ", DELIMITER)
        rt.add(cell.replace("|", "\\|"), role)
    rt.add(" |\n", DELIMITER)


def render_markdown_table(records: list[dict]) -> RoleText:
    cols = _columns(records)
    rt = RoleText()
    _md_row(rt, cols, KEY)
    rt.add("|" + "---|" * len(cols) + "\n", DELIMITER)
    for rec in records:
        _md_row(rt, [text_scalar(rec[c]) for c in cols], VALUE)
    rt.validate()
    return rt


def render_html_table(records: list[dict]) -> RoleText:
    cols = _columns(records)
    rt = RoleText()
    rt.add("<table>\n  <tr>", DELIMITER)
    for name in cols:
        rt.add("<th>", DELIMITER)
        rt.add(html.escape(name), KEY)
        rt.add("</th>", DELIMITER)
    rt.add("</tr>\n", DELIMITER)
    for rec in records:
        rt.add("  <tr>", DELIMITER)
        for name in cols:
            rt.add("<td>", DELIMITER)
            rt.add(html.escape(text_scalar(rec[name])), VALUE)
            rt.add("</td>", DELIMITER)
        rt.add("</tr>\n", DELIMITER)
    rt.add("</table>", DELIMITER)
    rt.validate()
    return rt


def render_logfmt(records: list[dict]) -> RoleText:
    cols = _columns(records)
    rt = RoleText()
    for rec in records:
        for j, name in enumerate(cols):
            if j:
                rt.add(" ", DELIMITER)
            rt.add(name, KEY)
            rt.add("=", DELIMITER)
            text = text_scalar(rec[name])
            if any(c in text for c in ' ="\\\''):
                rt.add_quoted(text.replace("\\", "\\\\").replace('"', '\\"'), VALUE)
            else:
                rt.add(text, VALUE)
        rt.add("\n", DELIMITER)
    rt.validate()
    return rt


def render_sentence_kv(records: list[dict]) -> RoleText:
    """The same records as English sentences: the zero-structure control.

    One sentence per record. Field names become noun phrases and values are
    unquoted, so the only DELIMITER tokens are the spaces, commas and full
    stops that any prose contains. See the module notes on role labelling.
    """
    cols = _columns(records)
    rt = RoleText()
    for rec in records:
        rt.add("Record", DELIMITER)      # sentence connector: repeated syntax, no payload
        rt.add(" ", DELIMITER)
        for j, name in enumerate(cols):
            if j:
                rt.add(",", DELIMITER)
                rt.add(" ", DELIMITER)
                if j == len(cols) - 1:
                    rt.add("and", DELIMITER)
                    rt.add(" ", DELIMITER)
            # Verbatim field name, underscores included, so the KEY spans are
            # byte-identical to those of the eight structured formats.
            rt.add(name, KEY)
            rt.add(" ", DELIMITER)
            text = text_scalar(rec[name])
            # Prose carries no quoting syntax, so a value that contains a space
            # or a comma is emitted as-is; needle uniqueness is verified on the
            # rendered text by _render_with_needle, so a collision just redraws.
            rt.add(text, VALUE)
        rt.add(".", DELIMITER)
        rt.add("\n", DELIMITER)
    rt.validate()
    return rt



# --------------------------------------------------------------------------- #
# The near-zero-structure prose control (reviewer round 3, item 3)
# --------------------------------------------------------------------------- #
#
# sentence_kv is NOT this control. It emits a literal "Record" connector once
# per row, separates fields with a fixed ", ... and ..." scaffold, and labels
# every field name KEY -- verbatim and repeated in every record. That is
# structured text in sentence clothing, and it measures 0.150 delimiter
# density, which Section IV-F reports honestly as a low-density STRUCTURED
# control rather than as prose.
#
# Three things differ here, all fixed before any measurement:
#   * no per-record connector token; sentence frames rotate
#   * no fixed separator scaffold; the frames carry their own connectives
#   * field words are VALUE, not KEY
#
# Field words stay verbatim because the question asks for a named field, and
# an unanswerable control could not distinguish "no gain because the mechanism
# is absent" from "no gain because nothing was readable". Labelling them VALUE
# is the same argument Mapping D makes for Retrieve.KV in Section IV-G: a word
# that carries meaning is content, not a delimiter. So DELIMITER here is
# whitespace and sentence punctuation only, and prose carries no KEY tokens.

_PROSE_FRAMES: tuple[tuple[str, str], ...] = (
    ("The entry known as", "records a"),
    ("The item labelled", "reports a"),
    ("Looking at", "we find a"),
    ("The file for", "notes a"),
    ("The record under", "carries a"),
)

_PROSE_JOINS: tuple[str, ...] = (
    "It also lists a", "Alongside this sits a", "The same entry gives a",
    "Recorded with it is a", "It further notes a",
)


def render_prose(records: list[dict]) -> RoleText:
    """Flowing prose: the near-zero-structure control.

    Only whitespace and sentence punctuation are DELIMITER; every word is
    VALUE, so no KEY tokens exist. See the notes above for why.
    """
    cols = [c for c in _columns(records) if c != "id"]
    rt = RoleText()
    for i, rec in enumerate(records):
        opener, verb = _PROSE_FRAMES[i % len(_PROSE_FRAMES)]
        rt.add(opener, VALUE)
        rt.add(" ", DELIMITER)
        rt.add(text_scalar(rec["id"]), VALUE)
        rt.add(" ", DELIMITER)
        for j, name in enumerate(cols):
            if j:
                rt.add(".", DELIMITER)
                rt.add(" ", DELIMITER)
                rt.add(_PROSE_JOINS[(i + j) % len(_PROSE_JOINS)], VALUE)
            else:
                rt.add(verb, VALUE)
            rt.add(" ", DELIMITER)
            rt.add(name, VALUE)
            rt.add(" ", DELIMITER)
            rt.add("of", VALUE)
            rt.add(" ", DELIMITER)
            rt.add(text_scalar(rec[name]), VALUE)
        rt.add(".", DELIMITER)
        rt.add(" ", DELIMITER)
    rt.validate()
    return rt

RECORD_FORMATS: dict[str, Callable[[list[dict]], RoleText]] = {
    "json": render_json,
    "json_compact": render_json_compact,
    "xml": render_xml,
    "yaml": render_yaml,
    "csv": render_csv,
    "markdown_table": render_markdown_table,
    "html_table": render_html_table,
    "logfmt": render_logfmt,
    # Negative control: zero markup, same records. See the module notes.
    "sentence_kv": render_sentence_kv,
    "prose": render_prose,
}

# ``json_nested`` maps to the legacy generator itself, whose signature is
# ``(rng, n_pairs, max_depth, needle) -> RoleText`` rather than ``(records)``;
# ``generate_document`` dispatches on the name, so callers never see the split.
FORMATS: dict[str, Callable[..., RoleText]] = {
    **RECORD_FORMATS,
    "json_nested": generate_json_sample,
}

# Characters each format uses as syntax. Used by the per-format lexical
# baseline: "a token is a delimiter iff every character is in this set".
_WS = " \t\n\r"
STRUCTURAL_CHARS: dict[str, str] = {
    "json": '{}[],:"' + _WS,
    "json_compact": '{}[],:"' + _WS,
    "json_nested": '{}[],:"' + _WS,
    "xml": "<>/" + _WS,
    "yaml": '-:"' + _WS,
    "csv": ',"' + _WS,
    "markdown_table": "|-" + _WS,
    "html_table": "<>/" + _WS,
    "logfmt": '="' + _WS,
    # Prose has no markup: only whitespace and sentence punctuation separate.
    "sentence_kv": ".," + _WS,
    # Genuine prose: a full stop and whitespace, nothing else.
    "prose": "." + _WS,
}


def list_formats() -> list[str]:
    return list(FORMATS)


def _check_format(fmt: str) -> None:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {list_formats()}")


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
@dataclass
class DocumentSample:
    rt: RoleText
    format: str
    records: list[dict]
    # {"record_id", "field", "value", "question", "answer", "record_index", "depth"}
    needle: dict | None


def _record_question(rid: str, field_name: str) -> str:
    return (f'In the record with id "{rid}", what is the value of the field '
            f'"{field_name}"? Answer with the value only.')


def _render_with_needle(
    renderer: Callable[[list[dict]], RoleText],
    records: list[dict],
    idx: int,
    field_name: str,
    rng: random.Random,
    answer: str | None = None,
) -> tuple[RoleText, list[dict], dict]:
    """Plant a unique answer in ``records[idx][field_name]`` and render.

    Uniqueness is verified on the rendered text, not assumed: an answer that
    also occurred elsewhere would make the retrieval question ambiguous.
    """
    for _ in range(50):
        ans = answer if answer is not None else _needle_answer(rng)
        planted = [dict(r) for r in records]
        planted[idx][field_name] = ans
        rt = renderer(planted)
        if rt.text.count(ans) == 1:
            rid = planted[idx]["id"]
            info = {
                "record_id": rid,
                "field": field_name,
                "value": ans,
                "question": _record_question(rid, field_name),
                "answer": ans,
                "record_index": idx,
                "depth": idx / max(len(records) - 1, 1),
            }
            return rt, planted, info
        answer = None  # a fixed answer collided; fall back to fresh draws
    raise RuntimeError("could not plant a unique needle answer")


def _nested_needle(rng: random.Random) -> tuple[str, str]:
    return f"{rng.choice(_FIELD_POOL)}_{_hex(rng, 4)}", _needle_answer(rng)


def _nested_info(key: str, answer: str) -> dict:
    return {
        "record_id": None,
        "field": key,
        "value": answer,
        "question": (f'In the JSON object, what is the value of the field "{key}"? '
                     "Answer with the value only."),
        "answer": answer,
    }


def generate_document(
    fmt: str,
    rng: random.Random,
    n_records: int = 8,
    n_fields: int = 5,
    needle: bool = False,
) -> DocumentSample:
    """One labeled document in ``fmt``.

    For ``json_nested`` there is no record model: ``n_records`` becomes the
    legacy ``n_pairs`` (max_depth 3), ``records`` is empty and the needle is a
    top-level key rather than a (record, field) cell.
    """
    _check_format(fmt)
    if fmt == "json_nested":
        n_pairs = max(2, n_records)
        if not needle:
            return DocumentSample(generate_json_sample(rng, n_pairs=n_pairs, max_depth=3),
                                  fmt, [], None)
        key, ans = _nested_needle(rng)
        rt = generate_json_sample(rng, n_pairs=n_pairs, max_depth=3, needle=(key, ans))
        return DocumentSample(rt, fmt, [], _nested_info(key, ans))

    renderer = RECORD_FORMATS[fmt]
    if n_records < 1:
        raise ValueError("n_records must be >= 1")
    fields = _field_names(rng, n_fields)
    kinds = _column_kinds(rng, fields)
    used: set[str] = set()
    records = [
        _make_record(rng, _fresh_id(rng, used), fields, kinds) for _ in range(n_records)
    ]
    if not needle:
        return DocumentSample(renderer(records), fmt, records, None)
    idx = rng.randrange(n_records)
    rt, records, info = _render_with_needle(renderer, records, idx, rng.choice(fields), rng)
    return DocumentSample(rt, fmt, records, info)


def _n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _smallest_reaching(size_fn: Callable[[int], int], target: int) -> int:
    """Smallest n with ``size_fn(n) >= target`` via doubling then bisection.

    Size is only approximately monotone in n (the needle cell moves with n), so
    the invariant kept is "``hi`` is known to reach the target" -- the returned n
    always satisfies it even if it is not strictly minimal.
    """
    hi = 1
    while size_fn(hi) < target:
        hi *= 2
    lo = hi // 2  # known (or assumed, when hi == 1) not to reach it
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if size_fn(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def grow_to_token_length(
    fmt: str,
    rng: random.Random,
    tokenizer,
    target_tokens: int,
    n_fields: int = 5,
    needle: bool = True,
) -> DocumentSample:
    """Add records until the document is at least ``target_tokens`` long.

    Records are generated as a growing prefix, so a longer candidate extends a
    shorter one instead of being a different document. The needle keeps a fixed
    *relative* depth drawn once, so length and needle depth are independent
    variables for long-context retrieval sweeps.
    """
    _check_format(fmt)
    if fmt == "json_nested":
        sub_seed = rng.randrange(2**32)
        key, ans = _nested_needle(rng) if needle else (None, None)

        def build_nested(n: int) -> RoleText:
            r = random.Random(sub_seed)
            return generate_json_sample(r, n_pairs=max(2, n), max_depth=3,
                                        needle=(key, ans) if needle else None)

        n = _smallest_reaching(lambda k: _n_tokens(tokenizer, build_nested(k).text),
                               target_tokens)
        return DocumentSample(build_nested(n), fmt, [],
                              _nested_info(key, ans) if needle else None)

    renderer = RECORD_FORMATS[fmt]
    fields = _field_names(rng, n_fields)
    kinds = _column_kinds(rng, fields)
    depth = rng.random()
    needle_field = rng.choice(fields)
    answer = _needle_answer(rng)
    used: set[str] = set()
    pool: list[dict] = []

    def build(n: int) -> tuple[RoleText, list[dict], dict | None]:
        while len(pool) < n:
            pool.append(_make_record(rng, _fresh_id(rng, used), fields, kinds))
        recs = pool[:n]
        if not needle:
            return renderer(recs), recs, None
        idx = min(int(depth * n), n - 1)
        return _render_with_needle(renderer, recs, idx, needle_field, rng, answer)

    n = _smallest_reaching(lambda k: _n_tokens(tokenizer, build(k)[0].text), target_tokens)
    rt, records, info = build(n)
    return DocumentSample(rt, fmt, records, info)


def delimiter_token_fraction(tokenizer, rt: RoleText) -> float:
    """Fraction of *tokens* (not characters) labeled DELIMITER."""
    _, labels = align_roles_to_tokens(tokenizer, rt)
    return sum(1 for r in labels if r == DELIMITER) / len(labels) if labels else 0.0


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
@dataclass
class MultiFormatProbeDataset(ProbeDataset):
    """``ProbeDataset`` plus the source format of every row."""

    formats: list[str] = field(default_factory=list)

    def subset(self, fmt: str) -> "MultiFormatProbeDataset":
        idx = [i for i, f in enumerate(self.formats) if f == fmt]
        if not idx:
            raise ValueError(f"no samples of format {fmt!r}")
        sel = torch.tensor(idx, dtype=torch.long)
        return MultiFormatProbeDataset(
            self.input_ids[sel], self.labels[sel], self.attention_mask[sel],
            [self.texts[i] for i in idx], [fmt] * len(idx),
        )


def build_multiformat_dataset(
    tokenizer,
    formats: list[str],
    n_per_format: int,
    seed: int,
    n_records: int = 8,
    n_fields: int = 5,
    max_length: int | None = 1024,
) -> MultiFormatProbeDataset:
    """``n_per_format`` labeled documents per format, interleaved round-robin.

    Each format draws from its own RNG seeded by ``(seed, format)``, so adding or
    removing a format leaves every other format's documents unchanged -- a
    cross-format comparison should not shift because the format list did.
    Document sizes vary per sample, like ``build_dataset``.
    """
    for fmt in formats:
        _check_format(fmt)
    per_fmt: dict[str, list[tuple[list[int], list[int], str]]] = {}
    for fmt in formats:
        rng = random.Random(f"{seed}:{fmt}")
        rows = []
        for _ in range(n_per_format):
            doc = generate_document(
                fmt, rng,
                n_records=rng.randint(max(2, n_records // 2), max(2, n_records)),
                n_fields=rng.randint(max(2, n_fields // 2), max(2, n_fields)),
            )
            ids, labels = align_roles_to_tokens(tokenizer, doc.rt)
            if max_length is not None:
                ids, labels = ids[:max_length], labels[:max_length]
            rows.append((ids, labels, doc.rt.text))
        per_fmt[fmt] = rows

    ordered: list[tuple[list[int], list[int], str, str]] = []
    for i in range(n_per_format):
        for fmt in formats:
            ids, labels, text = per_fmt[fmt][i]
            ordered.append((ids, labels, text, fmt))
    if not ordered:
        raise ValueError("empty dataset: need at least one format and n_per_format >= 1")

    width = max(len(r[0]) for r in ordered)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0
    n = len(ordered)
    input_ids = torch.full((n, width), pad_id, dtype=torch.long)
    labels_t = torch.full((n, width), -100, dtype=torch.long)
    attn = torch.zeros((n, width), dtype=torch.long)
    for i, (ids, labs, _, _) in enumerate(ordered):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        labels_t[i, :L] = torch.tensor(labs, dtype=torch.long)
        attn[i, :L] = 1
    return MultiFormatProbeDataset(
        input_ids, labels_t, attn, [r[2] for r in ordered], [r[3] for r in ordered]
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Print one labeled sample per format.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-records", type=int, default=3)
    ap.add_argument("--n-fields", type=int, default=4)
    args = ap.parse_args()
    for name in list_formats():
        d = generate_document(name, random.Random(args.seed), args.n_records,
                              args.n_fields, needle=True)
        frac = sum(1 for r in d.rt.roles if r == DELIMITER) / len(d.rt.roles)
        print(f"=== {name}  (delimiter char fraction {frac:.3f}) ===")
        print(d.rt.text[:700])
        print("Q:", d.needle["question"], "->", d.needle["answer"], "\n")
