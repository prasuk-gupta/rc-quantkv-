"""Tests for multi-format role-labeled document generation.

Three layers of checking, from weakest to strongest:

1. Every rendered document parses with that format's *real* parser (json, yaml,
   csv, xml.etree, html.parser; shlex for logfmt; a pipe splitter for markdown)
   and yields exactly the intended records.
2. Quote/tag-state-aware scans confirm that syntax characters are DELIMITER only
   where they are syntax, not where they occur inside a payload.
3. Maximal KEY and VALUE character runs are extracted from the role labels alone
   and compared with the field names / encoded values the document should hold.
   This catches any off-by-one in labeling, which (1) cannot see.

No model is downloaded: a mock fast tokenizer with adversarial chunking stands
in, as in ``test_dataset_generator.py``.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import shlex
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from xml.sax.saxutils import escape as xml_escape

import pytest
import torch
import yaml

from src.probe.dataset_generator import DELIMITER, KEY, VALUE, RoleText
from src.probe.formats import (
    FORMATS,
    RECORD_FORMATS,
    STRUCTURAL_CHARS,
    DocumentSample,
    MultiFormatProbeDataset,
    build_multiformat_dataset,
    delimiter_token_fraction,
    generate_document,
    grow_to_token_length,
    list_formats,
    text_scalar,
)

ALL_RECORD_FORMATS = list(RECORD_FORMATS)

# Review 3, item 3. prose is an unstructured control: no machine parser and
# no KEY role, by construction. The shared round-trip and KEY-content
# invariants do not apply to it, so they run over the parseable formats and
# test_prose_invariants below asserts what prose must satisfy instead.
UNSTRUCTURED_FORMATS = {"prose"}
PARSED_RECORD_FORMATS = [f for f in ALL_RECORD_FORMATS
                         if f not in UNSTRUCTURED_FORMATS]
SEEDS = range(6)


class MockFastTokenizer:
    """Offset-reporting tokenizer with adversarial 1-4 char chunk boundaries."""

    is_fast = True
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self):
        self._vocab: dict[str, int] = {}

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        offsets, ids = [], []
        i = 0
        while i < len(text):
            j = min(i + (i % 4) + 1, len(text))
            offsets.append((i, j))
            ids.append(self._vocab.setdefault(text[i:j], len(self._vocab) + 10))
            i = j
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, ids):
        rev = {v: k for k, v in self._vocab.items()}
        return "".join(rev.get(i, "?") for i in ids)


@pytest.fixture
def tok():
    return MockFastTokenizer()


def doc(fmt: str, seed: int, **kw) -> DocumentSample:
    kw.setdefault("n_records", 7)
    kw.setdefault("n_fields", 6)
    return generate_document(fmt, random.Random(seed), **kw)


# --------------------------------------------------------------------------- #
# Parsers (independent of the renderers)
# --------------------------------------------------------------------------- #
def parse_markdown(text: str) -> tuple[list[str], list[list[str]]]:
    lines = [ln for ln in text.split("\n") if ln]
    assert re.fullmatch(r"\|(---\|)+", lines[1]), f"bad separator row {lines[1]!r}"

    def cells(line: str) -> list[str]:
        assert line.startswith("| ") and line.endswith(" |")
        parts = re.split(r"(?<!\\)\|", line)[1:-1]
        return [p.strip().replace("\\|", "|") for p in parts]

    return cells(lines[0]), [cells(ln) for ln in lines[2:]]


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, str]]] = []
        self._cell: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("th", "td"):
            self._cell, self._buf = tag, []

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self.rows[-1].append((tag, "".join(self._buf)))
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._buf.append(data)


def parse_logfmt(text: str) -> list[list[tuple[str, str]]]:
    rows = []
    for line in text.split("\n"):
        if not line:
            continue
        pairs = []
        for token in shlex.split(line, posix=True):
            k, _, v = token.partition("=")
            pairs.append((k, v))
        rows.append(pairs)
    return rows


def assert_parses_to_records(fmt: str, text: str, records: list[dict]) -> None:
    cols = list(records[0])
    expected_text = [[text_scalar(r[c]) for c in cols] for r in records]
    if fmt in ("json", "json_compact"):
        assert json.loads(text) == records
    elif fmt == "yaml":
        assert yaml.safe_load(text) == records
    elif fmt == "xml":
        root = ET.fromstring(text)
        assert root.tag == "records"
        got = [[(child.tag, child.text or "") for child in rec] for rec in root]
        assert all(rec.tag == "record" for rec in root)
        assert got == [[(c, t) for c, t in zip(cols, row)] for row in expected_text]
    elif fmt == "csv":
        rows = list(csv.reader(io.StringIO(text)))
        assert rows[0] == cols
        assert rows[1:] == expected_text
    elif fmt == "markdown_table":
        header, rows = parse_markdown(text)
        assert header == cols
        assert rows == expected_text
    elif fmt == "html_table":
        p = _TableParser()
        p.feed(text)
        p.close()
        assert p.rows[0] == [("th", c) for c in cols]
        assert [[v for _, v in row] for row in p.rows[1:]] == expected_text
        assert all(tag == "td" for row in p.rows[1:] for tag, _ in row)
    elif fmt == "logfmt":
        assert parse_logfmt(text) == [list(zip(cols, row)) for row in expected_text]
    elif fmt == "sentence_kv":
        # Prose is deliberately not machine-parseable -- that is the point of
        # the control -- so there is no round-trip parser. Verify faithfulness
        # instead: one sentence per record, and within each sentence every
        # field name and its value appear, in column order.
        sentences = [ln for ln in text.splitlines() if ln.strip()]
        assert len(sentences) == len(records), (len(sentences), len(records))
        for sent, row in zip(sentences, expected_text):
            assert sent.startswith("Record "), sent
            assert sent.endswith("."), sent
            pos = 0
            for col, val in zip(cols, row):
                i = sent.find(col, pos)
                assert i >= pos, f"field {col!r} missing or out of order in {sent!r}"
                j = sent.find(val, i + len(col))
                assert j > i, f"value {val!r} for {col!r} missing in {sent!r}"
                pos = j + len(val)
    else:  # pragma: no cover
        raise AssertionError(f"no parser for {fmt}")


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_registry_lists_all_formats():
    expected = {"json", "json_compact", "xml", "yaml", "csv", "markdown_table",
                "html_table", "logfmt", "json_nested",
                # Review 2, item 11: the low-density structured control.
                "sentence_kv",
                # Review 3, item 3: the near-zero-markup prose control.
                # Unlike every other format it labels field names VALUE,
                # because in prose a field name is not an addressable lookup
                # key. That is what gives it key density 0.000, which is the
                # point of the control: with alpha_KEY = 0 every other format
                # lets the quota suppress a role that exists.
                "prose"}
    assert set(list_formats()) == expected == set(FORMATS)
    assert set(STRUCTURAL_CHARS) == expected


def test_unknown_format_rejected():
    with pytest.raises(ValueError, match="unknown format"):
        generate_document("toml", random.Random(0))


# --------------------------------------------------------------------------- #
# Parsing round-trip and basic label coverage
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", PARSED_RECORD_FORMATS)
@pytest.mark.parametrize("seed", SEEDS)
def test_parses_with_real_parser_to_intended_records(fmt, seed):
    d = doc(fmt, seed)
    assert d.format == fmt
    assert_parses_to_records(fmt, d.rt.text, d.records)


@pytest.mark.parametrize("fmt", PARSED_RECORD_FORMATS)
@pytest.mark.parametrize("seed", SEEDS)
def test_needle_documents_also_round_trip(fmt, seed):
    d = doc(fmt, seed, needle=True)
    assert_parses_to_records(fmt, d.rt.text, d.records)


def test_json_nested_alias_matches_legacy_generator():
    from src.probe.dataset_generator import generate_json_sample

    d = generate_document("json_nested", random.Random(5), n_records=9)
    legacy = generate_json_sample(random.Random(5), n_pairs=9, max_depth=3)
    assert d.rt.text == legacy.text and d.rt.roles == legacy.roles
    json.loads(d.rt.text)
    assert d.records == [] and d.needle is None


@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("seed", SEEDS)
def test_roles_cover_every_char_and_all_roles_present(fmt, seed):
    d = doc(fmt, seed)
    assert len(d.rt.roles) == len(d.rt.text)
    if fmt in UNSTRUCTURED_FORMATS:
        # prose has no KEY role by construction; see
        # test_prose_invariants for what it must satisfy.
        assert set(d.rt.roles) == {DELIMITER, VALUE}
    else:
        assert set(d.rt.roles) == {DELIMITER, KEY, VALUE}


def test_record_ids_and_field_names_unique():
    for fmt in ALL_RECORD_FORMATS:
        for seed in SEEDS:
            d = doc(fmt, seed, n_records=40)
            ids = [r["id"] for r in d.records]
            assert len(set(ids)) == len(ids)
            assert all(re.fullmatch(r"rec_\d{4}", i) for i in ids)
            cols = list(d.records[0])
            assert len(set(cols)) == len(cols) and cols[0] == "id"
            assert all(list(r) == cols for r in d.records)


# --------------------------------------------------------------------------- #
# Role runs reconstruct keys and values exactly
# --------------------------------------------------------------------------- #
def runs(rt: RoleText, role: int) -> list[str]:
    out, cur = [], []
    for ch, r in zip(rt.text, rt.roles):
        if r == role:
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def encoded_value(fmt: str, v: object) -> str:
    """How the payload of ``v`` should appear in the text (escapes included)."""
    if fmt in ("json", "json_compact"):
        return json.dumps(v)[1:-1] if isinstance(v, str) else json.dumps(v)
    if fmt == "yaml":
        if v is None:
            return "null"
        if isinstance(v, str):
            return v.replace("\\", "\\\\").replace('"', '\\"')
        return text_scalar(v)
    t = text_scalar(v)
    if fmt == "xml":
        return xml_escape(t)
    if fmt == "html_table":
        import html

        return html.escape(t)
    if fmt == "csv":
        return t.replace('"', '""') if any(c in t for c in ',"\n') else t
    if fmt == "markdown_table":
        return t.replace("|", "\\|")
    if fmt == "sentence_kv":
        # Prose has no quoting or escaping syntax: values are emitted bare.
        return t
    if fmt == "logfmt":
        return t.replace("\\", "\\\\").replace('"', '\\"') if any(c in t for c in ' ="\\\'') else t
    raise AssertionError(fmt)


@pytest.mark.parametrize("fmt", PARSED_RECORD_FORMATS)
@pytest.mark.parametrize("seed", SEEDS)
def test_key_and_value_runs_match_content(fmt, seed):
    d = doc(fmt, seed, needle=True)
    cols = list(d.records[0])
    if fmt in ("csv", "markdown_table", "html_table"):
        exp_keys = cols
    elif fmt == "xml":
        exp_keys = [c for _ in d.records for col in cols for c in (col, col)]
    else:
        exp_keys = [c for _ in d.records for c in cols]
    assert runs(d.rt, KEY) == exp_keys

    exp_vals = [encoded_value(fmt, r[c]) for r in d.records for c in cols]
    assert runs(d.rt, VALUE) == [v for v in exp_vals if v]


# --------------------------------------------------------------------------- #
# State-aware delimiter checks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["json", "json_compact"])
@pytest.mark.parametrize("seed", SEEDS)
def test_json_punctuation_outside_literals_is_delimiter(fmt, seed):
    d = doc(fmt, seed)
    in_str = escaped = False
    for ch, role in zip(d.rt.text, d.rt.roles):
        if in_str:
            if escaped:
                escaped = False
                assert role == VALUE
            elif ch == "\\":
                escaped = True
                assert role == VALUE, "escape backslash is payload encoding"
            elif ch == '"':
                in_str = False
                assert role == DELIMITER
            continue
        if ch == '"':
            in_str = True
            assert role == DELIMITER
        elif ch in "{}[],: \n":
            assert role == DELIMITER, f"{ch!r} outside a literal labeled {role}"
        else:
            assert role == VALUE, f"bare scalar char {ch!r} labeled {role}"


@pytest.mark.parametrize("fmt", ["xml", "html_table"])
@pytest.mark.parametrize("seed", SEEDS)
def test_markup_tag_chars_are_delimiter_except_field_tag_names(fmt, seed):
    d = doc(fmt, seed)
    text, roles = d.rt.text, d.rt.roles
    fields = set(d.records[0])
    i = 0
    n_tags = 0
    while i < len(text):
        if text[i] != "<":
            i += 1
            continue
        j = text.index(">", i)
        n_tags += 1
        m = re.fullmatch(r"</?([a-z_0-9]+)", text[i:j])
        assert m, f"unexpected tag {text[i:j + 1]!r}"
        name_lo, name_hi = m.start(1) + i, m.end(1) + i
        field_tag = fmt == "xml" and m.group(1) in fields
        for k in range(i, j + 1):
            want = KEY if field_tag and name_lo <= k < name_hi else DELIMITER
            assert roles[k] == want, f"{text[k]!r} in {text[i:j + 1]!r} labeled {roles[k]}"
        i = j + 1
    assert n_tags > 0


def test_xml_container_tags_are_delimiter_but_field_tags_key():
    d = doc("xml", 1)
    t = d.rt.text
    for container in ("<records>", "<record>", "</record>", "</records>"):
        k = t.index(container)
        assert set(d.rt.roles[k : k + len(container)]) == {DELIMITER}
    k = t.index("<id>") + 1
    assert d.rt.roles[k : k + 2] == [KEY, KEY]


@pytest.mark.parametrize("seed", SEEDS)
def test_html_th_is_key_td_is_value(seed):
    d = doc("html_table", seed)
    t, roles = d.rt.text, d.rt.roles
    for m in re.finditer(r"<(th|td)>(.*?)</\1>", t):
        want = KEY if m.group(1) == "th" else VALUE
        assert all(r == want for r in roles[m.start(2) : m.end(2)])


@pytest.mark.parametrize("seed", SEEDS)
def test_csv_quote_state(seed):
    d = doc("csv", seed, n_records=20)
    in_q = False
    t, roles = d.rt.text, d.rt.roles
    i = 0
    while i < len(t):
        ch = t[i]
        if in_q:
            if ch == '"' and i + 1 < len(t) and t[i + 1] == '"':
                assert roles[i] == roles[i + 1] == VALUE, "doubled quote is payload"
                i += 2
                continue
            if ch == '"':
                in_q = False
                assert roles[i] == DELIMITER
            else:
                assert roles[i] == VALUE
        elif ch == '"':
            in_q = True
            assert roles[i] == DELIMITER
        elif ch in ",\n":
            assert roles[i] == DELIMITER
        else:
            assert roles[i] in (KEY, VALUE)
        i += 1


@pytest.mark.parametrize("seed", SEEDS)
def test_markdown_pipes_and_separator_are_delimiter(seed):
    d = doc("markdown_table", seed, n_records=20)
    t, roles = d.rt.text, d.rt.roles
    sep_lo = t.index("\n") + 1
    sep_hi = t.index("\n", sep_lo)
    assert set(roles[sep_lo : sep_hi + 1]) == {DELIMITER}
    for k, ch in enumerate(t):
        if ch == "|":
            escaped = k > 0 and t[k - 1] == "\\"
            assert roles[k] == (VALUE if escaped else DELIMITER)


@pytest.mark.parametrize("seed", SEEDS)
def test_yaml_line_structure(seed):
    d = doc("yaml", seed)
    pos = 0
    for line in d.rt.text.split("\n"):
        if line:
            lead = 2
            assert line[:2] in ("- ", "  ")
            assert d.rt.roles[pos : pos + lead] == [DELIMITER, DELIMITER]
            colon = line.index(": ")
            assert all(r == KEY for r in d.rt.roles[pos + lead : pos + colon])
            assert d.rt.roles[pos + colon : pos + colon + 2] == [DELIMITER, DELIMITER]
        pos += len(line) + 1


@pytest.mark.parametrize("seed", SEEDS)
def test_logfmt_quote_state(seed):
    d = doc("logfmt", seed, n_records=15)
    t, roles = d.rt.text, d.rt.roles
    in_q = esc = False
    after_eq = False  # first "=" after a key is syntax; later ones are payload
    for k, ch in enumerate(t):
        if in_q:
            if esc:
                esc = False
                assert roles[k] == VALUE
            elif ch == "\\":
                esc = True
                assert roles[k] == VALUE
            elif ch == '"':
                in_q = False
                assert roles[k] == DELIMITER
            else:
                assert roles[k] == VALUE
        elif ch == '"':
            in_q = True
            assert roles[k] == DELIMITER
        elif ch in " \n":
            after_eq = False
            assert roles[k] == DELIMITER
        elif ch == "=" and not after_eq:
            after_eq = True
            assert roles[k] == DELIMITER
        else:
            assert roles[k] == (VALUE if after_eq else KEY)


# --------------------------------------------------------------------------- #
# Punctuation inside payloads
# --------------------------------------------------------------------------- #
_PAYLOAD_PATTERNS = {
    "timestamp": r"2026-\d\d-\d\dT\d\d:\d\d:\d\dZ",
    "url": r"https://api\.example\.com/v\d/[0-9a-f]{6}\?q=[0-9a-f]{4}",
    "braced": r"\{[0-9a-f]{4}\}",
    "kv_pair": r"a=\d, b=\d",
}


@pytest.mark.parametrize("fmt", ALL_RECORD_FORMATS)
def test_punctuation_bearing_values_are_labeled_value(fmt):
    found = {name: 0 for name in _PAYLOAD_PATTERNS}
    for seed in range(30):
        d = doc(fmt, seed, n_records=10)
        for name, pat in _PAYLOAD_PATTERNS.items():
            for m in re.finditer(pat, d.rt.text):
                span = d.rt.roles[m.start() : m.end()]
                assert all(r == VALUE for r in span), (
                    f"{fmt}: {m.group()!r} has non-VALUE chars {span}"
                )
                found[name] += 1
    assert all(found.values()), f"{fmt}: payload kinds never generated: {found}"


def test_inner_colon_slash_brace_chars_are_value_in_every_format():
    """Explicit per-character check on the syntax chars most likely to leak."""
    for fmt in ALL_RECORD_FORMATS:
        seen = set()
        for seed in range(30):
            d = doc(fmt, seed, n_records=10)
            for pat in _PAYLOAD_PATTERNS.values():
                for m in re.finditer(pat, d.rt.text):
                    for k in range(m.start(), m.end()):
                        if d.rt.text[k] in ":/{},=":
                            assert d.rt.roles[k] == VALUE
                            seen.add(d.rt.text[k])
        assert {":", "/", "{"} <= seen, f"{fmt}: saw only {seen}"


@pytest.mark.parametrize(
    "fmt,escape",
    [("csv", '""'), ("logfmt", '\\"'), ("markdown_table", "\\|"), ("xml", "&lt;"),
     ("html_table", "&quot;"), ("json", '\\"'), ("yaml", '\\"')],
)
def test_escape_paths_exercised_and_labeled_value(fmt, escape):
    hits = 0
    for seed in range(40):
        d = doc(fmt, seed, n_records=10)
        for m in re.finditer(re.escape(escape), d.rt.text):
            assert all(r == VALUE for r in d.rt.roles[m.start() : m.end()])
            hits += 1
    assert hits, f"{fmt} never produced the {escape!r} escape"


# --------------------------------------------------------------------------- #
# Needle
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("seed", range(8))
def test_needle_unique_value_labeled_and_question_consistent(fmt, seed):
    d = doc(fmt, seed, needle=True)
    nd = d.needle
    assert nd is not None and nd["answer"] == nd["value"]
    ans = nd["answer"]
    assert d.rt.text.count(ans) == 1
    k = d.rt.text.index(ans)
    assert all(r == VALUE for r in d.rt.roles[k : k + len(ans)])
    assert f'"{nd["field"]}"' in nd["question"]
    assert nd["field"] in d.rt.text

    if fmt == "json_nested":
        assert json.loads(d.rt.text)[nd["field"]] == ans
        return
    rid = nd["record_id"]
    assert f'id "{rid}"' in nd["question"]
    assert nd["field"] != "id"
    ids = [r["id"] for r in d.records]
    assert len(set(ids)) == len(ids)
    assert d.rt.text.count(rid) == 1
    (target,) = [r for r in d.records if r["id"] == rid]
    assert target[nd["field"]] == ans
    assert d.records.index(target) == nd["record_index"]
    # the answer occurs in no other cell
    assert sum(v == ans for r in d.records for v in r.values()) == 1


def test_needle_position_varies_across_seeds():
    idx = {doc("csv", s, n_records=10, needle=True).needle["record_index"] for s in range(20)}
    assert len(idx) > 3


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_generation_deterministic_under_seed(fmt):
    a, b = doc(fmt, 11, needle=True), doc(fmt, 11, needle=True)
    assert a.rt.text == b.rt.text and a.rt.roles == b.rt.roles
    assert a.records == b.records and a.needle == b.needle
    assert doc(fmt, 12).rt.text != a.rt.text


# --------------------------------------------------------------------------- #
# Length growth
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("target", [64, 700])
def test_grow_to_token_length_reaches_target(fmt, target, tok):
    d = grow_to_token_length(fmt, random.Random(3), tok, target, n_fields=4)
    n = len(tok(d.rt.text, add_special_tokens=False)["input_ids"])
    assert n >= target
    assert n < 2 * target + 400, f"overshoot: {n} tokens for target {target}"
    assert d.rt.text.count(d.needle["answer"]) == 1
    # prose keeps the length and needle assertions above but has no parser.
    if fmt != "json_nested" and fmt not in UNSTRUCTURED_FORMATS:
        assert_parses_to_records(fmt, d.rt.text, d.records)
        assert len(d.records) >= 1
        # bisection: one record fewer should not already reach the target
        # (allowing a small slack since needle placement moves with n)
        if len(d.records) > 2:
            shorter = RECORD_FORMATS[fmt](d.records[:-2])
            assert len(tok(shorter.text)["input_ids"]) < target


def test_grow_to_token_length_without_needle_and_deterministic(tok):
    a = grow_to_token_length("yaml", random.Random(9), tok, 300, needle=False)
    b = grow_to_token_length("yaml", random.Random(9), tok, 300, needle=False)
    assert a.needle is None and a.rt.text == b.rt.text
    assert len(tok(a.rt.text)["input_ids"]) >= 300


def test_grow_keeps_needle_depth_varied(tok):
    depths = {
        round(grow_to_token_length("logfmt", random.Random(s), tok, 400).needle["depth"], 2)
        for s in range(10)
    }
    assert len(depths) > 3


# --------------------------------------------------------------------------- #
# Token-level statistics and dataset assembly
# --------------------------------------------------------------------------- #
def test_delimiter_token_fraction_in_range_and_tracks_density(tok):
    def mean_frac(fmt):
        return sum(delimiter_token_fraction(tok, doc(fmt, s).rt) for s in range(5)) / 5

    fracs = {f: mean_frac(f) for f in FORMATS}
    # CSV can legitimately hit 0.0 here: the mock's 1-4 char chunks always merge
    # a lone comma into a content majority. Real BPE splits punctuation off.
    assert all(0.0 <= v < 1.0 for v in fracs.values())
    # markup is far denser than CSV, and indentation makes json denser than compact
    assert fracs["html_table"] > fracs["csv"] + 0.2
    assert fracs["json"] > fracs["json_compact"]


def test_build_multiformat_dataset_shapes_and_padding(tok):
    fmts = ["json", "csv", "xml", "logfmt"]
    ds = build_multiformat_dataset(tok, fmts, n_per_format=3, seed=7, n_records=6)
    assert isinstance(ds, MultiFormatProbeDataset)
    n = len(fmts) * 3
    assert len(ds) == n == len(ds.texts) == len(ds.formats)
    assert ds.input_ids.shape == ds.labels.shape == ds.attention_mask.shape
    assert ds.input_ids.shape[0] == n
    assert ds.formats[:4] == fmts, "samples interleave round-robin"
    pad = ds.attention_mask == 0
    assert (ds.labels[pad] == -100).all()
    assert (ds.labels[~pad] != -100).all()
    assert (ds.input_ids[pad] == tok.pad_token_id).all()
    assert set(ds.label_histogram()) == {"delimiter", "key", "value"}
    assert all(v > 0 for v in ds.label_histogram().values())


def test_build_multiformat_dataset_deterministic_and_format_independent(tok):
    a = build_multiformat_dataset(MockFastTokenizer(), ["csv", "yaml"], 3, seed=1)
    b = build_multiformat_dataset(MockFastTokenizer(), ["csv", "yaml"], 3, seed=1)
    assert a.texts == b.texts and a.formats == b.formats
    assert torch.equal(a.labels, b.labels)
    # adding a format must not change the documents of another format
    c = build_multiformat_dataset(MockFastTokenizer(), ["yaml", "xml", "csv"], 3, seed=1)
    assert c.subset("csv").texts == a.subset("csv").texts
    d = build_multiformat_dataset(MockFastTokenizer(), ["csv", "yaml"], 3, seed=2)
    assert d.texts != a.texts


def test_build_multiformat_dataset_truncation_and_subset(tok):
    ds = build_multiformat_dataset(tok, list(FORMATS), 2, seed=0, max_length=48)
    assert ds.input_ids.shape[1] <= 48
    sub = ds.subset("html_table")
    assert sub.formats == ["html_table"] * 2 and len(sub) == 2
    assert all("<table>" in t for t in sub.texts)
    with pytest.raises(ValueError):
        ds.subset("toml")


# --------------------------------------------------------------------------- #
# The unstructured control (Review 3, item 3)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", SEEDS)
def test_prose_invariants(seed):
    """What prose must satisfy in place of the structured invariants.

    It is exempt from the parser round-trip and from the KEY-content check,
    so the properties the control actually depends on are asserted here: full
    character coverage, no KEY role at all, every field name and value
    carried as VALUE, delimiters confined to sentence punctuation, and a
    unique needle answer.
    """
    d = doc("prose", seed, needle=True)

    # Full coverage, same as every other format.
    assert len(d.rt.roles) == len(d.rt.text)

    # No KEY role anywhere. This is what gives the control key density 0.000
    # and removes the alpha_KEY = 0 confound.
    assert KEY not in set(d.rt.roles)
    assert runs(d.rt, KEY) == []

    # Both remaining roles are present.
    assert {DELIMITER, VALUE} <= set(d.rt.roles)

    # Field names and values are both carried as VALUE, so the text reads as
    # prose rather than as labelled pairs.
    vals = runs(d.rt, VALUE)
    cols = [c for c in d.records[0] if c != "id"]
    for col in cols:
        assert col in vals, col

    # Delimiters are only sentence punctuation and whitespace -- no markup.
    delim_chars = {ch for ch, r in zip(d.rt.text, d.rt.roles)
                   if r == DELIMITER}
    assert delim_chars <= set(". \t\n"), delim_chars

    # The needle is still unique and answerable.
    assert d.rt.text.count(d.needle["answer"]) == 1
