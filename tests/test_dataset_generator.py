"""Tests for the labeled JSON generator and token-role alignment.

These run without downloading a model: a mock fast tokenizer chunks text into
arbitrary 1-4 character pieces, which deliberately straddles quote/content
boundaries far more aggressively than a real BPE tokenizer would. If alignment
survives that, it survives Llama-3.
"""

from __future__ import annotations

import json
import random

import pytest
import torch

from src.probe.dataset_generator import (
    DELIMITER,
    KEY,
    NUM_ROLES,
    VALUE,
    RoleText,
    align_roles_to_tokens,
    build_dataset,
    generate_json_sample,
)


class MockFastTokenizer:
    """Offset-reporting tokenizer with adversarial chunk boundaries."""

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


class SlowTokenizer(MockFastTokenizer):
    is_fast = False


@pytest.fixture
def tok():
    return MockFastTokenizer()


# --------------------------------------------------------------------------- #
# Text construction
# --------------------------------------------------------------------------- #
def test_generated_text_is_valid_json():
    for seed in range(12):
        rt = generate_json_sample(random.Random(seed), n_pairs=8, max_depth=3)
        json.loads(rt.text)  # raises if malformed


def test_char_roles_cover_every_character():
    for seed in range(8):
        rt = generate_json_sample(random.Random(seed), n_pairs=6)
        assert len(rt.roles) == len(rt.text)
        rt.validate()


def test_punctuation_outside_string_literals_is_a_delimiter():
    """Punctuation is only structural when it sits outside a quoted literal.

    Values deliberately embed ``:``, ``,`` and ``{}`` (timestamps, URLs, ratios),
    and those characters are payload, not syntax -- so the check has to track
    quote state rather than test characters in isolation.
    """
    for seed in range(6):
        rt = generate_json_sample(random.Random(seed), n_pairs=10, max_depth=2)
        in_string = False
        for ch, role in zip(rt.text, rt.roles):
            if ch == '"':
                assert role == DELIMITER, "quotes are always structural"
                in_string = not in_string
                continue
            if not in_string and ch in "{}[],:\n":
                assert role == DELIMITER, f"{ch!r} outside a literal labeled {role}"


def test_punctuation_inside_a_value_is_payload_not_syntax():
    """A colon inside a timestamp must not be labeled as a delimiter."""
    found = False
    for seed in range(40):
        rt = generate_json_sample(random.Random(seed), n_pairs=14, max_depth=1)
        idx = rt.text.find("T00:")
        for probe in ("https://", "2026-"):
            j = rt.text.find(probe)
            if j == -1:
                continue
            # every character of the literal, punctuation included, is VALUE
            k = j
            while rt.text[k] != '"':
                assert rt.roles[k] == VALUE, f"{rt.text[k]!r} in a value labeled DELIM"
                k += 1
            found = True
        if found:
            break
    assert found, "generator never produced a punctuation-bearing value"


def test_indentation_whitespace_is_a_delimiter():
    """Leading indentation is structure even though spaces can also be content."""
    rt = generate_json_sample(random.Random(0), n_pairs=8, max_depth=2)
    for line_start in (m for m, ch in enumerate(rt.text) if ch == "\n"):
        i = line_start + 1
        while i < len(rt.text) and rt.text[i] == " ":
            assert rt.roles[i] == DELIMITER, f"indent at {i} labeled {rt.roles[i]}"
            i += 1


def test_quotes_are_delimiters_not_content():
    """The quote characters bracket a key/value; only the inside is content."""
    rt = RoleText()
    rt.add_quoted("abc", KEY)
    assert rt.text == '"abc"'
    assert rt.roles == [DELIMITER, KEY, KEY, KEY, DELIMITER]


def test_all_three_roles_present():
    rt = generate_json_sample(random.Random(3), n_pairs=10)
    assert set(rt.roles) == {DELIMITER, KEY, VALUE}


# --------------------------------------------------------------------------- #
# Needle injection (used by the retrieval benchmark)
# --------------------------------------------------------------------------- #
def test_needle_is_present_and_labeled_as_value():
    rt = generate_json_sample(
        random.Random(7), n_pairs=6, needle=("secret_code", "ANSWER_42")
    )
    assert '"secret_code": "ANSWER_42"' in rt.text
    json.loads(rt.text)

    start = rt.text.index("ANSWER_42")
    span = rt.roles[start : start + len("ANSWER_42")]
    assert all(r == VALUE for r in span)

    kstart = rt.text.index("secret_code")
    assert all(r == KEY for r in rt.roles[kstart : kstart + len("secret_code")])


def test_needle_position_varies_with_seed():
    positions = set()
    for seed in range(20):
        rt = generate_json_sample(
            random.Random(seed), n_pairs=8, needle=("k", "V")
        )
        positions.add(rt.text.index('"k"'))
    assert len(positions) > 1, "needle always lands in the same slot"


# --------------------------------------------------------------------------- #
# Token alignment
# --------------------------------------------------------------------------- #
def test_alignment_returns_one_label_per_token(tok):
    rt = generate_json_sample(random.Random(1), n_pairs=8)
    ids, labels = align_roles_to_tokens(tok, rt)
    assert len(ids) == len(labels)
    assert all(0 <= l < NUM_ROLES for l in labels)


def test_pure_delimiter_tokens_never_take_a_content_role(tok):
    """Majority voting must not leak content roles into pure punctuation."""
    rt = generate_json_sample(random.Random(5), n_pairs=10)
    ids, labels = align_roles_to_tokens(tok, rt)
    for tid, role in zip(ids, labels):
        piece = tok.decode([tid])
        if piece.strip() and all(c in '{}[],:"' for c in piece):
            assert role == DELIMITER, f"{piece!r} labeled {role}"


def test_slow_tokenizer_rejected_with_clear_message():
    rt = generate_json_sample(random.Random(0), n_pairs=4)
    with pytest.raises(ValueError, match="fast tokenizer"):
        align_roles_to_tokens(SlowTokenizer(), rt)


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
def test_build_dataset_is_deterministic_under_seed():
    a = build_dataset(MockFastTokenizer(), n_samples=5, seed=42)
    b = build_dataset(MockFastTokenizer(), n_samples=5, seed=42)
    assert torch.equal(a.input_ids, b.input_ids)
    assert torch.equal(a.labels, b.labels)
    assert torch.equal(a.attention_mask, b.attention_mask)


def test_different_seeds_give_different_data():
    a = build_dataset(MockFastTokenizer(), n_samples=5, seed=1)
    b = build_dataset(MockFastTokenizer(), n_samples=5, seed=2)
    assert not torch.equal(a.input_ids, b.input_ids)


def test_padding_is_masked_out(tok):
    ds = build_dataset(tok, n_samples=6, seed=0)
    pad = ds.attention_mask == 0
    assert (ds.labels[pad] == -100).all(), "padded positions must be ignored by the loss"
    assert (ds.labels[~pad] != -100).all(), "real positions must carry a label"


def test_label_histogram_sums_to_one_and_covers_all_roles(tok):
    ds = build_dataset(tok, n_samples=8, seed=0)
    hist = ds.label_histogram()
    assert set(hist) == {"delimiter", "key", "value"}
    assert abs(sum(hist.values()) - 1.0) < 1e-6
    assert min(hist.values()) > 0.05, f"role starved: {hist}"


def test_class_weights_are_inverse_frequency(tok):
    ds = build_dataset(tok, n_samples=8, seed=0)
    hist = ds.label_histogram()
    w = ds.class_weights()
    assert w.shape == (NUM_ROLES,)
    assert abs(w.mean().item() - 1.0) < 1e-5, "weights should normalise to mean 1"
    # The rarest role must receive the largest weight.
    rarest = min(range(NUM_ROLES), key=lambda r: hist[["delimiter", "key", "value"][r]])
    assert w[rarest].item() == pytest.approx(w.max().item())


def test_max_length_truncation_respected(tok):
    ds = build_dataset(tok, n_samples=4, seed=0, max_length=64)
    assert ds.input_ids.shape[1] <= 64
