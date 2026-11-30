"""Synthetic JSON key-value corpus with ground-truth token-role labels.

The probe needs (token, role) supervision. Getting that alignment right is the
whole difficulty of this module: a BPE tokenizer will happily merge a closing
quote with the following comma, or split ``val_9f3a`` into three pieces, so any
post-hoc regex over the token strings drifts out of sync within a few hundred
tokens.

We avoid that by tracking roles at the *character* level while the JSON text is
being built, then tokenizing the finished string **once** (exactly as the model
would see it) and mapping each token back through its character offsets. The
token stream is therefore never perturbed by the labeling scheme.

Roles
-----
0  DELIMITER  structural syntax: ``{ } [ ] , : "`` and whitespace/newlines
1  KEY        the text inside a field name's quotes
2  VALUE      the payload -- string contents, numbers, booleans, null

Note that the quote characters *around* a key are DELIMITER; only the name
itself is KEY. Same for values. This is deliberate: the quotes are the part that
behaves like an attention sink, and lumping them in with the key would blur the
exact distinction the eviction policy depends on.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch

DELIMITER, KEY, VALUE = 0, 1, 2
LABEL_NAMES = ("delimiter", "key", "value")
NUM_ROLES = 3

# Characters that may legally carry a non-delimiter role. Anything outside a
# key/value literal is structural by definition.
_INDENT = "  "


# --------------------------------------------------------------------------- #
# Text building with parallel character roles
# --------------------------------------------------------------------------- #
@dataclass
class RoleText:
    """A string under construction with a role for every character."""

    parts: list[str] = field(default_factory=list)
    roles: list[int] = field(default_factory=list)

    def add(self, text: str, role: int) -> None:
        if not text:
            return
        self.parts.append(text)
        self.roles.extend([role] * len(text))

    def add_quoted(self, inner: str, inner_role: int) -> None:
        """Emit ``"inner"`` with the quotes as DELIMITER and inner as ``inner_role``."""
        self.add('"', DELIMITER)
        self.add(inner, inner_role)
        self.add('"', DELIMITER)

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def __len__(self) -> int:
        return len(self.roles)

    def validate(self) -> None:
        assert len(self.text) == len(self.roles), (
            f"char/role length mismatch: {len(self.text)} chars vs {len(self.roles)} roles"
        )


# --------------------------------------------------------------------------- #
# Random JSON content
# --------------------------------------------------------------------------- #
def _hex(rng: random.Random, n: int = 8) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def _natural_value(rng: random.Random) -> str:
    """A payload that contains structural punctuation inside it.

    On purely synthetic JSON the delimiter vocabulary is disjoint from content,
    which makes the delimiter-vs-content decision lexically trivial (measured:
    probe F1 = 1.000). Real payloads are not so clean -- timestamps, URLs, ratios
    and prose all embed ``:``, ``,``, ``/`` and ``{}`` inside a value. Including
    them keeps the probe honest, since a tokenizer lookup table cannot handle
    these but a contextual probe can.
    """
    kind = rng.randrange(5)
    if kind == 0:
        return f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z"
    if kind == 1:
        return f"https://api.example.com/v{rng.randint(1,3)}/{_hex(rng,6)}?q={_hex(rng,4)}"
    if kind == 2:
        return f"{rng.randint(1,99)}:{rng.randint(1,99)}"
    if kind == 3:
        return f"{{{_hex(rng,4)}}}"
    return f"a={rng.randint(0,9)}, b={rng.randint(0,9)}"


def _random_key(rng: random.Random) -> str:
    prefix = rng.choice(
        ["key", "field", "attr", "uuid", "node", "param", "slot", "tag"]
    )
    return f"{prefix}_{_hex(rng)}"


def _random_scalar(rng: random.Random) -> object:
    """A value with a deliberately varied surface form.

    If every value looked like ``val_<hex>`` the probe could separate keys from
    values on lexical prefix alone and would not generalise to real payloads.
    """
    kind = rng.random()
    if kind < 0.55:
        return f"val_{_hex(rng)}"
    if kind < 0.70:
        return rng.randint(0, 999_999)
    if kind < 0.80:
        return round(rng.uniform(-1000, 1000), rng.randint(1, 4))
    if kind < 0.88:
        return rng.choice([True, False])
    if kind < 0.90:
        return None
    if kind < 0.97:
        return _natural_value(rng)
    # Free-text-ish payload: the case that matters most at eval time, since real
    # answer spans are prose, not identifiers.
    words = ["alpha", "bravo", "delta", "echo", "kilo", "sierra", "tango", "zulu"]
    return " ".join(rng.choice(words) for _ in range(rng.randint(2, 5)))


def _emit_scalar(rt: RoleText, value: object) -> None:
    """Write a JSON scalar, labeling its payload characters VALUE."""
    if isinstance(value, str):
        rt.add_quoted(value, VALUE)
    elif value is None:
        rt.add("null", VALUE)
    elif isinstance(value, bool):
        rt.add("true" if value else "false", VALUE)
    else:
        rt.add(json.dumps(value), VALUE)


def _emit_value(
    rt: RoleText,
    rng: random.Random,
    depth: int,
    max_depth: int,
    n_pairs: int,
    indent: int,
) -> None:
    """Write any JSON value -- scalar, list, or nested object."""
    roll = rng.random()
    if depth < max_depth and roll < 0.28:
        _emit_object(rt, rng, depth + 1, max_depth, max(2, n_pairs // 2), indent)
    elif roll < 0.42:
        _emit_list(rt, rng, depth, max_depth, indent)
    else:
        _emit_scalar(rt, _random_scalar(rng))


def _emit_list(
    rt: RoleText, rng: random.Random, depth: int, max_depth: int, indent: int
) -> None:
    n = rng.randint(1, 4)
    rt.add("[", DELIMITER)
    for i in range(n):
        if i:
            rt.add(", ", DELIMITER)
        # Lists hold scalars only -- nesting objects inside lists inside objects
        # produces samples dominated by punctuation without adding role variety.
        _emit_scalar(rt, _random_scalar(rng))
    rt.add("]", DELIMITER)


def _emit_object(
    rt: RoleText,
    rng: random.Random,
    depth: int,
    max_depth: int,
    n_pairs: int,
    indent: int,
) -> None:
    pad = _INDENT * (indent + 1)
    close_pad = _INDENT * indent
    rt.add("{\n", DELIMITER)
    for i in range(n_pairs):
        rt.add(pad, DELIMITER)
        rt.add_quoted(_random_key(rng), KEY)
        rt.add(": ", DELIMITER)
        _emit_value(rt, rng, depth, max_depth, n_pairs, indent + 1)
        rt.add(",\n" if i < n_pairs - 1 else "\n", DELIMITER)
    rt.add(close_pad, DELIMITER)
    rt.add("}", DELIMITER)


def generate_json_sample(
    rng: random.Random,
    n_pairs: int = 12,
    max_depth: int = 3,
    needle: tuple[str, str] | None = None,
) -> RoleText:
    """Build one labeled JSON document.

    Parameters
    ----------
    n_pairs:
        Key-value pairs at the top level. Nested objects get roughly half.
    max_depth:
        Maximum object nesting depth.
    needle:
        Optional ``(key, value)`` pair inserted at a random position. Used by the
        retrieval benchmark to plant the answer inside structured noise; the
        probe training path leaves it ``None``.
    """
    rt = RoleText()
    if needle is None:
        _emit_object(rt, rng, depth=0, max_depth=max_depth, n_pairs=n_pairs, indent=0)
        rt.validate()
        return rt

    # Needle mode: flat object so the planted pair sits at a predictable depth.
    needle_key, needle_value = needle
    pos = rng.randrange(n_pairs)
    pad = _INDENT
    rt.add("{\n", DELIMITER)
    for i in range(n_pairs):
        rt.add(pad, DELIMITER)
        if i == pos:
            rt.add_quoted(needle_key, KEY)
            rt.add(": ", DELIMITER)
            rt.add_quoted(needle_value, VALUE)
        else:
            rt.add_quoted(_random_key(rng), KEY)
            rt.add(": ", DELIMITER)
            _emit_value(rt, rng, 0, max_depth, n_pairs, 1)
        rt.add(",\n" if i < n_pairs - 1 else "\n", DELIMITER)
    rt.add("}", DELIMITER)
    rt.validate()
    return rt


# --------------------------------------------------------------------------- #
# Character roles -> token roles
# --------------------------------------------------------------------------- #
def align_roles_to_tokens(
    tokenizer,
    rt: RoleText,
    add_special_tokens: bool = False,
) -> tuple[list[int], list[int]]:
    """Tokenize ``rt.text`` and project character roles onto tokens.

    A token spanning several characters takes the role held by the majority of
    its characters; ties are broken toward the *content* role (VALUE over KEY
    over DELIMITER). Rationale: when the tokenizer merges a quote with the start
    of a value (``"val`` as one piece), that token genuinely carries the value's
    information and should be protected like one. Biasing ties toward content is
    the conservative choice for a policy whose failure mode is dropping payload
    tokens. Pure-punctuation tokens are unaffected either way.

    Requires a fast tokenizer -- offset mapping is what makes this exact.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "A fast tokenizer is required for offset-based role alignment. "
            "Load with `AutoTokenizer.from_pretrained(..., use_fast=True)`."
        )

    encoding = tokenizer(
        rt.text,
        return_offsets_mapping=True,
        add_special_tokens=add_special_tokens,
    )
    char_roles = rt.roles
    labels: list[int] = []
    for start, end in encoding["offset_mapping"]:
        if start == end:  # special token or empty span
            labels.append(DELIMITER)
            continue
        counts = [0] * NUM_ROLES
        for r in char_roles[start:end]:
            counts[r] += 1
        # Ties break toward the higher role id, i.e. VALUE > KEY > DELIMITER.
        role = max(range(NUM_ROLES), key=lambda r: (counts[r], r))
        labels.append(role)

    input_ids = encoding["input_ids"]
    assert len(input_ids) == len(labels)
    return input_ids, labels


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
@dataclass
class ProbeDataset:
    """Flat token-level dataset: every row is one token with its role."""

    input_ids: torch.Tensor  # (n_samples, max_len) padded
    labels: torch.Tensor  # (n_samples, max_len), -100 where padded
    attention_mask: torch.Tensor  # (n_samples, max_len)
    texts: list[str]

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def label_histogram(self) -> dict[str, float]:
        valid = self.labels[self.labels != -100]
        total = valid.numel()
        return {
            LABEL_NAMES[r]: (valid == r).sum().item() / total for r in range(NUM_ROLES)
        }

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights, normalised to mean 1.0.

        Delimiters dominate structured text by construction, so an unweighted
        loss converges to a classifier that is excellent at brackets and useless
        at the distinction we actually care about.
        """
        valid = self.labels[self.labels != -100]
        counts = torch.bincount(valid, minlength=NUM_ROLES).float()
        counts = counts.clamp(min=1.0)
        weights = counts.sum() / (NUM_ROLES * counts)
        return weights / weights.mean()


def build_dataset(
    tokenizer,
    n_samples: int = 200,
    seed: int = 0,
    n_pairs: int = 12,
    max_depth: int = 3,
    max_length: int | None = 1024,
) -> ProbeDataset:
    """Generate ``n_samples`` labeled documents. Deterministic given ``seed``."""
    rng = random.Random(seed)
    all_ids: list[list[int]] = []
    all_labels: list[list[int]] = []
    texts: list[str] = []

    for _ in range(n_samples):
        rt = generate_json_sample(
            rng,
            n_pairs=rng.randint(max(2, n_pairs // 2), n_pairs),
            max_depth=max_depth,
        )
        ids, labels = align_roles_to_tokens(tokenizer, rt)
        if max_length is not None:
            ids, labels = ids[:max_length], labels[:max_length]
        all_ids.append(ids)
        all_labels.append(labels)
        texts.append(rt.text)

    width = max(len(x) for x in all_ids)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    n = len(all_ids)
    input_ids = torch.full((n, width), pad_id, dtype=torch.long)
    labels_t = torch.full((n, width), -100, dtype=torch.long)
    attn = torch.zeros((n, width), dtype=torch.long)
    for i, (ids, labs) in enumerate(zip(all_ids, all_labels)):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        labels_t[i, :L] = torch.tensor(labs, dtype=torch.long)
        attn[i, :L] = 1

    return ProbeDataset(input_ids, labels_t, attn, texts)


def save_jsonl(dataset: ProbeDataset, tokenizer, path: str, limit: int = 20) -> None:
    """Dump decoded (token, role) pairs for eyeballing the alignment."""
    with open(path, "w", encoding="utf-8") as f:
        for i in range(min(limit, len(dataset))):
            mask = dataset.attention_mask[i].bool()
            ids = dataset.input_ids[i][mask].tolist()
            labs = dataset.labels[i][mask].tolist()
            rows = [
                {"token": tokenizer.decode([t]), "role": LABEL_NAMES[r]}
                for t, r in zip(ids, labs)
            ]
            f.write(json.dumps({"text": dataset.texts[i], "tokens": rows}) + "\n")


def describe_alignment(
    dataset: ProbeDataset, tokenizer, index: int = 0, per_role: int = 15
) -> str:
    """Human-readable bucket dump -- the practical test that labeling is sane."""
    mask = dataset.attention_mask[index].bool()
    ids = dataset.input_ids[index][mask].tolist()
    labs = dataset.labels[index][mask].tolist()
    buckets: dict[int, list[str]] = {r: [] for r in range(NUM_ROLES)}
    for t, r in zip(ids, labs):
        buckets[r].append(repr(tokenizer.decode([t])))
    lines = []
    for r in range(NUM_ROLES):
        sample = buckets[r][:per_role]
        lines.append(
            f"{LABEL_NAMES[r]:<10} n={len(buckets[r]):<5} {' '.join(sample)}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description="Inspect the synthetic role dataset.")
    ap.add_argument("--model", default="microsoft/Phi-3-mini-4k-instruct")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", default=None, help="optional .jsonl output path")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    ds = build_dataset(tok, n_samples=args.n_samples, seed=args.seed)

    print(f"samples={len(ds)}  padded_width={ds.input_ids.shape[1]}")
    print("label histogram:", {k: f"{v:.3f}" for k, v in ds.label_histogram().items()})
    print("class weights:  ", ds.class_weights().tolist())
    print("\n--- sample 0 text ---")
    print(ds.texts[0][:600])
    print("\n--- role buckets (sample 0) ---")
    print(describe_alignment(ds, tok, 0))

    if args.dump:
        save_jsonl(ds, tok, args.dump)
        print(f"\nwrote {args.dump}")
