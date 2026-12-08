"""InfiniteBench Retrieve.KV as PromptBundles for the existing eviction harness.

`run_eval(..., samples=...)` accepts a prepared list, so this module needs no
change to `needle.py`: it produces the same PromptBundle the synthetic
generator produces, and every arm, budget, quant and metric applies unchanged.

ROLE MAPPING (pre-registered in docs/review2_tracking.md before any data was
loaded; the two mappings are reported side by side and D is the headline).

  MAPPING D -- DEFINITIONAL, PRIMARY.  Both UUIDs of a pair are VALUE.
      `methodology.tex` defines KEY as "a field name". A unique per-pair UUID
      is not a field name, so under the paper's own published definition this
      task contains NO key tokens, and the experiment tests the
      DELIMITER-vs-VALUE allocation only. q_KEY is vacuous here.

  MAPPING S -- SYNTACTIC, SECONDARY.  The UUID before the colon is KEY, as a
      probe trained on schema data would most likely label it. The
      KEY-suppressing arms then evict the lookup handles, and we predicted in
      advance that this would hurt them. It is reported as a measurement of
      how much the method depends on the role DEFINITION, not as a failure.

TRUNCATION. The official task is ~200k characters / 2500 pairs per example,
far beyond our hardware. Pairs are subsampled with the queried pair ALWAYS
retained and placed at its own original depth, order and separators
preserved. Call this "Retrieve.KV subsampled to N pairs", never plain
"InfiniteBench".
"""

from __future__ import annotations

import gzip
import io
import json

from src.eval.needle import (
    FORMAT_DISPLAY_NAMES,
    PromptBundle,
    build_prompt,
    prompt_overhead_tokens,
)
from src.probe.dataset_generator import DELIMITER, KEY, VALUE, RoleText
from src.probe.formats import DocumentSample

MAPPINGS = ("D", "S")
FORMAT_NAMES = {"D": "retrieve_kv", "S": "retrieve_kv_syn"}

# Without these the chat prompt would read "Read the following retrieve_kv data".
FORMAT_DISPLAY_NAMES.setdefault("retrieve_kv", "JSON")
FORMAT_DISPLAY_NAMES.setdefault("retrieve_kv_syn", "JSON")

# The benchmark's context begins with this literal before the JSON object.
WRAPPER = "JSON data:\n"


def load_examples(path: str) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else io.open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def subsample_pairs(pairs: list, queried_index: int, depth: float, n_keep: int) -> tuple[list, int]:
    """Keep ``n_keep`` pairs in original order, the queried pair at its own depth.

    Returns ``(kept, position_of_queried)``. Taking a contiguous block, or
    dropping the needle's depth, would change what the task measures: the arms
    differ precisely in what they retain outside the protected sink and window,
    so needle depth is a first-order variable here, not a nuisance one.
    """
    if n_keep < 3:
        raise ValueError("n_keep must be at least 3")
    n_keep = min(n_keep, len(pairs))
    before, after = pairs[:queried_index], pairs[queried_index + 1:]

    pos = round(depth * (n_keep - 1))
    pos = max(0, min(n_keep - 1, pos))
    n_before, n_after = pos, n_keep - 1 - pos
    # A region may be too small to supply its share; give the slack to the other.
    if n_before > len(before):
        n_after += n_before - len(before)
        n_before = len(before)
    if n_after > len(after):
        n_before += n_after - len(after)
        n_after = len(after)
        n_before = min(n_before, len(before))

    def stride(seq, k):
        if k <= 0:
            return []
        return [seq[round(i * len(seq) / k)] for i in range(k)] if k < len(seq) else list(seq)

    kept = stride(before, n_before) + [pairs[queried_index]] + stride(after, n_after)
    return kept, n_before


def render(pairs: list, queried_key: str, mapping: str) -> RoleText:
    """Reproduce the benchmark's own serialization, with a role per character."""
    if mapping not in MAPPINGS:
        raise ValueError("mapping must be one of %s" % (MAPPINGS,))
    key_role = VALUE if mapping == "D" else KEY

    rt = RoleText()
    rt.add(WRAPPER, DELIMITER)
    rt.add("{", DELIMITER)
    for i, (k, v) in enumerate(pairs):
        if i:
            rt.add(", ", DELIMITER)
        rt.add_quoted(k, key_role)
        rt.add(": ", DELIMITER)
        rt.add_quoted(v, VALUE)
    rt.add("}", DELIMITER)
    rt.validate()
    return rt


def build_samples(
    tokenizer,
    path: str,
    mapping: str,
    target_tokens: int,
    use_chat_template: bool = True,
    max_pairs: int | None = None,
) -> list[PromptBundle]:
    """One PromptBundle per example, each prompt grown to fit ``target_tokens``."""
    fmt = FORMAT_NAMES[mapping]
    examples = load_examples(path)
    overhead = prompt_overhead_tokens(tokenizer, fmt, use_chat_template)
    bundles: list[PromptBundle] = []

    for ex in examples:
        pairs = [tuple(p) for p in ex["pairs"]]
        # The benchmark's own question text carries the queried key, so it is
        # long; measure the real overhead for THIS example rather than a proxy.
        q_tokens = len(tokenizer(ex["question"], add_special_tokens=False)["input_ids"])
        doc_budget = int(target_tokens) - overhead - q_tokens
        if doc_budget < 64:
            raise ValueError("target_tokens=%d leaves no room for the document" % target_tokens)

        # UUIDs tokenize badly and unevenly, so fit by measurement, not by a
        # tokens-per-pair constant: grow while it fits, then step back.
        lo, hi = 3, min(len(pairs), max_pairs or len(pairs))
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            kept, pos = subsample_pairs(pairs, ex["queried_index"], ex["needle_depth"], mid)
            n_tok = len(tokenizer(render(kept, ex["queried_key"], mapping).text,
                                  add_special_tokens=False)["input_ids"])
            if n_tok <= doc_budget:
                best = (kept, pos, mid)
                lo = mid + 1
            else:
                hi = mid - 1
        if best is None:
            raise ValueError("example %d: even 3 pairs exceed the budget" % ex["id"])
        kept, pos, n_kept = best

        rt = render(kept, ex["queried_key"], mapping)
        retained_depth = pos / max(len(kept) - 1, 1)
        # A needle cannot be placed more finely than one retained slot, and at
        # ~68 tokens per pair the retained count is small, so the tolerance has
        # to be the resolution itself rather than a fixed constant.
        tol = max(0.02, 1.0 / max(len(kept) - 1, 1))
        if abs(retained_depth - ex["needle_depth"]) > tol:
            raise ValueError("example %d: needle moved from depth %.3f to %.3f (tol %.3f)"
                             % (ex["id"], ex["needle_depth"], retained_depth, tol))
        if rt.text.count(ex["answer"]) != 1:
            raise ValueError("example %d: answer not unique after subsampling" % ex["id"])

        doc = DocumentSample(
            rt=rt,
            format=fmt,
            records=[{"id": k, "value": v} for k, v in kept],
            needle={
                "record_id": ex["queried_key"],
                "field": "value",
                "value": ex["answer"],
                "question": ex["question"],
                "answer": ex["answer"],
                "record_index": pos,
                "depth": ex["needle_depth"],   # the ORIGINAL depth, which is what we report
            },
        )
        b = build_prompt(tokenizer, doc, use_chat_template=use_chat_template)
        b.sample_id = "rkv%s-id%03d-t%d" % (mapping, ex["id"], int(target_tokens))
        b.target_tokens = int(target_tokens)
        b.seed = 0          # no randomness: ids and pair selection are both deterministic
        b.n_pairs_kept = n_kept
        bundles.append(b)

    return bundles
