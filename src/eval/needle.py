"""End-to-end needle retrieval through a compressed KV cache.

This is the project's first DOWNSTREAM measurement: until now only attention
statistics and probe accuracy existed. One sample is a structured document
(``src.probe.formats``) with a single planted answer, wrapped in a question
prompt; every (arm, budget, quant) cell compresses the same prefill cache and
then answers the question through it.

Prompt and roles
----------------
The user message is "Read the following <FORMAT> data and answer the
question." + document + question, rendered with the model's chat template. The
template is rendered with a sentinel in place of the document and split there,
so the document text is inserted verbatim (a template may escape or trim
content, and the document's character roles must survive untouched). Prefix and
suffix characters -- system prompt, instruction, question, generation prompt --
get the VALUE role: they are content the answer depends on, never scaffold. The
assembled string is tokenized ONCE with ``add_special_tokens=False`` (the
template already contains its special tokens as text) and character roles are
projected onto tokens by offset majority vote, exactly as for probe training.

Tokens are assigned to prefix / document / suffix by the character their span
ENDS on. A BPE merge across a boundary (``]`` + ``\\n\\n`` of the suffix is one
Qwen token) is therefore counted as suffix, which puts it in the protected
window below -- the conservative direction.

The last-prompt-token rule (why the harness prefills T-1 tokens)
----------------------------------------------------------------
The logits that predict the first answer token come from the LAST prompt
token's forward pass. If the whole prompt is prefilled and then evicted, those
logits were computed with the full cache, are identical for every arm, and carry
no signal about the compression. Re-feeding the last prompt token would
duplicate it in the cache. So each sample prefills ``input_ids[:, :-1]`` (T-1
tokens) once, records attention on that pass, compresses, and feeds the final
prompt token as the FIRST DECODE STEP at true position T-1. Its logits -- and
everything after -- then depend on the compressed cache. With nothing evicted
this reproduces ``model(input_ids).logits[:, -1]`` exactly (tested), so any gap
between arms is caused by compression alone.

Every decode step passes ``position_ids=[[pos]]``, ``cache_position=[pos]`` with
``pos = cache.true_length`` and ``attention_mask=None``; after eviction HF would
otherwise rotate the query to the physical cache length (see
``src.cache.role_conditional_cache``).

The protected window
--------------------
``recent_window = max(cfg.recent_window, n_cached - suffix_start)``: the question
and generation prompt are never evicted. This is SnapKV's observation window,
and it is not a free parameter here: the base paper's probe-arm failure was an
eviction of the question tokens themselves, after which no policy can retrieve
anything. When a budget is smaller than sinks + protected window, it is raised
to that floor and the row records ``budget_clamped=True`` and the real
``budget_tokens`` / ``kv_bytes`` -- a sweep must not crash on one long question,
and must not silently report a compression it did not achieve.

Metrics
-------
* ``needle_retention_mean/min`` -- fraction of the answer's prompt tokens still in
  ``cache.kept_positions[l]``, mean / min over layers. It is independent of model
  capability: a 0.5B model may fail retrieval even with a full cache, but whether
  the answer survived eviction is directly observable, and a policy that evicts
  the answer cannot be rescued by a bigger model.
* ``role_retention`` -- per ORACLE role, fraction of document-span tokens kept
  (mean over layers). ``key_over_value_retention`` is directly comparable to the
  base paper's "KEY over-retained 1.8-1.9x" retention-rate figure.
* ``answer_nll`` / ``answer_token_acc`` -- teacher-forced through a deep copy of the
  compressed cache: feed the last prompt token, then each gold token but the
  last; score ``-log softmax(logits)[gold_t]`` and ``argmax == gold_t``. A graded
  signal that stays informative when greedy answers are all wrong.
* ``generated`` / ``em`` / ``contains`` / ``f1`` -- greedy decode (same first step) for
  ``len(gold) + extra_new_tokens`` tokens or until EOS / a newline after content.
* ``kv_bytes`` (right after compression, before decode), ``full_kv_bytes`` (the
  T-1 prefill cache), ``compression_ratio``, ``kept_tokens``, timings.

Memory: one sample holds the full prefill cache plus one compressed cache plus
its teacher-forcing copy. The eager prefill additionally materialises one
layer's attention at a time, ``heads * T^2 * 4`` bytes (softmax runs in float32).
"""

from __future__ import annotations

import copy
import gc
import inspect
import math
import os
import random
import time
import zlib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import yaml

from src.cache.role_conditional_cache import (
    CACHE_METHODS,
    QUOTA_METHODS,
    ROLE_METHODS,
    RoleConditionalCache,
    resolve_budget,
)
from src.models.llama_hook import AttentionRecorder, run_with_recording
from src.probe.dataset_generator import DELIMITER, KEY, LABEL_NAMES, VALUE, RoleText, align_roles_to_tokens
from src.probe.formats import FORMATS, DocumentSample, grow_to_token_length
from src.utils.logger import ResultsWriter, get_logger
from src.utils.metrics import (
    ThroughputTimer,
    exact_match,
    f1_token,
    kv_cache_bytes,
    normalize_answer,
    peak_gpu_memory_mb,
)

LOG = get_logger("eval.needle")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VARIANTS_PATH = str(PROJECT_ROOT / "configs" / "policy_variants.yaml")

DOC_SENTINEL = "<<RCQKV_DOCUMENT_SENTINEL_5b1e>>"
FORMAT_DISPLAY_NAMES = {
    "json": "JSON",
    "json_compact": "compact JSON",
    "json_nested": "JSON",
    "xml": "XML",
    "yaml": "YAML",
    "csv": "CSV",
    "markdown_table": "Markdown table",
    "html_table": "HTML table",
    "logfmt": "logfmt",
}
# Representative question used only to estimate prompt overhead before the document exists.
_OVERHEAD_QUESTION = (
    'In the record with id "rec_0000", what is the value of the field "region_code_abc"? '
    "Answer with the value only."
)

ARM_METHODS = tuple(m for m in CACHE_METHODS if m != "fixed")
EN_METHODS = ("h2o", "snapkv", "vatp", "rc", "rc_snapkv", "rc_quota")
QUANT_BITS = {"int8": 8, "int4": 4, "int2": 2}
ROLE_SOURCES = ("oracle", "probe")


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #
@dataclass
class PromptBundle:
    text: str
    input_ids: torch.Tensor  # (1, T) long
    role_ids: torch.Tensor  # (T,) long, oracle role of every prompt token
    doc_token_span: tuple[int, int]  # [start, end) token indices of the document
    suffix_start: int  # first token after the document (question + generation prompt)
    answer_token_positions: torch.Tensor  # (n,) long prompt indices overlapping the answer
    gold_answer: str
    gold_answer_ids: torch.Tensor  # (m,) long, no special tokens
    format: str
    n_tokens: int
    delimiter_token_fraction: float  # over document-span tokens
    question: str = ""
    needle_depth: float | None = None  # record-level depth from the generator
    # Token positions of the QUERIED RECORD's id inside the document, or None when
    # the format has no record id (the nested generators) or the id string is not
    # unique in the document. Item 5's token-specific hypothesis needs these: the
    # id is what tells the model WHICH record a value belongs to.
    id_token_positions: torch.Tensor | None = None
    used_chat_template: bool = True
    sample_id: str = ""
    target_tokens: int | None = None
    seed: int | None = None


def render_prompt_parts(
    tokenizer, fmt: str, question: str, use_chat_template: bool = True
) -> tuple[str, str, bool]:
    """``(prefix, suffix, used_chat_template)`` surrounding the document text."""
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        name = FORMAT_DISPLAY_NAMES.get(fmt, fmt)
        content = f"Read the following {name} data and answer the question.\n\n{DOC_SENTINEL}\n\nQuestion: {question}"
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        if rendered.count(DOC_SENTINEL) != 1:
            raise ValueError("chat template altered or duplicated the document sentinel")
        prefix, suffix = rendered.split(DOC_SENTINEL)
        return prefix, suffix, True
    # Plain prompt. Prepend BOS as text when the tokenizer would normally add it,
    # since the prompt is tokenized with add_special_tokens=False.
    bos = ""
    if tokenizer.bos_token and tokenizer("a")["input_ids"][:1] == [tokenizer.bos_token_id]:
        bos = tokenizer.bos_token
    return f"{bos}Document:\n", f"\n\nQuestion: {question}\nAnswer:", False


def build_prompt(tokenizer, sample: DocumentSample, use_chat_template: bool = True) -> PromptBundle:
    """Assemble prompt text, oracle token roles, document span and answer positions."""
    if sample.needle is None:
        raise ValueError("build_prompt needs a DocumentSample generated with needle=True")
    answer = str(sample.needle["answer"])
    question = str(sample.needle["question"])
    doc_text = sample.rt.text
    if doc_text.count(answer) != 1:
        raise ValueError(f"needle answer {answer!r} occurs {doc_text.count(answer)} times in the document")

    prefix, suffix, used_chat = render_prompt_parts(tokenizer, sample.format, question, use_chat_template)
    rt = RoleText()
    rt.add(prefix, VALUE)
    rt.parts.append(doc_text)
    rt.roles.extend(sample.rt.roles)
    rt.add(suffix, VALUE)
    rt.validate()
    text = rt.text

    ids, labels = align_roles_to_tokens(tokenizer, rt, add_special_tokens=False)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    assert enc["input_ids"] == ids, "re-tokenization for offsets diverged from role alignment"
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    T = len(ids)

    doc_start = len(prefix)
    doc_end = doc_start + len(doc_text)
    # Running max of span ends, so zero-width special-token spans cannot break monotonicity.
    ends, run = [], 0
    for s, e in offsets:
        run = max(run, e)
        ends.append(run)
    doc_first = next((i for i, e in enumerate(ends) if e > doc_start), T)
    suffix_start = next((i for i, e in enumerate(ends) if e > doc_end), T)

    def covered(char_idx: int) -> bool:
        return any(s <= char_idx < e for s, e in offsets)

    # The sentinel boundaries must be represented by real tokens on both sides.
    for c in (_first_non_ws(text, doc_start, doc_end), _last_non_ws(text, doc_start, doc_end),
              _first_non_ws(text, doc_end, len(text)), _last_non_ws(text, 0, doc_start)):
        assert c is None or covered(c), f"no token covers boundary character {c} ({text[c]!r})"
    assert doc_first < suffix_start, "document span is empty after tokenization"
    assert suffix_start < T, "no suffix tokens: the question / generation prompt is missing"

    ans_start = doc_start + doc_text.index(answer)
    ans_end = ans_start + len(answer)
    ans_pos = [i for i, (s, e) in enumerate(offsets) if s < e and s < ans_end and e > ans_start]
    assert ans_pos, "no token overlaps the needle answer"
    assert doc_first <= ans_pos[0] and ans_pos[-1] < suffix_start, "answer tokens fall outside the document span"

    # The queried record's id, located exactly as the answer span is. Absent or
    # ambiguous ids are recorded as None rather than raising: the nested formats
    # legitimately have no record id, and only the record formats are asked about.
    # Search doc_text ONLY -- the question repeats the id and sits in the
    # protected suffix, so searching the whole prompt would match there too.
    id_pos_t = None
    rid = None if sample.needle is None else sample.needle.get("record_id")
    if rid is not None and doc_text.count(str(rid)) == 1:
        rid_s = doc_start + doc_text.index(str(rid))
        rid_e = rid_s + len(str(rid))
        id_pos = [i for i, (a, b) in enumerate(offsets) if a < b and a < rid_e and b > rid_s]
        if id_pos and doc_first <= id_pos[0] and id_pos[-1] < suffix_start:
            id_pos_t = torch.tensor(id_pos, dtype=torch.long)

    role_ids = torch.tensor(labels, dtype=torch.long)
    doc_roles = role_ids[doc_first:suffix_start]
    # The prompt ends with the generation prompt, so the answer starts a new line /
    # turn in chat mode; the plain template ends with "Answer:" and expects " value".
    gold_text = answer if used_chat else " " + answer
    gold_ids = tokenizer(gold_text, add_special_tokens=False)["input_ids"]
    return PromptBundle(
        text=text,
        input_ids=torch.tensor([ids], dtype=torch.long),
        role_ids=role_ids,
        doc_token_span=(doc_first, suffix_start),
        suffix_start=suffix_start,
        answer_token_positions=torch.tensor(ans_pos, dtype=torch.long),
        gold_answer=answer,
        gold_answer_ids=torch.tensor(gold_ids, dtype=torch.long),
        format=sample.format,
        n_tokens=T,
        delimiter_token_fraction=float((doc_roles == DELIMITER).float().mean()) if doc_roles.numel() else 0.0,
        question=question,
        needle_depth=sample.needle.get("depth"),
        id_token_positions=id_pos_t,
        used_chat_template=used_chat,
    )


def _first_non_ws(text: str, lo: int, hi: int) -> int | None:
    return next((i for i in range(lo, hi) if not text[i].isspace()), None)


def _last_non_ws(text: str, lo: int, hi: int) -> int | None:
    return next((i for i in range(hi - 1, lo - 1, -1) if not text[i].isspace()), None)


def prompt_overhead_tokens(tokenizer, fmt: str, use_chat_template: bool = True) -> int:
    """Approximate prompt tokens outside the document (typical question length)."""
    prefix, suffix, _ = render_prompt_parts(tokenizer, fmt, _OVERHEAD_QUESTION, use_chat_template)
    return len(tokenizer(prefix + suffix, add_special_tokens=False)["input_ids"])


def make_samples(
    tokenizer,
    formats: Sequence[str],
    n_per_format: int,
    target_tokens: int,
    seed: int,
    n_fields: int = 5,
    use_chat_template: bool = True,
) -> list[PromptBundle]:
    """Prompts whose FULL length lands near ``target_tokens``, interleaved by format.

    Each sample draws from ``random.Random(f"{seed}:{fmt}:{i}")``, so it is fixed
    by (seed, format, index) regardless of which other formats or counts run --
    a resumed or extended sweep regenerates identical documents.
    """
    for fmt in formats:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; choose from {list(FORMATS)}")
    per_fmt: dict[str, list[PromptBundle]] = {}
    for fmt in formats:
        doc_target = max(16, int(target_tokens) - prompt_overhead_tokens(tokenizer, fmt, use_chat_template))
        bundles = []
        for i in range(n_per_format):
            rng = random.Random(f"{seed}:{fmt}:{i}")
            doc = grow_to_token_length(fmt, rng, tokenizer, doc_target, n_fields=n_fields, needle=True)
            b = build_prompt(tokenizer, doc, use_chat_template=use_chat_template)
            b.sample_id = f"{fmt}-t{int(target_tokens)}-s{seed}-{i}"
            b.target_tokens = int(target_tokens)
            b.seed = seed
            bundles.append(b)
        per_fmt[fmt] = bundles
    return [per_fmt[fmt][i] for i in range(n_per_format) for fmt in formats]


# --------------------------------------------------------------------------- #
# Arms, quant specs, config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Arm:
    name: str
    method: str
    role_weights: dict | None
    exposure_normalize: bool
    variant: str | None = None


def load_policy_variants(path: str | os.PathLike | None = None, section: str = "variants") -> dict[str, dict]:
    """``{variant: {"delimiter","key","value"}}`` from policy_variants.yaml.

    ``section="variants"`` holds score multipliers (rc, rc_snapkv);
    ``section="quota_variants"`` holds budget shares (rc_quota). They are kept in
    separate namespaces because the same numbers mean different things.
    """
    with open(path or DEFAULT_VARIANTS_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {name: dict(v["role_weights"]) for name, v in (raw.get(section) or {}).items()}


def load_quota_variants(path: str | os.PathLike | None = None) -> dict[str, dict]:
    return load_policy_variants(path, section="quota_variants")


def parse_arm(spec: str, variants: dict, quota_variants: dict | None = None) -> Arm:
    """Parse ``<method>[:<variant>][+en]`` (see the module docstring for semantics).

    ``rc_quota`` variants come from ``quota_variants`` (loaded from the default
    policy file when not given); ``rc`` / ``rc_snapkv`` variants from ``variants``.
    """
    name = spec.strip()
    body = name
    en = body.endswith("+en")
    if en:
        body = body[: -len("+en")]
    if "+" in body:
        raise ValueError(f"arm {spec!r}: the only suffix allowed is '+en'")
    method, sep, variant = body.partition(":")
    if method not in ARM_METHODS:
        raise ValueError(f"arm {spec!r}: unknown method {method!r}; expected one of {ARM_METHODS}")
    weights = None
    if method in ROLE_METHODS:
        pool = variants
        if method in QUOTA_METHODS:
            pool = quota_variants if quota_variants is not None else load_quota_variants()
        if not variant:
            raise ValueError(f"arm {spec!r}: method {method!r} needs ':<variant>' from {sorted(pool)}")
        if variant not in pool:
            raise ValueError(f"arm {spec!r}: unknown variant {variant!r}; expected one of {sorted(pool)}")
        v = pool[variant]
        weights = dict(v["role_weights"] if "role_weights" in v else v)
    elif sep:
        raise ValueError(f"arm {spec!r}: method {method!r} takes no variant")
    if en and method not in EN_METHODS:
        raise ValueError(f"arm {spec!r}: '+en' is only valid for {EN_METHODS}")
    return Arm(name=name, method=method, role_weights=weights, exposure_normalize=en, variant=variant or None)


def parse_quant(spec: str, group_size: int = 64, residual_length: int = 32) -> dict | None:
    """``"fp"`` -> None; ``"int4"`` -> quant kwargs; ``"int4+delim"`` -> mixed precision.

    The ``+<role>`` suffix keeps that role's tokens unquantized while everything
    else drops to the given bit width (``int4+delim``, ``int2+delim``, and
    ``+key`` / ``+value`` for completeness). This is the KVSink-style test: the
    eviction decision and the token budget are unchanged, so any difference is
    caused by precision alone.
    """
    s = spec.strip().lower()
    if s == "fp":
        return None
    base, _, roles = s.partition("+")
    if base not in QUANT_BITS:
        raise ValueError(f"unknown quant {spec!r}; expected 'fp' or one of {sorted(QUANT_BITS)}[+role]")
    b = QUANT_BITS[base]
    cfg = {"key_bits": b, "value_bits": b, "group_size": int(group_size), "residual_length": int(residual_length)}
    if roles:
        names = []
        for r in roles.split("+"):
            full = {"delim": "delimiter", "delimiter": "delimiter", "key": "key", "value": "value"}.get(r)
            if full is None:
                raise ValueError(f"unknown role {r!r} in quant spec {spec!r}; use delim, key or value")
            names.append(full)
        cfg["exact_roles"] = names
    return cfg


@dataclass
class EvalConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "auto"
    dtype: str = "auto"
    formats: list[str] = field(default_factory=lambda: ["json", "csv", "xml", "yaml"])
    n_per_format: int = 6
    target_tokens: int | list[int] = 1024
    seed: int = 1234
    n_fields: int = 5
    use_chat_template: bool = True
    arms: list[str] = field(default_factory=lambda: ["full", "h2o", "snapkv", "vatp"])
    budgets: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.4])
    quants: list[str] = field(default_factory=lambda: ["fp"])
    role_source: str = "oracle"
    probe: str | None = None
    # Added to the VALUE logit before the argmax when role_source="probe".
    # 0.0 reproduces the plain argmax exactly, so old probe runs are unchanged.
    value_margin: float = 0.0
    policy_variants: str = DEFAULT_VARIANTS_PATH
    sink_tokens: int = 4
    recent_window: int = 32
    snapkv_window: int = 32
    pool_kernel: int = 7
    # Item 4. "full" records the whole attention matrix via AttentionRecorder and
    # yields both attn_colsum and attn_window. "window" recomputes attn_window
    # only, at O(win*T), so h2o/vatp/rc cannot run -- run_ablation refuses them.
    score_mode: str = "full"
    group_size: int = 64
    residual_length: int = 32
    extra_new_tokens: int = 8
    limit: int | None = None
    out: str | None = None


def load_eval_config(path: str | os.PathLike, profile: str | None = None, overrides: dict | None = None) -> EvalConfig:
    """Top-level keys, then ``profiles.<profile>``, then non-None ``overrides``."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    profiles = raw.pop("profiles", {}) or {}
    merged = dict(raw)
    if profile is not None:
        if profile not in profiles:
            raise ValueError(f"unknown profile {profile!r}; available: {sorted(profiles)}")
        merged.update(profiles[profile] or {})
    merged.update({k: v for k, v in (overrides or {}).items() if v is not None})
    known = {f.name for f in fields(EvalConfig)}
    unknown = set(merged) - known
    if unknown:
        raise ValueError(f"unknown eval config keys {sorted(unknown)}")
    cfg = EvalConfig(**merged)
    if not Path(cfg.policy_variants).is_absolute() and not Path(cfg.policy_variants).exists():
        cfg.policy_variants = str(PROJECT_ROOT / cfg.policy_variants)
    return cfg


# --------------------------------------------------------------------------- #
# Prefill, compression, decode
# --------------------------------------------------------------------------- #
@dataclass
class PrefillState:
    """Everything shared by all arms of one sample (computed from T-1 tokens)."""

    full_cache: Any
    attn_colsum: list[torch.Tensor] | None  # None in window score_mode
    attn_window: list[torch.Tensor]
    role_ids: torch.Tensor  # (n_cached,) roles used for scoring (oracle or probe)
    n_cached: int
    prefill_seconds: float
    full_kv_bytes: int
    probe_role_accuracy: float | None = None
    probe_seconds: float | None = None  # None under oracle labels: no probe ran


def sliding_window_limit(model) -> int | None:
    """The model's sliding-window size, or None when it attends to everything.

    Phi-3-mini-4k sets ``sliding_window=2047``; Llama-3.1 and Qwen2.5 do not use one.
    """
    window = getattr(model.config, "sliding_window", None)
    if window is None or getattr(model.config, "use_sliding_window", True) is False:
        return None
    return int(window)


def disable_sliding_window(model) -> int | None:
    """Turn the window off and return what it was, so runs can record the change."""
    window = sliding_window_limit(model)
    if window is not None:
        model.config.sliding_window = None
        LOG.warning(
            "sliding_window=%d disabled: this model would otherwise attend to nothing "
            "through a compressed cache, and would hide any prompt token older than the "
            "window even with a full cache. Every arm is affected equally, but the model "
            "no longer matches its deployed configuration -- say so in the write-up.",
            window,
        )
    return window


def check_sliding_window(model, max_true_position: int) -> None:
    """Refuse to produce silently wrong numbers on a windowed model.

    After eviction the next token's TRUE position is far beyond the physical cache
    length. HF masks key column ``c`` whenever ``c <= cache_position - sliding_window``,
    so once the true position passes the window that condition holds for *every*
    surviving column: attention goes uniform and the answer is noise. It fails
    quietly -- no error, just bad numbers -- so it is checked up front.
    """
    window = sliding_window_limit(model)
    if window is not None and max_true_position >= window:
        raise ValueError(
            f"{getattr(model.config, '_name_or_path', 'model')} uses sliding-window attention "
            f"(window={window}), but this run reaches true position {max_true_position}. Past the "
            f"window every cached column is masked out and the results are meaningless.\n"
            f"Fix it either way:\n"
            f"  * keep prompts under the window: --target-tokens {max(256, window - 128)} or less, or\n"
            f"  * pass --disable-sliding-window to evaluate with full attention (documented deviation)."
        )


def _device_of(model) -> torch.device:
    return next(model.parameters()).device


def _logits_kwargs(model) -> dict:
    # Prefill logits are never used (see the last-prompt-token rule); keeping one
    # position avoids a T x vocab tensor (0.6 GB for Qwen at T=1024 in fp32).
    if "num_logits_to_keep" in inspect.signature(model.forward).parameters:
        return {"num_logits_to_keep": 1}
    return {}


@torch.no_grad()
def prefill(model, bundle: PromptBundle, cfg: EvalConfig, role_source: str = "oracle", probe=None,
            value_margin: float = 0.0) -> PrefillState:
    """Prefill all prompt tokens but the last, recording attention (and probe hidden)."""
    if role_source not in ROLE_SOURCES:
        raise ValueError(f"role_source must be one of {ROLE_SOURCES}, got {role_source!r}")
    if role_source == "probe" and probe is None:
        raise ValueError("role_source='probe' needs a RoleClassifier")
    device = _device_of(model)
    ids = bundle.input_ids[:, :-1].to(device)
    n_cached = ids.shape[1]
    timer = ThroughputTimer(device=device.type)
    probe_layer = probe.layer_idx if (probe is not None and role_source == "probe") else None
    mode = getattr(cfg, "score_mode", "full")
    if mode == "none":
        # No scores at all. The `full` arm evicts nothing, so it needs none, and
        # computing them would force a backend (eager for the matrix, or the
        # window scorer's hooks) on a run whose whole point is to vary the
        # backend. This is what lets the FINDING 15 backend check run on models
        # whose RoPE plumbing the window scorer does not support -- Phi-3
        # computes cos/sin inside the attention module rather than receiving
        # them, so the window path cannot hook it. Any arm that ranks tokens
        # must be refused by the caller before reaching here.
        timer.start()
        out = model(input_ids=ids, use_cache=True, **_logits_kwargs(model))
        seconds = timer.stop()
        colsum = window = None
        hidden = None
        if probe_layer is not None:
            raise ValueError("score_mode='none' cannot provide probe hidden states")
    elif mode == "window":
        # Window-only path: no output_attentions, so the heads x q x k matrix is
        # never built and the prefill may run on a fused backend. attn_colsum is
        # unavailable by construction; callers must not request arms that need it.
        from src.models.window_scorer import WindowAttentionRecorder

        with WindowAttentionRecorder(
            model, snapkv_window=cfg.snapkv_window, probe_layer_idx=probe_layer
        ) as wrec:
            timer.start()
            out = model(input_ids=ids, use_cache=True, **_logits_kwargs(model))
            seconds = timer.stop()
            window = wrec.scores(out.past_key_values)
            colsum, hidden = None, wrec.probe_hidden
    else:
        with AttentionRecorder(model, probe_layer_idx=probe_layer, snapkv_window=cfg.snapkv_window) as rec:
            timer.start()
            out = run_with_recording(model, rec, input_ids=ids, use_cache=True, **_logits_kwargs(model))
            seconds = timer.stop()
            colsum, window, hidden = list(rec.attn_colsum), list(rec.attn_window), rec.probe_hidden
    full = out.past_key_values
    del out

    oracle = bundle.role_ids[:n_cached]
    probe_acc = None
    probe_seconds = None
    if role_source == "probe":
        timer.start()
        # classify_protected with margin 0.0 is argmax, i.e. exactly classify().
        roles = probe.classify_protected(hidden, value_margin=value_margin).reshape(-1).long().cpu()
        probe_seconds = timer.stop()
        if roles.numel() != n_cached:
            raise ValueError(f"probe returned {roles.numel()} roles for {n_cached} cached tokens")
        probe_acc = float((roles == oracle).float().mean())
    else:
        roles = oracle.clone()
    return PrefillState(
        full, colsum, window, roles, n_cached, seconds, kv_cache_bytes(full), probe_acc, probe_seconds
    )


def effective_budget(budget: int | float, n_cached: int, sink_tokens: int, recent_window: int) -> tuple[int, bool]:
    """``(tokens, clamped)``: the resolved budget raised to the force-kept floor."""
    requested = resolve_budget(budget, n_cached)
    n_sink = min(sink_tokens, n_cached)
    recent_start = max(n_cached - recent_window, n_sink)
    forced = n_sink + (n_cached - recent_start)
    return max(requested, forced), forced > requested


def arm_rand_seed(cfg_seed: int, sample_id: str, arm_name: str) -> int:
    """Stable seed for the `random` arm: reproducible across runs and machines.

    crc32 rather than hash(): hash() of a str is salted per interpreter run, so
    a hash-derived seed would make the random baseline unreproducible.
    """
    tag = f"{sample_id}|{arm_name}".encode("utf-8")
    return (int(cfg_seed) * 2654435761 + zlib.crc32(tag)) % (2 ** 31 - 1)


def compress(
    state: PrefillState, bundle: PromptBundle, arm: Arm, budget: int | float, quant: dict | None, cfg: EvalConfig,
    rand_seed: int | None = None,
) -> tuple[RoleConditionalCache, dict]:
    """Build the arm's cache from the shared prefill; returns (cache, budget info)."""
    n = state.n_cached
    recent = max(cfg.recent_window, n - bundle.suffix_start)  # question + generation prompt stay
    if arm.method == "full":
        tokens, clamped, budget_arg = n, False, None
    else:
        tokens, clamped = effective_budget(budget, n, cfg.sink_tokens, recent)
        budget_arg = tokens
    cache = RoleConditionalCache.from_prefill(
        state.full_cache,
        method=arm.method,
        budget=budget_arg,
        attn_colsum=state.attn_colsum,
        attn_window=state.attn_window,
        role_ids=state.role_ids,
        role_weights=arm.role_weights,
        sink_tokens=cfg.sink_tokens,
        recent_window=recent,
        exposure_normalize=arm.exposure_normalize,
        pool_kernel=cfg.pool_kernel,
        quant=quant,
        rand_seed=rand_seed,
    )
    return cache, {"budget_tokens": int(tokens), "budget_clamped": bool(clamped), "protected_window": int(recent)}


@torch.no_grad()
def decode_step(model, cache: RoleConditionalCache, token_id: int) -> torch.Tensor:
    """Feed one token at the cache's TRUE position; returns float32 ``(vocab,)`` logits."""
    device = _device_of(model)
    pos = int(cache.true_length)
    out = model(
        input_ids=torch.tensor([[int(token_id)]], device=device),
        past_key_values=cache,
        position_ids=torch.tensor([[pos]], device=device),
        cache_position=torch.tensor([pos], device=device),
        attention_mask=None,
        use_cache=True,
    )
    return out.logits[0, -1].float()


@torch.no_grad()
def teacher_force(model, cache: RoleConditionalCache, first_token_id: int, gold_ids: torch.Tensor) -> dict:
    """Mutates ``cache``. Scores gold tokens; ``first_logits`` are the last prompt token's."""
    gold = [int(t) for t in gold_ids.reshape(-1).tolist()]
    if not gold:
        raise ValueError("gold answer tokenized to zero tokens")
    feed = [int(first_token_id)] + gold[:-1]
    nll, hits, first_logits = 0.0, 0, None
    for t, tok in enumerate(feed):
        logits = decode_step(model, cache, tok)
        cache.set_last_role(VALUE)
        if first_logits is None:
            first_logits = logits.detach().cpu().clone()
        nll += float(-torch.log_softmax(logits, dim=-1)[gold[t]])
        hits += int(int(logits.argmax()) == gold[t])
    return {"answer_nll": nll / len(gold), "answer_token_acc": hits / len(gold), "first_logits": first_logits}


def stop_token_ids(model, tokenizer) -> set[int]:
    ids: set[int] = set()
    for src in (tokenizer.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple)):
            ids.update(int(x) for x in src)
    return ids


@torch.no_grad()
def greedy_generate(
    model, tokenizer, cache: RoleConditionalCache, first_token_id: int, max_new_tokens: int, stop_ids: Iterable[int]
) -> tuple[str, int]:
    """Mutates ``cache``. Returns (answer text, forward passes run)."""
    stop = set(stop_ids)
    token, generated, steps = int(first_token_id), [], 0
    for _ in range(max_new_tokens):
        logits = decode_step(model, cache, token)
        cache.set_last_role(VALUE)
        steps += 1
        token = int(logits.argmax())
        if token in stop:
            break
        generated.append(token)
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if "\n" in text.lstrip():  # a newline after content ends a value-only answer
            break
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text.split("\n")[0].strip(), steps


# --------------------------------------------------------------------------- #
# Per-sample evaluation
# --------------------------------------------------------------------------- #
def budget_key(budget: int | float) -> float | int:
    return int(budget) if isinstance(budget, int) and not isinstance(budget, bool) else round(float(budget), 6)


def row_key(sample_id: str, arm: str, budget: int | float, quant: str, role_source: str,
            value_margin: float = 0.0) -> tuple:
    """Identity of one evaluated cell.

    ``value_margin`` is part of the key: the same sample under two probe
    margins is two different measurements, and without it they collide in
    resume and in aggregate.py. It defaults to 0.0 so that rows written before
    the margin existed keep exactly the key they had.
    """
    return (str(sample_id), str(arm), budget_key(budget), str(quant), str(role_source),
            float(value_margin))


def _row_key_from_row(row: dict) -> tuple | None:
    try:
        return row_key(row["sample_id"], row["arm"], row["budget"], row["quant"],
                       row["role_source"], row.get("value_margin", 0.0))
    except KeyError:
        return None


# Tokens either side of the answer span counted as its local context. 32 is the
# scale of one record in these prompts, so the window covers the enclosing
# record without reaching the neighbouring ones. Not tuned.
ANSWER_CONTEXT_WINDOW = 32


def retention_metrics(cache: RoleConditionalCache, bundle: PromptBundle, n_cached: int) -> dict:
    """Needle and per-role retention from ``kept_positions`` (call before decoding)."""
    answer = bundle.answer_token_positions
    d0, d1 = bundle.doc_token_span[0], min(bundle.doc_token_span[1], n_cached)
    doc_roles = bundle.role_ids[d0:d1]
    needle, per_role = [], {name: [] for name in LABEL_NAMES}

    # Item 5. Answer-span retention does not explain the probe collapse: with
    # needle_retention_mean AND _min matched, oracle labels still answer ~5x more
    # often (n=76, 9-0 discordant, p=0.004). The surviving hypothesis is that the
    # quota keeps the answer tokens but evicts the LOCAL CONTEXT that identifies
    # which record the value belongs to. These two metrics separate "kept the
    # answer's neighbourhood" from "kept VALUE tokens somewhere else entirely".
    ctx_lo = max(d0, int(answer.min()) - ANSWER_CONTEXT_WINDOW)
    ctx_hi = min(d1, int(answer.max()) + 1 + ANSWER_CONTEXT_WINDOW)
    in_ctx = torch.zeros(n_cached, dtype=torch.bool)
    in_ctx[ctx_lo:ctx_hi] = True
    in_ctx[answer] = False                      # neighbourhood EXCLUDES the answer
    value_rid = LABEL_NAMES.index("value")
    is_far_value = torch.zeros(n_cached, dtype=torch.bool)
    is_far_value[d0:d1] = doc_roles == value_rid
    is_far_value[ctx_lo:ctx_hi] = False         # VALUE tokens outside the window
    ctx_ret, far_val_ret = [], []

    # Item 5, token-specific form of hypothesis (b). answer_context_retention is
    # role-blind VOLUME over ~64 tokens and its null (0.306 vs 0.301, n=100) does
    # NOT settle whether the few tokens naming the queried record survive. A local
    # pre-check over 40 t4_phi3 prompts: the id is 6 tokens in every format, unique
    # in the document in 40/40, median 36 tokens from the answer (range 2-97), and
    # inside the +/-32 window in only 19/40. So W=32 covered the id about half the
    # time and diluted it ~6-in-64; these metrics isolate it.
    # id_answer_joint is the quantity no existing metric covers: retrieval needs the
    # id AND the answer in the SAME head's cache, so it is all-or-nothing per head,
    # mirroring `contains`.
    id_pos = bundle.id_token_positions
    if id_pos is not None:
        id_pos = id_pos[id_pos < n_cached]
        if id_pos.numel() == 0:
            id_pos = None
    id_ret, id_joint = [], []

    for kept in cache.kept_positions:
        kept = kept.detach().cpu()
        kept = kept[kept < n_cached]
        mask = torch.zeros(n_cached, dtype=torch.bool)
        mask[kept] = True
        needle.append(float(mask[answer].float().mean()))
        if id_pos is not None:
            kept_id = mask[id_pos]
            id_ret.append(float(kept_id.float().mean()))
            id_joint.append(float(bool(kept_id.all()) and bool(mask[answer].all())))
        if bool(in_ctx.any()):
            ctx_ret.append(float(mask[in_ctx].float().mean()))
        if bool(is_far_value.any()):
            far_val_ret.append(float(mask[is_far_value].float().mean()))
        doc_mask = mask[d0:d1]
        for rid, name in enumerate(LABEL_NAMES):
            sel = doc_roles == rid
            if bool(sel.any()):
                per_role[name].append(float(doc_mask[sel].float().mean()))
    role_ret = {n: (sum(v) / len(v) if v else None) for n, v in per_role.items()}
    ctx_mean = sum(ctx_ret) / len(ctx_ret) if ctx_ret else None
    far_val_mean = sum(far_val_ret) / len(far_val_ret) if far_val_ret else None
    id_mean = sum(id_ret) / len(id_ret) if id_ret else None
    id_min = min(id_ret) if id_ret else None
    id_joint_mean = sum(id_joint) / len(id_joint) if id_joint else None
    if id_pos is None:
        id_dist = None
    else:
        id_dist = int(min(abs(int(j) - int(a)) for j in id_pos for a in answer))

    def ratio(a: float | None, b: float | None) -> float | None:
        return a / b if a is not None and b not in (None, 0.0) else None

    return {
        "needle_retention_mean": sum(needle) / len(needle),
        "needle_retention_min": min(needle),
        "role_retention": role_ret,
        "key_over_value_retention": ratio(role_ret["key"], role_ret["value"]),
        "delimiter_over_value_retention": ratio(role_ret["delimiter"], role_ret["value"]),
        "answer_context_retention": ctx_mean,
        "distant_value_retention": far_val_mean,
        "context_over_distant_value": ratio(ctx_mean, far_val_mean),
        "answer_context_window": int(ANSWER_CONTEXT_WINDOW),
        "answer_context_tokens": int(in_ctx.sum()),
        "id_retention_mean": id_mean,
        "id_retention_min": id_min,
        "id_answer_joint": id_joint_mean,
        "id_tokens": None if id_pos is None else int(id_pos.numel()),
        "id_answer_distance": id_dist,
    }


def _as_arm(a: Arm | str, variants: dict | None, cfg: EvalConfig) -> Arm:
    if isinstance(a, Arm):
        return a
    if variants is None:
        variants = load_policy_variants(cfg.policy_variants)
    return parse_arm(a, variants, load_quota_variants(cfg.policy_variants))


def evaluate_sample(
    model,
    tokenizer,
    bundle: PromptBundle,
    arms: Sequence[Arm | str],
    budgets: Sequence[int | float],
    quants: Sequence[str],
    role_source: str = "oracle",
    probe=None,
    cfg: EvalConfig | None = None,
    skip_keys: set[tuple] | None = None,
    model_name: str | None = None,
) -> list[dict]:
    """One prefill, then one row per (arm, budget, quant) not in ``skip_keys``.

    ``full`` runs once per quant with budget recorded as 1.0.
    """
    cfg = cfg or EvalConfig()
    variants = None if all(isinstance(a, Arm) for a in arms) else load_policy_variants(cfg.policy_variants)
    arm_objs = [_as_arm(a, variants, cfg) for a in arms]
    quant_cfgs = {q: parse_quant(q, cfg.group_size, cfg.residual_length) for q in quants}
    combos = []
    for q in quants:
        for arm in arm_objs:
            for b in ([1.0] if arm.method == "full" else budgets):
                if skip_keys and row_key(bundle.sample_id, arm.name, b, q, role_source,
                                         getattr(cfg, "value_margin", 0.0)) in skip_keys:
                    continue
                combos.append((arm, b, q))
    if not combos:
        return []

    model_name = model_name or cfg.model or getattr(model.config, "_name_or_path", "")
    device = _device_of(model)
    stop_ids = stop_token_ids(model, tokenizer)
    last_token = int(bundle.input_ids[0, -1])
    last_role = int(bundle.role_ids[-1])
    gold_ids = bundle.gold_answer_ids
    max_new = int(gold_ids.numel()) + int(cfg.extra_new_tokens)
    T = bundle.n_tokens
    answer_pos = bundle.answer_token_positions

    check_sliding_window(model, bundle.n_tokens + max_new)
    # Item 7 of Review 2. Clear the peak counter so the eager-prefill peak is
    # attributed to the prefill and not to whichever arm happens to run first.
    peak_gpu_memory_mb(reset=True)
    state = prefill(model, bundle, cfg, role_source=role_source, probe=probe,
                    value_margin=getattr(cfg, "value_margin", 0.0))
    prefill_peak_mb = peak_gpu_memory_mb(reset=True) or None
    timer = ThroughputTimer(device=device.type)
    rows: list[dict] = []
    for arm, budget, q in combos:
        peak_gpu_memory_mb(reset=True)
        timer.start()
        cache, binfo = compress(
            state, bundle, arm, budget, quant_cfgs[q], cfg,
            rand_seed=(arm_rand_seed(cfg.seed, bundle.sample_id, arm.name)
                       if arm.method == "random" else None),
        )
        compress_seconds = timer.stop()
        kv_bytes = kv_cache_bytes(cache)
        kept_tokens = int(cache.get_seq_length())
        ret = retention_metrics(cache, bundle, state.n_cached)

        tf_cache = copy.deepcopy(cache)
        tf = teacher_force(model, tf_cache, last_token, gold_ids)
        del tf_cache

        timer.start()
        generated, steps = greedy_generate(model, tokenizer, cache, last_token, max_new, stop_ids)
        decode_seconds = timer.stop()
        del cache

        norm_gold, norm_gen = normalize_answer(bundle.gold_answer), normalize_answer(generated)
        rows.append(
            {
                "sample_id": bundle.sample_id,
                "format": bundle.format,
                "target_tokens": bundle.target_tokens,
                "needle_depth": bundle.needle_depth,
                "needle_token_depth": int(answer_pos[0]) / max(T - 1, 1),
                "arm": arm.name,
                "method": arm.method,
                "variant": arm.variant,
                "exposure_normalize": arm.exposure_normalize,
                "budget": budget_key(budget),
                "quant": q,
                "role_source": role_source,
                "value_margin": float(getattr(cfg, "value_margin", 0.0)),
                "model": model_name,
                "seed": bundle.seed,
                "delimiter_token_fraction": bundle.delimiter_token_fraction,
                "sliding_window": sliding_window_limit(model),
                "prompt_tokens": T,
                "answer_tokens": int(answer_pos.numel()),
                **binfo,
                **ret,
                "answer_nll": tf["answer_nll"],
                "answer_token_acc": tf["answer_token_acc"],
                "generated": generated,
                "gold_answer": bundle.gold_answer,
                "em": exact_match(generated, bundle.gold_answer),
                "contains": float(bool(norm_gold) and norm_gold in norm_gen),
                "f1": f1_token(generated, bundle.gold_answer),
                "kv_bytes": int(kv_bytes),
                "full_kv_bytes": int(state.full_kv_bytes),
                "compression_ratio": state.full_kv_bytes / kv_bytes if kv_bytes > 0 else None,
                "kept_tokens": kept_tokens,
                "prefill_seconds": state.prefill_seconds,
                "compress_seconds": compress_seconds,
                "decode_seconds": decode_seconds,
                "decode_tokens_per_second": steps / decode_seconds if decode_seconds > 0 else None,
                "probe_role_accuracy": state.probe_role_accuracy,
                # Item 7 of Review 2. compress_seconds above is the combined
                # allocate-and-quantize step; peak memory is this arm's own peak.
                "probe_seconds": state.probe_seconds,
                "prefill_peak_memory_mb": prefill_peak_mb,
                "peak_memory_mb": (peak_gpu_memory_mb(reset=True) or None),
                "last_prompt_token_role": LABEL_NAMES[last_role],
            }
        )
    del state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


# --------------------------------------------------------------------------- #
# Sweep driver and summaries
# --------------------------------------------------------------------------- #
def run_eval(
    cfg: EvalConfig,
    model,
    tokenizer,
    probe=None,
    writer: ResultsWriter | None = None,
    resume: bool = True,
    samples: list[PromptBundle] | None = None,
) -> list[dict]:
    """Evaluate every sample x cell, appending rows through ``writer``; returns new rows."""
    variants = load_policy_variants(cfg.policy_variants)
    quota_variants = load_quota_variants(cfg.policy_variants)
    arms = [parse_arm(a, variants, quota_variants) for a in cfg.arms]
    for q in cfg.quants:
        parse_quant(q, cfg.group_size, cfg.residual_length)
    if cfg.role_source not in ROLE_SOURCES:
        raise ValueError(f"role_source must be one of {ROLE_SOURCES}")
    if samples is None:
        targets = cfg.target_tokens if isinstance(cfg.target_tokens, (list, tuple)) else [cfg.target_tokens]
        samples = []
        for tt in targets:
            samples += make_samples(
                tokenizer, cfg.formats, cfg.n_per_format, int(tt), cfg.seed, cfg.n_fields, cfg.use_chat_template
            )
    if cfg.limit is not None:
        samples = samples[: cfg.limit]

    done: set[tuple] = set()
    if resume and writer is not None and os.path.exists(writer.path):
        done = {k for k in map(_row_key_from_row, ResultsWriter.read(writer.path)) if k is not None}

    all_rows: list[dict] = []
    t0, n_evaluated = time.perf_counter(), 0
    for i, bundle in enumerate(samples):
        rows = evaluate_sample(
            model, tokenizer, bundle, arms, cfg.budgets, cfg.quants, cfg.role_source, probe, cfg,
            skip_keys=done, model_name=cfg.model,
        )
        for row in rows:
            if writer is not None:
                writer.write(row)
            done.add(_row_key_from_row(row))
        all_rows += rows
        if rows:
            n_evaluated += 1
            elapsed = time.perf_counter() - t0
            eta = elapsed / n_evaluated * (len(samples) - i - 1)
            LOG.info(
                "[%d/%d] %s T=%d rows=%d needle_ret(full-arm-excl)=%.2f elapsed=%.0fs eta=%.0fs",
                i + 1, len(samples), bundle.sample_id, bundle.n_tokens, len(rows),
                _mean([r["needle_retention_mean"] for r in rows if r["method"] != "full"]) or float("nan"),
                elapsed, eta,
            )
        else:
            LOG.info("[%d/%d] %s already complete, skipped", i + 1, len(samples), bundle.sample_id)
    return all_rows


def _mean(xs: Iterable[float | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(vals) / len(vals) if vals else None


SUMMARY_METRICS = ("needle_retention_mean", "contains", "em", "answer_nll", "key_over_value_retention", "compression_ratio")


def summarize_rows(rows: Sequence[dict]) -> list[dict]:
    """Mean metrics per (quant, arm, budget, role_source), in first-seen arm order."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["quant"], r["arm"], r["budget"], r["role_source"],
                           r.get("value_margin", 0.0)), []).append(r)
    arm_order = {a: i for i, a in enumerate(dict.fromkeys(r["arm"] for r in rows))}
    out = []
    for (q, arm, b, rs, vm), rs_rows in sorted(groups.items(), key=lambda kv: (kv[0][0], arm_order[kv[0][1]], kv[0][2], kv[0][4])):
        entry = {"quant": q, "arm": arm, "budget": b, "role_source": rs,
                 "value_margin": vm, "n": len(rs_rows)}
        entry.update({m: _mean(r.get(m) for r in rs_rows) for m in SUMMARY_METRICS})
        out.append(entry)
    return out


def _fmt(v: Any, width: int) -> str:
    if v is None:
        s = "-"
    elif isinstance(v, float):
        s = f"{v:.3f}"
    else:
        s = str(v)
    return s[:width].ljust(width)


def format_table(rows: Sequence[dict], columns: Sequence[tuple[str, int]]) -> str:
    header = " ".join(name.ljust(w)[:w] for name, w in columns)
    lines = [header, "-" * len(header)]
    lines += [" ".join(_fmt(r.get(name), w) for name, w in columns) for r in rows]
    return "\n".join(lines)


SUMMARY_COLUMNS = (
    ("quant", 5), ("arm", 28), ("budget", 6), ("n", 4), ("needle_retention_mean", 10), ("contains", 8),
    ("em", 6), ("answer_nll", 10), ("key_over_value_retention", 10), ("compression_ratio", 10),
)
SANITY_COLUMNS = (
    ("sample_id", 22), ("arm", 10), ("budget", 6), ("kept_tokens", 6), ("needle_retention_mean", 8),
    ("answer_nll", 8), ("em", 5), ("contains", 5), ("gold_answer", 20), ("generated", 30),
)
