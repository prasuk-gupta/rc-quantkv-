"""Evaluation metrics: answer quality, KV memory footprint, throughput."""

from __future__ import annotations

import re
import string
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch

# Bits per element for the dtypes the cache may hold.
_DTYPE_BITS = {
    torch.float32: 32,
    torch.float16: 16,
    torch.bfloat16: 16,
    torch.int8: 8,
    torch.uint8: 8,
}


# --------------------------------------------------------------------------- #
# Answer quality
# --------------------------------------------------------------------------- #
def normalize_answer(s: str) -> str:
    """SQuAD-style normalisation: lowercase, strip articles/punctuation/space."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_token(prediction: str, ground_truth: str) -> float:
    """Token-overlap F1 between a prediction and a reference answer."""
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(ground_truth).split()
    if not pred or not gold:
        return float(pred == gold)
    common = Counter(pred) & Counter(gold)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred)
    recall = n_same / len(gold)
    return 2 * precision * recall / (precision + recall)


def aggregate(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, float]:
    """Mean EM / F1 over a set of predictions."""
    if len(predictions) != len(references):
        raise ValueError(
            f"length mismatch: {len(predictions)} predictions vs {len(references)} references"
        )
    if not predictions:
        return {"em": 0.0, "f1": 0.0, "n": 0}
    em = sum(exact_match(p, r) for p, r in zip(predictions, references))
    f1 = sum(f1_token(p, r) for p, r in zip(predictions, references))
    n = len(predictions)
    return {"em": em / n, "f1": f1 / n, "n": n}


# --------------------------------------------------------------------------- #
# KV cache memory
# --------------------------------------------------------------------------- #
def tensor_bits(t: torch.Tensor) -> int:
    """Bits occupied by a tensor, honouring quantized (packed) integer dtypes."""
    bits = _DTYPE_BITS.get(t.dtype)
    if bits is None:
        bits = t.element_size() * 8
    return t.numel() * bits


def kv_cache_bytes(cache) -> int:
    """Total bytes held by a KV cache.

    Accepts anything exposing ``key_cache`` / ``value_cache`` lists (the
    HuggingFace ``DynamicCache`` shape) or a legacy tuple-of-tuples. Quantized
    caches should additionally expose ``quant_metadata_tensors()`` returning the
    scale/zero-point tensors, so the reported figure includes their overhead --
    ignoring it would flatter INT4 results, since per-group scales are a real
    and non-trivial cost at small group sizes. Caches whose bit-packed codes
    live outside ``key_cache`` / ``value_cache`` (e.g. ``RoleConditionalCache``
    in quant mode, where those lists hold only the full-precision residual)
    expose them via ``quantized_storage_tensors()``.
    """
    total_bits = 0
    keys = getattr(cache, "key_cache", None)
    values = getattr(cache, "value_cache", None)

    if keys is not None and values is not None:
        for t in list(keys) + list(values):
            if t is not None:
                total_bits += tensor_bits(t)
    else:  # legacy tuple format: ((k, v), (k, v), ...)
        for layer in cache:
            for t in layer:
                if t is not None:
                    total_bits += tensor_bits(t)

    for extra in ("quant_metadata_tensors", "quantized_storage_tensors", "exact_precision_tensors"):
        fn = getattr(cache, extra, None)
        if callable(fn):
            for t in fn():
                if t is not None:
                    total_bits += tensor_bits(t)

    return total_bits // 8


def compression_ratio(compressed_bytes: int, baseline_bytes: int) -> float:
    """Baseline / compressed. Higher is better; 1.0 means no saving."""
    if compressed_bytes <= 0:
        raise ValueError("compressed_bytes must be positive")
    return baseline_bytes / compressed_bytes


def theoretical_kv_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    bits: int = 16,
    batch_size: int = 1,
) -> int:
    """Analytic full-cache size, for sanity-checking measured numbers."""
    elements = 2 * batch_size * n_layers * n_kv_heads * head_dim * seq_len
    return elements * bits // 8


# --------------------------------------------------------------------------- #
# Throughput
# --------------------------------------------------------------------------- #
@dataclass
class ThroughputTimer:
    """Accumulates decode timings and reports tokens/sec.

    Synchronises CUDA before each reading -- without that, timings measure how
    fast Python queues kernels, not how fast they run.
    """

    device: str = "cuda"
    _elapsed: float = 0.0
    _tokens: int = 0
    _start: float | None = field(default=None, repr=False)
    prefill_seconds: float | None = None

    def _sync(self) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def start(self) -> None:
        self._sync()
        self._start = time.perf_counter()

    def stop(self, n_tokens: int = 0) -> float:
        if self._start is None:
            raise RuntimeError("ThroughputTimer.stop() called before start()")
        self._sync()
        dt = time.perf_counter() - self._start
        self._start = None
        self._elapsed += dt
        self._tokens += n_tokens
        return dt

    def mark_prefill(self, seconds: float) -> None:
        self.prefill_seconds = seconds

    @property
    def tokens_per_second(self) -> float:
        return self._tokens / self._elapsed if self._elapsed > 0 else 0.0

    def summary(self) -> dict[str, float]:
        out = {
            "tokens": self._tokens,
            "seconds": self._elapsed,
            "tokens_per_second": self.tokens_per_second,
        }
        if self.prefill_seconds is not None:
            out["prefill_seconds"] = self.prefill_seconds
        return out

    def reset(self) -> None:
        self._elapsed, self._tokens, self._start = 0.0, 0, None
        self.prefill_seconds = None


@torch.no_grad()
def peak_gpu_memory_mb(reset: bool = False) -> float:
    """Peak allocated CUDA memory in MB (0.0 on CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    peak = torch.cuda.max_memory_allocated() / (1024**2)
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return peak
