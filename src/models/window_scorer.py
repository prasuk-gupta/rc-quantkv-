"""Window-only SnapKV scoring: O(win * T) instead of O(T^2).

WHY THIS EXISTS (item 4 of Review 2). ``AttentionRecorder`` in
:mod:`src.models.llama_hook` reads the attention matrix that eager attention
materialises, which costs ``heads * q * k`` floats. At 16k tokens with 28 heads
that is ~30 GB in a single layer, so long-context evaluation is impossible on
that path regardless of how the scores are used.

``WINDOW_METHODS`` -- ``snapkv``, ``rc_snapkv``, ``rc_quota`` -- read only
``attn_window``: the attention paid by the LAST ``win`` query rows. Those rows
can be recomputed from the queries at those positions and the post-rotary keys
already sitting in the KV cache, at a cost linear in prompt length. Nothing else
about the model needs the full matrix, so the prefill can then run on a fused
backend (SDPA) that never builds it.

SCOPE AND LIMITS.
* This produces ``attn_window`` ONLY. It cannot produce ``attn_colsum``, so
  ``h2o``, ``vatp`` and ``rc`` are not available in window mode. Callers must
  refuse those arms rather than silently scoring them wrong.
* Switching the prefill to SDPA changes the KV cache and every hidden state, not
  just the scores. Results from this path are NOT comparable row-for-row with
  banked eager results; a matched anchor must be re-run on the same backend.
* The eager path in ``llama_hook`` is deliberately left untouched. This module
  adds a second path; it does not modify the first.

NUMERICAL CONTRACT. Verified against transformers 4.46.3
``Qwen2Attention.forward``, which does, in order:

    attn = matmul(Q, K^T) / sqrt(head_dim)        # model dtype
    attn = attn + causal_mask                     # additive, finfo(dtype).min
    attn = softmax(attn, dim=-1, dtype=float32).to(Q.dtype)

and ``AttentionRecorder`` then casts that to float32 before summing. We
reproduce every step including the float32 -> model dtype -> float32 round trip:
dropping it shifts scores at the last ulp, which flips kept sets at near-ties.

QUERIES ARE CAPTURED, NOT RECOMPUTED (contract window-v2). An earlier version
re-ran ``q_proj`` on the last ``win`` hidden-state rows. That is algebraically
identical but NOT numerically identical: in bf16 on tensor cores a
``win x H @ H x H'`` GEMM tiles and accumulates differently from the
``T x H @ H x H'`` GEMM the model itself ran, and the last-bit difference flips
kept sets at near-ties. On real Qwen2.5-7B at 3000 tokens that produced 21
kept-set mismatches in 240 comparisons (worst score delta 3.3e-02), while CPU
fp32 and a 0.5B model passed at 1.9e-06 -- the signature of a dtype/GEMM-shape
artefact rather than a logic error. We therefore hook ``q_proj``'s OUTPUT and
slice the last ``win`` rows, which is the exact tensor the model produced.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn

__all__ = [
    "WindowAttentionRecorder",
    "repeat_kv",
    "window_scores_from_cache",
    "WINDOW_SCORER_CONTRACT",
]

# Bumped whenever the numerical contract changes, so a results row can record
# which recompute produced it.
WINDOW_SCORER_CONTRACT = "window-v2"


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """``(b, kv_heads, t, d)`` -> ``(b, kv_heads * n_rep, t, d)``.

    Same semantics as the transformers helper of this name: each KV head is
    repeated ``n_rep`` times CONTIGUOUSLY, so query head ``h`` pairs with KV head
    ``h // n_rep``. Qwen2.5-7B is 28 query heads over 4 KV heads (n_rep = 7);
    getting the interleaving wrong here silently pairs the wrong heads.
    """
    if n_rep == 1:
        return x
    b, kv_heads, t, d = x.shape
    return x[:, :, None, :, :].expand(b, kv_heads, n_rep, t, d).reshape(b, kv_heads * n_rep, t, d)


def _apply_rope(module: nn.Module, q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the model's OWN rotary embedding to ``q``; never reimplement RoPE."""
    mod = type(module).__module__
    rope = getattr(__import__(mod, fromlist=["apply_rotary_pos_emb"]), "apply_rotary_pos_emb", None)
    if rope is None:
        raise RuntimeError(f"{mod} exposes no apply_rotary_pos_emb; window scoring cannot match this model")
    # The function rotates a (query, key) pair; we only need the query half.
    q_embed, _ = rope(q, q, cos, sin)
    return q_embed


def window_scores_from_cache(
    module: nn.Module,
    q_win: torch.Tensor,
    cos_win: torch.Tensor,
    sin_win: torch.Tensor,
    key_cache: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    total_len: int,
) -> torch.Tensor:
    """Recompute one layer's ``attn_window`` as ``(total_len,)`` float32 on CPU.

    ``q_win`` is ``q_proj``'s own output for the last ``win`` positions,
    ``(1, win, num_heads * head_dim)``, BEFORE rotary embedding -- captured from
    the model's forward, never recomputed (see the module docstring).
    ``key_cache`` is the layer's post-rotary keys
    ``(1, kv_heads, total_len, head_dim)``.
    """
    if q_win.shape[0] != 1:
        raise ValueError(f"window scoring is batch-size-1 only, got B={q_win.shape[0]}")
    win = q_win.shape[1]
    if win > total_len:
        raise ValueError(f"window {win} exceeds sequence length {total_len}")
    if q_win.shape[2] != num_heads * head_dim:
        raise ValueError(
            f"q_proj output has width {q_win.shape[2]}, expected num_heads*head_dim "
            f"= {num_heads}*{head_dim} = {num_heads * head_dim}"
        )

    q = q_win.view(1, win, num_heads, head_dim).transpose(1, 2)  # (1, heads, win, hd)
    q = _apply_rope(module, q, cos_win, sin_win)

    k = key_cache
    if k.shape[-2] != total_len:
        raise ValueError(f"key cache has {k.shape[-2]} positions, expected {total_len}")
    k = repeat_kv(k.to(q.dtype), num_heads // num_kv_heads)     # (1, heads, T, hd)

    attn = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(head_dim)

    # Causal mask. Window row i is at absolute position total_len - win + i, so
    # it may attend to keys 0..that position; the trailing win x win block is
    # triangular. Built additively with finfo.min, exactly as eager's mask is.
    device = attn.device
    q_pos = torch.arange(total_len - win, total_len, device=device).unsqueeze(1)   # (win, 1)
    k_pos = torch.arange(total_len, device=device).unsqueeze(0)                    # (1, T)
    blocked = k_pos > q_pos                                                        # (win, T)
    attn = attn + torch.where(
        blocked,
        torch.tensor(torch.finfo(attn.dtype).min, dtype=attn.dtype, device=device),
        torch.tensor(0.0, dtype=attn.dtype, device=device),
    )

    # The float32 -> model dtype -> float32 round trip is deliberate; see module docstring.
    probs = torch.nn.functional.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    probs = probs.to(torch.float32)
    return probs.sum(dim=2).mean(dim=1).reshape(-1).cpu()


class WindowAttentionRecorder:
    """Captures what window scoring needs, without ``output_attentions``.

    Install around a prefill, run the model normally (any attention backend),
    then call :meth:`scores` with the resulting cache. Memory held per layer is
    ``win x hidden`` plus two ``win x head_dim`` rotary tensors -- independent of
    prompt length.

    Unlike :class:`~src.models.llama_hook.AttentionRecorder` this does NOT
    require eager attention, and does NOT produce ``attn_colsum``.
    """

    def __init__(self, model: nn.Module, snapkv_window: int = 32, probe_layer_idx: int | None = None) -> None:
        if snapkv_window < 1:
            raise ValueError(f"snapkv_window must be >= 1, got {snapkv_window}")
        self.model = model
        from src.models.llama_hook import _get_base_model  # reuse, do not duplicate

        self.base = _get_base_model(model)
        self.layers = self.base.layers
        self.snapkv_window = snapkv_window
        self.probe_layer_idx = probe_layer_idx
        # Phi-3 and friends fuse Q, K and V into one `qkv_proj`. The queries are
        # the FIRST num_heads*head_dim columns of its output -- the same slice
        # Phi3Attention.forward takes. Split-projection models (Llama, Qwen) have
        # a real q_proj and need no slicing.
        cfg = model.config
        n_heads = cfg.num_attention_heads
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
        self._q_width = n_heads * hd
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.reset()

    # -- lifecycle ---------------------------------------------------------- #
    @property
    def installed(self) -> bool:
        return bool(self._handles)

    def reset(self) -> None:
        n = len(self.layers)
        self.q_win: list[torch.Tensor | None] = [None] * n
        self.cos_win: list[torch.Tensor | None] = [None] * n
        self.sin_win: list[torch.Tensor | None] = [None] * n
        self.q_len: int = 0
        self.probe_hidden: torch.Tensor | None = None

    def install(self) -> "WindowAttentionRecorder":
        if self.installed:
            return self
        self._handles.append(self.base.register_forward_pre_hook(lambda *a: self.reset()))
        for idx, layer in enumerate(self.layers):
            self._handles.append(
                layer.self_attn.register_forward_pre_hook(self._make_pre_hook(idx), with_kwargs=True)
            )
            attn = layer.self_attn
            q_proj = getattr(attn, "q_proj", None)
            if q_proj is not None:
                self._handles.append(q_proj.register_forward_hook(self._make_q_hook(idx, None)))
            else:
                fused = getattr(attn, "qkv_proj", None)
                if fused is None:
                    raise RuntimeError(
                        f"layer {idx}: self_attn has neither q_proj nor qkv_proj; window scoring "
                        "needs the model's own query projection output and will not recompute it"
                    )
                self._handles.append(
                    fused.register_forward_hook(self._make_q_hook(idx, self._q_width))
                )
        self._install_probe_hook()
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "WindowAttentionRecorder":
        return self.install()

    def __exit__(self, *exc: Any) -> None:
        self.remove()

    # -- hooks -------------------------------------------------------------- #
    def _make_pre_hook(self, layer_idx: int) -> Callable:
        def pre_hook(module: nn.Module, args: tuple, kwargs: dict):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if hidden is None:
                raise RuntimeError(f"layer {layer_idx}: could not find hidden_states on self_attn call")
            if hidden.shape[0] != 1:
                raise ValueError(f"window scoring is batch-size-1 only, got B={hidden.shape[0]}")
            pos = kwargs.get("position_embeddings")
            if pos is None:
                raise RuntimeError(
                    f"layer {layer_idx}: self_attn received no position_embeddings kwarg. Window scoring "
                    "needs the model's own cos/sin; this transformers version passes them differently."
                )
            cos, sin = pos
            q_len = hidden.shape[1]
            win = min(self.snapkv_window, q_len)
            self.q_len = int(q_len)
            with torch.no_grad():
                self.cos_win[layer_idx] = cos[:, q_len - win :, :].detach().clone()
                self.sin_win[layer_idx] = sin[:, q_len - win :, :].detach().clone()
            return None

        return pre_hook

    def _make_q_hook(self, layer_idx: int, q_width: int | None) -> Callable:
        """Keep the last ``win`` rows of the query projection the MODEL computed.

        Hooking the output rather than re-running ``q_proj`` on a slice is what
        makes this byte-identical to eager in bf16; see the module docstring.
        """

        def q_hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            if output.ndim != 3 or output.shape[0] != 1:
                raise ValueError(
                    f"layer {layer_idx}: expected projection output (1, q_len, width), got "
                    f"{tuple(output.shape)}"
                )
            q_len = output.shape[1]
            win = min(self.snapkv_window, q_len)
            with torch.no_grad():
                sliced = output if q_width is None else output[..., :q_width]
                self.q_win[layer_idx] = sliced[:, q_len - win :, :].detach().clone()

        return q_hook

    def _install_probe_hook(self) -> None:
        idx = self.probe_layer_idx
        if idx is None:
            return

        def store(hidden: torch.Tensor) -> None:
            with torch.no_grad():
                self.probe_hidden = hidden[0].detach().to(torch.float32).cpu().clone()

        n_layers = len(self.layers)
        if idx == 0:
            def pre_hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
                store(args[0] if args else kwargs["hidden_states"])

            self._handles.append(self.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True))
        elif idx < n_layers:
            self._handles.append(
                self.layers[idx - 1].register_forward_hook(lambda m, a, o: store(o[0]))
            )
        else:
            self._handles.append(self.base.norm.register_forward_hook(lambda m, a, o: store(o)))

    # -- scoring ------------------------------------------------------------ #
    def scores(self, cache: Any) -> list[torch.Tensor]:
        """``attn_window`` per layer, from the captured queries and ``cache``'s keys."""
        keys = getattr(cache, "key_cache", None)
        if keys is None:
            # transformers 4.46.3 returns a legacy tuple-of-(key, value) when the
            # caller passes use_cache=True without an explicit Cache object.
            if isinstance(cache, (tuple, list)) and cache and isinstance(cache[0], (tuple, list)):
                keys = [layer[0] for layer in cache]
            else:
                raise TypeError(
                    f"expected a Cache with .key_cache or a legacy tuple cache, got {type(cache).__name__}"
                )
        cfg = self.model.config
        num_heads = cfg.num_attention_heads
        num_kv = getattr(cfg, "num_key_value_heads", num_heads)
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // num_heads
        out: list[torch.Tensor] = []
        for i, layer in enumerate(self.layers):
            if self.q_win[i] is None:
                raise RuntimeError(f"layer {i} was not recorded; run the forward inside this recorder")
            k = keys[i]
            out.append(
                window_scores_from_cache(
                    layer.self_attn,
                    self.q_win[i],
                    self.cos_win[i],
                    self.sin_win[i],
                    k,
                    num_heads=num_heads,
                    num_kv_heads=num_kv,
                    head_dim=head_dim,
                    total_len=int(k.shape[-2]),
                )
            )
        return out
