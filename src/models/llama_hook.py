"""Attention instrumentation for KV-cache eviction policies.

Every score-based eviction policy in this project needs signals that a plain
forward pass throws away:

* H2O ranks cached positions by *accumulated attention* -- the column sum of the
  attention probability matrix.
* SnapKV ranks them by the attention received from an *observation window* of
  the last few queries only.
* The value-norm term uses the L1 norm of each cached value vector.
* The role-conditional policy needs the hidden state at the probe layer.

Why forward hooks on ``self_attn`` rather than reading ``outputs.attentions``:
``output_attentions=True`` makes the model keep one ``(B, heads, q, k)`` tensor
*per layer* alive until the forward returns, i.e. ``L * heads * T^2`` floats for
a prefill. The hook reduces each layer's matrix to two ``(k,)`` vectors while it
is being produced and (by default) strips it from the returned tuple, so only
one layer's matrix is ever alive at a time.

CRITICAL: the model must use ``attn_implementation="eager"``. SDPA and
FlashAttention never materialise the probability matrix. (transformers 4.46.3's
SDPA module silently falls back to the eager math when ``output_attentions=True``
but drops ``cache_position``/``position_embeddings`` on the way, and that
fallback is scheduled for removal -- so we refuse it instead of relying on it.)

Value norms are read from the cache tensors, not from a ``v_proj`` hook: the
cache holds exactly the vectors that would be evicted, and this works unchanged
for Phi-3's fused ``qkv_proj``.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn

__all__ = [
    "get_decoder_layers",
    "assert_eager_attention",
    "AttentionRecorder",
    "run_with_recording",
    "value_l1_norms_from_cache",
    "exposure_normalize",
]


# --------------------------------------------------------------------------- #
# Model introspection
# --------------------------------------------------------------------------- #
def _get_base_model(model: nn.Module) -> nn.Module:
    """Return the decoder stack (the module owning ``layers``/``embed_tokens``).

    Accepts both ``*ForCausalLM`` wrappers (``model.model``) and a bare base
    model, so callers need not care which one they hold.
    """
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module) and isinstance(getattr(inner, "layers", None), nn.ModuleList):
        return inner
    if isinstance(getattr(model, "layers", None), nn.ModuleList):
        return model
    raise TypeError(
        f"Unsupported architecture {type(model).__name__}: expected decoder layers at "
        "`model.model.layers` (Llama/Qwen2/Mistral/Phi3 *ForCausalLM) or `model.layers` "
        "(their base models). GPT-2/OPT/Falcon-style layouts are not supported."
    )


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Decoder layers of a Llama/Qwen2/Mistral/Phi3 model (``model.model.layers``)."""
    return _get_base_model(model).layers


def assert_eager_attention(model: nn.Module) -> None:
    """Fail loudly if the model cannot produce attention probabilities.

    Checks both the config flag and the instantiated attention classes: the
    attention class is chosen at construction time, so editing the config
    afterwards does not change which forward actually runs.
    """
    impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if impl != "eager":
        raise ValueError(
            f"Attention instrumentation requires attn_implementation='eager', but the model uses "
            f"{impl!r}. SDPA and FlashAttention fuse softmax(QK^T)V into one kernel and never "
            "materialise the attention probabilities, so H2O/SnapKV scores cannot be computed. "
            "Load the model with `attn_implementation=\"eager\"`."
        )
    for i, layer in enumerate(get_decoder_layers(model)):
        name = type(layer.self_attn).__name__
        if "Sdpa" in name or "Flash" in name:
            raise ValueError(
                f"config says eager but layer {i} instantiated {name}; the attention class is "
                "fixed at construction -- rebuild/reload the model with attn_implementation='eager'."
            )


# --------------------------------------------------------------------------- #
# Recorder
# --------------------------------------------------------------------------- #
class AttentionRecorder:
    """Streams per-layer attention scores and a probe hidden state out of a forward.

    The caller must run the model with ``output_attentions=True`` (use
    :func:`run_with_recording`); the hooks only *read* the matrix the eager
    attention already returns. Batch size must be 1: eviction decisions are
    per-sequence, and averaging scores across a batch would be meaningless.

    After each forward pass (state is reset automatically at the start of each):

    * ``attn_colsum[l]``  -- ``(k_len,)`` attention summed over all query rows of
      the pass, mean over heads (H2O accumulated attention for this pass).
    * ``attn_window[l]``  -- same but over the last ``min(snapkv_window, q_len)``
      query rows only (SnapKV observation window, un-pooled).
    * ``probe_hidden``    -- ``(q_len, hidden)``, equal to
      ``hidden_states[probe_layer_idx][0]`` of ``output_hidden_states=True``.
    * ``q_len`` / ``k_len[l]``.
    """

    def __init__(
        self,
        model: nn.Module,
        probe_layer_idx: int | None = 1,
        snapkv_window: int = 32,
        strip_attention_outputs: bool = True,
    ) -> None:
        if snapkv_window < 1:
            raise ValueError(f"snapkv_window must be >= 1, got {snapkv_window}")
        self.model = model
        self.base = _get_base_model(model)
        self.layers = self.base.layers
        n_layers = len(self.layers)
        if probe_layer_idx is not None and not 0 <= probe_layer_idx <= n_layers:
            raise ValueError(
                f"probe_layer_idx must be in [0, {n_layers}] (hidden_states index), got {probe_layer_idx}"
            )
        self.probe_layer_idx = probe_layer_idx
        self.snapkv_window = snapkv_window
        self.strip_attention_outputs = strip_attention_outputs
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.n_forward = 0  # completed-or-started forward passes since install/reset
        self.reset()

    # -- lifecycle ---------------------------------------------------------- #
    @property
    def installed(self) -> bool:
        return bool(self._handles)

    def install(self) -> "AttentionRecorder":
        if self.installed:
            return self
        assert_eager_attention(self.model)
        # Pre-hook on the base model clears state so each record is exactly one pass.
        self._handles.append(self.base.register_forward_pre_hook(self._on_forward_start))
        for idx, layer in enumerate(self.layers):
            self._handles.append(layer.self_attn.register_forward_hook(self._make_attn_hook(idx)))
        self._install_probe_hook()
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "AttentionRecorder":
        return self.install()

    def __exit__(self, *exc: Any) -> None:
        self.remove()

    def reset(self) -> None:
        self.attn_colsum: list[torch.Tensor] = []
        self.attn_window: list[torch.Tensor] = []
        self.k_len: list[int] = []
        self.q_len: int = 0
        self.probe_hidden: torch.Tensor | None = None

    # -- hooks -------------------------------------------------------------- #
    def _on_forward_start(self, module: nn.Module, args: tuple) -> None:
        self.reset()
        self.n_forward += 1

    def _make_attn_hook(self, layer_idx: int) -> Callable:
        def hook(module: nn.Module, args: tuple, output: tuple) -> tuple | None:
            if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                raise RuntimeError(
                    f"Layer {layer_idx} attention returned no attention weights. Run the model with "
                    "output_attentions=True (see run_with_recording) and attn_implementation='eager'."
                )
            weights = output[1]
            if weights.dim() != 4:
                raise RuntimeError(f"expected (B, heads, q, k) attention weights, got {tuple(weights.shape)}")
            if weights.shape[0] != 1:
                raise ValueError(
                    f"AttentionRecorder supports batch size 1 only (got B={weights.shape[0]}): "
                    "eviction scores are per-sequence."
                )
            if len(self.attn_colsum) != layer_idx:
                # Layers must fire in order within one pass; anything else means the
                # record would mix passes (e.g. a layer called outside the base model).
                raise RuntimeError(
                    f"attention hook for layer {layer_idx} fired with {len(self.attn_colsum)} layers "
                    "recorded; layers must run in order inside a single base-model forward."
                )
            q_len, k_len = weights.shape[2], weights.shape[3]
            win = min(self.snapkv_window, q_len)
            with torch.no_grad():
                w = weights[0].detach().to(torch.float32)  # (heads, q, k); no-op copy if already fp32
                colsum = w.sum(dim=1).mean(dim=0)
                window = w[:, q_len - win :, :].sum(dim=1).mean(dim=0)
            self.attn_colsum.append(colsum.cpu())
            self.attn_window.append(window.cpu())
            self.k_len.append(int(k_len))
            self.q_len = int(q_len)
            if self.strip_attention_outputs:
                # Drop the only reference the model would keep, so this layer's
                # heads x q x k tensor is freed before the next layer allocates its own.
                return (output[0], None, *output[2:])
            return None

        return hook

    def _store_probe(self, hidden: torch.Tensor) -> None:
        if hidden.shape[0] != 1:
            raise ValueError(f"AttentionRecorder supports batch size 1 only (got B={hidden.shape[0]}).")
        with torch.no_grad():
            self.probe_hidden = hidden[0].detach().to(torch.float32).cpu().clone()

    def _install_probe_hook(self) -> None:
        idx = self.probe_layer_idx
        if idx is None:
            return
        n_layers = len(self.layers)
        if idx == 0:
            # Input to layer 0 == hidden_states[0]. A pre-hook (rather than hooking
            # embed_tokens) also works when the caller passes inputs_embeds.
            def pre_hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
                hidden = args[0] if args else kwargs["hidden_states"]
                self._store_probe(hidden)

            self._handles.append(self.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True))
        elif idx < n_layers:

            def layer_hook(module: nn.Module, args: tuple, output: tuple) -> None:
                self._store_probe(output[0])

            self._handles.append(self.layers[idx - 1].register_forward_hook(layer_hook))
        else:
            # hidden_states[L] is appended AFTER the final norm (transformers 4.46.3),
            # so it is not the raw output of the last layer.
            def norm_hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
                self._store_probe(output)

            self._handles.append(self.base.norm.register_forward_hook(norm_hook))


def run_with_recording(model: nn.Module, recorder: AttentionRecorder, **model_kwargs: Any) -> Any:
    """Run ``model(**model_kwargs)`` with the flags the recorder needs.

    Forces ``output_attentions=True``. If a cache is passed or ``use_cache=True``
    is requested, forces ``use_cache=True`` and, when no cache was given, creates a
    ``DynamicCache`` so the returned ``past_key_values`` is a Cache object (4.46.3
    otherwise converts a fresh cache back to the legacy tuple format).
    """
    if not recorder.installed:
        raise RuntimeError("AttentionRecorder is not installed; call recorder.install() or use `with recorder:`.")
    model_kwargs["output_attentions"] = True
    if model_kwargs.get("past_key_values") is not None or model_kwargs.get("use_cache"):
        model_kwargs["use_cache"] = True
        if model_kwargs.get("past_key_values") is None:
            from transformers import DynamicCache

            model_kwargs["past_key_values"] = DynamicCache()
    else:
        model_kwargs.setdefault("use_cache", False)
    return model(**model_kwargs)


# --------------------------------------------------------------------------- #
# Stateless score helpers
# --------------------------------------------------------------------------- #
def value_l1_norms_from_cache(cache: Any, layer_idx: int) -> torch.Tensor:
    """``(T,)`` float32 CPU: L1 norm of each cached value vector, mean over KV heads.

    ``cache`` may be a DynamicCache-like object with ``value_cache``, a callable
    ``get(layer_idx) -> (k, v)``, or an indexable legacy ``((k, v), ...)`` tuple.
    """
    if hasattr(cache, "value_cache"):
        values = cache.value_cache[layer_idx]
    elif callable(cache):
        values = cache(layer_idx)[1]
    else:
        values = cache[layer_idx][1]
    if values.dim() != 4:
        raise ValueError(f"expected (B, kv_heads, T, head_dim) values, got {tuple(values.shape)}")
    if values.shape[0] != 1:
        raise ValueError(f"value_l1_norms_from_cache supports batch size 1 only (got B={values.shape[0]}).")
    with torch.no_grad():
        return values[0].detach().to(torch.float32).abs().sum(dim=-1).mean(dim=0).cpu()


def exposure_normalize(colsum: torch.Tensor, n_queries_total: int | None = None) -> torch.Tensor:
    """Divide accumulated attention at position j by the number of queries that could see it.

    Like ranking shops by total sales, a shop that opened in November cannot be
    compared with one open all year until you divide by months open -- under a
    causal mask key j is visible to only ``n_queries_total - j`` queries, so raw
    column sums are biased towards early tokens.

    ``n_queries_total`` defaults to ``len(colsum)`` (a single prefill over T
    tokens, and also prefill + decode steps without eviction, where queries and
    keys grow together). Index j is assumed to be the absolute position.
    """
    if colsum.dim() != 1:
        raise ValueError(f"expected a (T,) score vector, got {tuple(colsum.shape)}")
    t = colsum.shape[0]
    n = t if n_queries_total is None else int(n_queries_total)
    if n < t:
        raise ValueError(f"n_queries_total={n} < len(colsum)={t}: some positions would have zero exposure")
    exposure = n - torch.arange(t, device=colsum.device, dtype=torch.float32)
    return colsum.to(torch.float32) / exposure
