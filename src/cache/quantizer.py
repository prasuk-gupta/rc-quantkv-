"""Asymmetric uniform low-bit KV quantization (KIVI-style).

Math
----
For one group ``g`` of real values, with ``levels = 2**bits - 1``::

    mn = min(g),  mx = max(g),  s = (mx - mn) / levels   (s == 0 -> s = 1.0)
    q     = clamp(round((x - mn) / s), 0, levels)        # uint8 code
    x_hat = q * s + mn

Every ``x`` in ``[mn, mn + levels*s]`` lands within half a step of a level, so
``|x - x_hat| <= s / 2``. A constant group gets ``s = 1``: all codes are 0 and
reconstruction is exactly ``mn``.

``s`` and ``mn`` are *stored* as float16, and the bound has to hold for the
stored values, not the float32 ones they were computed from -- fp16 rounding
of ``mn`` alone is ~5e-4 at magnitude 1, which exceeds a whole 8-bit step on
typical activations. So the stats are rounded *outward*: ``mn`` down to the
next fp16 value <= min(g), ``s`` up until ``mn16 + levels*s16 >= max(g)``,
and codes are computed against those stored values. The group's real range
then sits inside the representable range and the s/2 bound is exact up to
float32 arithmetic.

Axes (the KIVI asymmetry)
-------------------------
Tensors are ``(..., T, D)`` -- in practice ``(B, H, T, D)``.

* KEYS are quantized per-CHANNEL: stats are taken across tokens for each
  (head, channel), with tokens split into groups of ``group_size`` along T, so
  ``mn``/``scale`` are ``(B, H, ceil(T/G), D)``. Key activations have a few
  persistent outlier channels (large magnitude on every token); per-channel
  stats confine an outlier's huge range to its own channel instead of
  inflating the step size of every other channel of that token.
* VALUES are quantized per-TOKEN: stats are taken across channels for each
  (head, token), channels split into groups of ``group_size`` along D, so
  ``mn``/``scale`` are ``(B, H, T, ceil(D/G))``. Values have no fixed outlier
  channels, and attention output is a per-token mix of values, so per-token
  error control is what matters.

Partial groups are padded by replicating the last token/channel (which leaves
min/max unchanged) and the padding is dropped before packing, so packed bytes
count real elements only.

Codes are bit-packed into uint8 (2-bit: 4 codes/byte, 4-bit: 2, 8-bit: 1).
``storage_bytes`` counts packed codes plus both fp16 metadata tensors -- the
metadata is a real cost (~5% of fp16 at G=64) and ignoring it flatters
low-bit results.

A short full-precision residual of the most recent tokens bypasses
quantization (``KVQuantizer``): recent tokens dominate decode-time attention,
and keys can only be quantized per-channel once a full group has accumulated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

SUPPORTED_BITS = (2, 4, 8)
_AXES = ("channel", "token")
_META_DTYPE = torch.float16


def _check_bits(bits: int) -> None:
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits}")


# --------------------------------------------------------------------------- #
# Bit packing
# --------------------------------------------------------------------------- #
def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 codes in ``[0, 2**bits - 1]`` (any shape) into a flat uint8.

    Codes are laid out little-endian within each byte; the tail byte is zero
    padded, so callers must remember ``numel`` to unpack.
    """
    _check_bits(bits)
    if codes.dtype != torch.uint8:
        raise TypeError(f"codes must be uint8, got {codes.dtype}")
    flat = codes.reshape(-1)
    if flat.numel() and int(flat.max()) > (1 << bits) - 1:
        raise ValueError(f"code out of range for {bits}-bit packing")
    if bits == 8:
        return flat.clone()
    per_byte = 8 // bits
    pad = (-flat.numel()) % per_byte
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    grouped = flat.view(-1, per_byte)
    packed = grouped[:, 0].clone()
    for i in range(1, per_byte):
        # code < 2**bits and shift + bits <= 8, so uint8 shifts never overflow.
        packed |= grouped[:, i] << (i * bits)
    return packed


def unpack_codes(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Inverse of :func:`pack_codes` -> flat uint8 of length ``numel``."""
    _check_bits(bits)
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be uint8, got {packed.dtype}")
    flat = packed.reshape(-1)
    if bits == 8:
        return flat[:numel].clone()
    per_byte = 8 // bits
    if flat.numel() * per_byte < numel:
        raise ValueError("packed buffer too small for requested numel")
    shifts = torch.arange(0, 8, bits, dtype=torch.uint8, device=flat.device)
    mask = (1 << bits) - 1
    codes = (flat.unsqueeze(-1) >> shifts) & mask
    return codes.reshape(-1)[:numel].contiguous()


# --------------------------------------------------------------------------- #
# Group quantization
# --------------------------------------------------------------------------- #
def _group_dim(axis: str) -> int:
    """Dim along which groups are formed: keys group tokens, values group channels."""
    return -2 if axis == "channel" else -1


def _expand_stat(stat: torch.Tensor, axis: str, group_size: int, shape: tuple) -> torch.Tensor:
    """Broadcast a per-group stat back to element shape ``(..., T, D)``."""
    dim = _group_dim(axis)
    full = stat.repeat_interleave(group_size, dim=dim)
    return full[..., : shape[-2], :] if axis == "channel" else full[..., : shape[-1]]


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@dataclass
class QuantizedTensor:
    """Bit-packed codes plus fp16 per-group ``scale``/``mn`` for one tensor."""

    packed: torch.Tensor
    scale: torch.Tensor
    mn: torch.Tensor
    bits: int
    axis: str  # "channel" (keys) or "token" (values)
    group_size: int
    shape: tuple
    dtype: torch.dtype

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    def dequantize(self) -> torch.Tensor:
        cdt = _compute_dtype(self.dtype)
        codes = unpack_codes(self.packed, self.bits, self.numel).view(self.shape).to(cdt)
        scale = _expand_stat(self.scale.to(cdt), self.axis, self.group_size, self.shape)
        mn = _expand_stat(self.mn.to(cdt), self.axis, self.group_size, self.shape)
        return (codes * scale + mn).to(self.dtype)

    def half_step(self) -> torch.Tensor:
        """Per-element error bound ``s/2`` (in the compute dtype), for diagnostics."""
        cdt = _compute_dtype(self.dtype)
        return _expand_stat(self.scale.to(cdt), self.axis, self.group_size, self.shape) / 2

    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.packed, self.scale, self.mn))

    def metadata_tensors(self) -> list[torch.Tensor]:
        return [self.scale, self.mn]

    def packed_tensors(self) -> list[torch.Tensor]:
        return [self.packed]


def _quantize(x: torch.Tensor, bits: int, axis: str, group_size: int) -> QuantizedTensor:
    _check_bits(bits)
    if axis not in _AXES:
        raise ValueError(f"axis must be one of {_AXES}, got {axis!r}")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if x.ndim < 2 or not x.is_floating_point():
        raise ValueError("expected a floating tensor of shape (..., T, D)")

    shape = tuple(x.shape)
    cdt = _compute_dtype(x.dtype)
    xc = x.detach().to(cdt)
    dim = _group_dim(axis)
    length = shape[dim]
    if length == 0 or x.numel() == 0:
        raise ValueError("cannot quantize an empty tensor")
    n_groups = math.ceil(length / group_size)
    pad = n_groups * group_size - length
    if pad:
        # Replicating the last slice keeps each partial group's min/max intact.
        tail = xc.narrow(dim, length - 1, 1)
        rep_shape = list(xc.shape)
        rep_shape[dim] = pad
        xc = torch.cat([xc, tail.expand(*rep_shape)], dim=dim)

    lead = xc.shape[:-2]
    if axis == "channel":  # (..., G_t*G, D) -> (..., G_t, G, D); stats over tokens
        grouped = xc.reshape(*lead, n_groups, group_size, shape[-1])
        stat_dim = -2
    else:  # (..., T, G_d*G) -> (..., T, G_d, G); stats over channels
        grouped = xc.reshape(*lead, shape[-2], n_groups, group_size)
        stat_dim = -1

    levels = (1 << bits) - 1
    mn_real = grouped.amin(dim=stat_dim).double()
    mx_real = grouped.amax(dim=stat_dim).double()

    # Outward rounding into fp16 so the *stored* stats still cover [min, max].
    mn16 = mn_real.to(_META_DTYPE)
    mn16 = torch.where(
        mn16.double() > mn_real, torch.nextafter(mn16, torch.full_like(mn16, -math.inf)), mn16
    )
    scale16 = ((mx_real - mn16.double()) / levels).to(_META_DTYPE)
    short = mn16.double() + levels * scale16.double() < mx_real
    scale16 = torch.where(
        short, torch.nextafter(scale16, torch.full_like(scale16, math.inf)), scale16
    )
    scale16 = torch.where(scale16 == 0, torch.ones_like(scale16), scale16)
    if not (torch.isfinite(mn16).all() and torch.isfinite(scale16).all()):
        raise ValueError("tensor range exceeds float16 metadata range (|x| must be < ~6.5e4)")

    s = scale16.to(cdt).unsqueeze(stat_dim)
    m = mn16.to(cdt).unsqueeze(stat_dim)
    codes = torch.round((grouped - m) / s).clamp_(0, levels).to(torch.uint8)
    codes = codes.reshape(xc.shape)
    codes = codes[..., : shape[-2], :] if axis == "channel" else codes[..., : shape[-1]]

    return QuantizedTensor(
        packed=pack_codes(codes, bits),
        scale=scale16.contiguous(),
        mn=mn16.contiguous(),
        bits=bits,
        axis=axis,
        group_size=group_size,
        shape=shape,
        dtype=x.dtype,
    )


def quantize_keys(k: torch.Tensor, bits: int = 4, group_size: int = 64) -> QuantizedTensor:
    """Per-channel quantization: stats over token groups of ``group_size`` -> (B,H,ceil(T/G),D)."""
    return _quantize(k, bits, "channel", group_size)


def quantize_values(v: torch.Tensor, bits: int = 4, group_size: int = 64) -> QuantizedTensor:
    """Per-token quantization: stats over channel groups of ``group_size`` -> (B,H,T,ceil(D/G))."""
    return _quantize(v, bits, "token", group_size)


# --------------------------------------------------------------------------- #
# Streaming quantized KV store
# --------------------------------------------------------------------------- #
@dataclass
class _LayerState:
    k_chunks: list[QuantizedTensor] = field(default_factory=list)
    v_chunks: list[QuantizedTensor] = field(default_factory=list)
    k_res: torch.Tensor | None = None
    v_res: torch.Tensor | None = None
    # Mixed precision: tokens held at full precision *inside* the quantized span,
    # with their positions relative to the start of the sequence.
    exact_idx: torch.Tensor | None = None
    quant_idx: torch.Tensor | None = None
    k_exact: torch.Tensor | None = None
    v_exact: torch.Tensor | None = None

    @property
    def initialized(self) -> bool:
        return self.k_res is not None

    @property
    def n_exact(self) -> int:
        return 0 if self.exact_idx is None else int(self.exact_idx.numel())


class KVQuantizer:
    """Per-layer quantized K/V chunks plus a full-precision recent-token residual.

    Token order is oldest chunk -> newest chunk -> residual. The residual holds
    tensors exactly as given (same dtype, no copy-through-quantization), so the
    most recent ``residual_length`` tokens are always bit-identical to input.
    """

    def __init__(
        self,
        key_bits: int = 4,
        value_bits: int = 4,
        group_size: int = 64,
        residual_length: int = 32,
    ):
        _check_bits(key_bits)
        _check_bits(value_bits)
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        if residual_length < 0:
            raise ValueError("residual_length must be >= 0")
        self.key_bits = key_bits
        self.value_bits = value_bits
        self.group_size = group_size
        self.residual_length = residual_length
        self._layers: list[_LayerState] = []

    # -- internals ---------------------------------------------------------- #
    def _state(self, layer_idx: int, create: bool = False) -> _LayerState:
        if layer_idx < 0:
            raise IndexError("layer_idx must be >= 0")
        if layer_idx >= len(self._layers):
            if not create:
                raise IndexError(f"layer {layer_idx} has no cached tokens")
            self._layers.extend(_LayerState() for _ in range(layer_idx + 1 - len(self._layers)))
        return self._layers[layer_idx]

    @staticmethod
    def _check_pair(k: torch.Tensor, v: torch.Tensor) -> None:
        if k.ndim < 2 or v.ndim < 2 or k.shape[:-1] != v.shape[:-1]:
            raise ValueError(f"k/v must share (..., T) dims, got {tuple(k.shape)} / {tuple(v.shape)}")

    def _flush_group(self, st: _LayerState, n_tokens: int) -> None:
        """Quantize the oldest ``n_tokens`` (a multiple of group_size) of the residual."""
        k_old, v_old = st.k_res[..., :n_tokens, :], st.v_res[..., :n_tokens, :]
        st.k_chunks.append(quantize_keys(k_old, self.key_bits, self.group_size))
        st.v_chunks.append(quantize_values(v_old, self.value_bits, self.group_size))
        # clone() so the residual does not pin the storage of the dropped tokens.
        st.k_res = st.k_res[..., n_tokens:, :].clone()
        st.v_res = st.v_res[..., n_tokens:, :].clone()

    # -- mutation ----------------------------------------------------------- #
    def append(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Append new tokens; quantize the oldest full key-group once the residual overflows."""
        self._check_pair(k, v)
        st = self._state(layer_idx, create=True)
        if not st.initialized:
            st.k_res, st.v_res = k.clone(), v.clone()
        else:
            if k.dtype != st.k_res.dtype or v.dtype != st.v_res.dtype:
                raise ValueError("dtype of appended tokens differs from cached tokens")
            st.k_res = torch.cat([st.k_res, k], dim=-2)
            st.v_res = torch.cat([st.v_res, v], dim=-2)
        while st.k_res.shape[-2] > self.residual_length + self.group_size:
            self._flush_group(st, self.group_size)

    def load_full(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, exact_mask: torch.Tensor | None = None
    ) -> None:
        """Replace a layer with a full sequence (e.g. after prefill + eviction).

        The last ``residual_length`` tokens plus any partial leftover group stay
        in full precision; everything before is quantized as full groups. One
        chunk suffices: key groups along T and per-token value stats are the
        same as quantizing each group separately.

        ``exact_mask`` (a bool tensor over the T tokens) keeps the marked tokens
        at full precision inside the quantized span -- the mixed-precision
        experiment. KVSink (COLM 2025) and IntactKV report that attention-sink
        tokens must stay unquantized, and delimiters are this project's
        candidate sinks, so the policy is "evict by role, then also *protect the
        precision of* one role". Excluded tokens are removed before the groups
        are formed, so key per-channel statistics are computed over the tokens
        that are actually quantized rather than being skewed by outliers that
        were going to be stored exactly anyway.
        """
        self._check_pair(k, v)
        st = self._state(layer_idx, create=True)
        st.k_chunks, st.v_chunks = [], []
        st.exact_idx = st.k_exact = st.v_exact = None
        n_tokens = k.shape[-2]

        if exact_mask is None:
            st.k_res, st.v_res = k.clone(), v.clone()
            n_quant = (max(0, n_tokens - self.residual_length) // self.group_size) * self.group_size
            if n_quant:
                self._flush_group(st, n_quant)
            return

        mask = torch.as_tensor(exact_mask, dtype=torch.bool, device=k.device).reshape(-1)
        if mask.numel() != n_tokens:
            raise ValueError(f"exact_mask has {mask.numel()} entries for {n_tokens} tokens")
        # The recent residual is already full precision; only the older span matters.
        n_span = max(0, n_tokens - self.residual_length)
        span_mask = mask[:n_span]
        keep_exact = span_mask.nonzero(as_tuple=True)[0]
        quant_pos = (~span_mask).nonzero(as_tuple=True)[0]
        n_quant = (int(quant_pos.numel()) // self.group_size) * self.group_size
        if n_quant == 0:
            st.k_res, st.v_res = k.clone(), v.clone()
            return

        quant_pos = quant_pos[:n_quant]
        # Everything not quantized (exact tokens + leftover partial group) stays exact.
        exact_pos = torch.tensor(
            sorted(set(range(n_span)) - set(quant_pos.tolist())), dtype=torch.long, device=k.device
        )
        st.k_chunks.append(quantize_keys(k.index_select(-2, quant_pos), self.key_bits, self.group_size))
        st.v_chunks.append(quantize_values(v.index_select(-2, quant_pos), self.value_bits, self.group_size))
        st.exact_idx = exact_pos
        st.k_exact = k.index_select(-2, exact_pos).clone() if exact_pos.numel() else None
        st.v_exact = v.index_select(-2, exact_pos).clone() if exact_pos.numel() else None
        st.quant_idx = quant_pos
        st.k_res = k[..., n_span:, :].clone()
        st.v_res = v[..., n_span:, :].clone()

    # -- reads -------------------------------------------------------------- #
    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        st = self._state(layer_idx)
        if not st.initialized:
            raise IndexError(f"layer {layer_idx} has no cached tokens")
        if not st.k_chunks:
            return st.k_res, st.v_res
        if st.exact_idx is None:
            k = torch.cat([c.dequantize() for c in st.k_chunks] + [st.k_res], dim=-2)
            v = torch.cat([c.dequantize() for c in st.v_chunks] + [st.v_res], dim=-2)
            return k, v
        # Mixed precision: scatter the quantized and exact tokens back into their
        # original order, then append the full-precision residual.
        quant_idx = st.quant_idx
        n_span = int(quant_idx.numel() + st.exact_idx.numel())
        k_span = st.k_res.new_empty(st.k_res.shape[:-2] + (n_span, st.k_res.shape[-1]))
        v_span = st.v_res.new_empty(st.v_res.shape[:-2] + (n_span, st.v_res.shape[-1]))
        k_span.index_copy_(-2, quant_idx, st.k_chunks[0].dequantize())
        v_span.index_copy_(-2, quant_idx, st.v_chunks[0].dequantize())
        if st.k_exact is not None:
            k_span.index_copy_(-2, st.exact_idx, st.k_exact)
            v_span.index_copy_(-2, st.exact_idx, st.v_exact)
        return (torch.cat([k_span, st.k_res], dim=-2), torch.cat([v_span, st.v_res], dim=-2))

    def seq_length(self, layer_idx: int) -> int:
        if layer_idx >= len(self._layers) or not self._layers[layer_idx].initialized:
            return 0
        st = self._layers[layer_idx]
        return sum(c.shape[-2] for c in st.k_chunks) + st.n_exact + st.k_res.shape[-2]

    def residual_len(self, layer_idx: int) -> int:
        """Tokens currently held in full precision for a layer."""
        if layer_idx >= len(self._layers) or not self._layers[layer_idx].initialized:
            return 0
        return self._layers[layer_idx].k_res.shape[-2]

    def num_layers(self) -> int:
        return len(self._layers)

    # -- memory accounting -------------------------------------------------- #
    def _chunks(self) -> list[QuantizedTensor]:
        return [c for st in self._layers for c in st.k_chunks + st.v_chunks]

    def quant_metadata_tensors(self) -> list[torch.Tensor]:
        return [t for c in self._chunks() for t in c.metadata_tensors()]

    def quantized_storage_tensors(self) -> list[torch.Tensor]:
        return [t for c in self._chunks() for t in c.packed_tensors()]

    def residual_tensors(self) -> list[torch.Tensor]:
        """The recent full-precision window, strictly ``[k, v]`` per initialized layer.

        The pairwise layout is load-bearing: ``RoleConditionalCache._sync_residual``
        unpacks it two at a time to fill ``key_cache`` / ``value_cache``. Tokens kept
        exact by ``exact_roles`` live in :meth:`exact_tensors` instead.
        """
        return [t for st in self._layers if st.initialized for t in (st.k_res, st.v_res)]

    def exact_tensors(self) -> list[torch.Tensor]:
        """Full-precision tokens held *inside* the quantized span (mixed precision)."""
        return [t for st in self._layers if st.k_exact is not None for t in (st.k_exact, st.v_exact)]

    def exact_token_count(self) -> int:
        """Tokens held at full precision inside the quantized span, over all layers."""
        return sum(st.n_exact for st in self._layers)

    def storage_bytes(self) -> int:
        """Packed codes + fp16 scale/mn + residual + exact-precision tokens."""
        quant = sum(c.storage_bytes() for c in self._chunks())
        full = sum(t.numel() * t.element_size() for t in self.residual_tensors() + self.exact_tensors())
        return quant + full

    def fp_equivalent_bytes(self, bytes_per_element: int = 2) -> int:
        """Bytes the same K/V tokens would take unquantized (default fp16)."""
        n = sum(c.numel for c in self._chunks())
        n += sum(t.numel() for t in self.residual_tensors() + self.exact_tensors())
        return n * bytes_per_element
