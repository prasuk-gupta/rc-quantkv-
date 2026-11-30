"""Tests for KIVI-style asymmetric KV quantization (src/cache/quantizer.py).

The error-bound checks recompute the per-element half-step from the *stored*
fp16 scales with an independent broadcast, so a wrong axis convention or a
mis-ordered chunk shows up as a bound violation rather than being hidden by
the module's own helpers.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.cache.quantizer import (
    KVQuantizer,
    QuantizedTensor,
    pack_codes,
    quantize_keys,
    quantize_values,
    unpack_codes,
)

BITS = (2, 4, 8)
EPS = 1e-5


def _tol(x: torch.Tensor) -> torch.Tensor:
    """``EPS`` plus float32 round-off, which is relative (ulp ~1e-4 at |x| ~ 1e3)."""
    return EPS + 1e-6 * x.float().abs()


def _half_step(qt: QuantizedTensor) -> torch.Tensor:
    """Independent broadcast of stored scales to element shape, divided by 2."""
    *lead, t, d = qt.shape
    g = qt.group_size
    s = qt.scale.float()
    if qt.axis == "channel":  # (..., G_t, D): token i uses group i // g
        idx = torch.arange(t) // g
        full = s.index_select(-2, idx)
    else:  # (..., T, G_d): channel j uses group j // g
        idx = torch.arange(d) // g
        full = s.index_select(-1, idx)
    assert full.shape == qt.shape
    return full / 2


def _rand(shape, seed=0, offset=0.0, scale=1.0, dtype=torch.float32) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    # Offset makes group minima non-representable in fp16, exercising the
    # outward rounding of stored metadata.
    return (torch.randn(shape, generator=gen) * scale + offset).to(dtype)


# --------------------------------------------------------------------------- #
# Packing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", BITS)
def test_pack_unpack_identity_all_codes_odd_numel(bits):
    n_codes = 1 << bits
    # Every code value, repeated, with an odd total length to force tail padding.
    codes = torch.arange(n_codes, dtype=torch.uint8).repeat(7)
    codes = torch.cat([codes, torch.tensor([n_codes - 1, 1, 0], dtype=torch.uint8)])
    assert codes.numel() % 2 == 1
    packed = pack_codes(codes, bits)
    assert packed.dtype == torch.uint8 and packed.ndim == 1
    assert packed.numel() == math.ceil(codes.numel() * bits / 8)
    out = unpack_codes(packed, bits, codes.numel())
    assert torch.equal(out, codes)


@pytest.mark.parametrize("bits", BITS)
def test_pack_unpack_multidim_random(bits):
    gen = torch.Generator().manual_seed(bits)
    codes = torch.randint(0, 1 << bits, (3, 5, 7), generator=gen, dtype=torch.uint8)
    out = unpack_codes(pack_codes(codes, bits), bits, codes.numel())
    assert torch.equal(out.view(3, 5, 7), codes)


def test_pack_rejects_out_of_range_codes():
    with pytest.raises(ValueError):
        pack_codes(torch.tensor([4], dtype=torch.uint8), 2)
    with pytest.raises(ValueError):
        pack_codes(torch.tensor([0], dtype=torch.uint8), 3)


# --------------------------------------------------------------------------- #
# Round-trip error bounds and stat shapes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("quant", [quantize_keys, quantize_values])
def test_roundtrip_error_within_half_step(bits, quant):
    x = _rand((2, 3, 70, 45), seed=bits, offset=3.3, scale=2.0)
    qt = quant(x, bits=bits, group_size=16)
    err = (qt.dequantize().float() - x).abs()
    assert (err <= _half_step(qt) + EPS).all(), float((err - _half_step(qt)).max())


@pytest.mark.parametrize("quant", [quantize_keys, quantize_values])
def test_more_bits_less_error(quant):
    x = _rand((1, 2, 128, 64), seed=1)
    errs = {b: float((quant(x, bits=b, group_size=32).dequantize() - x).abs().max()) for b in BITS}
    assert errs[8] < errs[4] < errs[2]


def test_stat_shapes():
    b, h, t, d, g = 2, 3, 70, 45, 16
    x = _rand((b, h, t, d))
    qk = quantize_keys(x, bits=4, group_size=g)
    qv = quantize_values(x, bits=4, group_size=g)
    assert qk.axis == "channel" and qv.axis == "token"
    assert qk.scale.shape == qk.mn.shape == (b, h, math.ceil(t / g), d)
    assert qv.scale.shape == qv.mn.shape == (b, h, t, math.ceil(d / g))
    for qt in (qk, qv):
        assert qt.scale.dtype == qt.mn.dtype == torch.float16
        assert qt.packed.dtype == torch.uint8
        assert qt.dequantize().shape == x.shape


def test_per_channel_isolates_outlier_channel():
    """Why keys are per-channel: an outlier channel ruins per-token steps, not per-channel ones."""
    x = _rand((1, 2, 64, 64), seed=3)
    outlier = 5
    x[..., outlier] = 100.0 + _rand((1, 2, 64), seed=4)
    normal = torch.ones(64, dtype=torch.bool)
    normal[outlier] = False

    per_channel = quantize_keys(x, bits=4, group_size=64).dequantize()
    per_token = quantize_values(x, bits=4, group_size=64).dequantize()
    err_c = (per_channel - x).abs()[..., normal].mean()
    err_t = (per_token - x).abs()[..., normal].mean()

    # Per-channel step on a N(0,1) channel ~ range/15 ~ 0.4; per-token step is
    # dominated by the ~100 outlier ~ 6.7, so normal channels lose ~all precision.
    assert err_c < 0.2
    assert err_t > 10 * err_c


def test_constant_tensor_exact():
    x = torch.full((1, 2, 40, 20), 0.75)
    for quant in (quantize_keys, quantize_values):
        for bits in BITS:
            assert torch.equal(quant(x, bits=bits, group_size=16).dequantize(), x)
    # Groups that are each constant (but differ) also reconstruct exactly.
    per_channel_const = torch.arange(20, dtype=torch.float32).mul(0.25).expand(1, 2, 40, 20)
    assert torch.equal(quantize_keys(per_channel_const, 2, 16).dequantize(), per_channel_const)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_dtype_preserved(dtype):
    x = _rand((1, 2, 33, 20), seed=5, dtype=dtype)
    for quant in (quantize_keys, quantize_values):
        qt = quant(x, bits=4, group_size=8)
        out = qt.dequantize()
        assert out.dtype == dtype and qt.dtype == dtype
        # fp16 outputs add at most half an fp16 ulp (~5e-4 near |x|~1) of cast error.
        tol = 1e-3 if dtype == torch.float16 else EPS
        assert ((out.float() - x.float()).abs() <= _half_step(qt) + tol).all()


# --------------------------------------------------------------------------- #
# Storage accounting
# --------------------------------------------------------------------------- #
def test_storage_bytes_exact_formula():
    b, h, t, d, g = 1, 2, 101, 63, 32
    x = _rand((b, h, t, d))
    numel = b * h * t * d  # 12726, not divisible by 4
    for bits in BITS:
        packed = math.ceil(numel * bits / 8)
        qk = quantize_keys(x, bits=bits, group_size=g)
        qv = quantize_values(x, bits=bits, group_size=g)
        assert qk.storage_bytes() == packed + 2 * 2 * (b * h * math.ceil(t / g) * d)
        assert qv.storage_bytes() == packed + 2 * 2 * (b * h * t * math.ceil(d / g))
    # Hard-coded instance of the formula for 2-bit keys: ceil(12726/4) + 4*(2*4*63).
    assert quantize_keys(x, bits=2, group_size=g).storage_bytes() == 3182 + 2016


def test_4bit_storage_under_0p3_of_fp16():
    x = _rand((1, 2, 512, 64), dtype=torch.float16)
    fp16_bytes = x.numel() * 2
    for quant in (quantize_keys, quantize_values):
        ratio = quant(x, bits=4, group_size=64).storage_bytes() / fp16_bytes
        assert ratio < 0.3, ratio


# --------------------------------------------------------------------------- #
# KVQuantizer
# --------------------------------------------------------------------------- #
def _ramp_kv(t: int, h: int = 2, d: int = 16, step: float = 10.0, seed: int = 0):
    """K/V where token i sits at ``i * step`` plus small channel noise -> order is visible."""
    base = (torch.arange(t, dtype=torch.float32) * step).view(1, 1, t, 1)
    k = base + 0.3 * _rand((1, h, t, d), seed=seed)
    v = -base + 0.3 * _rand((1, h, t, d), seed=seed + 1)
    return k, v


def _assert_matches_within_bound(kvq: KVQuantizer, layer: int, k: torch.Tensor, v: torch.Tensor):
    st = kvq._layers[layer]
    k_hat, v_hat = kvq.get(layer)
    assert k_hat.shape == k.shape and v_hat.shape == v.shape
    assert k_hat.dtype == k.dtype and v_hat.dtype == v.dtype
    bound_k = torch.cat([_half_step(c) for c in st.k_chunks] + [torch.zeros_like(st.k_res)], dim=-2)
    bound_v = torch.cat([_half_step(c) for c in st.v_chunks] + [torch.zeros_like(st.v_res)], dim=-2)
    assert ((k_hat - k).abs() <= bound_k + _tol(k)).all()
    assert ((v_hat - v).abs() <= bound_v + _tol(v)).all()
    # Everything not yet quantized is bit-identical, which covers the last R tokens.
    n_q = sum(c.shape[-2] for c in st.k_chunks)
    assert torch.equal(k_hat[..., n_q:, :], k[..., n_q:, :])
    assert torch.equal(v_hat[..., n_q:, :], v[..., n_q:, :])
    r = min(kvq.residual_length, k.shape[-2])
    assert torch.equal(k_hat[..., k.shape[-2] - r :, :], k[..., k.shape[-2] - r :, :])


def test_kvquantizer_append_one_token_at_a_time():
    steps, g, r = 300, 32, 16
    kvq = KVQuantizer(key_bits=4, value_bits=4, group_size=g, residual_length=r)
    k_all, v_all = _ramp_kv(steps)
    for layer in range(2):
        for i in range(steps):
            kvq.append(layer, k_all[..., i : i + 1, :], v_all[..., i : i + 1, :])
            assert kvq.seq_length(layer) == i + 1
            assert kvq.residual_len(layer) <= r + g
            assert kvq.residual_len(layer) >= min(i + 1, r)
            if i % 37 == 0 or i == steps - 1:
                _assert_matches_within_bound(kvq, layer, k_all[..., : i + 1, :], v_all[..., : i + 1, :])
    assert kvq.num_layers() == 2
    # Flushes only ever take full key groups.
    assert all(c.shape[-2] == g for c in kvq._layers[0].k_chunks)
    assert len(kvq._layers[0].k_chunks) == 8  # 300 - 8*32 = 44 <= r + g


def test_kvquantizer_load_full_and_consistency_with_append():
    t, g, r = 300, 32, 16
    k, v = _ramp_kv(t, seed=7)
    loaded = KVQuantizer(group_size=g, residual_length=r)
    loaded.load_full(0, k, v)
    assert loaded.seq_length(0) == t
    # (300 - 16) // 32 * 32 = 256 quantized; residual = 16 + 284 % 32 = 44.
    assert loaded.residual_len(0) == 44
    _assert_matches_within_bound(loaded, 0, k, v)

    # For this T both paths quantize the same token groups, so results agree bit-for-bit.
    streamed = KVQuantizer(group_size=g, residual_length=r)
    for i in range(t):
        streamed.append(0, k[..., i : i + 1, :], v[..., i : i + 1, :])
    for a, b in zip(loaded.get(0), streamed.get(0)):
        assert torch.equal(a, b)

    # load_full replaces the layer; shorter than R keeps everything exact.
    loaded.load_full(0, k[..., :10, :], v[..., :10, :])
    assert loaded.seq_length(0) == 10 and not loaded._layers[0].k_chunks
    assert torch.equal(loaded.get(0)[0], k[..., :10, :])


def test_kvquantizer_token_order_preserved():
    t = 200
    kvq = KVQuantizer(key_bits=8, value_bits=8, group_size=16, residual_length=8)
    k, v = _ramp_kv(t, step=10.0)
    for start in range(0, t, 13):  # uneven multi-token appends
        kvq.append(0, k[..., start : start + 13, :], v[..., start : start + 13, :])
    k_hat, v_hat = kvq.get(0)
    # 8-bit key step on a 16-token group ~ 150/255 ~ 0.6 << ramp step of 10.
    tok_k = torch.round(k_hat.mean(dim=(0, 1, 3)) / 10.0)
    tok_v = torch.round(-v_hat.mean(dim=(0, 1, 3)) / 10.0)
    assert torch.equal(tok_k, torch.arange(t, dtype=torch.float32))
    assert torch.equal(tok_v, torch.arange(t, dtype=torch.float32))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_kvquantizer_dtype_and_accounting(dtype):
    t, h, d, g, r = 130, 2, 16, 32, 8
    k, v = (x.to(dtype) for x in _ramp_kv(t, h=h, d=d, step=0.1))
    kvq = KVQuantizer(key_bits=4, value_bits=2, group_size=g, residual_length=r)
    kvq.load_full(0, k, v)
    kvq.load_full(1, k, v)
    k_hat, v_hat = kvq.get(1)
    assert k_hat.dtype == dtype and v_hat.dtype == dtype

    packed = sum(p.numel() for p in kvq.quantized_storage_tensors())
    meta = sum(m.numel() * m.element_size() for m in kvq.quant_metadata_tensors())
    res = sum(x.numel() * x.element_size() for x in kvq.residual_tensors())
    assert kvq.storage_bytes() == packed + meta + res
    assert all(m.dtype == torch.float16 for m in kvq.quant_metadata_tensors())
    n_elements = 2 * (k.numel() + v.numel())  # two layers of K and V
    assert kvq.fp_equivalent_bytes() == 2 * n_elements
    assert kvq.fp_equivalent_bytes(4) == 4 * n_elements
    assert kvq.storage_bytes() < kvq.fp_equivalent_bytes(k.element_size())


def test_kvquantizer_rejects_bad_config_and_missing_layer():
    with pytest.raises(ValueError):
        KVQuantizer(key_bits=3)
    kvq = KVQuantizer()
    assert kvq.seq_length(0) == 0 and kvq.num_layers() == 0
    with pytest.raises(IndexError):
        kvq.get(0)


# --------------------------------------------------------------------------- #
# Mixed precision: keep one role's tokens unquantized (KVSink-style test)
# --------------------------------------------------------------------------- #
def _ramped(T=96, H=2, D=16, seed=0):
    """K/V whose channel 0 encodes the token index, so order is checkable."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, H, T, D, generator=g)
    v = torch.randn(1, H, T, D, generator=g)
    k[..., 0] = torch.arange(T, dtype=torch.float32)
    v[..., 0] = torch.arange(T, dtype=torch.float32)
    return k, v


def test_exact_tokens_are_bit_identical_and_others_are_not():
    k, v = _ramped()
    mask = torch.zeros(96, dtype=torch.bool)
    mask[torch.arange(0, 64, 3)] = True  # scattered through the quantized span
    q = KVQuantizer(key_bits=2, value_bits=2, group_size=8, residual_length=8)
    q.load_full(0, k, v, exact_mask=mask)
    gk, gv = q.get(0)
    assert gk.shape == k.shape and gv.shape == v.shape
    span = torch.arange(96 - 8)  # exclude the always-exact residual
    exact = span[mask[:88]]
    assert torch.equal(gk[..., exact, :], k[..., exact, :])
    assert torch.equal(gv[..., exact, :], v[..., exact, :])
    # At 2 bits the rest must actually be lossy, or the test proves nothing.
    lossy = span[~mask[:88]]
    assert not torch.equal(gk[..., lossy, :], k[..., lossy, :])
    assert (gk[..., lossy, :] - k[..., lossy, :]).abs().max() > 1e-3


def test_exact_mask_preserves_token_order():
    k, v = _ramped(T=80, seed=3)
    mask = torch.zeros(80, dtype=torch.bool)
    mask[[1, 2, 17, 33, 34, 60]] = True
    q = KVQuantizer(key_bits=8, value_bits=8, group_size=8, residual_length=8)
    q.load_full(0, k, v, exact_mask=mask)
    gk, _ = q.get(0)
    # Channel 0 holds each token's own index; 8-bit error is far below 0.5.
    torch.testing.assert_close(gk[0, 0, :, 0].round(), torch.arange(80, dtype=torch.float32))
    assert q.seq_length(0) == 80


def test_exact_tokens_cost_memory_and_are_counted():
    k, v = _ramped(T=128)
    none_exact = KVQuantizer(4, 4, group_size=16, residual_length=8)
    none_exact.load_full(0, k, v)
    half_exact = KVQuantizer(4, 4, group_size=16, residual_length=8)
    mask = torch.zeros(128, dtype=torch.bool)
    mask[:60] = True
    half_exact.load_full(0, k, v, exact_mask=mask)
    assert half_exact.exact_token_count() > 0
    # Protecting tokens must cost real bytes, and metrics must see them.
    assert half_exact.storage_bytes() > none_exact.storage_bytes()
    assert half_exact.seq_length(0) == none_exact.seq_length(0) == 128
    fp_bytes = sum(t.numel() * t.element_size() for t in (k, v))
    assert half_exact.storage_bytes() < fp_bytes  # still cheaper than no quantization


def test_all_exact_falls_back_to_full_precision():
    k, v = _ramped(T=64)
    q = KVQuantizer(4, 4, group_size=16, residual_length=8)
    q.load_full(0, k, v, exact_mask=torch.ones(64, dtype=torch.bool))
    gk, gv = q.get(0)
    assert torch.equal(gk, k) and torch.equal(gv, v)
    assert not q.quantized_storage_tensors()


def test_exact_mask_validates_length():
    k, v = _ramped(T=40)
    q = KVQuantizer(4, 4, group_size=8, residual_length=4)
    with pytest.raises(ValueError, match="exact_mask"):
        q.load_full(0, k, v, exact_mask=torch.ones(39, dtype=torch.bool))
