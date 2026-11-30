"""The value-norm collector must work on both attention layouts.

Llama and Qwen project V with its own ``v_proj``; Phi-3 fuses Q, K and V into
one ``qkv_proj`` laid out [Q | K | V]. Hooking the fused module without slicing
silently measures Q instead of V, so the fused path is checked against a V block
computed by hand.
"""

from __future__ import annotations

import importlib.util
import pathlib

import torch
from transformers import Phi3Config, Phi3ForCausalLM, Qwen2Config, Qwen2ForCausalLM

_SPEC = importlib.util.spec_from_file_location(
    "measure_attention_bias",
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "measure_attention_bias.py",
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
ValueNormCollector = _MOD.ValueNormCollector

VOCAB, SEQ = 1000, 11
_COMMON = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
               num_attention_heads=4, vocab_size=VOCAB, max_position_embeddings=128,
               pad_token_id=0)


def _tiny_phi3():
    return Phi3ForCausalLM(Phi3Config(num_key_value_heads=4, **_COMMON)).eval()


def _tiny_qwen2():
    return Qwen2ForCausalLM(Qwen2Config(num_key_value_heads=2, **_COMMON)).eval()


def _run(model):
    collector = ValueNormCollector(model)
    ids = torch.randint(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    return collector, ids


def test_split_qkv_collects_one_norm_vector_per_layer():
    model = _tiny_qwen2()
    collector, _ = _run(model)
    assert len(collector.norms) == model.config.num_hidden_layers
    assert collector.norms[0].shape == (SEQ,)
    assert torch.isfinite(collector.norms[0]).all()
    collector.remove()


def test_fused_qkv_measures_the_value_block_not_the_query_block():
    model = _tiny_phi3()
    collector, ids = _run(model)
    assert len(collector.norms) == model.config.num_hidden_layers

    layer = model.model.layers[0]
    with torch.no_grad():
        hidden = model.model.embed_tokens(ids)
        qkv = layer.self_attn.qkv_proj(layer.input_layernorm(hidden))[0]
    n_kv = model.config.num_key_value_heads
    expected = qkv[:, collector._v_start:].float().view(SEQ, n_kv, -1).abs().sum(-1).mean(-1)

    assert torch.allclose(expected, collector.norms[0], atol=1e-5)
    # The Q block must give a different answer, or the slice is a no-op.
    q_block = qkv[:, : collector._v_start // 2].float().view(SEQ, n_kv, -1).abs().sum(-1).mean(-1)
    assert not torch.allclose(q_block, collector.norms[0], atol=1e-5)
    collector.remove()


def test_unknown_attention_layout_is_rejected_loudly():
    model = _tiny_qwen2()
    for layer in model.model.layers:
        del layer.self_attn.v_proj
    try:
        ValueNormCollector(model)
    except AttributeError as exc:
        assert "v_proj" in str(exc) and "qkv_proj" in str(exc)
    else:
        raise AssertionError("expected an AttributeError naming both projection styles")
