"""Tests for src/models/llama_hook.py.

Everything runs on tiny random-init eager models (no checkpoints): the recorder's
contract is purely numerical -- its reductions must match what the model's own
``output_attentions`` / ``output_hidden_states`` return -- so random weights are
as good a witness as real ones.
"""

from __future__ import annotations

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from src.models.llama_hook import (
    AttentionRecorder,
    assert_eager_attention,
    exposure_normalize,
    get_decoder_layers,
    run_with_recording,
    value_l1_norms_from_cache,
)

N_LAYERS = 2
SEQ = 20

_COMMON = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=512,
)


def _build(arch: str, attn_implementation: str = "eager"):
    torch.manual_seed(0)
    if arch == "qwen2":
        model = Qwen2ForCausalLM(Qwen2Config(**_COMMON, attn_implementation=attn_implementation))
    else:
        model = LlamaForCausalLM(LlamaConfig(**_COMMON, attn_implementation=attn_implementation))
    return model.eval()


@pytest.fixture(params=["qwen2", "llama"], scope="module")
def model(request):
    return _build(request.param)


@pytest.fixture(scope="module")
def input_ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 128, (1, SEQ), generator=g)


@torch.no_grad()
def _reference(model, input_ids):
    return model(input_ids=input_ids, output_attentions=True, output_hidden_states=True, use_cache=False)


@torch.no_grad()
def test_colsum_and_window_match_model_attentions(model, input_ids):
    ref = _reference(model, input_ids)
    window = 5
    with AttentionRecorder(model, snapkv_window=window, strip_attention_outputs=False) as rec:
        run_with_recording(model, rec, input_ids=input_ids)
    assert len(rec.attn_colsum) == len(rec.attn_window) == N_LAYERS
    assert rec.q_len == SEQ and rec.k_len == [SEQ] * N_LAYERS
    for layer, attn in enumerate(ref.attentions):
        w = attn[0].float()  # (heads, q, k)
        expected_col = w.sum(1).mean(0)
        expected_win = w[:, -window:, :].sum(1).mean(0)
        got_col, got_win = rec.attn_colsum[layer], rec.attn_window[layer]
        assert got_col.dtype == torch.float32 and got_col.device.type == "cpu"
        assert got_col.shape == (SEQ,)
        torch.testing.assert_close(got_col, expected_col, atol=1e-5, rtol=0)
        torch.testing.assert_close(got_win, expected_win, atol=1e-5, rtol=0)


@torch.no_grad()
def test_window_edge_cases(model, input_ids):
    ref = _reference(model, input_ids)
    with AttentionRecorder(model, snapkv_window=SEQ + 10) as rec:
        run_with_recording(model, rec, input_ids=input_ids)
    for layer in range(N_LAYERS):
        torch.testing.assert_close(rec.attn_window[layer], rec.attn_colsum[layer], atol=1e-6, rtol=0)

    with AttentionRecorder(model, snapkv_window=1) as rec:
        run_with_recording(model, rec, input_ids=input_ids)
    for layer, attn in enumerate(ref.attentions):
        last_row = attn[0, :, -1, :].float().mean(0)
        torch.testing.assert_close(rec.attn_window[layer], last_row, atol=1e-5, rtol=0)


@torch.no_grad()
def test_colsum_total_mass_equals_q_len(model, input_ids):
    with AttentionRecorder(model) as rec:
        run_with_recording(model, rec, input_ids=input_ids)
    for layer in range(N_LAYERS):
        assert rec.attn_colsum[layer].sum().item() == pytest.approx(SEQ, abs=1e-4)
        assert rec.attn_window[layer].sum().item() == pytest.approx(min(32, SEQ), abs=1e-4)


@torch.no_grad()
def test_strip_frees_attentions_without_changing_logits(model, input_ids):
    ref = _reference(model, input_ids)
    with AttentionRecorder(model, strip_attention_outputs=True) as rec:
        out = run_with_recording(model, rec, input_ids=input_ids)
    assert len(out.attentions) == N_LAYERS
    assert all(a is None for a in out.attentions)
    torch.testing.assert_close(out.logits, ref.logits, atol=1e-6, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize("probe_layer_idx", [0, 1, 2])
def test_probe_hidden_matches_hidden_states(model, input_ids, probe_layer_idx):
    ref = _reference(model, input_ids)
    with AttentionRecorder(model, probe_layer_idx=probe_layer_idx) as rec:
        run_with_recording(model, rec, input_ids=input_ids)
    assert rec.probe_hidden is not None
    assert rec.probe_hidden.shape == (SEQ, _COMMON["hidden_size"])
    assert rec.probe_hidden.dtype == torch.float32
    torch.testing.assert_close(rec.probe_hidden, ref.hidden_states[probe_layer_idx][0], atol=1e-6, rtol=0)


@torch.no_grad()
def test_probe_none_records_no_hidden(model, input_ids):
    with AttentionRecorder(model, probe_layer_idx=None) as rec:
        run_with_recording(model, rec, input_ids=input_ids)
    assert rec.probe_hidden is None
    assert len(rec.attn_colsum) == N_LAYERS


@torch.no_grad()
def test_remove_detaches_hooks(model, input_ids):
    rec = AttentionRecorder(model).install()
    n_hooks = sum(len(l.self_attn._forward_hooks) for l in get_decoder_layers(model))
    assert n_hooks == N_LAYERS
    run_with_recording(model, rec, input_ids=input_ids)
    assert len(rec.attn_colsum) == N_LAYERS
    passes = rec.n_forward

    rec.remove()
    rec.reset()
    assert all(len(l.self_attn._forward_hooks) == 0 for l in get_decoder_layers(model))
    out = model(input_ids=input_ids, output_attentions=True, use_cache=False)
    assert rec.attn_colsum == [] and rec.attn_window == [] and rec.probe_hidden is None
    assert rec.n_forward == passes
    assert all(isinstance(a, torch.Tensor) for a in out.attentions)
    with pytest.raises(RuntimeError, match="not installed"):
        run_with_recording(model, rec, input_ids=input_ids)


@torch.no_grad()
def test_state_resets_each_pass(model, input_ids):
    with AttentionRecorder(model) as rec:
        run_with_recording(model, rec, input_ids=input_ids)
        run_with_recording(model, rec, input_ids=input_ids[:, :7])
    assert len(rec.attn_colsum) == N_LAYERS
    assert rec.q_len == 7 and rec.k_len == [7] * N_LAYERS


@torch.no_grad()
def test_missing_output_attentions_raises(model, input_ids):
    with AttentionRecorder(model) as rec:
        with pytest.raises(RuntimeError, match="output_attentions=True"):
            model(input_ids=input_ids, use_cache=False)


@torch.no_grad()
def test_batch_size_must_be_one(model, input_ids):
    with AttentionRecorder(model) as rec:
        with pytest.raises(ValueError, match="batch size 1"):
            run_with_recording(model, rec, input_ids=input_ids.repeat(2, 1))


def test_assert_eager_attention_rejects_sdpa():
    assert_eager_attention(_build("qwen2", "eager"))
    sdpa = _build("qwen2", "sdpa")
    with pytest.raises(ValueError, match="eager"):
        assert_eager_attention(sdpa)
    with pytest.raises(ValueError, match="eager"):
        AttentionRecorder(sdpa).install()
    # Flipping the config after construction does not swap the attention class.
    sdpa.config._attn_implementation = "eager"
    with pytest.raises(ValueError, match="instantiated"):
        assert_eager_attention(sdpa)


def test_get_decoder_layers_errors_on_unknown_layout():
    assert len(get_decoder_layers(_build("qwen2"))) == N_LAYERS
    with pytest.raises(TypeError, match="Unsupported architecture"):
        get_decoder_layers(torch.nn.Linear(2, 2))


@torch.no_grad()
def test_decode_step_records_full_key_length(model, input_ids):
    with AttentionRecorder(model, probe_layer_idx=1) as rec:
        out = run_with_recording(model, rec, input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        assert isinstance(cache, DynamicCache)
        next_tok = out.logits[:, -1:].argmax(-1)
        step = run_with_recording(model, rec, input_ids=next_tok, past_key_values=cache)
    assert rec.q_len == 1
    assert rec.k_len == [SEQ + 1] * N_LAYERS
    for layer in range(N_LAYERS):
        assert rec.attn_colsum[layer].shape == (SEQ + 1,)
        assert rec.attn_colsum[layer].sum().item() == pytest.approx(1.0, abs=1e-5)
        torch.testing.assert_close(rec.attn_window[layer], rec.attn_colsum[layer])
    assert rec.probe_hidden.shape == (1, _COMMON["hidden_size"])

    # The decode-step column sums must match an uncached full forward's last row.
    full = torch.cat([input_ids, next_tok], dim=1)
    ref = _reference(model, full)
    for layer, attn in enumerate(ref.attentions):
        torch.testing.assert_close(rec.attn_colsum[layer], attn[0, :, -1, :].float().mean(0), atol=1e-5, rtol=0)
    torch.testing.assert_close(step.logits[:, -1], ref.logits[:, -1], atol=1e-5, rtol=0)


@torch.no_grad()
def test_value_l1_norms_from_cache(model, input_ids):
    cache = DynamicCache()
    model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    for layer in range(N_LAYERS):
        v = cache.value_cache[layer]  # (1, kv_heads, T, head_dim)
        expected = torch.stack(
            [
                torch.stack([v[0, h, t].abs().sum() for h in range(v.shape[1])]).mean()
                for t in range(v.shape[2])
            ]
        )
        got = value_l1_norms_from_cache(cache, layer)
        assert got.shape == (SEQ,) and got.dtype == torch.float32
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
        # Callable and legacy-tuple access paths agree.
        getter = lambda i: (cache.key_cache[i], cache.value_cache[i])  # noqa: E731
        torch.testing.assert_close(value_l1_norms_from_cache(getter, layer), got)
        torch.testing.assert_close(value_l1_norms_from_cache(cache.to_legacy_cache(), layer), got)


def test_exposure_normalize():
    t = 8
    out = exposure_normalize(torch.ones(t))
    expected = 1.0 / (t - torch.arange(t, dtype=torch.float32))
    torch.testing.assert_close(out, expected)
    assert out[-1].item() == pytest.approx(1.0)

    out2 = exposure_normalize(torch.ones(t), n_queries_total=t + 3)
    torch.testing.assert_close(out2, 1.0 / (t + 3 - torch.arange(t, dtype=torch.float32)))
    with pytest.raises(ValueError):
        exposure_normalize(torch.ones(t), n_queries_total=t - 1)


@torch.no_grad()
def test_exposure_normalize_on_uniform_causal_attention():
    """Uniform causal attention (row i spreads 1/(i+1)) is the textbook early-token bias.

    Column sums are harmonic tails; after exposure normalisation the first token
    is no longer inflated by merely having been visible longest.
    """
    t = 10
    attn = torch.tril(torch.ones(t, t)) / torch.arange(1, t + 1, dtype=torch.float32)[:, None]
    col = attn.sum(0)
    norm = exposure_normalize(col)
    assert col[0] > col[-1] * 5
    assert norm[0] / norm[-1] < col[0] / col[-1]
