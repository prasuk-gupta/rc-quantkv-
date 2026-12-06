"""Job 1 of the item-4 parity gate: the window recompute must equal eager's.

These run on CPU with tiny randomly-initialised models, so they cost nothing and
can gate every GPU stage that follows. They hold the INTERNALS IDENTICAL -- the
model runs under eager in both arms of each comparison -- so any disagreement is
our recompute, not backend drift. Backend drift (SDPA vs eager) is job 2 and is
measured on real hardware, not asserted here.

The GQA case matters most: Qwen2.5-7B is 28 query heads over 4 KV heads, so a
wrong repeat_kv pairs queries with the wrong keys. Phi-3-mini is 32/32 and would
never catch it.
"""

from __future__ import annotations

import pytest
import torch

from src.cache.role_conditional_cache import RoleConditionalCache
from src.models.llama_hook import AttentionRecorder, run_with_recording
from src.models.window_scorer import WindowAttentionRecorder

ARMS = ("snapkv", "rc_snapkv", "rc_quota")
# The real weights the published sweeps use, from configs/policy_variants.yaml:
# rc_snapkv uses the "suppress_key" multipliers, rc_quota the "paper_no_key"
# quotas. Role order is (DELIMITER, KEY, VALUE).
ROLE_WEIGHTS = {
    "snapkv": None,
    "rc_snapkv": {"delimiter": 1.0, "key": 0.1, "value": 1.0},
    "rc_quota": {"delimiter": 0.25, "key": 0.0, "value": 0.75},
}
BUDGETS = (0.05, 0.1, 0.2, 0.3)
WIN = 8


def _tiny_qwen(dtype: torch.dtype, n_heads: int = 8, n_kv: int = 2):
    """Tiny Qwen2 with GQA (n_heads / n_kv groups), eager attention."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=n_heads, num_key_value_heads=n_kv, max_position_embeddings=512,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg).to(dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _tiny_llama(dtype: torch.dtype):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=8, num_key_value_heads=8, max_position_embeddings=512,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).to(dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _both_paths(model, ids):
    """Return (eager attn_window, window-recompute scores, cache) from one model."""
    with AttentionRecorder(model, probe_layer_idx=None, snapkv_window=WIN) as rec:
        out = run_with_recording(model, rec, input_ids=ids, use_cache=True)
        eager = [t.clone() for t in rec.attn_window]
    cache_eager = out.past_key_values

    with WindowAttentionRecorder(model, snapkv_window=WIN) as wrec:
        out2 = model(input_ids=ids, use_cache=True)
        recomputed = wrec.scores(out2.past_key_values)
    return eager, recomputed, cache_eager


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_heads,n_kv", [(8, 2), (8, 8)])
def test_window_recompute_matches_eager(dtype, n_heads, n_kv):
    """The recomputed window scores equal the ones eager's matrix produces."""
    model = _tiny_qwen(dtype, n_heads, n_kv)
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (1, 96))
    eager, recomputed, _ = _both_paths(model, ids)

    assert len(eager) == len(recomputed) == 3
    tol = 1e-5 if dtype == torch.float32 else 3e-2
    for layer, (a, b) in enumerate(zip(eager, recomputed)):
        assert a.shape == b.shape, f"layer {layer}: {a.shape} vs {b.shape}"
        assert torch.allclose(a, b, atol=tol, rtol=tol), (
            f"layer {layer}: max abs diff {(a - b).abs().max().item():.3e} (tol {tol})"
        )


def test_window_recompute_matches_eager_llama():
    """Same check on a Llama config, so the path is not Qwen-specific."""
    model = _tiny_llama(torch.float32)
    torch.manual_seed(2)
    ids = torch.randint(0, 256, (1, 96))
    eager, recomputed, _ = _both_paths(model, ids)
    for layer, (a, b) in enumerate(zip(eager, recomputed)):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), f"layer {layer} mismatch"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("budget", BUDGETS)
def test_kept_sets_identical(dtype, arm, budget):
    """THE GATE: the eviction decision is byte-identical, not merely close.

    Scores only matter through which tokens survive. This compares the kept
    positions directly, which is the quantity every downstream result depends on.
    """
    model = _tiny_qwen(dtype)
    torch.manual_seed(3)
    # 256 tokens so that even a 5% budget (12) exceeds the 10 force-kept
    # positions (2 sink + 8 recent); below that the cache refuses to build.
    ids = torch.randint(0, 256, (1, 256))
    eager, recomputed, cache = _both_paths(model, ids)
    n = ids.shape[1]
    roles = torch.randint(0, 3, (n,))

    def kept(window):
        c = RoleConditionalCache.from_prefill(
            cache, method=arm, budget=max(1, int(budget * n)),
            attn_window=window, role_ids=roles,
            role_weights=ROLE_WEIGHTS[arm],
            sink_tokens=2, recent_window=WIN,
        )
        return c.kept_positions[0]

    a, b = kept(eager), kept(recomputed)
    a = torch.as_tensor(a).reshape(-1).tolist()
    b = torch.as_tensor(b).reshape(-1).tolist()
    assert a == b, (
        f"{arm} @ {budget} ({dtype}): kept sets differ -- "
        f"{len(set(a) ^ set(b))} positions disagree"
    )

def _tiny_phi3(dtype: torch.dtype):
    """Tiny Phi-3, which FUSES Q/K/V into one `qkv_proj` instead of a `q_proj`.

    Regression test for a real failure: the window scorer hooked `q_proj` only,
    so it raised on Phi-3 and the whole Phi-3 backend check could not run.
    Llama and Qwen both split their projections, so no existing test covered
    the fused layout.
    """
    from transformers import Phi3Config, Phi3ForCausalLM

    cfg = Phi3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=8, num_key_value_heads=8, max_position_embeddings=512,
        attn_implementation="eager",
        # Phi3Config defaults pad_token_id to 32000, past this tiny vocab.
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    torch.manual_seed(0)
    model = Phi3ForCausalLM(cfg).to(dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_fused_qkv_is_detected_not_rejected_for_lacking_q_proj():
    """Phi-3 fuses Q/K/V, and the scorer must find the queries in `qkv_proj`.

    It once raised "self_attn has no q_proj" here, which blocked the FINDING 15
    backend check on Phi-3 entirely. Llama and Qwen both split their
    projections, so nothing else covers the fused layout.
    """
    model = _tiny_phi3(torch.float32)
    attn = model.model.layers[0].self_attn
    assert not hasattr(attn, "q_proj"), "test is pointless if the model has a split q_proj"
    assert hasattr(attn, "qkv_proj")

    rec = WindowAttentionRecorder(model, snapkv_window=WIN)
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (1, 96))
    with pytest.raises(RuntimeError) as err:
        with rec:
            model(input_ids=ids, use_cache=True)
    msg = str(err.value)
    # It must get PAST the projection lookup and fail on the KNOWN limit below.
    assert "q_proj" not in msg, f"still failing on the projection lookup: {msg}"
    assert "position_embeddings" in msg


def test_phi3_window_scoring_refuses_cleanly_known_limit():
    """DOCUMENTS A LIMITATION, and will fail loudly if someone fixes it.

    transformers 4.46.3 Phi3Attention computes RoPE INSIDE the module --
    `cos, sin = self.rotary_emb(value_states, position_ids, ...)` -- instead of
    receiving `position_embeddings` from the decoder layer the way Qwen2 and
    Llama do. So the pre-hook cannot see cos/sin and window scoring cannot run
    on Phi-3. It refuses with a specific message rather than scoring wrongly,
    which is the behaviour this test pins.

    CONSEQUENCE: long-context (window-scored) results are Qwen-only. The Phi-3
    backend check uses score_mode='none', which needs no scores at all.
    To lift this, hook `self_attn.rotary_emb`'s output and keep the test.
    """
    model = _tiny_phi3(torch.float32)
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (1, 96))
    with pytest.raises(RuntimeError, match="position_embeddings"):
        with WindowAttentionRecorder(model, snapkv_window=WIN):
            model(input_ids=ids, use_cache=True)
