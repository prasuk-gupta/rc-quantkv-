"""Tests for role-conditional eviction (src/cache/role_conditional_cache.py).

Two kinds of evidence:

* Alignment: synthetic caches whose K/V entries *encode their own original
  position*, so any partial reorder of keys, values, roles or scores shows up
  as a concrete mismatch rather than a subtly wrong benchmark number.
* Numerical equivalence: decoding a tiny random eager Qwen2 through the evicted
  cache must reproduce, logit for logit, decoding through the FULL cache with
  the evicted columns masked out. That oracle is independent of the cache code,
  and it only matches if RoPE positions, the causal mask and the per-layer
  lengths are all handled correctly.
"""

from __future__ import annotations

import copy
import warnings

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from src.cache.role_conditional_cache import (
    CACHE_METHODS,
    SCORING_METHODS,
    RoleConditionalCache,
    policy_scores,
    resolve_budget,
    select_keep_positions,
)
from src.probe.dataset_generator import DELIMITER, KEY, VALUE
from src.utils.metrics import kv_cache_bytes

UNIFORM_W = {"delimiter": 1.0, "key": 1.0, "value": 1.0}
SUPPRESS_DELIM_W = {"delimiter": 0.1, "key": 1.0, "value": 1.0}
Q8_SMALL = {"key_bits": 8, "value_bits": 8, "group_size": 4, "residual_length": 4}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _synthetic_cache(n_layers: int = 3, T: int = 48, H: int = 2, D: int = 8, seed: int = 0) -> DynamicCache:
    """Channel 0 of every key/value head holds the token's original position."""
    g = torch.Generator().manual_seed(seed)
    cache = DynamicCache()
    pos = torch.arange(T, dtype=torch.float32)
    for layer in range(n_layers):
        k = torch.randn(1, H, T, D, generator=g)
        v = torch.rand(1, H, T, D, generator=g) * 40  # varied ||v||_1, not position-dominated
        k[..., 0] = pos
        v[..., 0] = pos
        cache.update(k, v, layer)
    return cache


def _synthetic_attn(n_layers: int, T: int, seed: int = 1) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    colsum = [torch.rand(T, generator=g) * 10 for _ in range(n_layers)]
    window = [torch.rand(T, generator=g) for _ in range(n_layers)]
    return colsum, window


def _roles(T: int) -> torch.Tensor:
    return torch.arange(T) % 3  # DELIMITER, KEY, VALUE, DELIMITER, ...


def _tiny_model(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        attn_implementation="eager",
        # Sharper than the 0.02 default so a wrong RoPE position moves logits
        # by ~0.1 rather than ~1e-3, well clear of the equivalence tolerance.
        initializer_range=0.05,
    )
    return Qwen2ForCausalLM(config).eval()


@torch.no_grad()
def _prefill(model, T: int = 40, seed: int = 0, output_attentions: bool = False):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (1, T), generator=g)
    out = model(ids, past_key_values=DynamicCache(), use_cache=True, output_attentions=output_attentions)
    return out


@torch.no_grad()
def _step(model, cache, token: torch.Tensor, pos: int | None, attention_mask: torch.Tensor | None = None):
    kwargs = {}
    if pos is not None:
        kwargs = {"position_ids": torch.tensor([[pos]]), "cache_position": torch.tensor([pos])}
    out = model(token, past_key_values=cache, attention_mask=attention_mask, use_cache=True, **kwargs)
    return out.logits[0, -1]


def _fixed_keep(T: int = 40) -> torch.Tensor:
    middle = [7, 11, 15, 18, 22, 25, 29, 31]
    return torch.tensor(list(range(4)) + middle + list(range(T - 8, T)))


def _decode_vs_masked_reference(model, quant: dict | None, n_steps: int = 5):
    """Return per-step (reference, compressed, compressed-without-positions) logits."""
    T = 40
    out = _prefill(model, T)
    full = out.past_key_values
    keep = _fixed_keep(T)
    evicted = sorted(set(range(T)) - set(keep.tolist()))

    rc = RoleConditionalCache.from_prefill(full, method="fixed", keep_positions=keep, quant=quant)
    rc_nopos = copy.deepcopy(rc)
    ref = copy.deepcopy(full)

    token = out.logits[:, -1].argmax(-1, keepdim=True)
    rows = []
    for s in range(n_steps):
        pos = T + s
        mask = torch.ones(1, pos + 1)
        mask[0, evicted] = 0  # same columns in every layer -> exact eviction oracle
        l_ref = _step(model, ref, token, pos, attention_mask=mask)
        l_rc = _step(model, rc, token, pos)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            l_bug = _step(model, rc_nopos, token, None)  # HF infers pos = physical length
        rows.append((l_ref, l_rc, l_bug))
        token = l_ref.argmax().view(1, 1)  # teacher-force identical tokens into all paths
    return rc, rows, keep


# --------------------------------------------------------------------------- #
# select_keep_positions / resolve_budget
# --------------------------------------------------------------------------- #
def test_sinks_and_recent_always_kept_and_budget_exact():
    T, budget = 50, 20
    scores = torch.zeros(T)
    scores[4:42] = torch.linspace(1, 100, 38)  # middle scores dwarf sinks/recent (all 0)
    keep = select_keep_positions(scores, budget, sink_tokens=4, recent_window=8)
    assert keep.numel() == budget
    assert set(range(4)) <= set(keep.tolist())
    assert set(range(42, 50)) <= set(keep.tolist())
    assert torch.equal(keep, torch.sort(keep).values)
    assert keep.unique().numel() == keep.numel()


def test_topk_picks_crafted_positions():
    T = 20
    scores = torch.ones(T) * 0.5
    scores[[6, 9, 13]] = torch.tensor([3.0, 5.0, 4.0])
    scores[0] = 1e9  # sink: huge but already forced, must not consume a middle slot
    keep = select_keep_positions(scores, budget=2 + 4 + 2, sink_tokens=2, recent_window=4)
    assert keep.tolist() == [0, 1, 9, 13, 16, 17, 18, 19]


def test_ties_prefer_earlier_position():
    scores = torch.ones(12)
    keep = select_keep_positions(scores, budget=5, sink_tokens=1, recent_window=1)
    assert keep.tolist() == [0, 1, 2, 3, 11]


def test_keep_all_when_T_within_budget():
    scores = torch.rand(10)
    assert select_keep_positions(scores, 10).tolist() == list(range(10))
    assert select_keep_positions(scores, 64, sink_tokens=4, recent_window=32).tolist() == list(range(10))


def test_budget_smaller_than_forced_raises():
    with pytest.raises(ValueError, match="sink_tokens"):
        select_keep_positions(torch.rand(100), budget=20, sink_tokens=4, recent_window=32)
    with pytest.raises(TypeError):
        select_keep_positions(torch.rand(100), budget=0.5)


def test_resolve_budget():
    assert resolve_budget(0.3, 40) == 12  # 0.3 * 40 = 12.000000000000002 must not ceil to 13
    assert resolve_budget(0.2, 101) == 21
    assert resolve_budget(1.0, 17) == 17
    assert resolve_budget(25, 40) == 25
    assert resolve_budget(500, 40) == 40
    assert resolve_budget(0, 40) == 1
    assert resolve_budget(0.001, 40) == 1
    with pytest.raises(ValueError):
        resolve_budget(1.5, 40)
    with pytest.raises(TypeError):
        resolve_budget(True, 40)


# --------------------------------------------------------------------------- #
# policy_scores
# --------------------------------------------------------------------------- #
S = torch.tensor([4.0, 1.0, 2.0, 8.0, 0.5, 3.0])
W = torch.tensor([0.0, 5.0, 1.0, 0.0, 0.0, 3.0])
V = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
R = torch.tensor([DELIMITER, KEY, VALUE, DELIMITER, KEY, VALUE])
WTS = {"delimiter": 0.2, "key": 0.5, "value": 1.0}
W_ROLE = torch.tensor([0.2, 0.5, 1.0, 0.2, 0.5, 1.0])
POOL3 = torch.tensor([5.0, 5.0, 5.0, 1.0, 3.0, 3.0])  # maxpool k=3 of W, edges padded with -inf
EXPO = torch.tensor([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])


@pytest.mark.parametrize(
    "method,expected",
    [
        ("h2o", S),
        ("snapkv", POOL3),
        ("vatp", S * V),
        ("rc", S * V * W_ROLE),
        ("rc_snapkv", POOL3 * W_ROLE),
    ],
)
def test_policy_scores_match_hand_reference(method, expected):
    out = policy_scores(method, S, W, V, R, WTS, pool_kernel=3)
    assert out.dtype == torch.float32 and out.shape == (6,)
    torch.testing.assert_close(out, expected)


def test_exposure_normalize_divides_by_T_minus_j():
    torch.testing.assert_close(policy_scores("h2o", S, W, V, R, WTS, exposure_normalize=True), S / EXPO)
    torch.testing.assert_close(
        policy_scores("vatp", S, W, V, R, WTS, exposure_normalize=True), S / EXPO * V
    )
    w_norm = W / EXPO  # [0, 1, .25, 0, 0, 3]
    pooled = torch.tensor([1.0, 1.0, 1.0, 0.25, 3.0, 3.0])
    torch.testing.assert_close(policy_scores("snapkv", S, w_norm * EXPO, V, R, WTS, True, 3), pooled)
    torch.testing.assert_close(policy_scores("rc_snapkv", S, W, V, R, WTS, True, 3), pooled * W_ROLE)


def test_rc_suppress_delimiter_lowers_only_delimiters():
    base = policy_scores("vatp", S, W, V, R, None)
    rc = policy_scores("rc", S, W, V, R, SUPPRESS_DELIM_W)
    delim = R == DELIMITER
    torch.testing.assert_close(rc[delim], base[delim] * 0.1)
    torch.testing.assert_close(rc[~delim], base[~delim])
    # Uniform weights reduce rc to vatp exactly (the policy_variants "uniform" control).
    torch.testing.assert_close(policy_scores("rc", S, W, V, R, UNIFORM_W), base)


@pytest.mark.parametrize("kernel", [1, 2, 3, 7, 8, 15])
def test_maxpool_keeps_length(kernel):
    out = policy_scores("snapkv", None, W, None, None, None, pool_kernel=kernel)
    assert out.shape == W.shape
    assert bool((out >= W).all())  # a max over a window containing j is >= the value at j


def test_policy_scores_errors_and_purity():
    with pytest.raises(ValueError, match="does not score"):
        policy_scores("full", S, W, V, R, WTS)
    with pytest.raises(ValueError, match="unknown"):
        policy_scores("bogus", S, W, V, R, WTS)
    with pytest.raises(ValueError, match="role_ids"):
        policy_scores("rc", S, W, V, None, WTS)
    with pytest.raises(ValueError, match="role_ids"):
        policy_scores("rc_snapkv", S, W, V, None, WTS)
    with pytest.raises(ValueError, match="role_weights"):
        policy_scores("rc", S, W, V, R, {"delimiter": 1.0, "value": 1.0})
    s = S.clone()
    out = policy_scores("h2o", s, None, None, None, None)
    out.mul_(0)
    assert torch.equal(s, S)  # returned scores never alias the input


# --------------------------------------------------------------------------- #
# Alignment through eviction and decoding
# --------------------------------------------------------------------------- #
def _expected_scores(method, colsum, window, full, roles, layer):
    if method == "full":
        return None
    v_l1 = full.value_cache[layer][0].abs().sum(-1).mean(0)
    return policy_scores(method, colsum[layer], window[layer], v_l1, roles, SUPPRESS_DELIM_W, pool_kernel=5)


def _assert_aligned(rc, roles_by_pos, scores_by_layer, exact: bool):
    rc.check_alignment()
    for layer in range(len(rc)):
        k, v = rc[layer]
        kept = rc.kept_positions[layer]
        assert k.shape[-2] == v.shape[-2] == rc.get_seq_length(layer) == kept.numel()
        for t in (k, v):
            for head in range(t.shape[1]):
                enc = t[0, head, :, 0]
                if exact:
                    assert torch.equal(enc, kept.to(enc.dtype))
                else:  # 8-bit error on a range <= ~60 is < 0.5, so rounding recovers the position
                    assert torch.equal(enc.round().long(), kept)
        assert torch.equal(rc.role_ids[layer], roles_by_pos[kept])
        if scores_by_layer is None:
            assert rc.scores[layer] is None
        else:
            assert torch.equal(rc.scores[layer], scores_by_layer[layer][kept])


@pytest.mark.parametrize("quant", [None, Q8_SMALL], ids=["fp", "int8"])
@pytest.mark.parametrize("method", ["h2o", "snapkv", "vatp", "rc", "rc_snapkv", "full"])
def test_alignment_survives_eviction_and_appends(method, quant):
    n_layers, T = 3, 48
    full = _synthetic_cache(n_layers, T)
    colsum, window = _synthetic_attn(n_layers, T)
    roles = _roles(T)
    rc = RoleConditionalCache.from_prefill(
        full,
        method=method,
        budget=20,
        attn_colsum=colsum,
        attn_window=window,
        role_ids=roles,
        role_weights=SUPPRESS_DELIM_W,
        sink_tokens=4,
        recent_window=8,
        pool_kernel=5,
        quant=quant,
    )
    exact = quant is None
    expected_len = T if method == "full" else 20
    assert rc.get_seq_length() == expected_len and rc.true_length == T
    scores_full = (
        None
        if method == "full"
        else [_expected_scores(method, colsum, window, full, roles, l) for l in range(n_layers)]
    )
    _assert_aligned(rc, roles, scores_full, exact)

    # Decode appends: positions continue from true_length, roles default to VALUE
    # unless set_last_role() overrides them, scores append 0.
    roles_ext = roles.clone()
    g = torch.Generator().manual_seed(7)
    for step in range(7):
        pos = T + step
        for layer in range(n_layers):
            k = torch.randn(1, 2, 1, 8, generator=g)
            v = torch.rand(1, 2, 1, 8, generator=g) * 40
            k[..., 0] = pos
            v[..., 0] = pos
            k_out, v_out = rc.update(k, v, layer, {"cache_position": torch.tensor([pos])})
            assert k_out.shape[-2] == rc.get_seq_length(layer)
        role = DELIMITER if step % 3 == 0 else VALUE
        if role == DELIMITER:
            rc.set_last_role(DELIMITER)
        roles_ext = torch.cat([roles_ext, torch.tensor([role])])
        if scores_full is not None:
            scores_full = [torch.cat([s, torch.zeros(1)]) for s in scores_full]
        _assert_aligned(rc, roles_ext, scores_full, exact)
    assert rc.true_length == T + 7
    assert rc.get_seq_length() == expected_len + 7


def test_per_layer_independence_same_physical_length():
    n_layers, T = 4, 64
    full = _synthetic_cache(n_layers, T, seed=3)
    colsum, window = _synthetic_attn(n_layers, T, seed=4)
    rc = RoleConditionalCache.from_prefill(
        full, method="rc", budget=0.25, attn_colsum=colsum, attn_window=window,
        role_ids=_roles(T), role_weights=SUPPRESS_DELIM_W, sink_tokens=2, recent_window=4,
    )
    lengths = {rc.get_seq_length(l) for l in range(n_layers)}
    assert lengths == {16}
    kept = rc.kept_positions
    assert any(not torch.equal(kept[0], kept[l]) for l in range(1, n_layers))


def test_fixed_keep_positions_per_layer_must_have_equal_lengths():
    full = _synthetic_cache(2, 20)
    ok = [torch.tensor([0, 3, 19]), torch.tensor([1, 2, 19])]
    rc = RoleConditionalCache.from_prefill(full, method="fixed", keep_positions=ok)
    assert [p.tolist() for p in rc.kept_positions] == [[0, 3, 19], [1, 2, 19]]
    assert rc.role_ids == [None, None] and rc.scores == [None, None]
    with pytest.raises(ValueError, match="physical lengths"):
        RoleConditionalCache.from_prefill(
            full, method="fixed", keep_positions=[torch.tensor([0, 19]), torch.tensor([0, 5, 19])]
        )
    with pytest.raises(ValueError, match="keep_positions"):
        RoleConditionalCache.from_prefill(full, method="h2o", budget=5, keep_positions=ok[0])


def test_from_prefill_never_mutates_source():
    n_layers, T = 2, 40
    full = _synthetic_cache(n_layers, T)
    snapshot = copy.deepcopy(full)
    colsum, window = _synthetic_attn(n_layers, T)
    for method in CACHE_METHODS:
        for quant in (None, Q8_SMALL):
            kwargs = {"keep_positions": _fixed_keep(T)} if method == "fixed" else {}
            if method == "random":
                kwargs["rand_seed"] = 7
            rc = RoleConditionalCache.from_prefill(
                full, method=method, budget=24, attn_colsum=colsum, attn_window=window,
                role_ids=_roles(T), role_weights=SUPPRESS_DELIM_W, sink_tokens=4, recent_window=8,
                quant=quant, **kwargs,
            )
            if quant is None:
                for a, b in zip(rc.key_cache + rc.value_cache, full.key_cache + full.value_cache):
                    assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
                rc.value_cache[0].zero_()  # writes to the copy must not reach the source
            rc.update(torch.zeros(1, 2, 1, 8), torch.zeros(1, 2, 1, 8), 0)
            rc.set_last_role(KEY)
    assert full._seen_tokens == snapshot._seen_tokens
    for a, b in zip(full.key_cache + full.value_cache, snapshot.key_cache + snapshot.value_cache):
        assert torch.equal(a, b)


def test_check_alignment_detects_corruption():
    full = _synthetic_cache(2, 30)
    colsum, window = _synthetic_attn(2, 30)
    rc = RoleConditionalCache.from_prefill(
        full, method="rc", budget=16, attn_colsum=colsum, attn_window=window,
        role_ids=_roles(30), role_weights=UNIFORM_W, sink_tokens=2, recent_window=4,
    )
    bad = copy.deepcopy(rc)
    bad.role_ids[1] = bad.role_ids[1][:-1]  # a "partial reorder": roles lose a slot
    with pytest.raises(AssertionError, match="role_ids"):
        bad.check_alignment()
    bad = copy.deepcopy(rc)
    bad.kept_positions[0] = bad.kept_positions[0].flip(0)
    with pytest.raises(AssertionError, match="increasing"):
        bad.check_alignment()


# --------------------------------------------------------------------------- #
# The central claim
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("delim_first", [True, False])
def test_value_outlives_delimiter_at_equal_attention_and_norm(delim_first):
    # T=6: sinks {0,1}, recent {4,5}, one slot left for middle positions 2 vs 3.
    T, budget = 6, 5
    roles = torch.tensor([KEY, KEY, DELIMITER, VALUE, KEY, KEY])
    if not delim_first:
        roles[2], roles[3] = VALUE, DELIMITER
    value_pos = int((roles[2:4] == VALUE).nonzero()) + 2
    s, v = torch.ones(T), torch.ones(T)  # identical attention mass and value norm

    rc_keep = select_keep_positions(policy_scores("rc", s, None, v, roles, SUPPRESS_DELIM_W), budget, 2, 2)
    vatp_keep = select_keep_positions(policy_scores("vatp", s, None, v, None, None), budget, 2, 2)
    assert value_pos in rc_keep.tolist()
    # VATP cannot tell them apart: the tie-break (earlier position) decides, so
    # it keeps the delimiter or the value depending only on token order.
    assert vatp_keep.tolist() == [0, 1, 2, 4, 5]
    assert (int(roles[2]) == VALUE) == (not delim_first)

    # Same outcome through from_prefill with identical ||v||_1 per position.
    cache = DynamicCache()
    cache.update(torch.randn(1, 2, T, 4), torch.ones(1, 2, T, 4), 0)
    rc = RoleConditionalCache.from_prefill(
        cache, method="rc", budget=budget, attn_colsum=[s], attn_window=None, role_ids=roles,
        role_weights=SUPPRESS_DELIM_W, sink_tokens=2, recent_window=2,
    )
    assert value_pos in rc.kept_positions[0].tolist()
    assert int(rc.role_ids[0][2]) == VALUE


# --------------------------------------------------------------------------- #
# Numerical equivalence with a tiny eager Qwen2
# --------------------------------------------------------------------------- #
def test_decode_matches_masked_full_cache_fp():
    model = _tiny_model()
    rc, rows, keep = _decode_vs_masked_reference(model, quant=None)
    worst_bug = 0.0
    for l_ref, l_rc, l_bug in rows:
        torch.testing.assert_close(l_rc, l_ref, atol=1e-4, rtol=0)
        assert int(l_rc.argmax()) == int(l_ref.argmax())
        worst_bug = max(worst_bug, float((l_bug - l_ref).abs().max()))
    # Without explicit positions HF rotates the new query to the physical length
    # (20, not 40): logits move far beyond the tolerance above.
    assert worst_bug > 1e-2
    assert rc.true_length == 45 and rc.get_seq_length() == keep.numel() + 5
    assert rc.kept_positions[0][-5:].tolist() == [40, 41, 42, 43, 44]
    rc.check_alignment()


def test_decode_without_positions_warns():
    model = _tiny_model()
    out = _prefill(model, 40)
    rc = RoleConditionalCache.from_prefill(out.past_key_values, method="fixed", keep_positions=_fixed_keep(40))
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    with pytest.warns(RuntimeWarning, match="position"):
        _step(model, rc, token, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rc2 = RoleConditionalCache.from_prefill(
            out.past_key_values, method="fixed", keep_positions=_fixed_keep(40)
        )
        _step(model, rc2, token, 40)  # explicit true position: silent


def test_decode_matches_masked_full_cache_int8():
    model = _tiny_model()
    quant = {"key_bits": 8, "value_bits": 8, "group_size": 8, "residual_length": 8}
    rc, rows, keep = _decode_vs_masked_reference(model, quant=quant)
    assert rc.quantized_storage_tensors(), "survivors should actually be quantized"
    assert rc.key_cache[0].shape[-2] >= 5  # residual covers every decoded token
    for l_ref, l_rc, l_bug in rows:
        scale = float(l_ref.abs().max())
        err = float((l_rc - l_ref).abs().max())
        assert err <= 1e-2 * scale, (err, scale)
        # Quantization noise is far smaller than the RoPE-position bug.
        assert err < 0.1 * float((l_bug - l_ref).abs().max())
    assert rc.get_seq_length() == keep.numel() + 5
    rc.check_alignment()


@pytest.mark.parametrize("method", list(SCORING_METHODS) + ["full"])
def test_real_attention_policies_decode(method):
    """Smoke test: policies driven by real prefill attentions decode cleanly."""
    model = _tiny_model()
    T = 40
    out = _prefill(model, T, output_attentions=True)
    colsum = [a[0].mean(0).sum(0) for a in out.attentions]  # (T,) per layer
    window = [a[0, :, -8:, :].mean(0).sum(0) for a in out.attentions]
    roles = torch.randint(0, 3, (T,), generator=torch.Generator().manual_seed(5))
    rc = RoleConditionalCache.from_prefill(
        out.past_key_values, method=method, budget=0.5, attn_colsum=colsum, attn_window=window,
        role_ids=roles, role_weights=SUPPRESS_DELIM_W, sink_tokens=4, recent_window=8,
        exposure_normalize=method in ("h2o", "rc"),
        # `random` scores from a seed alone; every other method ignores this.
        rand_seed=11 if method == "random" else None,
    )
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    for s in range(3):
        logits = _step(model, rc, token, T + s)
        assert torch.isfinite(logits).all()
        rc.set_last_role(KEY)
        token = logits.argmax().view(1, 1)
    base = T if method == "full" else 20
    assert rc.get_seq_length() == base + 3 and rc.true_length == T + 3
    assert rc.role_ids[1][-3:].tolist() == [KEY, KEY, KEY]
    rc.check_alignment()


def test_fresh_cache_prefill_tracks_positions():
    model = _tiny_model()
    ids = torch.randint(0, 128, (1, 12), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        ref = model(ids, past_key_values=DynamicCache(), use_cache=True).logits
        rc = RoleConditionalCache()
        got = model(ids, past_key_values=rc, use_cache=True).logits
    torch.testing.assert_close(got, ref)
    assert rc.true_length == 12 and rc.kept_positions[1].tolist() == list(range(12))
    assert rc.role_ids[0].tolist() == [VALUE] * 12
    rc.check_alignment()


# --------------------------------------------------------------------------- #
# Memory accounting and guard rails
# --------------------------------------------------------------------------- #
def _fp16_cache(n_layers: int = 2, T: int = 256, H: int = 2, D: int = 64) -> DynamicCache:
    g = torch.Generator().manual_seed(11)
    cache = DynamicCache()
    for layer in range(n_layers):
        cache.update(
            torch.randn(1, H, T, D, generator=g).half(), torch.randn(1, H, T, D, generator=g).half(), layer
        )
    return cache


def test_int4_storage_below_fp_at_T256():
    full = _fp16_cache()
    q4 = {"key_bits": 4, "value_bits": 4, "group_size": 64, "residual_length": 32}
    fp = RoleConditionalCache.from_prefill(full, method="full")
    int4 = RoleConditionalCache.from_prefill(full, method="full", quant=q4)
    assert fp.storage_bytes() == 2 * 2 * 256 * 64 * 2 * 2  # layers*H*T*D*bytes*(K,V)
    assert int4.storage_bytes() < 0.5 * fp.storage_bytes()
    assert int4.get_seq_length() == fp.get_seq_length() == 256


def test_kv_cache_bytes_matches_storage_bytes_both_modes():
    full = _fp16_cache(T=200)
    assert kv_cache_bytes(full) == sum(t.numel() * t.element_size() for t in full.key_cache + full.value_cache)
    q4 = {"key_bits": 4, "value_bits": 4, "group_size": 32, "residual_length": 16}
    colsum, window = _synthetic_attn(2, 200)
    for quant in (None, q4, {**q4, "enabled": False}):
        rc = RoleConditionalCache.from_prefill(
            full, method="h2o", budget=120, attn_colsum=colsum, attn_window=window,
            sink_tokens=4, recent_window=16, quant=quant,
        )
        assert rc.is_quantized == (quant is q4)
        assert kv_cache_bytes(rc) == rc.storage_bytes()
        for _ in range(40):  # crosses several residual flushes in quant mode
            for layer in range(2):
                rc.update(torch.randn(1, 2, 1, 64).half(), torch.randn(1, 2, 1, 64).half(), layer)
            assert kv_cache_bytes(rc) == rc.storage_bytes()
        assert rc.get_seq_length() == 160 and rc[0][0].shape[-2] == 160
        assert len(rc.to_legacy_cache()) == 2 and len(list(iter(rc))) == 2
        rc.check_alignment()


def test_guard_rails():
    full = _synthetic_cache(2, 20)
    rc = RoleConditionalCache.from_prefill(full, method="full")
    for call in (lambda: rc.crop(5), lambda: rc.reorder_cache(torch.tensor([0])),
                 lambda: rc.batch_select_indices(torch.tensor([0]))):
        with pytest.raises(NotImplementedError):
            call()
    assert rc.get_max_cache_shape() is None
    with pytest.raises(KeyError):
        rc[2]
    with pytest.raises(ValueError, match="sink_tokens"):
        RoleConditionalCache.from_prefill(
            full, method="h2o", budget=5, attn_colsum=_synthetic_attn(2, 20)[0], recent_window=8
        )
    batched = DynamicCache()
    batched.update(torch.randn(2, 2, 10, 4), torch.randn(2, 2, 10, 4), 0)
    with pytest.raises(ValueError, match="batch"):
        RoleConditionalCache.from_prefill(batched, method="full")
    with pytest.raises(ValueError, match="role_id"):
        rc.set_last_role(3)


# --------------------------------------------------------------------------- #
# rc_quota: the base paper's per-role budget quotas
# --------------------------------------------------------------------------- #
from src.cache.role_conditional_cache import quota_keep_positions  # noqa: E402


def _quota_setup(T=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(T, generator=g), torch.randint(0, 3, (T,), generator=g)


def _role_counts(keep, roles, lo, hi):
    mid = keep[(keep >= lo) & (keep < hi)]
    return [int((roles[mid] == r).sum()) for r in range(3)]


def test_quota_counts_follow_shares_exactly():
    scores, roles = _quota_setup()
    keep = quota_keep_positions(scores, roles, budget=30, quotas={"delimiter": 0.25, "key": 0.0, "value": 0.75},
                                sink_tokens=2, recent_window=8)
    assert keep.numel() == 30 and bool((keep[1:] > keep[:-1]).all())
    assert set(range(2)) | set(range(52, 60)) <= set(keep.tolist())
    d, key, v = _role_counts(keep, roles, 2, 52)
    assert key == 0  # zero quota, no spill
    assert (d, v) == (5, 15)  # k=20 split 0.25/0.75


def test_quota_ranks_only_within_a_role():
    T = 20
    roles = torch.tensor([KEY] * 10 + [VALUE] * 10)
    scores = torch.cat([torch.full((10,), 100.0), torch.arange(10, dtype=torch.float32)])
    keep = quota_keep_positions(scores, roles, budget=4, quotas={"delimiter": 0, "key": 0.5, "value": 0.5},
                                sink_tokens=0, recent_window=0)
    # A multiplier policy would take all four from the huge key scores; quotas force 2 + 2.
    assert keep.tolist() == [0, 1, 18, 19]


def test_quota_slack_redistributes_to_positive_roles_only():
    roles = torch.tensor([DELIMITER] * 2 + [VALUE] * 30 + [KEY] * 30)
    scores = torch.rand(62, generator=torch.Generator().manual_seed(3))
    keep = quota_keep_positions(scores, roles, budget=20, quotas={"delimiter": 0.5, "key": 0.0, "value": 0.5},
                                sink_tokens=0, recent_window=0)
    d, key, v = _role_counts(keep, roles, 0, 62)
    assert (d, key, v) == (2, 0, 18)  # delimiter saturates at 2; its slack goes to value, not key
    spilled = quota_keep_positions(scores, roles, budget=40, quotas={"delimiter": 0.5, "key": 0.0, "value": 0.5},
                                   sink_tokens=0, recent_window=0, spill_to_zero_weight=True)
    assert spilled.numel() == 40 and _role_counts(spilled, roles, 0, 62) == [2, 8, 30]
    unspilled = quota_keep_positions(scores, roles, budget=40, quotas={"delimiter": 0.5, "key": 0.0, "value": 0.5},
                                     sink_tokens=0, recent_window=0)
    assert unspilled.numel() == 32  # faithful default leaves budget unused, like the paper's No-KEY


def test_quota_is_layer_invariant_in_counts():
    _, roles = _quota_setup(T=80, seed=1)
    q = {"delimiter": 0.25, "key": 0.02, "value": 0.73}
    sizes = set()
    for seed in range(5):
        scores = torch.rand(80, generator=torch.Generator().manual_seed(100 + seed))
        keep = quota_keep_positions(scores, roles, 37, q, sink_tokens=4, recent_window=10)
        sizes.add((keep.numel(), tuple(_role_counts(keep, roles, 4, 70))))
    assert len(sizes) == 1, sizes  # different scores, identical per-role counts -> equal layer lengths


def test_quota_guard_rails():
    scores, roles = _quota_setup(T=20)
    with pytest.raises(ValueError, match="force-kept"):
        quota_keep_positions(scores, roles, 5, {"value": 1.0}, sink_tokens=4, recent_window=8)
    with pytest.raises(ValueError, match="unknown quota"):
        quota_keep_positions(scores, roles, 15, {"prose": 1.0})
    with pytest.raises(ValueError, match="positive quota"):
        quota_keep_positions(scores, roles, 15, {"delimiter": 0, "key": 0, "value": 0}, 2, 2)
    assert quota_keep_positions(scores, roles, 50, {"value": 1.0}).tolist() == list(range(20))


def test_rc_quota_from_prefill_decodes_with_equal_layer_lengths():
    model = _tiny_model()
    T = 40
    out = _prefill(model, T, output_attentions=True)
    window = [a[0, :, -8:, :].mean(0).sum(0) for a in out.attentions]
    roles = torch.randint(0, 3, (T,), generator=torch.Generator().manual_seed(9))
    rc = RoleConditionalCache.from_prefill(
        out.past_key_values, method="rc_quota", budget=0.5, attn_window=window, role_ids=roles,
        role_weights={"delimiter": 0.25, "key": 0.02, "value": 0.73}, sink_tokens=4, recent_window=8,
    )
    lengths = {rc.get_seq_length(l) for l in range(len(rc))}
    assert lengths == {20}
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    assert torch.isfinite(_step(model, rc, token, T)).all()
    rc.check_alignment()


# --------------------------------------------------------------------------- #
# Mixed precision by role (quant exact_roles)
# --------------------------------------------------------------------------- #
def test_exact_roles_keep_that_role_unquantized():
    """Delimiter tokens survive INT2 bit-exact; other roles do not."""
    T = 96
    full = _synthetic_cache(n_layers=2, T=T)
    roles = _roles(T)  # 0,1,2 repeating
    q2 = {"key_bits": 2, "value_bits": 2, "group_size": 8, "residual_length": 8,
          "exact_roles": ["delimiter"]}
    rc = RoleConditionalCache.from_prefill(full, method="full", quant=q2, role_ids=roles)
    k_got, v_got = rc[0]
    k_ref, v_ref = full[0]
    span = torch.arange(T - 8)  # the residual is exact for every role
    delim = span[(roles[:T - 8] == DELIMITER)]
    other = span[(roles[:T - 8] != DELIMITER)]
    assert torch.equal(k_got[..., delim, :], k_ref[..., delim, :])
    assert torch.equal(v_got[..., delim, :], v_ref[..., delim, :])
    assert (k_got[..., other, :] - k_ref[..., other, :]).abs().max() > 1e-3
    assert rc.get_seq_length() == T
    rc.check_alignment()


def test_exact_roles_cost_memory_but_stay_below_fp():
    T = 128
    full = _synthetic_cache(n_layers=2, T=T)
    roles = _roles(T)
    base = {"key_bits": 4, "value_bits": 4, "group_size": 16, "residual_length": 8}
    plain = RoleConditionalCache.from_prefill(full, method="full", quant=base, role_ids=roles)
    mixed = RoleConditionalCache.from_prefill(
        full, method="full", quant={**base, "exact_roles": ["delimiter"]}, role_ids=roles
    )
    fp = RoleConditionalCache.from_prefill(full, method="full")
    assert plain.storage_bytes() < mixed.storage_bytes() < fp.storage_bytes()
    assert kv_cache_bytes(mixed) == mixed.storage_bytes()


def test_unknown_exact_role_rejected():
    full = _synthetic_cache(n_layers=1, T=32)
    with pytest.raises(ValueError, match="exact_roles"):
        RoleConditionalCache.from_prefill(
            full, method="full", role_ids=_roles(32),
            quant={"key_bits": 4, "value_bits": 4, "group_size": 8, "residual_length": 4,
                   "exact_roles": ["punctuation"]},
        )
