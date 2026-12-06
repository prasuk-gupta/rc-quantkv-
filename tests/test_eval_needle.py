"""Tests for the needle-retrieval harness (src/eval/needle.py).

A tiny random Qwen2 cannot answer anything, so these test mechanics, not
accuracy. The load-bearing one is the last-prompt-token rule: with nothing
evicted, the harness's compressed path must reproduce plain ``model(input_ids)``
logits exactly -- otherwise every arm comparison measures the harness, not the
compression.
"""

from __future__ import annotations

import json
import random

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.eval.needle import (
    EvalConfig,
    build_prompt,
    compress,
    decode_step,
    effective_budget,
    evaluate_sample,
    load_eval_config,
    load_policy_variants,
    make_samples,
    parse_arm,
    parse_quant,
    prefill,
    run_eval,
)
from src.probe.dataset_generator import DELIMITER, KEY, VALUE
from src.probe.formats import generate_document
from src.utils.logger import ResultsWriter

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID, use_fast=True, local_files_only=True)
    except Exception as e:  # pragma: no cover - environment without the cached tokenizer
        pytest.skip(f"cached tokenizer unavailable: {e}")


@pytest.fixture(scope="module")
def model(tok):
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        attn_implementation="eager", tie_word_embeddings=True, initializer_range=0.05,
    )
    return Qwen2ForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def variants():
    return load_policy_variants()


def _doc(fmt="json", seed=3, n_records=4):
    return generate_document(fmt, random.Random(seed), n_records=n_records, n_fields=3, needle=True)


def _cfg(**kw):
    base = dict(sink_tokens=4, recent_window=8, snapkv_window=8, group_size=8, residual_length=8,
                extra_new_tokens=2)
    base.update(kw)
    return EvalConfig(**base)


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["json", "csv", "xml", "yaml", "markdown_table"])
@pytest.mark.parametrize("chat", [True, False])
def test_build_prompt_spans_and_roles(tok, fmt, chat):
    sample = _doc(fmt)
    b = build_prompt(tok, sample, use_chat_template=chat)
    T = b.input_ids.shape[1]
    assert b.role_ids.shape == (T,) and b.n_tokens == T
    assert sample.rt.text in b.text and sample.needle["question"] in b.text
    d0, d1 = b.doc_token_span
    assert 0 < d0 < d1 == b.suffix_start < T
    # Prefix and suffix are content, never scaffold.
    assert (b.role_ids[:d0] == VALUE).all() and (b.role_ids[b.suffix_start:] == VALUE).all()
    doc_roles = set(b.role_ids[d0:d1].tolist())
    assert {DELIMITER, VALUE} <= doc_roles
    if fmt != "markdown_table":
        assert KEY in doc_roles
    answer_text = tok.decode(b.input_ids[0, b.answer_token_positions].tolist())
    assert sample.needle["answer"] in answer_text.replace(" ", "") or sample.needle["answer"] in answer_text
    assert b.used_chat_template == chat
    assert 0.0 < b.delimiter_token_fraction < 1.0


def test_make_samples_is_deterministic_and_near_target(tok):
    a = make_samples(tok, ["json", "csv"], n_per_format=2, target_tokens=300, seed=7)
    b = make_samples(tok, ["json", "csv"], n_per_format=2, target_tokens=300, seed=7)
    assert [x.text for x in a] == [x.text for x in b]
    assert [x.format for x in a] == ["json", "csv", "json", "csv"]  # interleaved
    for x in a:
        assert 250 <= x.n_tokens <= 420, x.n_tokens
    # Adding a format must not change another format's documents.
    c = make_samples(tok, ["csv"], n_per_format=2, target_tokens=300, seed=7)
    assert [x.text for x in c] == [x.text for x in a if x.format == "csv"]


# --------------------------------------------------------------------------- #
# Arm and quant grammar
# --------------------------------------------------------------------------- #
def test_parse_arm_grammar(variants):
    assert parse_arm("full", variants).method == "full"
    a = parse_arm("rc_snapkv:suppress_key+en", variants)
    assert a.method == "rc_snapkv" and a.variant == "suppress_key" and a.exposure_normalize
    assert a.role_weights == variants["suppress_key"]
    assert parse_arm("vatp+en", variants).role_weights is None
    for bad in ["rc", "h2o:suppress_key", "nope", "rc:nope", "full+en", "fixed", "h2o+xx"]:
        with pytest.raises(ValueError):
            parse_arm(bad, variants)


def test_parse_quant():
    assert parse_quant("fp") is None
    assert parse_quant("int4", 32, 16) == {"key_bits": 4, "value_bits": 4, "group_size": 32, "residual_length": 16}
    with pytest.raises(ValueError):
        parse_quant("int3")


def test_effective_budget_clamps_to_forced_floor():
    assert effective_budget(0.5, 100, 4, 8) == (50, False)
    tokens, clamped = effective_budget(0.05, 100, 4, 40)
    assert tokens == 44 and clamped


def test_eval_config_profiles_and_unknown_keys(tmp_path):
    cfg = load_eval_config("configs/eval_benchmarks.yaml", profile="cpu_sanity")
    assert cfg.formats == ["json"] and cfg.budgets == [0.2]
    cfg = load_eval_config("configs/eval_benchmarks.yaml", profile="cpu_pilot", overrides={"n_per_format": 1})
    assert cfg.n_per_format == 1 and "int4" in cfg.quants
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: x\nbudgts: [0.1]\n")
    with pytest.raises(ValueError, match="budgts"):
        load_eval_config(bad)


# --------------------------------------------------------------------------- #
# The last-prompt-token rule
# --------------------------------------------------------------------------- #
@torch.no_grad()
def test_full_arm_reproduces_plain_inference(tok, model, variants):
    b = build_prompt(tok, _doc("json", n_records=3))
    cfg = _cfg()
    state = prefill(model, b, cfg)
    assert state.n_cached == b.n_tokens - 1
    cache, info = compress(state, b, parse_arm("full", variants), 1.0, None, cfg)
    got = decode_step(model, cache, int(b.input_ids[0, -1]))
    ref = model(b.input_ids).logits[0, -1].float()
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=0)
    assert cache.true_length == b.n_tokens


@torch.no_grad()
def test_eviction_changes_first_token_logits(tok, model, variants):
    """If evicting changed nothing, the rule would not be doing its job."""
    b = build_prompt(tok, _doc("json", n_records=4))
    cfg = _cfg()
    state = prefill(model, b, cfg)
    last = int(b.input_ids[0, -1])
    full, _ = compress(state, b, parse_arm("full", variants), 1.0, None, cfg)
    small, info = compress(state, b, parse_arm("h2o", variants), 0.2, None, cfg)
    assert small.get_seq_length() < full.get_seq_length()
    assert float((decode_step(model, small, last) - decode_step(model, full, last)).abs().max()) > 1e-3
    # The question and generation prompt are always kept.
    kept = set(small.kept_positions[0].tolist())
    assert set(range(b.suffix_start, state.n_cached)) <= kept


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
def test_evaluate_sample_rows(tok, model, variants):
    b = build_prompt(tok, _doc("json", n_records=4))
    b.sample_id = "json-test-0"
    cfg = _cfg()
    arms = ["full", "h2o", "vatp+en", "rc:suppress_key", "rc_snapkv:suppress_key"]
    rows = evaluate_sample(model, tok, b, arms, budgets=[0.3, 0.6], quants=["fp", "int8"], cfg=cfg)
    # full once per quant; 4 scored arms x 2 budgets per quant
    assert len(rows) == 2 * (1 + 4 * 2)
    json.dumps(rows)  # serializable
    by = {(r["arm"], r["budget"], r["quant"]): r for r in rows}
    full = by[("full", 1.0, "fp")]
    assert full["needle_retention_mean"] == 1.0 and full["compression_ratio"] == pytest.approx(1.0)
    assert full["role_retention"] == {"delimiter": 1.0, "key": 1.0, "value": 1.0}
    assert by[("h2o", 0.3, "fp")]["kv_bytes"] < by[("h2o", 0.6, "fp")]["kv_bytes"] < full["kv_bytes"]
    assert by[("full", 1.0, "int8")]["kv_bytes"] < full["kv_bytes"]
    for r in rows:
        assert torch.isfinite(torch.tensor(r["answer_nll"]))
        assert 0.0 <= r["needle_retention_min"] <= r["needle_retention_mean"] <= 1.0
        for v in r["role_retention"].values():
            assert v is None or 0.0 <= v <= 1.0
        assert r["em"] in (0.0, 1.0) and r["contains"] in (0.0, 1.0)


def test_small_budget_can_evict_the_answer(tok, model, variants):
    """needle_retention must be able to go below 1, or it measures nothing."""
    cfg = _cfg(recent_window=4)
    worst = 1.0
    for seed in range(6):
        b = build_prompt(tok, _doc("json", seed=seed, n_records=6))
        b.sample_id = f"s{seed}"
        rows = evaluate_sample(model, tok, b, ["h2o"], budgets=[0.1], quants=["fp"], cfg=cfg)
        worst = min(worst, rows[0]["needle_retention_mean"])
    assert worst < 1.0


def test_run_eval_resumes(tok, model, tmp_path):
    cfg = _cfg(formats=["csv"], n_per_format=1, target_tokens=200, arms=["full", "h2o"], budgets=[0.4],
               quants=["fp"])
    out = tmp_path / "rows.jsonl"
    first = run_eval(cfg, model, tok, writer=ResultsWriter(str(out)))
    assert len(first) == 2 and len(ResultsWriter.read(str(out))) == 2
    again = run_eval(cfg, model, tok, writer=ResultsWriter(str(out)))
    assert again == [] and len(ResultsWriter.read(str(out))) == 2


def test_cli_help():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "scripts/run_eval_synthetic.py", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--profile" in r.stdout


def test_rc_quota_arm_uses_its_own_variant_namespace(variants):
    from src.eval.needle import load_quota_variants

    quotas = load_quota_variants()
    a = parse_arm("rc_quota:paper_alpha_key_002+en", variants, quotas)
    assert a.method == "rc_quota" and a.exposure_normalize
    assert a.role_weights == {"delimiter": 0.25, "key": 0.02, "value": 0.75}
    with pytest.raises(ValueError, match="unknown variant"):
        parse_arm("rc_quota:suppress_key", variants, quotas)  # a multiplier variant is not a quota
    with pytest.raises(ValueError, match="unknown variant"):
        parse_arm("rc:paper_no_key", variants, quotas)


def test_rc_quota_arm_evaluates(tok, model):
    b = build_prompt(tok, _doc("json", n_records=4))
    b.sample_id = "json-quota-0"
    rows = evaluate_sample(model, tok, b, ["rc_quota:paper_no_key", "rc_quota:paper_alpha_key_002"],
                           budgets=[0.5], quants=["fp"], cfg=_cfg())
    by = {r["arm"]: r for r in rows}
    assert set(by) == {"rc_quota:paper_no_key", "rc_quota:paper_alpha_key_002"}
    # alpha_KEY = 0 keeps no document keys outside the forced sink/recent regions.
    assert by["rc_quota:paper_no_key"]["role_retention"]["key"] < by["rc_quota:paper_alpha_key_002"]["role_retention"]["key"] + 1e-9


# --------------------------------------------------------------------------- #
# Sliding-window models (Phi-3) must not silently produce nonsense
# --------------------------------------------------------------------------- #
def _tiny_phi3(tok, sliding):
    from transformers import Phi3Config, Phi3ForCausalLM

    torch.manual_seed(0)
    cfg = Phi3Config(
        vocab_size=len(tok), pad_token_id=0, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=4096, attn_implementation="eager", sliding_window=sliding,
        initializer_range=0.05,
    )
    return Phi3ForCausalLM(cfg).eval()


def test_sliding_window_model_is_refused_not_silently_wrong(tok):
    """HF masks every column of a compressed cache once the true position passes the
    window, so the run must fail loudly rather than return uniform-attention noise."""
    from src.eval.needle import disable_sliding_window, sliding_window_limit

    b = build_prompt(tok, _doc("json", n_records=4))
    model = _tiny_phi3(tok, sliding=32)          # far below the prompt length
    assert sliding_window_limit(model) == 32
    with pytest.raises(ValueError, match="sliding-window"):
        evaluate_sample(model, tok, b, ["full", "h2o"], budgets=[0.3], quants=["fp"], cfg=_cfg())

    # Disabling it makes the run legal again, and says what it was.
    assert disable_sliding_window(model) == 32
    assert sliding_window_limit(model) is None
    rows = evaluate_sample(model, tok, b, ["full", "h2o"], budgets=[0.3], quants=["fp"], cfg=_cfg())
    assert len(rows) == 2 and all(r["sliding_window"] is None for r in rows)


def test_prompt_below_the_window_is_allowed_and_recorded(tok):
    b = build_prompt(tok, _doc("json", n_records=4))
    model = _tiny_phi3(tok, sliding=4096)        # comfortably above the prompt
    rows = evaluate_sample(model, tok, b, ["full", "h2o"], budgets=[0.3], quants=["fp"], cfg=_cfg())
    assert all(r["sliding_window"] == 4096 for r in rows)


@torch.no_grad()
def test_windowed_model_masks_everything_when_it_should_have_been_refused(tok):
    """Documents the failure the guard exists to prevent (bypassing the guard)."""
    from src.cache.role_conditional_cache import RoleConditionalCache

    b = build_prompt(tok, _doc("json", n_records=4))
    model = _tiny_phi3(tok, sliding=32)
    cfg = _cfg()
    state = prefill(model, b, cfg)
    small, _ = compress(state, b, parse_arm("h2o", load_policy_variants()), 0.3, None, cfg)
    logits = decode_step(model, small, int(b.input_ids[0, -1]))
    built = model.model._update_causal_mask(
        None, torch.zeros(1, 1, model.config.hidden_size), torch.tensor([small.true_length]), small, False
    )
    min_dtype = torch.finfo(built.dtype).min
    assert bool((built <= min_dtype / 2).all()), "expected every column to be masked"
    assert torch.isfinite(logits).all()  # no crash: it just quietly attends to nothing


# --------------------------------------------------------------------------- #
# Item 5: the queried record's id span (token-specific form of hypothesis (b))
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["json", "csv", "xml", "yaml", "markdown_table", "logfmt"])
def test_id_span_is_located_in_record_formats(tok, fmt):
    sample = _doc(fmt, n_records=4)
    b = build_prompt(tok, sample)
    rid = str(sample.needle["record_id"])
    assert b.id_token_positions is not None, f"{fmt}: no id span located"
    pos = b.id_token_positions.tolist()
    assert pos == sorted(pos) and len(set(pos)) == len(pos), "id positions must be sorted and unique"
    # the span must lie inside the document, never in the protected suffix
    d0, d1 = b.doc_token_span
    assert d0 <= pos[0] and pos[-1] < d1 <= b.suffix_start
    # and it must actually cover the id text
    decoded = tok.decode(b.input_ids[0, pos[0]: pos[-1] + 1])
    assert rid in decoded, f"{fmt}: decoded id span {decoded!r} does not contain {rid!r}"


def test_id_span_is_none_when_the_format_has_no_record_id(tok):
    """json_nested has no record_id; that is legitimate, not an error."""
    sample = _doc("json_nested", n_records=4)
    assert sample.needle.get("record_id") is None
    b = build_prompt(tok, sample)
    assert b.id_token_positions is None


@torch.no_grad()
def test_id_metrics_are_one_on_an_uncompressed_cache(tok, model, variants):
    from src.eval.needle import retention_metrics

    b = build_prompt(tok, _doc("json", n_records=4))
    cfg = _cfg()
    state = prefill(model, b, cfg)
    cache, _ = compress(state, b, parse_arm("full", variants), 1.0, None, cfg)
    m = retention_metrics(cache, b, state.n_cached)
    assert m["id_retention_mean"] == pytest.approx(1.0)
    assert m["id_retention_min"] == pytest.approx(1.0)
    assert m["id_answer_joint"] == pytest.approx(1.0)
    assert m["id_tokens"] == b.id_token_positions.numel()
    assert m["id_answer_distance"] >= 0


@torch.no_grad()
def test_id_metrics_are_none_without_a_record_id(tok, model, variants):
    from src.eval.needle import retention_metrics

    b = build_prompt(tok, _doc("json_nested", n_records=4))
    cfg = _cfg()
    state = prefill(model, b, cfg)
    cache, _ = compress(state, b, parse_arm("full", variants), 1.0, None, cfg)
    m = retention_metrics(cache, b, state.n_cached)
    for k in ("id_retention_mean", "id_retention_min", "id_answer_joint",
              "id_tokens", "id_answer_distance"):
        assert m[k] is None, f"{k} should be None without a record id"


@torch.no_grad()
def test_id_answer_joint_is_all_or_nothing_and_bounded(tok, model, variants):
    """joint counts heads keeping EVERY id token AND every answer token, so it can
    never exceed the mean id retention, and it is a fraction of heads."""
    from src.eval.needle import retention_metrics

    b = build_prompt(tok, _doc("json", n_records=6))
    cfg = _cfg()
    state = prefill(model, b, cfg)
    for budget in (0.2, 0.5):
        cache, _ = compress(state, b, parse_arm("snapkv", variants), budget, None, cfg)
        m = retention_metrics(cache, b, state.n_cached)
        assert 0.0 <= m["id_answer_joint"] <= 1.0
        assert m["id_answer_joint"] <= m["id_retention_mean"] + 1e-9
        assert m["id_retention_min"] <= m["id_retention_mean"] + 1e-9
        assert 0.0 <= m["id_retention_mean"] <= 1.0


# --------------------------------------------------------------------------- #
# Item 4: window score_mode wiring
# --------------------------------------------------------------------------- #
@torch.no_grad()
def test_window_score_mode_matches_full_through_prefill(tok, model, variants):
    """score_mode='window' reaches prefill and reproduces the full path's decisions.

    This is the WIRING check, distinct from tests/test_window_scorer.py which
    tests the recompute in isolation. Both arms run under eager here, so the
    model internals are identical and any difference is the plumbing.
    """
    b = build_prompt(tok, _doc("json", n_records=4))
    full_state = prefill(model, b, _cfg())
    win_state = prefill(model, b, _cfg(score_mode="window"))

    assert full_state.attn_colsum is not None
    assert win_state.attn_colsum is None, "window mode must not fabricate attn_colsum"
    assert len(win_state.attn_window) == len(full_state.attn_window)
    for i, (a, c) in enumerate(zip(full_state.attn_window, win_state.attn_window)):
        assert torch.allclose(a, c, atol=1e-5, rtol=1e-5), f"layer {i} window scores differ"

    for arm_name in ("snapkv", "rc_snapkv:suppress_key", "rc_quota:paper_no_key"):
        arm = parse_arm(arm_name, variants)
        a, _ = compress(full_state, b, arm, 0.3, None, _cfg())
        c, _ = compress(win_state, b, arm, 0.3, None, _cfg(score_mode="window"))
        assert a.kept_positions[0].tolist() == c.kept_positions[0].tolist(), (
            f"{arm_name}: window mode kept a different set"
        )


@torch.no_grad()
def test_window_score_mode_refuses_colsum_arms(tok, model, variants):
    """An arm needing attn_colsum must fail loudly, not score against nothing."""
    b = build_prompt(tok, _doc("json", n_records=3))
    state = prefill(model, b, _cfg(score_mode="window"))
    with pytest.raises((ValueError, TypeError, AttributeError)):
        compress(state, b, parse_arm("h2o", variants), 0.3, None, _cfg(score_mode="window"))
