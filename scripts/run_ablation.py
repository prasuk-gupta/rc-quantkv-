"""Named ablation sweeps -- one focused question each, instead of a cross product.

The full grid (8 formats x 25 prompts x 9 arms x 5 budgets x 3 precisions) is
about 24,600 evaluations, which is hours of GPU time spent mostly on cells no
claim depends on. Each sweep below varies only what its question needs and
pins everything else, which costs roughly a seventh of that.

All sweeps append to ONE results file and skip rows already present, so cells
shared between sweeps are computed once, and an interrupted run resumes by
re-running the same command.

    python scripts/run_ablation.py --profile t4_phi3 --sweep all --dry-run
    python scripts/run_ablation.py --profile t4_phi3 --sweep core,quant
    python scripts/run_ablation.py --profile kaggle_llama8b --sweep all --device-map balanced
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.needle import (  # noqa: E402
    SUMMARY_COLUMNS,
    EvalConfig,
    format_table,
    load_eval_config,
    load_policy_variants,
    load_quota_variants,
    parse_arm,
    run_eval,
    summarize_rows,
)
from src.utils.logger import ResultsWriter, get_logger  # noqa: E402

LOG = get_logger("run_ablation")

QUOTA = "rc_quota:paper_no_key"
QUOTA_K = "rc_quota:paper_alpha_key_002"
RC_MULT = "rc_snapkv:suppress_key"

# Each sweep overrides only the fields its question needs.
SWEEPS: dict[str, dict] = {
    # Which eviction rule keeps the answer, across the budget range? The headline.
    "core": {
        "question": "Which policy preserves the answer across budgets (full precision)?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "h2o", "snapkv", "vatp", "rc:suppress_key", RC_MULT, QUOTA, QUOTA_K],
        "budgets": [0.05, 0.1, 0.2, 0.3, 0.5], "quants": ["fp"],
    },
    # The project's contribution: does the role-aware gain survive low-bit storage?
    "quant": {
        "question": "Does the role-conditional gain survive INT4 and INT2 KV quantization?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "vatp", RC_MULT, QUOTA],
        "budgets": [0.1, 0.3], "quants": ["fp", "int4", "int2"],
    },
    # Does the effect track delimiter density? Needs breadth of format, not of budget.
    "formats": {
        "question": "Does the gain track delimiter density across all eight formats?",
        "formats": ["json", "json_compact", "xml", "yaml", "csv", "markdown_table", "html_table", "logfmt"],
        "n_per_format": 15,
        "arms": ["full", "h2o", "snapkv", "vatp", QUOTA],
        "budgets": [0.2], "quants": ["fp"],
    },
    # How much of the gain survives when roles come from the probe, not ground truth?
    "probe": {
        "question": "Does the learned probe recover the oracle-label gain?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": [RC_MULT, QUOTA], "budgets": [0.1, 0.2], "quants": ["fp"],
        "role_source": "probe",
    },
    # KVSink-style: does protecting one role's PRECISION (not its survival) help?
    # Same eviction decision and same budget in every cell, so only precision differs.
    "mixed": {
        "question": "Does keeping delimiters at full precision recover low-bit losses?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", QUOTA],
        "budgets": [0.2],
        "quants": ["fp", "int4", "int4+delim", "int2", "int2+delim"],
    },
    # Exposure normalization as a policy (not just a measurement control).
    "exposure": {
        "question": "Does exposure normalization help as an eviction policy?",
        "formats": ["json", "xml"], "n_per_format": 15,
        "arms": ["h2o", "h2o+en", "vatp", "vatp+en", QUOTA, QUOTA + "+en"],
        "budgets": [0.1, 0.2], "quants": ["fp"],
    },
    # --- Review 2 items ------------------------------------------------- #
    # Item 9: random eviction as a quantitative floor. Same sinks, same
    # recent window, same retained count as every other arm -- only the
    # middle-token choice is random, which is what makes it a fair floor.
    "random": {
        "question": "How much of each policy's gain is the policy, and how much is just keeping k tokens?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "random", "snapkv", RC_MULT, QUOTA],
        "budgets": [0.05, 0.1, 0.2, 0.3, 0.5], "quants": ["fp"],
    },
    # Item 8: is the method robust to the quota, or tuned to one setting?
    # value_075 is the published config and acts as the sweep's own control:
    # if it does not reproduce the published number, discard the sweep.
    # His item 1 ("MOST IMPORTANT") + item 3, together. The banked Qwen-7B rows
    # fail his wording twice: r2_qwen7b_T1800 is fp-only at n=50/cell, and the
    # fp16-vs-INT4 three-way exists only at T=4096 at n=100. He asked for
    # "SnapKV vs Role Multipliers vs Role Quotas at 20% and 30% budgets with
    # fp16 and INT4"; n_per_format 100 over two formats gives n=200 per cell,
    # which also clears his item-3 floor on the second model. MULT is
    # rc_snapkv:suppress_key -- "RC-Mult-Oracle" in make_paper_tables.js --
    # so this is the same controlled contrast the Phi-3 headline uses.
    "model2_main": {
        "question": "Item 1+3: SnapKV vs multipliers vs quotas on Qwen2.5-7B, 20/30%, fp16 and INT4, n=200",
        "formats": ["json", "xml"], "n_per_format": 100,
        "arms": ["full", "snapkv", "rc_snapkv:suppress_key", QUOTA],
        "budgets": [0.2, 0.3], "quants": ["fp", "int4"],
        # 4096, not the profile's 3000 and not 1800: it makes this run serve
        # item 4 as well, and it matches the banked r2_qwen7b_T4096 grid so the
        # n=100 rows there and the n=200 rows here are the same configuration.
        "target_tokens": 4096,
    },
    # Mandal 2026 (arXiv:2607.13205), our antecedent, reports a combined-vs-SnapKV
    # margin of +0.00 on Qwen2.5-7B at B=5%, and marks the over-baseline lever
    # absent on Qwen entirely (their Table 5, C9). We measure +0.220 at B=0.2
    # (p=1.0e-09). Before claiming we contradict them we have to rule out the
    # obvious confound: they report a low-budget regime and we do not. Our own
    # Phi-3 id sweep had a floor null at B=0.1, so this is a live risk.
    # Same 200 prompts, same arms, same precisions as model2_main -- only the
    # budgets change, so the two files stack into one budget curve.
    # Replication seeds for the Qwen budget curve. Every sweep in this project
    # used seed 1234, so every p-value we report -- including the 21-0 quota-vs-
    # SnapKV result at B=0.05 -- is conditional on one prompt draw. These two
    # sweeps re-draw the prompts and repeat the whole curve, taking n=200 -> n=600
    # per cell. `seed` is an EvalConfig field and sweep_config() setattr's every
    # spec key onto the config, so no plumbing change is needed. sample_id embeds
    # the seed (json-t4096-s777-0), so new rows cannot collide with banked ones
    # and all three seeds can share one results file.
    # Budgets are the union of model2_main and model2_lowbudget so one sweep per
    # seed reproduces the entire curve.
    "model2_seed777": {
        "question": "Seed replication 1/2: whole Qwen budget curve at seed 777 (n=200 -> 600)",
        "formats": ["json", "xml"], "n_per_format": 100,
        "arms": ["full", "snapkv", "rc_snapkv:suppress_key", QUOTA],
        "budgets": [0.05, 0.1, 0.2, 0.3], "quants": ["fp", "int4"],
        "target_tokens": 4096,
        "seed": 777,
    },
    "model2_seed999": {
        "question": "Seed replication 2/2: whole Qwen budget curve at seed 999 (n=200 -> 600)",
        "formats": ["json", "xml"], "n_per_format": 100,
        "arms": ["full", "snapkv", "rc_snapkv:suppress_key", QUOTA],
        "budgets": [0.05, 0.1, 0.2, 0.3], "quants": ["fp", "int4"],
        "target_tokens": 4096,
        "seed": 999,
    },
    "model2_lowbudget": {
        "question": "Does the Qwen quota-over-SnapKV gain survive at B=0.05/0.10? (reconcile vs Mandal 2026)",
        "formats": ["json", "xml"], "n_per_format": 100,
        "arms": ["full", "snapkv", "rc_snapkv:suppress_key", QUOTA],
        "budgets": [0.05, 0.1], "quants": ["fp", "int4"],
        "target_tokens": 4096,
    },
    "quota_sweep": {
        "question": "Does the gain depend on the particular VALUE quota, or hold across it?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "snapkv"] + [f"rc_quota:value_{v}" for v in
                                      ("050", "060", "070", "075", "080", "090")],
        "budgets": [0.2, 0.3], "quants": ["fp"],
    },
    # Item 10: the published INT4 evidence covers json and xml only, while the
    # fp16 evidence covers all eight. This closes that asymmetry.
    "quant_formats": {
        "question": "Does the INT4 result hold across all eight serialisations, not just json and xml?",
        "formats": ["json", "json_compact", "xml", "yaml", "csv", "markdown_table", "html_table", "logfmt"],
        "n_per_format": 15,
        "arms": ["full", "snapkv", QUOTA],
        "budgets": [0.2, 0.3], "quants": ["fp", "int4"],
    },
    # Item 11, PARTIAL. sentence_kv renders the same records as English
    # sentences ("Record id rec_1, label X, and created_at Z."), which still
    # carries field names and punctuation: measured delimiter fraction 0.150,
    # BETWEEN csv (0.092) and json_compact (0.181). It is a low-density
    # STRUCTURED control, not the zero-markup prose control item 11 asks for.
    # It separates delimiter COUNT from markup CHARACTER; the genuine
    # unstructured-prose control still has to be written.
    "sentence_kv_control": {
        "question": "Does the gain fall at the low-density end, as the density hypothesis predicts?",
        "formats": ["sentence_kv", "csv", "json"], "n_per_format": 25,
        "arms": ["full", "snapkv", RC_MULT, QUOTA],
        "budgets": [0.2, 0.3], "quants": ["fp"],
    },
    # Item 5: the deployable path. Oracle labels show a gain; predicted labels
    # do not show a significant end-to-end one. Run the probe arms at the full
    # budget range so the margin sweep has something to move.
    "probe_wide": {
        "question": "Does better VALUE recall translate into better answer accuracy?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "snapkv", RC_MULT, QUOTA],
        "budgets": [0.1, 0.2, 0.3], "quants": ["fp"],
        "role_source": "probe",
    },
    # Item 5 follow-up. probe_wide showed rc_quota:paper_no_key collapsing from
    # ~0.70 (oracle) to 0.055 (probe) while snapkv held at 0.200 in both, so the
    # loss is caused by probe label error alone. paper_no_key gives KEY tokens
    # ZERO budget, so a VALUE token the probe mislabels as KEY is evicted
    # outright. This sweep runs paper_no_key and paper_alpha_key_002 (KEY gets a
    # small nonzero quota) side by side on the same prompts under the same probe:
    # if the alpha arm recovers, zero-budget KEY is the mechanism.
    # Item 5. FINDING 6: with needle_retention_mean AND _min matched between the
    # oracle and probe runs, oracle labels still answer ~5x more often (n=76, 9-0
    # discordant, p=0.004). So the probe collapse is NOT answer-span loss and not
    # across-layer concentration. The surviving hypothesis is token identity: the
    # quota keeps the answer but evicts the LOCAL CONTEXT identifying which record
    # the value belongs to. These two sweeps are identical except for the label
    # source, so `answer_context_retention` and `distant_value_retention` (new in
    # retention_metrics) can be paired by sample_id. Same formats/n/seed in both,
    # or the pairing breaks.
    # Item 4. The long-context curve and its backend anchor. ONLY the three
    # WINDOW_METHODS arms plus full: h2o / vatp / rc need attn_colsum, which
    # window scoring cannot produce, so they are deliberately absent rather than
    # silently mis-scored. Run this at 4096 under SDPA to get the anchor the 8k
    # and 16k points are compared against -- the banked 4096 rows are EAGER and
    # mixing them in would confound context length with backend.
    "longctx": {
        "question": "Does the role-conditional gain hold as context grows? (window scoring, SDPA)",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "snapkv", RC_MULT, QUOTA],
        "budgets": [0.05, 0.1, 0.2, 0.3], "quants": ["fp"],
    },
    # FINDING 15. The full arm evicts nothing, so any difference between two
    # backends on it is the BACKEND, not the eviction policy. On Qwen2.5-7B
    # eager scored em 0.680 against SDPA's 0.960 on provably identical
    # documents, 14-0 one-sided, with digit corruption in verbatim copying.
    # The whole Phi-3 study also ran eager -- reading attention scores forces
    # it -- so the same question has to be asked there. Full arm ONLY: the
    # other arms would cost 13 rows per prompt and answer nothing extra.
    # Run twice, eager/full and sdpa/window, into SEPARATE files.
    "backend_full": {
        "question": "FINDING 15: does the eager-vs-SDPA full-cache gap appear on this model too?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full"],
        "budgets": [0.3], "quants": ["fp"],
    },
    "ctx_oracle": {
        "question": "Does the quota evict the answer's local context? (oracle labels)",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "snapkv", RC_MULT, QUOTA],
        "budgets": [0.2, 0.3], "quants": ["fp"],
        "role_source": "oracle",
    },
    "ctx_probe": {
        "question": "Does the quota evict the answer's local context? (probe labels)",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "snapkv", RC_MULT, QUOTA],
        "budgets": [0.2, 0.3], "quants": ["fp"],
        "role_source": "probe",
    },
    "probe_keyquota": {
        "question": "Does giving KEY a small nonzero quota rescue the probe-labelled arms?",
        "formats": ["json", "xml"], "n_per_format": 25,
        "arms": ["full", "snapkv", QUOTA, QUOTA_K],
        "budgets": [0.2, 0.3], "quants": ["fp"],
        "role_source": "probe",
    },
    # Item 5, token-specific hypothesis (b). ctx_oracle/ctx_probe answered the
    # VOLUME question and died on power: 50 samples per budget over two budgets
    # left only 7 pairs once answer-span retention was matched. These are sized
    # like FINDING 6 instead, which yielded 198 matched pairs: all 8 formats
    # (200 samples per budget) and three budgets, so 0.2-wide bins still hold
    # usable n. Arms trimmed to the faithful quota arm plus the byte-identity
    # control; the score-multiplier arm is not a faithful reproduction and is
    # dropped to buy samples.
    "id_oracle": {
        "question": "Does the quota evict the queried record's id? (oracle labels)",
        # formats omitted on purpose: inherits the profile's full list
        # (all 8 for t4_phi3), which is what buys the sample size.
        "n_per_format": 25,
        "arms": ["full", "snapkv", QUOTA],
        "budgets": [0.1, 0.2, 0.3], "quants": ["fp"],
        "role_source": "oracle",
    },
    "id_probe": {
        "question": "Does the quota evict the queried record's id? (probe labels)",
        # formats omitted on purpose: inherits the profile's full list
        # (all 8 for t4_phi3), which is what buys the sample size.
        "n_per_format": 25,
        "arms": ["full", "snapkv", QUOTA],
        "budgets": [0.1, 0.2, 0.3], "quants": ["fp"],
        "role_source": "probe",
    },
}
ORDER = ["core", "quant", "mixed", "formats", "probe", "exposure",
         "random", "quota_sweep", "quant_formats", "sentence_kv_control", "probe_wide",
         "ctx_oracle", "ctx_probe", "probe_keyquota", "id_oracle", "id_probe",
         "model2_main", "model2_lowbudget", "model2_seed777", "model2_seed999"]

# Sweeps added for Review 2. They introduce arms and formats the published run
# never had, so they must not share its results file (see the guard in main()).
REVIEW2_SWEEPS = {"random", "quota_sweep", "quant_formats", "sentence_kv_control", "probe_wide",
                  "probe_keyquota", "ctx_oracle", "ctx_probe", "id_oracle", "id_probe",
                  "model2_main", "model2_lowbudget", "model2_seed777", "model2_seed999"}


def sweep_config(base: EvalConfig, name: str, overrides: dict) -> EvalConfig:
    spec = SWEEPS[name]
    cfg = EvalConfig(**{f: getattr(base, f) for f in base.__dataclass_fields__})
    for key, value in spec.items():
        if key != "question":
            setattr(cfg, key, value)
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    return cfg


def n_evaluations(cfg: EvalConfig) -> int:
    scored = [a for a in cfg.arms if not a.startswith("full")]
    per_prompt = (1 if len(scored) < len(cfg.arms) else 0) + len(scored) * len(cfg.budgets)
    targets = cfg.target_tokens if isinstance(cfg.target_tokens, (list, tuple)) else [cfg.target_tokens]
    return len(cfg.formats) * cfg.n_per_format * len(targets) * per_prompt * len(cfg.quants)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval_benchmarks.yaml")
    ap.add_argument("--profile", required=True, help="model/base settings, e.g. t4_phi3")
    ap.add_argument("--sweep", default="all", help="comma list of " + ", ".join(ORDER) + ", or 'all'")
    ap.add_argument("--out", default=None, help="results JSONL shared by every sweep")
    ap.add_argument("--probe", default=None, help="probe checkpoint (required for the 'probe' sweep)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--n-per-format", type=int, default=None, help="override every sweep's sample count")
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--budgets", default=None,
                    help="comma list of cache budgets overriding the sweep's, e.g. "
                         "0.0126,0.0252. Exists for the matched-ABSOLUTE-budget control: "
                         "a fixed FRACTION keeps 4x more tokens at 16k than at 4k, so a "
                         "fixed-fraction curve confounds context length with cache size.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--disable-sliding-window", action="store_true",
                    help="evaluate a windowed model (e.g. Phi-3) with full attention; without this, "
                         "prompts longer than the window are refused")
    ap.add_argument("--device-map", default=None, help="'balanced' to shard across 2 GPUs")
    ap.add_argument("--seconds-per-eval", type=float, default=0.8, help="for the --dry-run estimate")
    ap.add_argument("--allow-shared-results", action="store_true",
                    help="permit Review 2 sweeps to append to the published results file (not advised)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit without loading a model")
    # Item 4. The attention backend is fixed when the model is constructed, which
    # happens once per invocation and before any sweep's config is applied, so it
    # cannot be a sweep key. Window scoring recomputes attn_window at O(win*T);
    # SDPA never builds the attention matrix, which is what makes long contexts
    # fit. The two are independent on purpose: eager + window is the parity check.
    ap.add_argument("--attn-backend", choices=["eager", "sdpa"], default="eager",
                    help="attention implementation (default eager, as every banked result used)")
    ap.add_argument("--score-mode", choices=["full", "window", "none"], default="full",
                    help="'window' recomputes attn_window only; h2o/vatp/rc are then refused")
    args = ap.parse_args()

    names = ORDER if args.sweep.strip() == "all" else [s.strip() for s in args.sweep.split(",") if s.strip()]
    unknown = [n for n in names if n not in SWEEPS]
    if unknown:
        raise SystemExit(f"unknown sweep(s) {unknown}; choose from {ORDER}")

    base = load_eval_config(args.config, profile=args.profile,
                            overrides={"model": args.model, "device": args.device, "dtype": args.dtype})
    budgets_override = None
    if args.budgets:
        budgets_override = [float(b) for b in args.budgets.split(",") if b.strip()]
        if any(b <= 0 or b > 1 for b in budgets_override):
            raise SystemExit(f"budgets must be in (0, 1]; got {budgets_override}")
    overrides = {"n_per_format": args.n_per_format, "target_tokens": args.target_tokens,
                 "probe": args.probe, "budgets": budgets_override}
    configs = {n: sweep_config(base, n, overrides) for n in names}

    # Validate arms and the probe requirement before spending minutes on a model load.
    variants = load_policy_variants(base.policy_variants)
    quotas = load_quota_variants(base.policy_variants)
    for name, cfg in configs.items():
        for arm in cfg.arms:
            parse_arm(arm, variants, quotas)
        if cfg.role_source == "probe" and not cfg.probe:
            raise SystemExit(f"sweep '{name}' needs a probe checkpoint: pass --probe")

    # Window scoring produces attn_window only. Refuse colsum-based arms HERE,
    # loudly, rather than letting them reach the scorer and fail per prompt --
    # or worse, silently score against the wrong signal.
    for cfg in configs.values():
        cfg.score_mode = args.score_mode
    if args.score_mode == "none":
        # Scores are not computed at all, so only arms that rank nothing can run.
        for name, cfg in configs.items():
            bad = sorted({a for a in cfg.arms if parse_arm(a, variants, quotas).method != "full"})
            if bad:
                raise SystemExit(
                    f"--score-mode none cannot run {bad} in sweep '{name}': every arm except "
                    "'full' ranks tokens and so needs attention scores." + chr(10) +
                    "Use --score-mode window (or full) for those."
                )
    if args.score_mode == "window":
        from src.cache.role_conditional_cache import WINDOW_METHODS

        allowed = set(WINDOW_METHODS) | {"full", "fixed", "random"}
        for name, cfg in configs.items():
            bad = sorted({a for a in cfg.arms if parse_arm(a, variants, quotas).method not in allowed})
            if bad:
                raise SystemExit(
                    f"--score-mode window cannot run {bad} in sweep '{name}': those arms need "
                    "attn_colsum, which the window path does not compute." + chr(10) +
                    f"Allowed methods: {sorted(allowed)}"
                )

    tag = base.model.split("/")[-1]
    out = args.out or f"results/ablation_{tag}.jsonl"

    # Guard: the default results file is what reproduce.py reads and every
    # published number derives from. The Review 2 sweeps add arms and formats
    # the published run never had, and row_key carries neither model nor
    # context length, so mixing them in would corrupt the paper's tables
    # silently. Require an explicit --out.
    requested_r2 = sorted(set(names) & REVIEW2_SWEEPS)
    if requested_r2 and args.out is None and not args.allow_shared_results:
        raise SystemExit(
            "refusing to write Review 2 sweeps into the published results file\n"
            f"  sweeps: {', '.join(requested_r2)}\n"
            f"  file:   {out}\n"
            "Pass --out results/review2_<name>.jsonl (recommended), or\n"
            "--allow-shared-results if you really intend to append to the published file."
        )
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    total = sum(n_evaluations(c) for c in configs.values())
    print(f"\nprofile {args.profile}   model {base.model}   -> {out}")
    print(f"{'sweep':<10}{'prompts':>8}{'evals':>8}{'est':>9}   question")
    for name in names:
        cfg = configs[name]
        n = n_evaluations(cfg)
        print(f"{name:<10}{len(cfg.formats) * cfg.n_per_format:>8}{n:>8}"
              f"{n * args.seconds_per_eval / 60:>8.0f}m   {SWEEPS[name]['question']}")
    print(f"{'TOTAL':<10}{'':>8}{total:>8}{total * args.seconds_per_eval / 60:>8.0f}m")
    print("(cells shared between sweeps are computed once; rerunning resumes)\n")
    if args.dry_run:
        return

    from src.utils.device import load_model_and_tokenizer, run_metadata

    LOG.info("loading %s", base.model)
    model, tokenizer = load_model_and_tokenizer(
        base.model, device=base.device, dtype=base.dtype, device_map=args.device_map,
        attn_implementation=args.attn_backend,
    )
    if args.disable_sliding_window:
        from src.eval.needle import disable_sliding_window

        disable_sliding_window(model)

    probe = None
    if any(c.role_source == "probe" for c in configs.values()):
        from src.probe.role_classifier import RoleClassifier

        probe_path = next(c.probe for c in configs.values() if c.role_source == "probe")
        probe = RoleClassifier(probe_path, device=str(next(model.parameters()).device))
        if probe.model_name != base.model:
            raise SystemExit(f"probe was trained on {probe.model_name}, not {base.model}")
        LOG.info("probe: %s", probe.describe().replace("\n", " "))

    writer = ResultsWriter(out, run_metadata=run_metadata(base.model, args, model))
    t0 = time.perf_counter()
    for name in names:
        LOG.info("=== sweep '%s': %s ===", name, SWEEPS[name]["question"])
        rows = run_eval(configs[name], model, tokenizer, probe=probe, writer=writer, resume=True)
        LOG.info("sweep '%s': %d new rows (%.0f min elapsed)", name, len(rows), (time.perf_counter() - t0) / 60)

    all_rows = [r for r in ResultsWriter.read(out) if r.get("model") == base.model]
    print(f"\n{len(all_rows)} rows for {base.model} in {out}\n")
    print(format_table(summarize_rows(all_rows), SUMMARY_COLUMNS))
    print(f"\nNext:  python scripts/plot_results.py {out} --out figures/eval_{tag}")


if __name__ == "__main__":
    main()
