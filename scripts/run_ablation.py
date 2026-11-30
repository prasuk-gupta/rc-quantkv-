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
}
ORDER = ["core", "quant", "mixed", "formats", "probe", "exposure"]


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
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--disable-sliding-window", action="store_true",
                    help="evaluate a windowed model (e.g. Phi-3) with full attention; without this, "
                         "prompts longer than the window are refused")
    ap.add_argument("--device-map", default=None, help="'balanced' to shard across 2 GPUs")
    ap.add_argument("--seconds-per-eval", type=float, default=0.8, help="for the --dry-run estimate")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit without loading a model")
    args = ap.parse_args()

    names = ORDER if args.sweep.strip() == "all" else [s.strip() for s in args.sweep.split(",") if s.strip()]
    unknown = [n for n in names if n not in SWEEPS]
    if unknown:
        raise SystemExit(f"unknown sweep(s) {unknown}; choose from {ORDER}")

    base = load_eval_config(args.config, profile=args.profile,
                            overrides={"model": args.model, "device": args.device, "dtype": args.dtype})
    overrides = {"n_per_format": args.n_per_format, "target_tokens": args.target_tokens, "probe": args.probe}
    configs = {n: sweep_config(base, n, overrides) for n in names}

    # Validate arms and the probe requirement before spending minutes on a model load.
    variants = load_policy_variants(base.policy_variants)
    quotas = load_quota_variants(base.policy_variants)
    for name, cfg in configs.items():
        for arm in cfg.arms:
            parse_arm(arm, variants, quotas)
        if cfg.role_source == "probe" and not cfg.probe:
            raise SystemExit(f"sweep '{name}' needs a probe checkpoint: pass --probe")

    tag = base.model.split("/")[-1]
    out = args.out or f"results/ablation_{tag}.jsonl"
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

    from src.utils.device import load_model_and_tokenizer

    LOG.info("loading %s", base.model)
    model, tokenizer = load_model_and_tokenizer(
        base.model, device=base.device, dtype=base.dtype, device_map=args.device_map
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

    writer = ResultsWriter(out, run_metadata={"model": base.model, "profile": args.profile})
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
