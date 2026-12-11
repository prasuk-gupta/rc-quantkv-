"""Needle retrieval through a compressed KV cache -- the downstream benchmark.

Generates structured documents with one planted answer, prefills each once, then
answers the question through every (arm x budget x quant) cache built from that
prefill. Rows go to an append-only JSONL, so an interrupted run (a Colab
disconnect, a laptop sleep) resumes where it stopped.

    # does the model do the task at all, and does the harness work?
    python scripts/run_eval_synthetic.py --profile cpu_sanity --sanity

    # the CPU pilot
    python scripts/run_eval_synthetic.py --profile cpu_pilot

    # override anything from the command line
    python scripts/run_eval_synthetic.py --profile cpu_pilot --formats json,csv \
        --arms full,h2o,rc:suppress_key --budgets 0.1,0.2 --quants fp,int4

See src/eval/needle.py for exactly how each metric is defined.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.needle import (  # noqa: E402
    SANITY_COLUMNS,
    SUMMARY_COLUMNS,
    format_table,
    load_eval_config,
    run_eval,
    summarize_rows,
)
from src.utils.logger import ResultsWriter, get_logger  # noqa: E402

LOG = get_logger("run_eval_synthetic")


def _csv(value: str | None, cast=str):
    if value is None:
        return None
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def _budget(v: str) -> int | float:
    f = float(v)
    return int(f) if f > 1 and f.is_integer() else f


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval_benchmarks.yaml")
    ap.add_argument("--profile", default=None, help="profile under `profiles:` in the config")
    ap.add_argument("--model", default=None)
    ap.add_argument("--formats", default=None, help="comma list, e.g. json,csv,xml")
    ap.add_argument("--n-per-format", type=int, default=None)
    ap.add_argument("--target-tokens", default=None, help="comma list of full-prompt lengths")
    ap.add_argument("--arms", default=None, help="comma list of <method>[:<variant>][+en]")
    ap.add_argument("--budgets", default=None, help="comma list; fractions (0,1] or absolute token counts")
    ap.add_argument("--quants", default=None, help="comma list of fp,int8,int4,int2")
    ap.add_argument("--role-source", choices=["oracle", "probe"], default=None)
    ap.add_argument("--probe", default=None, help="probe checkpoint (needed with --role-source probe)")
    ap.add_argument("--value-margin", type=float, default=None,
                    help="added to the VALUE logit before the argmax (probe only); "
                         "0.0 is the plain argmax and reproduces earlier probe runs")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None, help="results JSONL (default results/eval_<model>.jsonl)")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N | mps")
    ap.add_argument("--dtype", default=None, help="auto | float32 | float16 | bfloat16")
    ap.add_argument("--disable-sliding-window", action="store_true",
                    help="evaluate a windowed model (e.g. Phi-3) with full attention; without this, "
                         "prompts longer than the window are refused")
    ap.add_argument("--device-map", default=None,
                    help="accelerate device map, e.g. 'auto' or 'balanced' — shards one model "
                         "across several GPUs (Llama-3.1-8B fp16 needs 2 x T4)")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N samples")
    ap.add_argument("--no-resume", action="store_true", help="re-evaluate rows already in --out")
    ap.add_argument("--sanity", action="store_true",
                    help="print every row with the generated text (use with a small profile)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    targets = _csv(args.target_tokens, int)
    overrides = {
        "model": args.model,
        "formats": _csv(args.formats),
        "n_per_format": args.n_per_format,
        "target_tokens": (targets[0] if targets and len(targets) == 1 else targets),
        "arms": _csv(args.arms),
        "budgets": _csv(args.budgets, _budget),
        "quants": _csv(args.quants),
        "role_source": args.role_source,
        "value_margin": args.value_margin,
        "probe": args.probe,
        "seed": args.seed,
        "device": args.device,
        "dtype": args.dtype,
        "limit": args.limit,
        "out": args.out,
    }
    cfg = load_eval_config(args.config, profile=args.profile, overrides=overrides)
    if cfg.role_source == "probe" and not cfg.probe:
        raise SystemExit("--role-source probe needs --probe <checkpoint>")

    tag = cfg.model.split("/")[-1]
    out = cfg.out or f"results/eval_{tag}{'_' + args.profile if args.profile else ''}.jsonl"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if args.no_resume and os.path.exists(out):
        LOG.warning("--no-resume: existing rows in %s will be duplicated, not replaced", out)

    # Imported late so --help works instantly and never touches model weights.
    from src.utils.device import load_model_and_tokenizer

    LOG.info("loading %s (device=%s dtype=%s, eager attention)", cfg.model, cfg.device, cfg.dtype)
    model, tokenizer = load_model_and_tokenizer(
        cfg.model, device=cfg.device, dtype=cfg.dtype, device_map=args.device_map
    )

    if args.disable_sliding_window:
        from src.eval.needle import disable_sliding_window

        disable_sliding_window(model)

    probe = None
    if cfg.role_source == "probe":
        from src.probe.role_classifier import RoleClassifier

        probe = RoleClassifier(cfg.probe, device=str(next(model.parameters()).device))
        if probe.model_name != cfg.model:
            raise SystemExit(f"probe was trained on {probe.model_name}, not {cfg.model}")

    from src.utils.device import run_metadata

    writer = ResultsWriter(out, run_metadata=run_metadata(cfg.model, args, model))
    rows = run_eval(cfg, model, tokenizer, probe=probe, writer=writer, resume=not args.no_resume)

    all_rows = [r for r in ResultsWriter.read(out) if r.get("model") == cfg.model]
    if args.sanity and rows:
        print("\n" + format_table(rows, SANITY_COLUMNS))
    print(f"\n{len(rows)} new rows -> {out}  ({len(all_rows)} rows for this model in the file)\n")
    if all_rows:
        print(format_table(summarize_rows(all_rows), SUMMARY_COLUMNS))
        print(
            "\nneedle_retention: fraction of the answer's tokens still cached (model-independent)."
            "\ncontains/em: the generated answer. answer_nll: teacher-forced loss of the gold answer."
            "\nkey_over_value_retention: comparable to the base paper's KEY over-retention figure."
        )


if __name__ == "__main__":
    main()
