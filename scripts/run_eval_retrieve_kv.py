"""Item 2: evaluate InfiniteBench Retrieve.KV through the same eviction harness.

Identical to scripts/run_eval_synthetic.py except that the samples come from
the benchmark instead of the generator, so every arm, budget, quant and metric
is the one the rest of the paper reports. `--mapping` selects the role mapping
pre-registered in docs/review2_tracking.md (D is the headline, S the secondary).

    # free CPU gate -- does the quota arm collapse under mapping D?
    python scripts/run_eval_retrieve_kv.py --data data/retrieve_kv_n10.jsonl.gz \
        --mapping D --profile cpu_pilot --target-tokens 2048 \
        --arms full,snapkv,rc_quota:paper_no_key --budgets 0.2 --quants fp --sanity

    # the real run (Colab T4)
    python scripts/run_eval_retrieve_kv.py --data data/retrieve_kv_n200.jsonl.gz \
        --mapping D --profile t4_phi3 --target-tokens 4096 --disable-sliding-window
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
from src.eval.retrieve_kv import FORMAT_NAMES, build_samples  # noqa: E402
from src.utils.logger import ResultsWriter, get_logger  # noqa: E402

LOG = get_logger("run_eval_retrieve_kv")


def _csv(value, cast=str):
    if value is None:
        return None
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def _budget(v: str):
    f = float(v)
    return int(f) if f > 1 and f.is_integer() else f


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output of scripts/fetch_retrieve_kv.py")
    ap.add_argument("--mapping", choices=["D", "S"], required=True)
    ap.add_argument("--config", default="configs/eval_benchmarks.yaml")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--budgets", default=None)
    ap.add_argument("--quants", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--device-map", default=None)
    ap.add_argument("--disable-sliding-window", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--sanity", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    overrides = {
        "model": args.model,
        "target_tokens": args.target_tokens,
        "arms": _csv(args.arms),
        "budgets": _csv(args.budgets, _budget),
        "quants": _csv(args.quants),
        "device": args.device,
        "dtype": args.dtype,
        "limit": args.limit,
        "out": args.out,
        # Roles come from the pre-registered mapping, which IS the oracle here.
        "role_source": "oracle",
        "formats": [FORMAT_NAMES[args.mapping]],
    }
    cfg = load_eval_config(args.config, profile=args.profile, overrides=overrides)

    tag = cfg.model.split("/")[-1]
    out = cfg.out or "results/retrieve_kv_%s_map%s_t%d.jsonl" % (
        tag, args.mapping, int(cfg.target_tokens))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    from src.utils.device import load_model_and_tokenizer, run_metadata

    LOG.info("loading %s (device=%s dtype=%s, eager attention)", cfg.model, cfg.device, cfg.dtype)
    model, tokenizer = load_model_and_tokenizer(
        cfg.model, device=cfg.device, dtype=cfg.dtype, device_map=args.device_map
    )
    if args.disable_sliding_window:
        from src.eval.needle import disable_sliding_window
        disable_sliding_window(model)

    samples = build_samples(
        tokenizer, args.data, args.mapping,
        target_tokens=int(cfg.target_tokens),
        use_chat_template=cfg.use_chat_template,
        max_pairs=args.max_pairs,
    )
    dens = sum(b.delimiter_token_fraction for b in samples) / len(samples)
    LOG.info("%d samples, mapping %s, %d-%d pairs kept, %d-%d tokens, delimiter density %.3f",
             len(samples), args.mapping,
             min(b.n_pairs_kept for b in samples), max(b.n_pairs_kept for b in samples),
             min(b.n_tokens for b in samples), max(b.n_tokens for b in samples), dens)

    writer = ResultsWriter(out, run_metadata=run_metadata(cfg.model, args, model))
    rows = run_eval(cfg, model, tokenizer, probe=None, writer=writer,
                    resume=not args.no_resume, samples=samples)

    all_rows = [r for r in ResultsWriter.read(out) if r.get("model") == cfg.model]
    if args.sanity and rows:
        print("\n" + format_table(rows, SANITY_COLUMNS))
    print("\n%d new rows -> %s  (%d rows for this model)\n" % (len(rows), out, len(all_rows)))
    if all_rows:
        print(format_table(summarize_rows(all_rows), SUMMARY_COLUMNS))


if __name__ == "__main__":
    main()
