"""Item 4, parity gate job 2: how far SDPA's eviction decisions drift from eager's.

Job 1 (scripts/parity_window.py) held the model internals identical and asked
whether the window recompute reproduces eager's scores. It does, bit for bit.
This asks a DIFFERENT question, and the answer is NOT expected to be identity:
switching the prefill to SDPA changes the KV cache and every hidden state, so the
scores move for reasons that have nothing to do with our math. We MEASURE that
drift rather than gate on it.

Why this cannot be one process: an L4 holds one 7B model, not two. So this script
records kept sets for ONE backend into a JSON, and is run twice:

    python scripts/parity_backend.py --profile kaggle_qwen7b --attn-backend eager \
        --n-per-format 5 --out /content/drive/MyDrive/rc_quantkv_results/kept_eager.json
    python scripts/parity_backend.py --profile kaggle_qwen7b --attn-backend sdpa \
        --score-mode window \
        --n-per-format 5 --out /content/drive/MyDrive/rc_quantkv_results/kept_sdpa.json
    python scripts/parity_backend.py --compare kept_eager.json kept_sdpa.json

It writes NO results rows and scores NO generations: the paired `em` half of the
backend question comes from the 4k anchor (stage 3) compared against the banked
eager rows, because that comparison has to be made on real result rows anyway.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

sys.path.insert(0, ".")

from src.utils.logger import get_logger  # noqa: E402

LOG = get_logger("parity_backend")

ARMS = ("snapkv", "rc_snapkv:suppress_key", "rc_quota:paper_no_key")
BUDGETS = (0.05, 0.1, 0.2, 0.3)


def jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    union = sa | sb
    return 1.0 if not union else len(sa & sb) / len(union)


def do_compare(path_a: str, path_b: str) -> None:
    A = json.load(open(path_a))
    B = json.load(open(path_b))
    ka, kb = A["kept"], B["kept"]
    shared = sorted(set(ka) & set(kb))
    if not shared:
        raise SystemExit("the two files share no (sample, arm, budget) keys")
    missing = (set(ka) ^ set(kb))
    print()
    print("=" * 74)
    print("PARITY GATE JOB 2 -- SDPA vs eager eviction drift (measured, not gated)")
    print("=" * 74)
    print(f"A: {A['attn_backend']:>6} / score_mode {A['score_mode']:<6}  {path_a}")
    print(f"B: {B['attn_backend']:>6} / score_mode {B['score_mode']:<6}  {path_b}")
    print(f"model: {A['model']}   prompts at {A['target_tokens']} tokens")
    if missing:
        print(f"WARNING: {len(missing)} keys present in only one file; comparing the {len(shared)} shared")
    print()

    per: dict[tuple[str, float], list[float]] = {}
    identical = 0
    for key in shared:
        sample, arm, budget = key.rsplit("|", 2)
        j = jaccard(ka[key], kb[key])
        if j == 1.0:
            identical += 1
        per.setdefault((arm, float(budget)), []).append(j)

    print(f"{'arm':<26} {'budget':>7} {'mean Jaccard':>13} {'min':>8} {'identical':>10}")
    print("-" * 74)
    for (arm, budget) in sorted(per):
        vals = per[(arm, budget)]
        n_id = sum(1 for v in vals if v == 1.0)
        print(f"{arm:<26} {budget:>7.2f} {sum(vals)/len(vals):>13.4f} "
              f"{min(vals):>8.4f} {n_id:>6}/{len(vals):<3}")
    print("-" * 74)
    allv = [v for vs in per.values() for v in vs]
    print(f"{'ALL':<26} {'':>7} {sum(allv)/len(allv):>13.4f} {min(allv):>8.4f} "
          f"{identical:>6}/{len(allv):<3}")
    print()
    print("How to read this. Jaccard 1.0 means SDPA evicted exactly what eager did.")
    print("Values below 1.0 are NOT a failure -- they are the size of the backend")
    print("effect, and they are the reason a 16k SDPA result may not be compared")
    print("against banked 4k EAGER rows. The 4k anchor exists to absorb exactly this.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                    help="compare two previously written files and exit")
    ap.add_argument("--config", default="configs/eval_benchmarks.yaml")
    ap.add_argument("--profile")
    ap.add_argument("--attn-backend", choices=("eager", "sdpa"), default="eager")
    ap.add_argument("--score-mode", choices=("full", "window"), default="full")
    ap.add_argument("--n-per-format", type=int, default=5)
    ap.add_argument("--formats", default="json,xml")
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.compare:
        do_compare(*args.compare)
        return
    if not args.profile or not args.out:
        raise SystemExit("--profile and --out are required unless --compare is used")

    from src.eval.needle import (
        compress, load_eval_config, load_policy_variants, load_quota_variants,
        make_samples, parse_arm, prefill,
    )
    from src.utils.device import load_model_and_tokenizer

    cfg = load_eval_config(args.config, profile=args.profile)
    cfg.score_mode = args.score_mode
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    target = args.target_tokens or (
        cfg.target_tokens if isinstance(cfg.target_tokens, int) else cfg.target_tokens[0]
    )

    variants = load_policy_variants(cfg.policy_variants)
    quotas = load_quota_variants(cfg.policy_variants)
    arms = [parse_arm(a, variants, quotas) for a in ARMS]

    LOG.info("loading %s under %s, score_mode=%s", cfg.model, args.attn_backend, args.score_mode)
    model, tokenizer = load_model_and_tokenizer(
        cfg.model, device=cfg.device, dtype=cfg.dtype,
        attn_implementation=args.attn_backend,
    )
    actual = getattr(model.config, "_attn_implementation", "?")
    if actual != args.attn_backend:
        raise SystemExit(f"asked for {args.attn_backend} but model reports {actual}")
    LOG.info("confirmed attn backend: %s", actual)

    bundles = make_samples(
        tokenizer, formats, args.n_per_format, target, cfg.seed,
        n_fields=cfg.n_fields, use_chat_template=cfg.use_chat_template,
    )
    kept: dict[str, list[int]] = {}
    for bi, b in enumerate(bundles, 1):
        with torch.no_grad():
            state = prefill(model, b, cfg)
            for arm in arms:
                for budget in BUDGETS:
                    c, _ = compress(state, b, arm, budget, None, cfg)
                    kept[f"{b.sample_id}|{arm.name}|{budget}"] = c.kept_positions[0].tolist()
                    del c
        del state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        LOG.info("[%d/%d] %s", bi, len(bundles), b.sample_id)

    payload = {
        "model": cfg.model,
        "attn_backend": actual,
        "score_mode": args.score_mode,
        "target_tokens": target,
        "seed": cfg.seed,
        "arms": list(ARMS),
        "budgets": list(BUDGETS),
        "kept": kept,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh)
    print(f"wrote {len(kept)} kept sets -> {args.out}")


if __name__ == "__main__":
    main()
