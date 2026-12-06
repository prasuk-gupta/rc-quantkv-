"""Item 4, parity gate job 1 on real hardware: window recompute vs eager's matrix.

Runs the SAME model under EAGER attention twice per prompt -- once recording the
full attention matrix (score_mode="full"), once recomputing only the window
(score_mode="window") -- and compares what the two produce. Because the model
internals are identical in both arms, any disagreement is the recompute, not
backend drift. Backend drift is job 2 (scripts/parity_backend.py) and is a
separate question.

This writes NO results rows. It prints a verdict and exits non-zero on failure,
so it is safe to run against any checkout and cannot contaminate a results file.

    python scripts/parity_window.py --profile kaggle_qwen7b --n-per-format 10
"""

from __future__ import annotations

import argparse
import sys

import torch

sys.path.insert(0, ".")

from src.cache.role_conditional_cache import RoleConditionalCache  # noqa: E402
from src.eval.needle import (  # noqa: E402
    compress,
    effective_budget,
    load_eval_config,
    make_samples,
    prefill,
)
from src.utils.logger import get_logger  # noqa: E402

LOG = get_logger("parity_window")

ARMS = ("snapkv", "rc_snapkv:suppress_key", "rc_quota:paper_no_key")
BUDGETS = (0.05, 0.1, 0.2, 0.3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval_benchmarks.yaml")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--n-per-format", type=int, default=10)
    ap.add_argument("--formats", default="json,xml")
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--score-atol", type=float, default=2e-3,
                    help="tolerance on the window scores themselves (bf16 is coarse)")
    args = ap.parse_args()

    cfg = load_eval_config(args.config, profile=args.profile)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    target = args.target_tokens or (
        cfg.target_tokens if isinstance(cfg.target_tokens, int) else cfg.target_tokens[0]
    )

    from src.eval.needle import load_policy_variants, load_quota_variants, parse_arm
    from src.utils.device import load_model_and_tokenizer

    variants = load_policy_variants(cfg.policy_variants)
    quotas = load_quota_variants(cfg.policy_variants)
    arms = [parse_arm(a, variants, quotas) for a in ARMS]

    LOG.info("loading %s under EAGER (both arms of this check use eager)", cfg.model)
    model, tokenizer = load_model_and_tokenizer(
        cfg.model, device=cfg.device, dtype=cfg.dtype, attn_implementation="eager"
    )
    bundles = make_samples(
        tokenizer, formats, args.n_per_format, target, cfg.seed,
        n_fields=cfg.n_fields, use_chat_template=cfg.use_chat_template,
    )
    LOG.info("%d prompts, target %d tokens, arms %s, budgets %s",
             len(bundles), target, list(ARMS), list(BUDGETS))

    full_cfg = load_eval_config(args.config, profile=args.profile)
    win_cfg = load_eval_config(args.config, profile=args.profile)
    win_cfg.score_mode = "window"

    n_cmp = n_bad = 0
    worst_score_diff = 0.0
    worst_layer = -1
    failures: list[str] = []

    for bi, b in enumerate(bundles, 1):
        with torch.no_grad():
            s_full = prefill(model, b, full_cfg)
            s_win = prefill(model, b, win_cfg)

        if s_win.attn_colsum is not None:
            raise SystemExit("window mode produced attn_colsum; it must not")

        for layer, (a, c) in enumerate(zip(s_full.attn_window, s_win.attn_window)):
            d = (a - c).abs().max().item()
            if d > worst_score_diff:
                worst_score_diff, worst_layer = d, layer
            if d > args.score_atol:
                failures.append(f"{b.sample_id} layer {layer}: score diff {d:.3e}")

        for arm in arms:
            for budget in BUDGETS:
                with torch.no_grad():
                    ca, _ = compress(s_full, b, arm, budget, None, full_cfg)
                    cb, _ = compress(s_win, b, arm, budget, None, win_cfg)
                ka = ca.kept_positions[0].tolist()
                kb = cb.kept_positions[0].tolist()
                n_cmp += 1
                if ka != kb:
                    n_bad += 1
                    sym = set(ka) ^ set(kb)
                    # A near-tie swaps a pair at the score boundary. Report the
                    # score gap so a disagreement can be judged, not just counted.
                    gap = ""
                    if sym:
                        sc = s_full.attn_window[0]
                        vals = sorted(float(sc[p]) for p in sym if p < sc.numel())
                        if len(vals) >= 2:
                            gap = f", layer0 score gap {vals[-1] - vals[0]:.3e}"
                    failures.append(
                        f"{b.sample_id} {arm.name} @ {budget}: {len(sym)} positions differ{gap}"
                    )
                del ca, cb
        del s_full, s_win
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        LOG.info("[%d/%d] %s  kept-set comparisons so far: %d, mismatches: %d",
                 bi, len(bundles), b.sample_id, n_cmp, n_bad)

    print()
    print("=" * 70)
    print("PARITY GATE JOB 1 -- window recompute vs eager attention matrix")
    print("=" * 70)
    print(f"model              : {cfg.model}")
    print(f"prompts            : {len(bundles)} ({', '.join(formats)}) at {target} tokens")
    print(f"kept-set comparisons: {n_cmp}   mismatches: {n_bad}")
    print(f"worst score diff   : {worst_score_diff:.3e} (layer {worst_layer}, tol {args.score_atol:.0e})")
    if failures:
        print(f"\nfirst {min(20, len(failures))} of {len(failures)} failures:")
        for f in failures[:20]:
            print("  " + f)
    verdict = "PASS" if n_bad == 0 and worst_score_diff <= args.score_atol else "FAIL"
    print(f"\nVERDICT: {verdict}")
    if verdict == "FAIL":
        print("Do NOT proceed to the SDPA stages; the recompute does not reproduce eager.")
        raise SystemExit(1)
    print("Window recompute reproduces eager's eviction decisions. Job 2 (backend drift) is next.")


if __name__ == "__main__":
    main()
