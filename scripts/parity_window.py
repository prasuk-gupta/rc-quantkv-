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


def arm_layer(arm: object, state: object) -> int:
    """Layer whose window scores the policy ranks on; 0 unless the arm says otherwise."""
    idx = getattr(arm, "score_layer", None)
    if idx is None:
        idx = getattr(arm, "layer_idx", None)
    n = len(state.attn_window)
    return int(idx) if isinstance(idx, int) and 0 <= idx < n else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval_benchmarks.yaml")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--n-per-format", type=int, default=10)
    ap.add_argument("--formats", default="json,xml")
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--score-rtol", type=float, default=2e-3,
                    help="tolerance on window scores, RELATIVE to each position's own "
                         "magnitude. Absolute tolerance is meaningless here: a sink "
                         "position accumulates ~28 summed over 32 query rows, where one "
                         "bf16 ulp is already ~0.1.")
    ap.add_argument("--dtype", default=None,
                    help="override the profile dtype, e.g. float32. fp32 is the "
                         "discriminating run: it separates a logic bug from bf16 rounding.")
    args = ap.parse_args()

    cfg = load_eval_config(args.config, profile=args.profile)
    if args.dtype:
        cfg.dtype = args.dtype
    # TF32 would reintroduce exactly the shape-dependent accumulation this check
    # exists to rule out, so an fp32 run must really be fp32.
    if str(cfg.dtype).endswith("float32"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert not torch.backends.cuda.matmul.allow_tf32, "TF32 still on; fp32 run is not decisive"
        LOG.info("fp32 run: TF32 disabled and asserted off")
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
    worst_abs = [0.0]
    tie_flips = 0
    failures: list[str] = []

    for bi, b in enumerate(bundles, 1):
        with torch.no_grad():
            s_full = prefill(model, b, full_cfg)
            s_win = prefill(model, b, win_cfg)

        if s_win.attn_colsum is not None:
            raise SystemExit("window mode produced attn_colsum; it must not")

        for layer, (a, c) in enumerate(zip(s_full.attn_window, s_win.attn_window)):
            rel = ((a - c).abs() / a.abs().clamp(min=1e-3)).max().item()
            absd = (a - c).abs().max().item()
            if rel > worst_score_diff:
                worst_score_diff, worst_layer = rel, layer
                worst_abs[0] = absd
            if rel > args.score_rtol:
                failures.append(
                    f"{b.sample_id} layer {layer}: rel score diff {rel:.3e} (abs {absd:.3e})"
                )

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
                    dropped = sorted(set(ka) - set(kb))   # eager kept, window did not
                    added = sorted(set(kb) - set(ka))     # window kept, eager did not
                    # A near-tie swap and a wrong ranking look identical if you only
                    # count differing positions. What separates them is the EAGER score
                    # of the token that fell out against the one that came in, measured
                    # against bf16's own resolution at that magnitude (one bf16 ulp is
                    # 2^-8 of the value). Scored on the layer the policy actually used.
                    sc = s_full.attn_window[arm_layer(arm, s_full)]
                    def _sc(p: int) -> float:
                        return float(sc[p]) if p < sc.numel() else float("nan")
                    detail = ""
                    if dropped and added:
                        d0 = max(dropped, key=_sc) if len(dropped) > 1 else dropped[0]
                        a0 = max(added, key=_sc) if len(added) > 1 else added[0]
                        sd, sa = _sc(d0), _sc(a0)
                        gap = abs(sd - sa)
                        mag = max(abs(sd), abs(sa), 1e-9)
                        ulp = mag * (2.0 ** -8)
                        near = gap <= ulp
                        if near:
                            tie_flips += 1
                        detail = (
                            f"; dropped p{d0} score {sd:.4f} vs added p{a0} score {sa:.4f}"
                            f" -> gap {gap:.3e}, bf16 ulp at that magnitude {ulp:.3e}"
                            f" ({'NEAR-TIE' if near else 'RANKING DIFFERS'})"
                        )
                    failures.append(
                        f"{b.sample_id} {arm.name} @ {budget}: "
                        f"{len(dropped)} dropped / {len(added)} added{detail}"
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
    print(f"worst REL score diff: {worst_score_diff:.3e} (layer {worst_layer}, "
          f"abs {worst_abs[0]:.3e}, rel tol {args.score_rtol:.0e})")
    print(f"dtype              : {cfg.dtype}")
    if n_bad:
        print(f"of {n_bad} kept-set mismatches, {tie_flips} are near-ties within one bf16 ulp")
    if failures:
        print(f"\nfirst {min(20, len(failures))} of {len(failures)} failures:")
        for f in failures[:20]:
            print("  " + f)
    verdict = "PASS" if n_bad == 0 and worst_score_diff <= args.score_rtol else "FAIL"
    print(f"\nVERDICT: {verdict}")
    if verdict == "FAIL":
        print("Do NOT proceed to the SDPA stages; the recompute does not reproduce eager.")
        raise SystemExit(1)
    print("Window recompute reproduces eager's eviction decisions. Job 2 (backend drift) is next.")


if __name__ == "__main__":
    main()
