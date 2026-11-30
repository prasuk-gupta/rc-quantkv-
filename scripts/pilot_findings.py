"""Compute the paired comparisons behind the Week 4 findings and write them to JSON.

Numbers are computed from the results file, never typed by hand; the narrative in
``POINTS`` is written against these exact intervals and must be revised if a rerun
moves them.

    python scripts/pilot_findings.py results/eval_pilot_qwen05b.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.aggregate import fmt_ci, interaction_effect, load_rows, mean_ci, paired_difference  # noqa: E402

QUOTA = "rc_quota:paper_no_key"

COMPARISONS = [
    ("Base paper's quota allocator vs VATP", QUOTA, "vatp"),
    ("Base paper's quota allocator vs SnapKV", QUOTA, "snapkv"),
    ("Quotas vs score multipliers (same SnapKV score)", QUOTA, "rc_snapkv:suppress_key"),
    ("Suppress keys vs suppress delimiters (multipliers)", "rc:suppress_key", "rc:suppress_delimiter"),
    ("Paper's alpha_KEY = 0 vs 0.02", QUOTA, "rc_quota:paper_alpha_key_002"),
]

POINTS = [
    {"title": "H2O keeps the answer no better than chance.",
     "text": "At 30%, 50% and 70% budgets it retained 24%, 47% and 71% of the answer's tokens — about the budget "
             "itself — and answered 0%, 0% and 13% correctly, against 53% with the full cache."},
    {"title": "The base paper's key over-retention reproduces on Qwen2.5-0.5B.",
     "text": "Under H2O, keys were kept 1.86×, 1.34× and 1.10× as often as values at 30/50/70% budgets, shrinking as "
             "the budget grows — the same pattern as the paper's 1.94/1.79/1.65× on Llama-3.1-8B at 5/10/20%."},
    {"title": "The paper's quota allocator is the clear winner, and it replicates.",
     "text": "Against VATP it kept 20–29 more percentage points of the answer at every budget, with confidence "
             "intervals excluding zero, and at a 70% budget it matched full-cache accuracy exactly (difference "
             "0.00 ± 0.21). Setting the key quota to zero was marginally better than 0.02."},
    {"title": "How roles are used matters more than which role is suppressed.",
     "text": "On the same SnapKV score, quotas kept 13–14 points more of the answer than score multipliers at 30% "
             "and 50% and 5 points more at 70%, all intervals excluding zero. Suppressing keys versus delimiters with multipliers made almost "
             "no difference, with a small edge for suppressing keys at 70% — the base paper's direction."},
    {"title": "Unlike the paper's Qwen2.5-7B result, the role correction still beats SnapKV here.",
     "text": "The paper reports no gain over SnapKV on Qwen-7B. On Qwen-0.5B the quota allocator kept 13–21 more "
             "points of the answer than SnapKV (intervals exclude zero); the accuracy gain is only clear at 30%. "
             "Smaller model, 1k rather than 16k contexts and head-averaged scores are all plausible reasons."},
    {"title": "INT4 did not change the picture.",
     "text": "Quantizing the kept cache to INT4 raised answer loss only slightly (full cache +0.06 ± 0.05), and no "
             "method's advantage over VATP grew or shrank measurably: every difference-in-differences interval "
             "includes zero. At this scale the two compressions combine without visible interference. Kept-cache "
             "memory fell to 1/10.8 of the full 32-bit cache at a 30% budget."},
    {"title": "The gain follows delimiter density, suggestively.",
     "text": "At a 50% budget the quota allocator kept 90% of the answer on JSON (38% delimiters) and 98% on XML "
             "(34%), but only 42% on CSV (9%) — no better than H2O. This matches the base paper's finding that "
             "role policies stop helping on sparse-structure tables. Five prompts per format is too few to claim it."},
]

CAVEAT = (
    "15 prompts per cell on a 0.5B model that answers only 53% of questions even with the full cache, at ~1,060 "
    "tokens instead of the paper's 8k–32k, using exact (oracle) role labels rather than the probe, and INT4 only. "
    "Eviction is decided from full-precision attention before quantization, so these runs cannot detect the other "
    "known failure mode — quantization corrupting which tokens get selected (Q-Hitter). Treat every result as a "
    "direction to confirm on Llama-3.1-8B and Phi-3 with 25+ prompts per format, not as a headline number."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default="figures/week4/pilot_findings.json")
    args = ap.parse_args()
    rows = load_rows(args.jsonl)
    budgets = sorted({r["budget"] for r in rows if r["arm"] != "full"})

    comparisons = []
    for title, a, b in COMPARISONS:
        entry = {"title": title, "arm": a, "baseline": b, "cells": []}
        for bud in budgets:
            where = {"budget": bud, "quant": "fp"}
            ret = paired_difference(rows, a, b, "needle_retention_mean", where)
            acc = paired_difference(rows, a, b, "contains", where)
            nll = paired_difference(rows, a, b, "answer_nll", where)
            entry["cells"].append({
                "budget": bud,
                "retention": fmt_ci(ret), "retention_sig": ret["lo"] is not None and (ret["lo"] > 0 or ret["hi"] < 0),
                "accuracy": fmt_ci(acc), "accuracy_sig": acc["lo"] is not None and (acc["lo"] > 0 or acc["hi"] < 0),
                "answer_loss": fmt_ci(nll), "loss_sig": nll["lo"] is not None and (nll["lo"] > 0 or nll["hi"] < 0),
            })
        comparisons.append(entry)

    quant = []
    for arm in [QUOTA, "rc_snapkv:suppress_key", "rc:suppress_key", "snapkv"]:
        quant.append({"arm": arm, "cells": [
            {"budget": b, "did_answer_loss": fmt_ci(interaction_effect(rows, arm, "int4", "answer_nll", b))}
            for b in budgets]})

    full_fp = {r["sample_id"]: r for r in rows if r["arm"] == "full" and r["quant"] == "fp"}
    full_q = {r["sample_id"]: r for r in rows if r["arm"] == "full" and r["quant"] == "int4"}
    int4_cost = fmt_ci(mean_ci(full_q[s]["answer_nll"] - full_fp[s]["answer_nll"] for s in full_fp if s in full_q))

    memory = []
    for arm, q in [("full", "fp"), ("full", "int4"), (QUOTA, "fp"), (QUOTA, "int4")]:
        for bud in ([1.0] if arm == "full" else budgets):
            sel = [r["compression_ratio"] for r in rows if r["arm"] == arm and r["quant"] == q and r["budget"] == bud]
            if sel:
                memory.append({"arm": arm, "quant": q, "budget": bud, "ratio": sum(sel) / len(sel)})

    out = {
        "model": rows[0]["model"], "n_samples": len({r["sample_id"] for r in rows}), "budgets": budgets,
        "comparisons": comparisons, "quant_interaction": quant, "full_cache_int4_answer_loss_cost": int4_cost,
        "memory": memory, "points": POINTS, "caveat": CAVEAT,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    for c in comparisons:
        print(f"\n{c['title']}")
        for cell in c["cells"]:
            print(f"  {cell['budget']}: retention {cell['retention']}{'*' if cell['retention_sig'] else ''}"
                  f"  accuracy {cell['accuracy']}{'*' if cell['accuracy_sig'] else ''}"
                  f"  loss {cell['answer_loss']}{'*' if cell['loss_sig'] else ''}")
    print(f"\nINT4 cost on full cache (answer loss): {int4_cost}")
    for m in memory:
        print(f"  memory {m['arm']:<24} {m['quant']:<4} b={m['budget']}: {m['ratio']:.2f}x smaller")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
