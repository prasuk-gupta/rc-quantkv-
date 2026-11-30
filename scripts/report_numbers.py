"""Every number the write-up quotes, computed from one results file.

pilot_findings.py was written for the Qwen-0.5B pilot: it carries that run's prose as
string constants and only ever computes the quantization interaction for int4. This
script derives everything from the file instead, so the report cannot quote a number
that is not in the data.

    python scripts/report_numbers.py results/ablation_Phi-3-mini-4k-instruct.jsonl

Oracle rows only, unless a section says otherwise: the 'probe' sweep re-runs the same
cells with predicted roles, and averaging the two is how an oracle number silently
becomes a probe number.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.aggregate import fmt_ci, load_rows, mean_ci, paired_difference  # noqa: E402

QUOTA = "rc_quota:paper_no_key"
QUOTA_K = "rc_quota:paper_alpha_key_002"
MULT = "rc_snapkv:suppress_key"
BASELINES = ("snapkv", "vatp", "h2o")


def oracle(rows):
    return [r for r in rows if r.get("role_source") == "oracle"]


def _match(rows, arm, budget, quant):
    return [r for r in rows
            if r["arm"] == arm and r["budget"] == budget and r["quant"] == quant]


def cell(rows, arm, budget, quant, metric, only=None):
    """mean_ci of one cell. ``only`` restricts to a given set of sample_ids."""
    vals = [r[metric] for r in _match(rows, arm, budget, quant)
            if r.get(metric) is not None and (only is None or r["sample_id"] in only)]
    c = mean_ci(vals)
    c["n"] = len(vals)
    return c


def common_samples(rows, arm, budget, quants):
    """Sample ids measured in EVERY one of ``quants`` for this cell.

    The sweeps do not cover the same prompts at every precision: 'fp' cells come
    from the 8-format sweep (140 prompts) while every quantized cell comes from
    the 2-format one (50). Comparing their means directly compares format mixes,
    not precisions.
    """
    sets = []
    for q in quants:
        ids = {r["sample_id"] for r in _match(rows, arm, budget, q)}
        if ids:
            sets.append(ids)
    return set.intersection(*sets) if sets else set()


def section(title):
    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default=None, help="also write the numbers as JSON")
    args = ap.parse_args()

    rows = load_rows(args.jsonl)
    orc = oracle(rows)
    budgets = sorted({r["budget"] for r in orc if r["arm"] != "full"})
    arms = list(dict.fromkeys(r["arm"] for r in orc if r["arm"] != "full"))
    arms.sort()
    payload: dict = {"source": args.jsonl, "n_rows": len(rows),
                     "model": rows[0].get("model"), "budgets": budgets}

    print(f"file        : {args.jsonl}")
    print(f"rows        : {len(rows)}  (oracle {len(orc)}, probe {len(rows) - len(orc)})")
    print(f"model       : {payload['model']}")
    print(f"prompts     : {len({r['sample_id'] for r in orc})} "
          f"over {len({r['format'] for r in orc})} formats, "
          f"{sorted({r['target_tokens'] for r in orc})[0]} tokens")

    # ---------------------------------------------------------------- full cache
    section("1. FULL CACHE -- the ceiling every compressed arm is measured against")
    QUANTS = ["fp", "int4", "int4+delim", "int2", "int2+delim"]
    shared = common_samples(orc, "full", 1.0, QUANTS)
    print(f"restricted to the {len(shared)} prompts measured at EVERY precision "
          f"(fp alone covers more, and mixing them compares format mixes)\n")
    print(f"{'quant':<12}{'answers correct':>18}{'answer loss':>18}{'memory saved':>16}{'n':>6}")
    full_by_quant = {}
    for q in QUANTS:
        c = cell(orc, "full", 1.0, q, "contains", only=shared)
        nll = cell(orc, "full", 1.0, q, "answer_nll", only=shared)
        comp = cell(orc, "full", 1.0, q, "compression_ratio", only=shared)
        if c["mean"] is None:
            continue
        full_by_quant[q] = {"contains": c, "answer_nll": nll, "compression": comp}
        print(f"{q:<12}{fmt_ci(c):>18}{fmt_ci(nll):>18}"
              f"{comp['mean']:>15.2f}x{c['n']:>6}")
    payload["full_cache"] = full_by_quant

    # ---------------------------------------------------------------- main table
    # json+xml only: that is the 'core' sweep's basis, so every arm is scored on the
    # same 50 prompts. The 'formats' sweep adds 90 more prompts for four arms only,
    # which would make one row of the table a different population from the next.
    core = [r for r in orc if r["format"] in ("json", "xml")]
    section("2. ANSWERS CORRECT by arm and budget "
            "(full precision, oracle roles, json+xml, same 50 prompts everywhere)")
    head = f"{'arm':<30}" + "".join(f"{b:>14.0%}" for b in budgets) + "   n per cell"
    print(head); print("-" * len(head))
    main_table = {}
    for a in arms:
        line = f"{a:<30}"
        main_table[a] = {}
        ns = []
        for b in budgets:
            c = cell(core, a, b, "fp", "contains")
            main_table[a][b] = c
            line += f"{c['mean']:>14.3f}" if c["mean"] is not None else f"{'-':>14}"
            if c["n"]:
                ns.append(c["n"])
        print(line + "   " + "/".join(str(n) for n in sorted(set(ns))))
    payload["contains_fp"] = main_table

    section("3. NEEDLE RETENTION by arm and budget "
            "(fraction of answer tokens kept, json+xml)")
    print(head); print("-" * len(head))
    for a in arms:
        line = f"{a:<30}"
        for b in budgets:
            c = cell(core, a, b, "fp", "needle_retention_mean")
            line += f"{c['mean']:>14.3f}" if c["mean"] is not None else f"{'-':>14}"
        print(line)

    # ---------------------------------------------------------------- paired
    section("4. PAIRED COMPARISONS (same prompts, so difficulty cancels; * = CI excludes 0)")
    print("restricted to json+xml, so every budget column rests on the same 50 prompts")
    comparisons = [
        ("quotas vs SnapKV", QUOTA, "snapkv"),
        ("quotas vs VATP", QUOTA, "vatp"),
        ("quotas vs H2O", QUOTA, "h2o"),
        ("quotas vs multipliers", QUOTA, MULT),
        ("multipliers vs SnapKV", MULT, "snapkv"),
        ("alpha_key=0 vs 0.02", QUOTA, QUOTA_K),
    ]
    paired = {}
    for label, a, b in comparisons:
        print(f"\n{label}")
        paired[label] = {}
        for bud in budgets:
            out = []
            for metric in ("contains", "needle_retention_mean", "answer_nll"):
                d = paired_difference(core, a, b, metric, where={"budget": bud, "quant": "fp"})
                star = "*" if d["mean"] is not None and d["half"] is not None \
                    and abs(d["mean"]) > d["half"] else " "
                out.append(f"{metric.split('_')[0]:>9} {fmt_ci(d)}{star}")
                paired[label].setdefault(str(bud), {})[metric] = d
            print(f"  {bud:>5.0%}  " + "   ".join(out))

    payload["paired"] = paired

    # ---------------------------------------------------------------- quant
    section("5. PRECISION: what each storage format costs, and what it buys")
    print("each row restricted to the prompts that cell's arm/budget was measured on "
          "at EVERY precision\n")
    print(f"{'arm':<26}{'budget':>8}  {'quant':<12}{'correct':>18}{'memory':>12}{'n':>6}")
    quant_rows = []
    for arm in ("full", QUOTA, MULT, "vatp"):
        for b in ([1.0] if arm == "full" else budgets):
            present = [q for q in ("fp", "int4", "int4+delim", "int2", "int2+delim")
                       if _match(orc, arm, b, q)]
            if len(present) < 2:
                continue
            shared_b = common_samples(orc, arm, b, present)
            for q in present:
                c = cell(orc, arm, b, q, "contains", only=shared_b)
                comp = cell(orc, arm, b, q, "compression_ratio", only=shared_b)
                if c["mean"] is None:
                    continue
                quant_rows.append({"arm": arm, "budget": b, "quant": q,
                                   "contains": c, "compression": comp})
                print(f"{arm:<26}{b:>8.0%}  {q:<12}{fmt_ci(c):>18}"
                      f"{comp['mean']:>11.2f}x{c['n']:>6}")
            print()
    payload["precision"] = quant_rows

    section("6. QUANTIZATION COST, paired against the same arm at full precision")
    # Reported on BOTH metrics on purpose. answer_nll is the more sensitive one
    # at n=50, but a claim of "no quality cost" must also survive the metric the
    # headline table uses, which is accuracy. The two disagree at 30%/int4, and
    # the paper reports the disagreement rather than the kinder number.
    quant_cost = {}
    for metric, sign in (("answer_nll", "above 0 = quantization hurt"),
                         ("contains", "below 0 = quantization hurt")):
        print("")
        print(f"-- {metric}   ({sign}; * = CI excludes 0)")
        for arm in ("full", QUOTA, MULT):
            for b in ([1.0] if arm == "full" else budgets):
                line = []
                for q in ("int4", "int4+delim", "int2", "int2+delim"):
                    pairs = defaultdict(dict)
                    for r in orc:
                        if r["arm"] == arm and r["budget"] == b and r["quant"] in (q, "fp"):
                            pairs[r["sample_id"]][r["quant"]] = r[metric]
                    d = mean_ci(v[q] - v["fp"] for v in pairs.values()
                                if q in v and "fp" in v)
                    if d["mean"] is not None:
                        star = "*" if abs(d["mean"]) > (d["half"] or 0) else " "
                        line.append(f"{q:>11} {fmt_ci(d)}{star}")
                        quant_cost.setdefault(arm, {}).setdefault(
                            str(b), {}).setdefault(q, {})[metric] = d
                if line:
                    print(f"{arm:<26}{b:>8.0%}  " + "   ".join(line))
    payload["quant_cost"] = quant_cost

    # Is a compressed arm distinguishable from an uncompressed cache at all?
    section("6b. COMPRESSED ARM vs FULL CACHE, paired, fp, json+xml")
    full_by = {r["sample_id"]: r for r in core
               if r["arm"] == "full" and r["quant"] == "fp"}
    vs_full = {}
    for b in budgets:
        by = {r["sample_id"]: r for r in core
              if r["arm"] == QUOTA and r["budget"] == b and r["quant"] == "fp"}
        sh = sorted(set(by) & set(full_by))
        if not sh:
            continue
        d = mean_ci(by[k]["contains"] - full_by[k]["contains"] for k in sh)
        star = "*" if abs(d["mean"]) > (d["half"] or 0) else " "
        print(f"  quotas @{b:>4.0%} minus full cache   contains {fmt_ci(d)}{star}  n={len(sh)}")
        vs_full[str(b)] = d
    payload["quota_vs_full"] = vs_full

    # ---------------------------------------------------------------- probe
    section("7. ORACLE LABELS vs THE LEARNED PROBE (same cells, roles predicted)")
    print(f"{'arm':<30}{'budget':>8}{'oracle':>12}{'probe':>12}{'cost':>12}")
    probe_rows = []
    prb = [r for r in rows if r.get("role_source") == "probe"]
    prb_core = [r for r in prb if r["format"] in ("json", "xml")]
    for a in sorted({r["arm"] for r in prb}):
        for b in sorted({r["budget"] for r in prb if r["arm"] == a}):
            o = cell(core, a, b, "fp", "contains")
            p = cell(prb_core, a, b, "fp", "contains")
            if o["mean"] is None or p["mean"] is None:
                continue
            # paired on the sample ids both label sources actually share
            by_o = {r["sample_id"]: r for r in core
                    if r["arm"] == a and r["budget"] == b and r["quant"] == "fp"}
            by_p = {r["sample_id"]: r for r in prb_core
                    if r["arm"] == a and r["budget"] == b and r["quant"] == "fp"}
            both = sorted(set(by_o) & set(by_p))
            cost = {m: mean_ci(by_p[k][m] - by_o[k][m] for k in both)
                    for m in ("contains", "needle_retention_mean")}
            vs_snap = {}
            for m in ("contains", "needle_retention_mean"):
                snap = {r["sample_id"]: r for r in core
                        if r["arm"] == "snapkv" and r["budget"] == b and r["quant"] == "fp"}
                sh = sorted(set(by_p) & set(snap))
                vs_snap[m] = mean_ci(by_p[k][m] - snap[k][m] for k in sh)
            probe_rows.append({"arm": a, "budget": b, "oracle": o, "probe": p,
                               "paired_cost": cost, "probe_vs_snapkv": vs_snap})
            print(f"{a:<30}{b:>8.0%}{o['mean']:>12.3f}{p['mean']:>12.3f}"
                  f"{p['mean'] - o['mean']:>+12.3f}")
            print(f"{'':<30}{'':>8}  paired cost  "
                  + "   ".join(f"{m.split('_')[0]} {fmt_ci(cost[m])}" for m in cost)
                  + "   | probe-quotas vs SnapKV  "
                  + "   ".join(f"{m.split('_')[0]} {fmt_ci(vs_snap[m])}" for m in vs_snap))
    payload["probe_vs_oracle"] = probe_rows

    # ---------------------------------------------------------------- formats
    section("8. BY FORMAT at 20% budget (does the gain track delimiter density?)")
    print(f"{'format':<16}{'delim frac':>12}{'snapkv':>10}{'quotas':>10}{'gain':>10}")
    fmt_rows = []
    for f in sorted({r["format"] for r in orc}):
        sub = [r for r in orc if r["format"] == f]
        dfrac = mean_ci(r.get("delimiter_token_fraction") for r in sub)
        s = cell(sub, "snapkv", 0.2, "fp", "needle_retention_mean")
        q = cell(sub, QUOTA, 0.2, "fp", "needle_retention_mean")
        if s["mean"] is None or q["mean"] is None:
            continue
        fmt_rows.append({"format": f, "delim_fraction": dfrac["mean"],
                         "snapkv": s, "quota": q})
        print(f"{f:<16}{dfrac['mean']:>12.3f}{s['mean']:>10.3f}{q['mean']:>10.3f}"
              f"{q['mean'] - s['mean']:>+10.3f}")
    payload["by_format"] = fmt_rows

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
