"""Exact McNemar test for two arms on the same prompts, per budget.

The ablation tables report marginal means, which say nothing about whether a
difference survives pairing. Every arm sees the SAME prompts, so the right test
is paired: for each budget, count prompts where arm A answers and arm B does not
(b) and the reverse (c), then an exact two-sided binomial test on b of b+c.
Discordant pairs only - concordant pairs carry no information about the
difference, which is the whole point of pairing.

    python scripts/paired_test.py results.jsonl --a rc_quota:paper_no_key --b snapkv
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import comb


def exact_binom_two_sided(b: int, n: int) -> float:
    """P(|X - n/2| >= |b - n/2|) for X ~ Binom(n, 0.5); 1.0 when n == 0."""
    if n == 0:
        return 1.0
    probs = [comb(n, k) * 0.5 ** n for k in range(n + 1)]
    target = probs[b] * (1 + 1e-9)  # tolerate float wobble on symmetric terms
    return min(1.0, sum(p for p in probs if p <= target))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--a", required=True, help="arm under test")
    ap.add_argument("--b", required=True, help="baseline arm")
    ap.add_argument("--metric", default="contains")
    ap.add_argument("--quant", default="fp")
    ap.add_argument("--role-source", default=None, help="filter, e.g. oracle/probe")
    args = ap.parse_args()

    # (budget, sample_id) -> {arm: bool}
    cells: dict[tuple[float, str], dict[str, bool]] = defaultdict(dict)
    seen_quant, seen_role = set(), set()
    for path in args.files:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                seen_quant.add(r.get("quant"))
                seen_role.add(r.get("role_source"))
                if r.get("quant") != args.quant:
                    continue
                if args.role_source and r.get("role_source") != args.role_source:
                    continue
                if r.get("arm") not in (args.a, args.b):
                    continue
                cells[(r["budget"], r["sample_id"])][r["arm"]] = bool(r[args.metric])

    print(f"metric={args.metric} quant={args.quant} "
          f"role_source={args.role_source or 'ALL'}")
    print(f"quant values present: {sorted(x for x in seen_quant if x)}")
    print(f"role_source present:  {sorted(x for x in seen_role if x)}")
    print(f"\n{args.a}  vs  {args.b}\n")
    print(f"{'budget':>7} {'pairs':>6} {'A':>6} {'B':>6} {'A>B':>5} {'B>A':>5} "
          f"{'p':>9}  verdict")
    print("-" * 64)

    by_budget: dict[float, list[dict[str, bool]]] = defaultdict(list)
    for (budget, _sid), arms in cells.items():
        if args.a in arms and args.b in arms:
            by_budget[budget].append(arms)

    for budget in sorted(by_budget):
        pairs = by_budget[budget]
        b = sum(1 for p in pairs if p[args.a] and not p[args.b])
        c = sum(1 for p in pairs if p[args.b] and not p[args.a])
        a_rate = sum(p[args.a] for p in pairs) / len(pairs)
        b_rate = sum(p[args.b] for p in pairs) / len(pairs)
        p = exact_binom_two_sided(b, b + c)
        if b + c == 0:
            verdict = "no discordant pairs"
        elif p >= 0.05:
            verdict = "NOT significant"
        else:
            verdict = "significant" + (" (A better)" if b > c else " (B better)")
        print(f"{budget:>7.2f} {len(pairs):>6} {a_rate:>6.3f} {b_rate:>6.3f} "
              f"{b:>5} {c:>5} {p:>9.4f}  {verdict}")

    print("\nNo multiple-comparison correction is applied. Five budgets are "
          "tested, so\nfor a family-wise 0.05 a Bonferroni threshold is 0.01.")


if __name__ == "__main__":
    main()
