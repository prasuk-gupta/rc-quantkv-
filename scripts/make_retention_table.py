"""Per-role retention at a fixed budget, written to figures/week4/role_retention.json.

    python scripts/make_retention_table.py results/ablation_Phi-3-mini-4k-instruct.jsonl

Consumed by scripts/make_paper_tables.js to emit paper/sections/tab_retention.tex.
Restricted to json+xml at full precision with oracle labels, which is the same
50-prompt basis the headline table uses -- mixing formats here would compare
format mixes rather than policies.
"""

from __future__ import annotations

import argparse
import json

BUDGET = 0.3
FORMATS = ("json", "xml")

LABELS = [
    ("h2o", "H2O"),
    ("snapkv", "SnapKV"),
    ("vatp", "VATP"),
    ("rc_snapkv:suppress_key", "Role multipliers"),
    ("rc_quota:paper_no_key", "Role quotas"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--out", default="figures/week4/role_retention.json")
    args = ap.parse_args()

    with open(args.jsonl, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    out = []
    for arm, label in LABELS:
        sel = [
            r
            for r in rows
            if r["arm"] == arm
            and r["budget"] == args.budget
            and r["quant"] == "fp"
            and r.get("role_source") == "oracle"
            and r["format"] in FORMATS
        ]
        if not sel:
            continue
        out.append(
            {
                "arm": arm,
                "label": label,
                "n": len(sel),
                "delimiter": mean(r["role_retention"]["delimiter"] for r in sel),
                "key": mean(r["role_retention"]["key"] for r in sel),
                "value": mean(r["role_retention"]["value"] for r in sel),
                "key_over_value": mean(r["key_over_value_retention"] for r in sel),
                "delim_over_value": mean(r["delimiter_over_value_retention"] for r in sel),
            }
        )

    assert out, "no rows matched -- check budget and formats"
    payload = {
        "source": args.jsonl,
        "budget": args.budget,
        "formats": list(FORMATS),
        "quant": "fp",
        "role_source": "oracle",
        "rows": out,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)

    print(f"{'arm':<22}{'delim':>8}{'key':>8}{'value':>8}{'key/val':>9}{'delim/val':>11}{'n':>5}")
    for r in out:
        print(
            f"{r['label']:<22}{r['delimiter']:>8.3f}{r['key']:>8.3f}{r['value']:>8.3f}"
            f"{r['key_over_value']:>9.3f}{r['delim_over_value']:>11.3f}{r['n']:>5}"
        )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
