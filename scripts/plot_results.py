"""Tables and figures from a needle-eval JSONL.

    python scripts/plot_results.py results/eval_pilot_qwen05b.jsonl --out figures/eval

Writes, into --out:
  retention_vs_budget.png   answer tokens still cached, per arm (fp)
  accuracy_vs_budget.png    'contains' accuracy per arm, fp and each low-bit quant
  role_retention.png        per-role retention and KEY/VALUE ratio at one budget
  quant_interaction.png     difference-in-differences vs VATP under low-bit KV
  quality_vs_memory.png     answer loss vs actual bytes (the fair view across precisions)
  summary.json / summary.md the numbers behind every figure, with 95% CIs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker  # noqa: E402

from src.eval.aggregate import (  # noqa: E402
    fmt_ci,
    interaction_effect,
    load_rows,
    markdown_table,
    paired_difference,
    to_table,
)

INK, MUTED, RULE = "#101A22", "#5F707A", "#C4D0D6"

# Review 2. Figures are rendered at the width they are DISPLAYED at, never
# larger. A figure drawn 15.5 in wide and placed in a 7.16 in IEEE
# 	extwidth is scaled to 0.46, which takes an 8.5 pt axis label down to an
# effective 3.9 pt and is the reason the earlier figures were hard to read at
# 100% zoom. Rendering at the display width keeps every label at its stated
# point size. 7.16 in is the two-column 	extwidth of IEEEtran at
# letterpaper; 3.45 in is one column.
FULL_W, COL_W = 7.16, 3.45
# No text in a figure may fall below 8 pt once rendered at FULL_W.
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_ANNOT = 10, 9, 8, 8, 8
ROLE_COLORS = {"delimiter": "#7C8A96", "key": "#A06C1E", "value": "#0E7C6B"}
ARM_STYLE = {
    "full": ("#101A22", "--"),
    "h2o": ("#AE3D2A", "-"),
    "snapkv": ("#D9822B", "-"),
    "vatp": ("#7C8A96", "-"),
}
PALETTE = ["#0E7C6B", "#2E6FAC", "#8A4FB0", "#A06C1E", "#3E9E5A", "#C2477A", "#4B5563"]
METRICS = ["needle_retention_mean", "contains", "em", "answer_nll", "answer_token_acc",
           "key_over_value_retention", "role_retention.delimiter", "role_retention.key",
           "role_retention.value", "compression_ratio", "kv_bytes"]


def arm_color(arm: str, idx: int) -> tuple[str, str]:
    return ARM_STYLE.get(arm, (PALETTE[idx % len(PALETTE)], "-"))


# Review 1, item 21: figures must use the same arm names as the tables, so a
# reader cannot confuse the oracle result with the probe result. The raw keys
# (rc_quota:paper_no_key and the rest) stay as the lookup keys; only what is
# printed changes.
ARM_LABEL = {
    "full": "full cache",
    "h2o": "H2O",
    "snapkv": "SnapKV",
    "vatp": "VATP",
}


def arm_label(arm: str, role_source: str | None = None) -> str:
    if arm in ARM_LABEL:
        return ARM_LABEL[arm]
    base = "RC-Quota" if arm.startswith("rc_quota") else (
        "RC-Mult" if arm.startswith("rc_snapkv") else arm.split(":")[0])
    if role_source in ("oracle", "probe"):
        base += "-" + role_source.capitalize()
    if arm.endswith("+en"):
        base += " (exposure-norm.)"
    if "alpha_key_002" in arm:
        base += r" ($\alpha_{KEY}$=0.02)"
    return base


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=FS_TITLE, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=FS_LABEL, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(labelsize=7.5, colors=MUTED)
    ax.grid(color=RULE, lw=0.5, alpha=0.6)


def line_panel(ax, table, metric, arms, budgets, quant, role_source=None):
    scored = [a for a in arms if a != "full"]
    for i, arm in enumerate(arms):
        color, ls = arm_color(arm, scored.index(arm) if arm in scored else 0)
        if arm == "full":
            cell = next((e for e in table if e["arm"] == "full" and e["quant"] == quant), None)
            if cell and cell[metric]["mean"] is not None:
                ax.axhline(cell[metric]["mean"], color=color, ls="--", lw=1.1, label="full cache")
            continue
        pts = [(b, next((e for e in table if e["arm"] == arm and e["budget"] == b and e["quant"] == quant), None))
               for b in budgets]
        pts = [(b, e[metric]) for b, e in pts if e and e[metric]["mean"] is not None]
        if not pts:
            continue
        xs = [b for b, _ in pts]
        ys = [c["mean"] for _, c in pts]
        err = [c["half"] or 0.0 for _, c in pts]
        ax.errorbar(xs, ys, yerr=err, color=color, ls=ls, lw=1.4, marker="o",
                    ms=3.5, capsize=2.5, label=arm_label(arm, role_source))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default="figures/eval")
    ap.add_argument("--role-budget", type=float, default=None, help="budget for the role-retention panel")
    ap.add_argument("--formats", default=None,
                    help="comma list to restrict to, e.g. json,xml. The sweeps do not all "
                         "cover the same formats: 'core'/'quant' run json+xml while 'formats' "
                         "adds six more for four arms only. Plotting the union puts curves "
                         "built on different prompt populations on one axis, so the lines are "
                         "not comparable. Pass the common set for the headline figures.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load_rows(args.jsonl)
    if args.formats:
        keep = {f.strip() for f in args.formats.split(",") if f.strip()}
        rows = [r for r in rows if r.get("format") in keep]
        if not rows:
            raise SystemExit(f"no rows left after --formats {sorted(keep)}")
        print(f"restricted to formats {sorted(keep)}: {len(rows)} rows, "
              f"{len({r['sample_id'] for r in rows})} prompts")
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    quants = list(dict.fromkeys(r["quant"] for r in rows))
    budgets = sorted({r["budget"] for r in rows if r["arm"] != "full"})
    # role_source MUST be in the group key. The 'probe' sweep re-runs the same
    # (arm, budget, quant) cells as 'core' with predicted roles instead of oracle
    # ones; without it the two are averaged together and every oracle number is
    # dragged toward the (worse) probe number.
    table = to_table(rows, ["quant", "arm", "budget", "role_source"], METRICS)
    by_format = to_table(rows, ["format", "quant", "arm", "budget", "role_source"],
                         ["needle_retention_mean", "contains"])

    # The figures show one role source at a time; summary.json/md keep both.
    sources = list(dict.fromkeys(r.get("role_source") for r in rows))
    main_source = "oracle" if "oracle" in sources else (sources[0] if sources else None)
    fig_table = [e for e in table if e["role_source"] == main_source]

    # 1. retention vs budget (fp)
    fig, ax = plt.subplots(figsize=(FULL_W, 3.8))
    line_panel(ax, fig_table, "needle_retention_mean", arms, budgets, "fp")
    _style(ax, "Did the answer survive eviction?", "KV budget (fraction of prompt kept)",
           "answer tokens still cached")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=FS_LEGEND, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "retention_vs_budget.png"), dpi=200)
    plt.close(fig)

    # 2. accuracy vs budget, one panel per precision.
    #
    # Review 1, item 11: the earlier version drew every arm at every precision,
    # five panels of eight curves, and the reviewer could not read it. It now
    # shows the three precisions that carry the argument and only the arms the
    # comparison is actually between. The dropped arms (h2o, the +delim
    # variants) remain in the full grid written below for the supplement, so
    # nothing is lost, it is just no longer in the headline figure.
    HEADLINE_QUANTS = [q for q in ("fp", "int4", "int2") if q in quants]
    # Exactly the five the reviewer asked for: the two strongest role-blind
    # baselines, the two role mechanisms under the headline configuration, and
    # the full-cache reference. The exposure-normalised (+en) and
    # alpha_key=0.02 variants are ablations and belong in the supplement.
    HEADLINE_ARMS = [a for a in arms
                     if a == "full"
                     or a in ("snapkv", "vatp")
                     or a in ("rc_snapkv:suppress_key", "rc_quota:paper_no_key")]
    PANEL_TITLE = {"fp": "fp16", "int4": "INT4", "int2": "INT2"}

    ncols = min(3, len(HEADLINE_QUANTS))
    nrows = math.ceil(len(HEADLINE_QUANTS) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(FULL_W, 2.75 * nrows),
                             squeeze=False)
    flat = [a for row in axes for a in row]
    for ax, q in zip(flat, HEADLINE_QUANTS):
        line_panel(ax, fig_table, "contains", HEADLINE_ARMS, budgets, q, main_source)
        _style(ax, f"({'abc'[HEADLINE_QUANTS.index(q)]}) {PANEL_TITLE.get(q, q)}",
               "KV budget (fraction of prompt kept)", "contains gold answer")
        ax.set_ylim(-0.02, 1.05)
    for ax in flat[len(HEADLINE_QUANTS):]:   # hide any unused cell in the last row
        ax.set_visible(False)
    # One shared legend under the grid: inside the first panel it sits on top
    # of the curves it is labelling.
    handles, labels = flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=FS_LEGEND, frameon=False, loc="lower center",
               ncol=min(6, max(1, len(labels))), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(os.path.join(args.out, "accuracy_vs_budget.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig)

    # 3. role retention at one budget (fp)
    rb = args.role_budget if args.role_budget is not None else budgets[len(budgets) // 2]
    # Review 1, items 11 and 21: the same five arms as the other figures, under
    # the same names. Ten columns of raw arm keys was unreadable, and the
    # ablation arms belong in the supplement with the rest of them.
    scored = [a for a in HEADLINE_ARMS if a != "full"]
    cells = {a: next((e for e in fig_table if e["arm"] == a and e["budget"] == rb and e["quant"] == "fp"), None)
             for a in scored}
    # Arms never run at this budget (the exposure sweep only covers 0.1/0.2) would
    # otherwise occupy labelled but empty columns, reading as "kept nothing".
    scored = [a for a in scored if cells.get(a)]
    cells = {a: cells[a] for a in scored}
    fig, ax = plt.subplots(figsize=(FULL_W, 3.9))
    width = 0.26
    for j, role in enumerate(["delimiter", "key", "value"]):
        xs = [i + (j - 1) * width for i in range(len(scored))]
        ys = [(cells[a][f"role_retention.{role}"]["mean"] or 0.0) if cells[a] else 0.0 for a in scored]
        ax.bar(xs, ys, width=width, color=ROLE_COLORS[role], label=role, zorder=3)
    ax.axhline(rb, color=MUTED, lw=0.9, ls=":", zorder=4, label=f"random eviction ({rb:.0%})")
    ax.set_xticks(range(len(scored)))
    ax.set_xticklabels([arm_label(a, main_source) for a in scored],
                       rotation=12, ha="right", fontsize=FS_TICK)
    for i, a in enumerate(scored):
        c = cells[a]
        if c and c["key_over_value_retention"]["mean"] is not None:
            ax.text(i, 0.96, f"K/V {c['key_over_value_retention']['mean']:.2f}x", ha="center", fontsize=FS_ANNOT,
                    color=INK, bbox=dict(fc="white", ec="none", pad=0.6))
    _style(ax, f"Which roles each policy keeps (budget {rb:.0%}, fp)", "", "fraction of role's tokens kept")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=FS_LEGEND, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "role_retention.png"), dpi=200)
    plt.close(fig)

    # 4. quantization interaction
    low = [q for q in quants if q != "fp"]
    interactions = []
    if low:
        fig, ax = plt.subplots(figsize=(FULL_W, 3.6))
        cand = [a for a in scored if a != "vatp"]
        width = 0.8 / max(1, len(low) * len(budgets))
        k = 0
        for q in low:
            for b in budgets:
                vals = [interaction_effect(rows, a, q, "answer_nll", b) for a in cand]
                for a, v in zip(cand, vals):
                    interactions.append({"arm": a, "quant": q, "budget": b, "metric": "answer_nll", **v})
                # A cell with no data must not be drawn as a zero-height bar: that is
                # indistinguishable from a measured "no interaction" result. Many
                # (quant, budget) pairs are never run -- e.g. the mixed sweep has no
                # vatp arm, so every int4+delim/int2+delim cell is empty by construction.
                drawn = [(i, v) for i, v in enumerate(vals) if v["mean"] is not None]
                if not drawn:
                    k += 1
                    continue
                offset = (k - (len(low) * len(budgets) - 1) / 2) * width
                ax.bar([i + offset for i, _ in drawn], [v["mean"] for _, v in drawn], width=width,
                       yerr=[v["half"] or 0.0 for _, v in drawn], capsize=2, label=f"{q} @ {b:.0%}",
                       color=PALETTE[k % len(PALETTE)], zorder=3)
                k += 1
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(cand)))
        ax.set_xticklabels(cand, rotation=25, ha="right", fontsize=FS_TICK)
        # Eviction is decided from full-precision prefill attention, so quantization never
        # changes WHICH tokens survive -- retention is identical by construction. The only
        # channel left is damage to the kept values, which shows up in the answer loss.
        _style(ax, "Does quantization hurt role-aware eviction more than VATP?", "",
               "Δ answer loss vs VATP\n(quant − fp; below 0 = hurt less)")
        ax.legend(fontsize=FS_LEGEND, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "quant_interaction.png"), dpi=200)
        plt.close(fig)

    # 5. quality vs actual memory -- the only fair view when precision settings
    # cost different amounts (protecting delimiters keeps ~38% of JSON tokens at
    # full precision, so it buys quality with bytes rather than for free).
    #
    # Review 1, item 12. The reviewer could not read the earlier version. The
    # frontier is the result; everything else is context, so everything else
    # is drawn as context: small, grey and unlabelled.
    if len(quants) > 1:
        MARKER = {"full": "*", "snapkv": "o", "vatp": "^"}

        def marker_for(a: str) -> str:
            if a in MARKER:
                return MARKER[a]
            if a.startswith("rc_quota"):
                return "s"          # budget quotas
            if a.startswith("rc_snapkv"):
                return "D"          # score multipliers
            return "x"

        def method_label(a: str) -> str:
            if a == "full":
                return "full cache"
            if a.startswith("rc_quota"):
                return "RC-Quota"
            if a.startswith("rc_snapkv"):
                return "RC-Mult"
            return ARM_LABEL.get(a, a.split(":")[0])

        fig, ax = plt.subplots(figsize=(FULL_W, 4.2))
        pts = []
        for q in HEADLINE_QUANTS:
            for a in HEADLINE_ARMS:
                for bnd in ([1.0] if a == "full" else budgets):
                    e = next((x for x in fig_table if x["arm"] == a and x["budget"] == bnd
                              and x["quant"] == q), None)
                    if not e or e["kv_bytes"]["mean"] is None or e["answer_nll"]["mean"] is None:
                        continue
                    pts.append({"x": e["kv_bytes"]["mean"] / 1e6,
                                "y": e["answer_nll"]["mean"],
                                "arm": a, "budget": bnd, "quant": q,
                                "qi": HEADLINE_QUANTS.index(q)})
        if pts:
            # Pareto frontier: no other point is both cheaper and better.
            def dominated(p):
                return any(o["x"] <= p["x"] and o["y"] <= p["y"] and o is not p
                           and (o["x"] < p["x"] or o["y"] < p["y"]) for o in pts)

            front = sorted([p for p in pts if not dominated(p)], key=lambda p: p["x"])
            rest = [p for p in pts if dominated(p)]

            # context, drawn back
            for p in rest:
                ax.scatter(p["x"], p["y"], s=16, marker=marker_for(p["arm"]),
                           color="#C7CDD3", zorder=2, linewidths=0)

            # the result, drawn front
            ax.plot([p["x"] for p in front], [p["y"] for p in front],
                    color=INK, lw=1.3, zorder=3, alpha=0.8)
            for p in front:
                ax.scatter(p["x"], p["y"], s=62, marker=marker_for(p["arm"]),
                           color=PALETTE[p["qi"] % len(PALETTE)], zorder=4,
                           linewidths=0.8, edgecolors="white")
            # Short labels, always up and to the right of their own point.
            # Offsetting left to dodge a collision made labels read as
            # belonging to the point on their left, which is worse than the
            # collision. The method is carried by the marker and the legend,
            # so the label only has to carry budget and precision; the caption
            # states that the frontier is RC-Quota throughout.
            for i, p in enumerate(front):
                if p["arm"] == "full":
                    tag = "full cache"
                else:
                    tag = f"{p['budget']:.0%}"
                    if not p["arm"].startswith("rc_quota"):
                        tag = f"{method_label(p['arm'])} {tag}"
                ax.annotate(f"{tag}\n{PANEL_TITLE.get(p['quant'], p['quant'])}",
                            (p["x"], p["y"]), fontsize=FS_ANNOT, color=INK,
                            xytext=(7, 6 if i % 2 == 0 else -18),
                            textcoords="offset points", linespacing=1.15)

            ax.set_xscale("log")
            ax.set_xticks([20, 50, 100, 200, 400, 800])
            ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
            # A log axis also lays down minor ticks at 3x, 4x, 6x and labels
            # them, which collides with the round numbers set above.
            ax.xaxis.set_minor_locator(mticker.NullLocator())
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_xlim(min(p["x"] for p in pts) * 0.75,
                        max(p["x"] for p in pts) * 1.35)

            from matplotlib.lines import Line2D
            prec = [Line2D([], [], ls="", marker="o", ms=6,
                           color=PALETTE[i % len(PALETTE)],
                           label=PANEL_TITLE.get(q, q))
                    for i, q in enumerate(HEADLINE_QUANTS)]
            prec.append(Line2D([], [], ls="", marker="o", ms=4, color="#C7CDD3",
                               label="dominated"))
            meth = [Line2D([], [], ls="", marker=m, ms=6, color=MUTED, label=lab)
                    for lab, m in (("full cache", "*"), ("SnapKV", "o"), ("VATP", "^"),
                                   ("RC-Quota", "s"), ("RC-Mult", "D"))]
            first = ax.legend(handles=prec, fontsize=FS_LEGEND, frameon=False, title="storage",
                              title_fontsize=FS_LEGEND, loc="upper left",
                              bbox_to_anchor=(1.01, 1.0))
            ax.add_artist(first)
            ax.legend(handles=meth, fontsize=FS_LEGEND, frameon=False, title="method",
                      title_fontsize=FS_LEGEND, loc="upper left",
                      bbox_to_anchor=(1.01, 0.55))

        _style(ax, "Answer quality against the memory actually used",
               "KV cache (MB, log scale, incl. quantization metadata)",
               "answer loss (lower is better)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "quality_vs_memory.png"), dpi=200,
                    bbox_inches="tight")
        plt.close(fig)

    # paired advantages over the baselines (fp)
    paired = []
    for a in scored:
        for base in ("h2o", "vatp"):
            if a == base:
                continue
            for b in budgets:
                for metric in ("needle_retention_mean", "contains"):
                    paired.append({"arm": a, "baseline": base, "budget": b, "metric": metric,
                                   **paired_difference(rows, a, base, metric, where={"budget": b, "quant": "fp"})})

    summary = {"n_rows": len(rows), "n_samples": len({r["sample_id"] for r in rows}), "arms": arms,
               "quants": quants, "budgets": budgets, "table": table, "by_format": by_format,
               "paired_vs_baseline_fp": paired, "quant_interaction": interactions,
               "model": rows[0].get("model") if rows else None}
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    md = markdown_table(table, ["quant", "arm", "budget", "role_source"],
                        ["needle_retention_mean", "contains", "em", "answer_nll", "key_over_value_retention"])
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    print(f"\nwrote figures and summary to {args.out}")
    best = sorted((p for p in paired if p["metric"] == "needle_retention_mean" and p["baseline"] == "vatp"
                   and p["mean"] is not None), key=lambda p: -p["mean"])[:5]
    print("\nlargest paired retention gains over VATP (fp):")
    for p in best:
        print(f"  {p['arm']:<32} budget {p['budget']:<4} {fmt_ci(p)}  (n={p['n']})")


if __name__ == "__main__":
    main()
