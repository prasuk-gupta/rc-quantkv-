"""Two figures for the Review 2 results: long context, and the attention backend.

Both are computed from the banked rows, never from the tables, so a figure
cannot drift from the numbers it illustrates. Every proportion carries a
Wilson 95% interval. That is the point of these two figures rather than a
decoration: the long-context comparison is n=50 per cell on a single seed, and
without intervals the reader sees a rise from +0.12 to +0.30 and reads an
amplification that the difference-in-differences test did not support.

Wilson is used instead of the normal approximation because several cells sit
at or near 0.02, where the normal interval runs below zero and is worthless.

Usage:
    python scripts/plot_review2_figures.py --out paper
"""

from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, RULE = "#101A22", "#5F707A", "#C4D0D6"
# Same arm colours as plot_results.py, so a reader moving between figures
# does not have to relearn them.
ARM_COLOR = {
    "snapkv": "#A06C1E",
    "rc_snapkv:suppress_key": "#8A4FB0",
    "rc_quota:paper_no_key": "#0E7C6B",
    "full": "#4B5563",
}
ARM_LABEL = {
    "snapkv": "SnapKV",
    "rc_snapkv:suppress_key": "RC-Mult-Oracle",
    "rc_quota:paper_no_key": "RC-Quota-Oracle",
    "full": "full cache",
}
FULL_W = 7.16
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND = 10, 9, 8, 8

ARMS = ["snapkv", "rc_snapkv:suppress_key", "rc_quota:paper_no_key"]


def load(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval. Returns (point, low, high)."""
    if n == 0:
        return (float("nan"),) * 3
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def cell(rows, arm, budget):
    sub = [r for r in rows
           if r["arm"] == arm and r["budget"] == budget
           and r["quant"] == "fp" and r["role_source"] == "oracle"]
    if not sub:
        return None
    hits = sum(1 for r in sub if r["em"] >= 0.5)
    point, lo, hi = wilson(hits, len(sub))
    kept = sorted(r["kept_tokens"] for r in sub)[len(sub) // 2]
    return {"p": point, "lo": lo, "hi": hi, "n": len(sub), "kept": kept}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=FS_TITLE, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=FS_LABEL, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, color=MUTED)
    ax.tick_params(labelsize=FS_TICK, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.grid(True, axis="y", color=RULE, lw=0.6, alpha=0.5)
    ax.set_axisbelow(True)


def figure_longctx(out: str) -> None:
    panels = [
        ("(a) $4{,}096$-token prompts", "artifacts/anchor_sdpa_4k.jsonl"),
        ("(b) $16{,}384$-token prompts", "artifacts/longctx_sdpa_16k_matched.jsonl"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.1), sharey=True)
    for ax, (title, path) in zip(axes, panels):
        rows = load(path)
        if not rows:
            ax.set_visible(False)
            continue
        budgets = sorted({r["budget"] for r in rows if r["arm"] in ARMS})
        for arm in ARMS:
            xs, ys, los, his = [], [], [], []
            for b in budgets:
                c = cell(rows, arm, b)
                if c is None:
                    continue
                xs.append(c["kept"])
                ys.append(c["p"])
                los.append(c["p"] - c["lo"])
                his.append(c["hi"] - c["p"])
            if not xs:
                continue
            ax.errorbar(xs, ys, yerr=[los, his], marker="o", ms=4.5, lw=1.8,
                        capsize=3, color=ARM_COLOR[arm], label=ARM_LABEL[arm])
        style(ax, title, "retained tokens", "exact match")
        ax.set_xscale("log")
        ax.set_xticks([207, 414, 828, 1242])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        # A log axis draws its own decade minor labels, which land on top of
        # the four kept-token ticks that are the whole point of the axis.
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.get_xaxis().set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(-0.05, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=FS_LEGEND, frameon=False,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    path = os.path.join(out, "longctx_matched.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def figure_backend(out: str) -> None:
    """Full-cache accuracy under each backend. The full arm evicts nothing, so
    every bar measures the same quantity and the pairs should match."""
    # Each pair must be measured on the SAME documents, or the comparison is
    # between prompt sets and not between backends. The Qwen eager file holds
    # 200 prompts and the SDPA file 50, so the eager bar is restricted to the
    # 50 the two share. tab_backend reports the wider eager set separately.
    restrict = {r["sample_id"] for r in load("artifacts/anchor_sdpa_4k.jsonl")}
    specs = [
        ("Qwen2.5-7B\neager", "artifacts/r2_qwen7b_main.jsonl", restrict),
        ("Qwen2.5-7B\nSDPA", "artifacts/anchor_sdpa_4k.jsonl", None),
        ("Phi-3-mini\neager", "artifacts/phi3_eager_none.jsonl", None),
        ("Phi-3-mini\nSDPA", "artifacts/phi3_sdpa_none.jsonl", None),
    ]
    labels, points, los, his, ns = [], [], [], [], []
    for label, path, keep in specs:
        rows = [r for r in load(path)
                if r["arm"] == "full" and r["quant"] == "fp"
                and (keep is None or r["sample_id"] in keep)]
        if not rows:
            continue
        # The Qwen eager file holds the full arm at several budgets, but the
        # full arm evicts nothing, so one budget's worth is the measurement
        # and repeating it would fake the sample size.
        seen, uniq = set(), []
        for r in rows:
            if r["sample_id"] in seen:
                continue
            seen.add(r["sample_id"])
            uniq.append(r)
        hits = sum(1 for r in uniq if r["em"] >= 0.5)
        p, lo, hi = wilson(hits, len(uniq))
        labels.append(label)
        points.append(p)
        los.append(p - lo)
        his.append(hi - p)
        ns.append(len(uniq))

    fig, ax = plt.subplots(figsize=(FULL_W * 0.62, 3.1))
    colors = ["#A06C1E", "#0E7C6B", "#A06C1E", "#0E7C6B"]
    xs = range(len(labels))
    ax.bar(xs, points, color=colors, width=0.62, zorder=2)
    ax.errorbar(xs, points, yerr=[los, his], fmt="none", ecolor=INK,
                capsize=4, lw=1.4, zorder=3)
    for x, p, n, hi_off in zip(xs, points, ns, his):
        ax.text(x, 0.03, f"n={n}", ha="center", fontsize=FS_TICK, color="white",
                zorder=4)
        ax.text(x, p + hi_off + 0.035, f"{p:.2f}", ha="center", fontsize=FS_TICK,
                color=INK, zorder=4)
    style(ax, "", "", "exact match, uncompressed cache")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=FS_TICK)
    ax.set_ylim(0, 1.12)
    fig.tight_layout()
    path = os.path.join(out, "backend_effect.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    import matplotlib.ticker  # noqa: F401  (used via matplotlib.ticker above)
    figure_longctx(args.out)
    figure_backend(args.out)
