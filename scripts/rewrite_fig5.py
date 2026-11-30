"""Replace the quality-versus-memory figure block in plot_results.py.

Review 1, item 12. The previous pass moved the legends out and labelled only
the frontier, which helped, but the plot was still busy: five precisions of
colour, every dominated point drawn at full strength, and one 725 MB outlier
stretching the axis so that the interesting low-memory region was squeezed
into the left fifth.

This version makes the frontier the only thing the eye lands on:

  * only fp16, INT4 and INT2 (the +delim mixed-precision arms are the
    ablation the paper reports as Pareto dominated, so they belong in the
    supplement, not the headline figure)
  * dominated points drawn small and light grey, with no labels
  * frontier points drawn full size, coloured by precision, joined by a
    line, and labelled
  * log x-axis, so a 30 MB cache and a 700 MB cache can share an axis
    without flattening everything below 100 MB

The figure is still built from the same table; nothing about the numbers
changes, only what is emphasised.
"""

import re

PATH = r"C:\Sem7\NLP\Project\rc_quantkv\scripts\plot_results.py"

NEW = '''    # 5. quality vs actual memory -- the only fair view when precision settings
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

        fig, ax = plt.subplots(figsize=(7.2, 4.2))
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
            for i, p in enumerate(front):
                tag = method_label(p["arm"])
                if p["arm"] != "full":
                    tag += f"@{p['budget']:.0%}"
                ax.annotate(f"{tag}\\n{PANEL_TITLE.get(p['quant'], p['quant'])}",
                            (p["x"], p["y"]), fontsize=6.2, color=INK,
                            xytext=(6, 7 if i % 2 == 0 else -17),
                            textcoords="offset points", linespacing=1.15)

            ax.set_xscale("log")
            ax.set_xticks([20, 50, 100, 200, 400, 800])
            ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())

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
            first = ax.legend(handles=prec, fontsize=7, frameon=False, title="storage",
                              title_fontsize=7, loc="upper left",
                              bbox_to_anchor=(1.01, 1.0))
            ax.add_artist(first)
            ax.legend(handles=meth, fontsize=7, frameon=False, title="method",
                      title_fontsize=7, loc="upper left",
                      bbox_to_anchor=(1.01, 0.55))

        _style(ax, "Answer quality against the memory actually used",
               "KV cache (MB, log scale, incl. quantization metadata)",
               "answer loss (lower is better)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "quality_vs_memory.png"), dpi=200,
                    bbox_inches="tight")
        plt.close(fig)
'''

src = open(PATH, encoding="utf-8").read().split("\n")

start = next(i for i, l in enumerate(src) if "# 5. quality vs actual memory" in l)
end = next(i for i, l in enumerate(src) if i > start and l.strip() == "plt.close(fig)")

print(f"  replacing lines {start + 1}..{end + 1}")
out = "\n".join(src[:start]) + "\n" + NEW + "\n".join(src[end + 1:])

# mticker is needed for the log-axis tick labels
if "import matplotlib.ticker as mticker" not in out:
    out = out.replace("import matplotlib.pyplot as plt",
                      "import matplotlib.pyplot as plt\nimport matplotlib.ticker as mticker", 1)
    print("  added the matplotlib.ticker import")

open(PATH, "w", encoding="utf-8").write(out)
print(f"  wrote {PATH}")
