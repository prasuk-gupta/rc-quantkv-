"""Render the Week 3 report figures: DFD, pipeline flowchart, bias funnel.

Written with matplotlib primitives rather than graphviz so the report can be
regenerated anywhere the project's venv runs, with no system-level graph tooling.

    python scripts/make_report_figures.py --out figures/
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK = "#101A22"
SOFT = "#35454F"
MUTED = "#5F707A"
RULE = "#C4D0D6"
DELIM = "#7C8A96"
KEY = "#A06C1E"
VALUE = "#0E7C6B"
CRIT = "#AE3D2A"
SURF = "#FFFFFF"
SUNK = "#EDF1F3"

FONT = {"family": "DejaVu Sans"}
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 200})


# --------------------------------------------------------------------------- #
def box(ax, x, y, w, h, label, sub=None, fc=SURF, ec=RULE, lw=1.2, fs=8.5,
        tc=INK, rounded=0.02, bold=True):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.004,rounding_size={rounded}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
    )
    ty = y + h / 2 + (0.012 if sub else 0)
    ax.text(x + w / 2, ty, label, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", zorder=3)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.020, sub, ha="center", va="center",
                fontsize=max(8, fs - 1.6), color=MUTED, zorder=3)


def store(ax, x, y, w, h, label, sub=None):
    """Open-ended data-store symbol (Gane-Sarson style)."""
    ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor=SUNK,
                                    edgecolor="none", zorder=2))
    ax.plot([x, x + w], [y + h, y + h], color=SOFT, lw=1.4, zorder=3)
    ax.plot([x, x + w], [y, y], color=SOFT, lw=1.4, zorder=3)
    ax.text(x + w / 2, y + h / 2 + (0.011 if sub else 0), label, ha="center",
            va="center", fontsize=8, color=INK, fontweight="bold", zorder=4)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.019, sub, ha="center", va="center",
                fontsize=8, color=MUTED, zorder=4)


def arrow(ax, p, q, label=None, color=SOFT, style="-|>", lw=1.2, off=0.0,
          fs=6.8, rad=0.0, la="center"):
    ax.add_patch(
        FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11,
                        color=color, lw=lw, zorder=4,
                        connectionstyle=f"arc3,rad={rad}",
                        shrinkA=2, shrinkB=3)
    )
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx, my + off, label, ha=la, va="center", fontsize=fs,
                color=MUTED, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.9))


def finish(fig, ax, path, title=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10.5, color=INK, fontweight="bold", pad=8)
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------------------- #
def figure_dfd(path):
    """Level-1 data flow diagram."""
    fig, ax = plt.subplots(figsize=(9.0, 5.2))

    EW, EH = 0.155, 0.105          # external entity
    PW, PH = 0.165, 0.098          # process
    SW, SH = 0.165, 0.080          # data store

    # ---- external entities (left in, right out) ----
    box(ax, 0.005, 0.805, EW, EH, "Schema-dense", "prompt (JSON/XML)",
        fc="#EAF3F1", ec=VALUE, fs=8)
    box(ax, 0.005, 0.075, EW, EH, "User query", '"value of key X?"',
        fc="#EAF3F1", ec=VALUE, fs=8)
    box(ax, 0.845, 0.245, 0.150, EH, "Answer", "+ cache metrics",
        fc="#EAF3F1", ec=VALUE, fs=8)

    # ---- processes ----
    box(ax, 0.225, 0.808, PW, PH, "1.0  Tokenise", "+ role labels", fs=8)
    box(ax, 0.225, 0.640, PW, PH, "2.0  Prefill", "layer-1 states", fs=8)
    box(ax, 0.470, 0.640, PW, PH, "3.0  Role probe", "Linear(H, 3)", fs=8, ec=VALUE)
    box(ax, 0.470, 0.432, PW, PH, "4.0  Score", "S x ||v|| x w_role", fs=8)
    box(ax, 0.470, 0.100, PW, PH, "5.0  Evict", "keep top-B", fs=8)
    box(ax, 0.660, 0.100, PW, PH, "6.0  Quantise", "INT4 / INT2", fs=8,
        ec=CRIT, fc="#FBF0EE")
    box(ax, 0.660, 0.430, PW, PH, "7.0  Decode", "generate answer", fs=8)

    # ---- data stores ----
    # "13 KB" was the Qwen pilot probe (2,691 parameters), left over in a
    # diagram that describes the Phi-3 headline pipeline. Phi-3 has
    # d_model = 3072, so the probe is 3072*3+3 = 9,219 parameters. The
    # parameter count is stated instead of a byte size, because the byte size
    # depends on the storage dtype and the text gives it.
    store(ax, 0.470, 0.812, SW, SH, "D1  Probe weights", "9,219 parameters")
    store(ax, 0.225, 0.108, SW, SH, "D2  KV cache", "K, V, roles, scores")
    store(ax, 0.660, 0.690, SW, SH, "D3  Results", "EM, bytes, tok/s")

    a = arrow
    # entity -> 1.0
    a(ax, (0.160, 0.858), (0.225, 0.858), "raw text", off=0.030)
    # 1.0 -> 2.0
    a(ax, (0.307, 0.808), (0.307, 0.740), "token ids", off=0.0, la="left", fs=6.8)
    # 2.0 -> 3.0
    a(ax, (0.390, 0.689), (0.470, 0.689), "hidden states", off=0.030)
    # D1 -> 3.0
    a(ax, (0.552, 0.812), (0.552, 0.740), "probe weights", off=0.0, la="left", fs=6.8)
    # 3.0 -> 4.0
    a(ax, (0.552, 0.640), (0.552, 0.532), "role ids", off=0.0, la="left", fs=6.8)
    # 4.0 -> 5.0
    a(ax, (0.552, 0.432), (0.552, 0.200), "importance scores", off=0.0,
      la="left", fs=6.8)
    # D2 <-> 5.0  (separate lanes so labels never collide)
    a(ax, (0.390, 0.170), (0.470, 0.170), "K, V, roles", off=0.028)
    a(ax, (0.470, 0.126), (0.390, 0.126), "survivors", off=-0.028)
    # user query -> 5.0
    a(ax, (0.083, 0.075), (0.083, 0.035), None, style="-")
    a(ax, (0.083, 0.035), (0.552, 0.035), "query tokens", off=0.024, style="-")
    a(ax, (0.552, 0.035), (0.552, 0.100), None)
    # 5.0 -> 6.0 -> 7.0
    a(ax, (0.635, 0.149), (0.660, 0.149), "kept KV", off=0.068)
    a(ax, (0.743, 0.198), (0.743, 0.430), "packed KV", off=0.0, la="left", fs=6.8)
    # 7.0 -> D3, 7.0 -> answer
    a(ax, (0.743, 0.528), (0.743, 0.690), "metrics", off=0.0, la="left", fs=6.8)
    a(ax, (0.825, 0.455), (0.900, 0.350), None, rad=-0.25)

    ax.text(0.005, 0.975, "Level-1 DFD - RC-QuantKV inference path", fontsize=11.5,
            color=INK, fontweight="bold")
    ax.text(0.005, 0.930,
            "Rounded box = process    Open bar = data store    "
            "Teal = external entity    Red = this project's contribution",
            fontsize=8, color=MUTED)
    finish(fig, ax, path)


# --------------------------------------------------------------------------- #
def figure_flowchart(path):
    """Execution flowchart, prefill through decode."""
    fig, ax = plt.subplots(figsize=(7.4, 8.6))

    def term(ax, x, y, w, h, label, fc="#EAF3F1", ec=VALUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.004,rounding_size=0.03",
                     facecolor=fc, edgecolor=ec, lw=1.4, zorder=2))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=8.5, color=INK, fontweight="bold", zorder=3)

    def dec(ax, x, y, w, h, label, sub=None):
        cx, cy = x + w / 2, y + h / 2
        ax.add_patch(mpatches.Polygon(
            [(cx, y + h), (x + w, cy), (cx, y), (x, cy)],
            closed=True, facecolor="#FBF6EC", edgecolor=KEY, lw=1.3, zorder=2))
        ax.text(cx, cy + (0.008 if sub else 0), label, ha="center", va="center",
                fontsize=8.5, color=INK, fontweight="bold", zorder=3)
        if sub:
            ax.text(cx, cy - 0.014, sub, ha="center", va="center", fontsize=8,
                    color=MUTED, zorder=3)

    # Review 2. Boxes widened from 0.40 to 0.48 because the subtitle font was
    # raised to 8 pt so the diagram stays legible at its printed size; at the
    # old width the longest subtitles ran past the box edge.
    W, X = 0.48, 0.26
    term(ax, X, 0.940, W, 0.042, "START  ·  schema-dense prompt")
    box(ax, X, 0.872, W, 0.048, "Tokenise prompt", "fast tokenizer + offsets", fs=8)
    box(ax, X, 0.804, W, 0.048, "Prefill forward pass",
        "attn_implementation = eager", fs=8)
    box(ax, X, 0.736, W, 0.048, "Extract layer-1 hidden states", "h[1]  (T, H)", fs=8)
    box(ax, X, 0.668, W, 0.048, "Role probe  ->  role id per token",
        "0 delim  ·  1 key  ·  2 value", fs=8, ec=VALUE)
    box(ax, X, 0.600, W, 0.048, "Accumulate attention  S_i",
        "and value norms  ||v_i||_1", fs=8)
    box(ax, X, 0.532, W, 0.048, "Score  =  S_i x ||v_i||_1 x w_role(i)",
        "w from configs/policy_variants.yaml", fs=8)

    dec(ax, X - 0.015, 0.436, W + 0.03, 0.074, "cache length > budget?")
    box(ax, X, 0.352, W, 0.048, "Force-keep sinks + recent window",
        "first 4  ·  last 32-64", fs=8)
    box(ax, X, 0.284, W, 0.048, "Evict lowest-scoring positions",
        "reorder K, V, roles, scores together", fs=8, ec=CRIT)

    dec(ax, X - 0.015, 0.188, W + 0.03, 0.074, "quantisation enabled?")
    box(ax, X, 0.104, W, 0.048, "Quantise KV  ·  INT4 / INT2",
        "per-channel K  ·  per-token V  ·  fp16 residual", fs=8, ec=CRIT,
        fc="#FBF0EE")
    box(ax, X, 0.036, W, 0.048, "Decode next token", "append to cache, repeat", fs=8)
    term(ax, X + 0.03, -0.036, W - 0.06, 0.042, "END  ·  answer + metrics")

    def down(y0, y1, x=0.50, label=None):
        arrow(ax, (x, y0), (x, y1), label, off=0.0)

    for y0, y1 in [(0.940, 0.920), (0.872, 0.852), (0.804, 0.784),
                   (0.736, 0.716), (0.668, 0.648), (0.600, 0.580),
                   (0.532, 0.510), (0.436, 0.400), (0.352, 0.332),
                   (0.284, 0.262), (0.188, 0.152), (0.104, 0.084),
                   (0.036, 0.006)]:
        down(y0, y1)

    ax.text(0.515, 0.418, "yes", fontsize=8, color=MUTED)
    ax.text(0.515, 0.170, "yes", fontsize=8, color=MUTED)

    # "no" bypass paths
    arrow(ax, (0.715, 0.473), (0.80, 0.473), None, rad=0)
    arrow(ax, (0.80, 0.473), (0.80, 0.084), None, style="-", rad=0)
    arrow(ax, (0.80, 0.084), (0.715, 0.060), None, rad=0)
    ax.text(0.723, 0.489, "no", fontsize=8, color=MUTED)

    arrow(ax, (0.715, 0.225), (0.775, 0.225), None)
    arrow(ax, (0.775, 0.225), (0.775, 0.060), None, style="-")
    arrow(ax, (0.775, 0.060), (0.715, 0.060), None)
    ax.text(0.722, 0.241, "no", fontsize=8, color=MUTED)

    # decode loop back
    arrow(ax, (0.30, 0.060), (0.215, 0.060), None)
    arrow(ax, (0.215, 0.060), (0.215, 0.624), None, style="-")
    arrow(ax, (0.215, 0.624), (0.30, 0.624), None)
    ax.text(0.205, 0.34, "decode loop  ·  probe + score only, no re-prefill",
            rotation=90, ha="center", va="center", fontsize=8, color=MUTED)

    ax.text(0.02, 0.995, "RC-QuantKV execution flowchart", fontsize=11,
            color=INK, fontweight="bold")
    ax.set_ylim(-0.06, 1.0)
    ax.set_xlim(0, 1)
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------------------- #
def figure_bias(path, analysis: dict | None = None):
    """The bias funnel: what survives each methodological control."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.25, 1]}
    )

    labels = [
        "Raw attention\n(incl. BOS sinks)",
        "− first 4 positions\n(evictable only)",
        "− causal-mask exposure\n(role effect alone)",
        "− VATP value-norm term\n(what is left to fix)",
    ]
    vals = [5.02, 1.86, 1.43, 1.13]
    cols = [DELIM, DELIM, DELIM, VALUE]

    ypos = range(len(vals))[::-1]
    ax1.barh(list(ypos), vals, color=cols, height=0.6, zorder=3)
    ax1.axvline(1.0, color=CRIT, lw=1.1, ls="--", zorder=4)
    ax1.text(1.04, 3.42, "parity", fontsize=7, color=CRIT)
    for y, v in zip(ypos, vals):
        ax1.text(v + 0.10, y, f"{v:.2f}x", va="center", fontsize=8.5,
                 color=INK, fontweight="bold")
    ax1.set_yticks(list(ypos))
    ax1.set_yticklabels(labels, fontsize=7.6, color=SOFT)
    ax1.set_xlim(0, 6.0)
    ax1.set_xlabel("delimiter attention ÷ value attention", fontsize=8, color=SOFT)
    ax1.set_title("What survives each control", fontsize=9.5, color=INK,
                  fontweight="bold", loc="left")
    for s in ("top", "right", "left"):
        ax1.spines[s].set_visible(False)
    ax1.spines["bottom"].set_color(RULE)
    ax1.tick_params(axis="x", labelsize=7, colors=MUTED)
    ax1.grid(axis="x", color=RULE, lw=0.5, alpha=0.6, zorder=0)

    # Right: per-role comparison
    roles = ["delimiter", "key", "value"]
    h2o = [1.86, 1.19, 1.00]
    vatp = [1.47, 1.20, 1.00]
    x = range(len(roles))
    ax2.bar([i - 0.19 for i in x], h2o, width=0.36, color=DELIM,
            label="H2O (attention only)", zorder=3)
    ax2.bar([i + 0.19 for i in x], vatp, width=0.36, color=VALUE,
            label="VATP (attn × ||v||)", zorder=3)
    ax2.axhline(1.0, color=CRIT, lw=1.1, ls="--", zorder=4)
    for i, (a, b) in enumerate(zip(h2o, vatp)):
        ax2.text(i - 0.19, a + 0.035, f"{a:.2f}", ha="center", fontsize=7, color=INK)
        ax2.text(i + 0.19, b + 0.035, f"{b:.2f}", ha="center", fontsize=7, color=INK)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(roles, fontsize=8, color=SOFT)
    ax2.set_ylim(0, 2.25)
    ax2.set_ylabel("over-ranking vs value", fontsize=8, color=SOFT)
    ax2.set_title("Effective over-ranking by policy", fontsize=9.5, color=INK,
                  fontweight="bold", loc="left")
    ax2.legend(fontsize=7, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax2.spines[s].set_color(RULE)
    ax2.tick_params(labelsize=7, colors=MUTED)
    ax2.grid(axis="y", color=RULE, lw=0.5, alpha=0.6, zorder=0)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    ap.add_argument("--analysis", default="results/bias_analysis_qwen05b.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    analysis = None
    if os.path.exists(args.analysis):
        analysis = json.load(open(args.analysis, encoding="utf-8"))

    figure_dfd(os.path.join(args.out, "dfd.png"))
    figure_flowchart(os.path.join(args.out, "flowchart.png"))
    figure_bias(os.path.join(args.out, "bias.png"), analysis)


if __name__ == "__main__":
    main()
