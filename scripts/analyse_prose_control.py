"""Analyse the prose control and emit paper/tab_prose.tex (round 3, item 3).

Implements the 2026-12-11 pre-registration and its two amendments exactly:

  * Budgets 0.5 and 0.7. Budget 0.3 was excluded in advance because the
    selection pilot put SnapKV at 0.000 there, and a non-superiority test
    against a floored baseline passes for free.
  * HEADROOM RULE (amendment 1): a budget carries a claim only if SnapKV
    mean `contains` lies in [0.10, 0.90]. Outside it the budget is reported
    and explicitly labelled uninformative.
  * TWO METRICS (amendment 2). `contains` is the registered primary and is
    underpowered by construction at this n -- roughly 465 documents per
    budget would be needed -- so it is reported with its CI and never
    described as establishing absence. `needle_retention_mean` is
    continuous, far better conditioned, and was registered in advance as
    the measure that carries the non-superiority claim.
  * delta = +0.05 throughout. Non-superiority holds when the UPPER bound of
    the 95% CI on quota minus snapkv falls below delta.

    python scripts/analyse_prose_control.py [--check]
"""
import argparse
import io
import json
import math
import os
import sys

B = chr(92)
DELTA = 0.05
BUDGETS = (0.5, 0.7)
HEADROOM = (0.10, 0.90)
NEED_N = 465          # documents per budget the accuracy test would need
QUOTA = "rc_quota:paper_no_key"
PAPER_TOKENIZER = "microsoft/Phi-3-mini-4k-instruct"
# The model the prose control was actually evaluated on.
EVAL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(HERE, "artifacts")
OUT = os.path.join(HERE, "paper", "tab_prose.tex")

METRICS = [
    ("contains",
     "Answer accuracy (registered primary; underpowered at this $n$)"),
    ("needle_retention_mean",
     "Needle retention (registered in advance as carrying the claim)"),
]


def rows(name):
    p = os.path.join(ART, name)
    if not os.path.exists(p):
        raise SystemExit("missing artifact: " + p)
    return [json.loads(l) for l in io.open(p, encoding="utf8") if l.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def paired(rs, budget, metric):
    q = {r["sample_id"]: r.get(metric) for r in rs
         if r["arm"] == QUOTA and abs(r["budget"] - budget) < 1e-9}
    s = {r["sample_id"]: r.get(metric) for r in rs
         if r["arm"] == "snapkv" and abs(r["budget"] - budget) < 1e-9}
    ks = sorted(set(q) & set(s))
    return [(q[k], s[k]) for k in ks
            if q[k] is not None and s[k] is not None]


def diff_ci(pairs):
    d = [a - b for a, b in pairs]
    n = len(d)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), n
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    return m, m - 1.96 * se, m + 1.96 * se, n


def _block(blocks, want):
    for b in blocks:
        if b.get("model") == want:
            return b
    return None


def density(want=None):
    """Densities for one tokenizer.

    Default is the Phi-3 row, which is the one comparable with the published
    density table and so serves as calibration. Pass want=EVAL_MODEL for the
    densities of the tokenizer that actually produced the evaluated sample ---
    that is the honest figure for a caption describing this run.
    """
    p = os.path.join(ART, "r3_prose_density.json")
    d = json.load(io.open(p, encoding="utf8"))
    blocks = d.get("tokenizers") or []
    chosen = _block(blocks, want or PAPER_TOKENIZER)
    if chosen is None and want is None and blocks:
        chosen = blocks[0]
    if chosen is None:
        raise SystemExit(
            "no tokenizer block for %r in r3_prose_density.json"
            % (want or PAPER_TOKENIZER))
    return {r["format"]: r for r in chosen["formats"]}, chosen["model"]


def build():
    rs = rows("r3_prose.jsonl")
    # Calibration densities (Phi-3, comparable with the published table) and
    # the densities of the tokenizer that produced the evaluated sample. The
    # caption must quote the latter; the former is only the cross-check.
    dens, tok_name = density()
    edens, eval_tok = density(EVAL_MODEL)
    pr_d = edens["prose"]
    csv_d = edens.get("csv", {})
    cal_pr = dens["prose"]

    full_acc = mean([r.get("contains") for r in rs if r["arm"] == "full"])

    lines = []
    verdicts = []
    for metric, title in METRICS:
        lines.append(B + "midrule")
        lines.append(B + "multicolumn{7}{l}{" + B + "emph{" + title + "}} "
                     + B + B)
        for bud in BUDGETS:
            pr = paired(rs, bud, metric)
            if not pr:
                continue
            sn_acc = mean([b for _, b in paired(rs, bud, "contains")])
            informative = HEADROOM[0] <= sn_acc <= HEADROOM[1]
            m, lo, hi, n = diff_ci(pr)
            ok = hi < DELTA
            if not informative:
                mark = B + "textit{uninf.}"
            else:
                mark = (B + "checkmark") if ok else "no"
            verdicts.append({"metric": metric, "budget": bud, "n": n,
                             "snapkv": mean([b for _, b in pr]),
                             "quota": mean([a for a, _ in pr]),
                             "diff": m, "lo": lo, "hi": hi,
                             "informative": informative, "supported": ok})
            lines.append("%.1f & %d & %.3f & %.3f & $%+.3f$ & "
                         "[$%+.3f$, $%+.3f$] & %s %s%s"
                         % (bud, n, mean([b for _, b in pr]),
                            mean([a for a, _ in pr]), m, lo, hi, mark, B, B))

    cap = ("The prose control, on %s with oracle roles. Delimiter density "
           "$%.3f$ on that model's own tokenizer, against $%.3f$ for csv, and "
           "no \\textsc{key} tokens at all; the Phi-3 tokenizer gives $%.3f$ "
           "for the same sample, which is the figure comparable with "
           "Table~\\ref{tab:density}. The registered claim is "
           "non-superiority, that the upper bound falls below $+%.2f$. The "
           "accuracy panel is underpowered by construction at this $n$ "
           "(about $%d$ documents per budget would be needed) and is reported "
           "for completeness; retention was registered in advance as the "
           "measure carrying the claim."
           % (eval_tok.split("/")[-1],
              pr_d["delimiter_density"],
              csv_d.get("delimiter_density", float("nan")),
              cal_pr["delimiter_density"], DELTA, NEED_N))

    tex = (
        "%% GENERATED by scripts/analyse_prose_control.py --- do not edit.\n"
        "%% Pre-registered 2026-12-11 with amendments 1 and 2; see\n"
        "%% docs/review2_tracking.md.\n"
        "%% Densities from the %s tokenizer.\n" % tok_name
        + "%% Full cache answers %.3f of questions on prose.\n" % full_acc
        + "%% Verify: python scripts/analyse_prose_control.py --check\n"
        # table* (full width): seven columns overflow a single column by
        # about 44pt, which LaTeX reports as an overfull hbox.
        + B + "begin{table*}[t]\n"
        + B + "caption{" + cap + "}\n"
        + B + "label{tab:prose}\n"
        + B + "centering\n" + B + "footnotesize\n"
        + B + "begin{tabular}{@{}ccccccc@{}}\n" + B + "toprule\n"
        # NOTE the doubled %% in 95\%%: the two adjacent literals are joined
        # before the % operator runs, so a single % here is read as a format
        # specifier and raises.
        + "Budget & $n$ & SnapKV & Quota & Diff. & 95\\%% CI & "
          "Upper $<+%.2f$ " % DELTA + B + B + "\n"
        + "\n".join(lines) + "\n"
        + B + "bottomrule\n" + B + "end{tabular}\n" + B + "end{table*}\n"
    )
    return tex, verdicts, full_acc, pr_d, csv_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    tex, verdicts, full_acc, pr_d, csv_d = build()
    if a.check:
        cur = io.open(OUT, encoding="utf8").read() if os.path.exists(OUT) else ""
        if cur != tex:
            sys.stderr.write("DRIFT: " + OUT + "\n")
            return 1
        print("tab_prose.tex matches the prose artifacts")
        return 0
    io.open(OUT, "w", encoding="utf8").write(tex)
    print("wrote " + OUT)
    print("")
    print("density (eval tokenizer): prose %.4f delim / %.4f key   "
          "csv %.4f / %.4f"
          % (pr_d["delimiter_density"], pr_d["key_density"],
             csv_d.get("delimiter_density", float("nan")),
             csv_d.get("key_density", float("nan"))))
    print("full cache contains = %.3f" % full_acc)
    print("")
    for v in verdicts:
        if not v["informative"]:
            note = "UNINFORMATIVE (SnapKV outside the headroom band)"
        elif v["supported"]:
            note = "non-superiority SUPPORTED"
        else:
            note = "non-superiority NOT supported"
        print("  %-22s budget %.1f  n=%3d  snapkv %.3f  quota %.3f  "
              "diff %+.4f  CI [%+.4f, %+.4f]  %s"
              % (v["metric"], v["budget"], v["n"], v["snapkv"], v["quota"],
                 v["diff"], v["lo"], v["hi"], note))
    return 0


if __name__ == "__main__":
    sys.exit(main())
