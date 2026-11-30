"""Regenerate every table and figure in the paper from the results file.

Review 1, item 23: the reviewer asked for "one command reproducing each
table". This is that command.

    python scripts/reproduce.py              # regenerate everything
    python scripts/reproduce.py --check      # regenerate and diff, change nothing

--check is the useful one in CI or before a submission: it copies the current
paper/ artefacts aside, regenerates them, and reports any that differ. A
difference means the committed paper no longer matches the results file, which
is exactly the drift that put a 20%-budget figure under a 30%-budget caption
in an earlier draft.

What this does NOT regenerate is the results file itself. Producing
results/ablation_Phi-3-mini-4k-instruct.jsonl takes a GPU and several hours;
see REPRODUCE.md for that command. This script covers everything downstream
of it, which is every number and every figure in the paper.
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
JSONL = ROOT / "results" / "ablation_Phi-3-mini-4k-instruct.jsonl"
PY = sys.executable

# Every step, in dependency order. Each is (description, argv, [outputs]).
STEPS: list[tuple[str, list[str], list[str]]] = [
    (
        "statistics from the raw results",
        [PY, "scripts/report_numbers.py", str(JSONL),
         "--out", "figures/week4/numbers_phi3.json"],
        ["figures/week4/numbers_phi3.json"],
    ),
    (
        "per-role retention at the 30% budget",
        [PY, "scripts/make_retention_table.py", str(JSONL),
         "--budget", "0.3", "--out", "figures/week4/role_retention.json"],
        ["figures/week4/role_retention.json"],
    ),
    (
        "all 12 LaTeX tables",
        ["node", "scripts/make_paper_tables.js"],
        [f"paper/tab_{n}.tex" for n in
         ("formats", "setup", "main", "paired", "precision", "density", "probe",
          "probe_vs_snapkv", "retention", "quantcost", "bias", "probequality")],
    ),
    (
        "result figures",
        # --formats: the sweeps do not all cover the same formats, so the
        #   headline figures use the common json+xml set.
        # --role-budget: must match the caption in results.tex. Leaving it to
        #   the default picks the middle budget, which is 20%, not 30%.
        [PY, "scripts/plot_results.py", str(JSONL), "--out", "paper",
         "--formats", "json,xml", "--role-budget", "0.3"],
        ["paper/accuracy_vs_budget.png", "paper/quality_vs_memory.png",
         "paper/role_retention.png", "paper/retention_vs_budget.png"],
    ),
    (
        "architecture diagrams",
        [PY, "scripts/make_report_figures.py", "--out", "paper"],
        ["paper/dfd.png", "paper/flowchart.png"],
    ),
]

BUILD = ["pdflatex -interaction=nonstopmode main.tex",
         "bibtex main",
         "pdflatex -interaction=nonstopmode main.tex",
         "pdflatex -interaction=nonstopmode main.tex"]


def run(desc: str, argv: list[str]) -> None:
    print(f"  {desc}")
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"FAILED: {' '.join(argv)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="regenerate into a copy and report differences")
    args = ap.parse_args()

    if not JSONL.exists():
        raise SystemExit(f"results file missing: {JSONL}\nSee REPRODUCE.md.")

    outputs = [o for _, _, outs in STEPS for o in outs]

    saved: dict[str, str] = {}
    if args.check:
        tmp = tempfile.mkdtemp(prefix="rcq_check_")
        for o in outputs:
            src = ROOT / o
            if src.exists():
                dst = Path(tmp) / Path(o).name
                shutil.copy2(src, dst)
                saved[o] = str(dst)
        print(f"  saved {len(saved)} existing artefacts for comparison\n")

    for desc, argv, _ in STEPS:
        run(desc, argv)

    print()
    if not args.check:
        print(f"  regenerated {len(outputs)} artefacts")
        print("\n  now rebuild the PDF:")
        for c in BUILD:
            print(f"    cd paper && {c}")
        return

    differing = []
    for o in outputs:
        before = saved.get(o)
        now = ROOT / o
        if before is None:
            differing.append((o, "did not exist before"))
        elif not now.exists():
            differing.append((o, "was not regenerated"))
        elif not filecmp.cmp(before, str(now), shallow=False):
            differing.append((o, "CHANGED"))

    if differing:
        print(f"  {len(differing)} of {len(outputs)} artefacts differ:\n")
        for o, why in differing:
            print(f"    {why:<24} {o}")
        print("\n  The committed paper does not match the results file.")
        raise SystemExit(1)

    print(f"  all {len(outputs)} artefacts reproduce byte for byte")


if __name__ == "__main__":
    main()
