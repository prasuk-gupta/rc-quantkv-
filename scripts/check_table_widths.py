"""Measure every single-column table against the text column width.

A table wider than \columnwidth does not error -- LaTeX just lets it run over
the gutter and print on top of the other column, which is how Tables IX, XIV,
XX, XXIII and XXIV came to overlap body text in the compiled PDF.

Writes paper/_measure.tex, compiles it, and reports each table's natural width
next to the column width. Exit code 1 if any single-column table is too wide.

    python scripts/check_table_widths.py
"""
import glob
import io
import os
import re
import subprocess
import sys

B = chr(92)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(HERE, "paper")

PREAMBLE = [
    B + "documentclass[conference]{IEEEtran}",
    B + "usepackage{booktabs,amsmath,amssymb,graphicx,multirow,array,xcolor}",
    B + "begin{document}",
]


def body_of(path):
    """Return (sizecmd, tabular) for a single-column table file, else None."""
    s = io.open(path, encoding="utf8").read()
    if (B + "begin{table}") not in s:
        return None  # table* spans both columns already
    m = re.search(re.escape(B + "begin{tabular}") + r".*?" + re.escape(B + "end{tabular}"),
                  s, re.S)
    if not m:
        return None
    size = ""
    for cmd in ("footnotesize", "scriptsize", "small", "tiny"):
        if B + cmd in s:
            size = B + cmd + " "
            break
    return size, m.group(0)


def main():
    files = sorted(glob.glob(os.path.join(PAPER, "tab_*.tex")))
    picked = []
    lines = list(PREAMBLE)
    for f in files:
        got = body_of(f)
        if not got:
            continue
        size, tab = got
        picked.append(os.path.basename(f))
        lines.append(B + "sbox0{" + size + tab + "}")
        lines.append(B + "typeout{TABWIDTH %s %s %s}"
                     % (os.path.basename(f), B + "the" + B + "wd0",
                        B + "the" + B + "columnwidth"))
    lines.append(B + "end{document}")

    src = os.path.join(PAPER, "_measure.tex")
    io.open(src, "w", encoding="utf8").write("\n".join(lines))
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "_measure.tex"],
                   cwd=PAPER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    log = io.open(os.path.join(PAPER, "_measure.log"),
                  encoding="utf8", errors="replace").read()
    bad = []
    print("%-26s %10s %10s" % ("table", "width", "column"))
    for m in re.finditer(r"TABWIDTH (\S+) ([\d.]+)pt ([\d.]+)pt", log):
        name, w, col = m.group(1), float(m.group(2)), float(m.group(3))
        flag = ""
        if w > col:
            flag = "  <-- TOO WIDE by %.1fpt" % (w - col)
            bad.append((name, w, col))
        print("%-26s %9.1fpt %9.1fpt%s" % (name, w, col, flag))

    for f in ("_measure.tex", "_measure.log", "_measure.aux", "_measure.pdf"):
        p = os.path.join(PAPER, f)
        if os.path.exists(p):
            os.remove(p)

    print()
    if bad:
        print("%d table(s) overflow the column and will print over the other one:"
              % len(bad))
        for n, w, c in bad:
            print("   %s (%.1fpt vs %.1fpt)" % (n, w, c))
        return 1
    print("all %d single-column tables fit." % len(picked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
