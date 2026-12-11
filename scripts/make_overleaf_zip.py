"""Rebuild build/overleaf_update.zip from whatever paper/ actually contains.

    python scripts/make_overleaf_zip.py

Why this exists. The previous zip was assembled from a hand-written file list
and silently went stale: appendix.tex, tab_prose.tex and tab_probemargin.tex
were added to the paper afterwards and were missing from it, which would have
broken the Overleaf compile with undefined references and a missing \\input.
This script enumerates the directory instead, so a new table or section is
picked up with no list to remember to update.

main.bbl is included deliberately: Overleaf does not always re-run bibtex on
upload, and shipping the .bbl makes the first compile there match the local
one.

It also fails loudly if a file \\input by main.tex is not going into the zip.
"""
import io
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(HERE, "paper")
OUT = os.path.join(HERE, "build", "overleaf_update.zip")

KEEP = (".tex", ".bib", ".png", ".pdf", ".bbl", ".cls", ".bst")
# Build by-products Overleaf regenerates itself; shipping them is noise and
# a stale .aux can confuse its first compile.
SKIP_EXT = (".aux", ".log", ".out", ".blg", ".synctex.gz", ".toc", ".lof",
            ".lot", ".fls", ".fdb_latexmk")


def inputs_of(path):
    """Every file main.tex (recursively) pulls in via \\input."""
    seen, stack = set(), [path]
    while stack:
        p = stack.pop()
        if not os.path.exists(p):
            continue
        txt = io.open(p, encoding="utf8", errors="replace").read()
        for name in re.findall(r"\\input\{([^}]+)\}", txt):
            name = name.strip()
            fn = name if name.endswith(".tex") else name + ".tex"
            if fn not in seen:
                seen.add(fn)
                stack.append(os.path.join(PAPER, fn))
    return seen


def main():
    if not os.path.isdir(PAPER):
        raise SystemExit("no paper/ directory at %s" % PAPER)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    names = []
    for fn in sorted(os.listdir(PAPER)):
        full = os.path.join(PAPER, fn)
        if not os.path.isfile(full):
            continue
        if fn.endswith(SKIP_EXT):
            continue
        if fn == "main.pdf":          # the output, not a source
            continue
        if fn.endswith(KEEP):
            names.append(fn)

    needed = inputs_of(os.path.join(PAPER, "main.tex"))
    missing = sorted(n for n in needed if n not in names)
    if missing:
        raise SystemExit(
            "refusing to write the zip: main.tex inputs these files but they "
            "are not being included: %s" % ", ".join(missing))

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in names:
            z.write(os.path.join(PAPER, fn), fn)

    print("wrote %s | %d files" % (OUT, len(names)))
    for fn in ("appendix.tex", "tab_prose.tex", "tab_probemargin.tex"):
        print("   %-22s %s" % (fn, "present" if fn in names else "MISSING"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
