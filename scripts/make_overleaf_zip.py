"""Build build/overleaf_update.zip: everything Overleaf needs to compile, nothing else.

The zip is flat, matching the existing Overleaf project layout. Before writing
it the script resolves every \\input and \\includegraphics reachable from
main.tex and fails if any of them is missing from the set, so an incomplete
upload cannot be produced silently.
"""
import io
import os
import re
import sys
import zipfile

B = chr(92)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
OUT = os.path.join(ROOT, "build", "overleaf_update.zip")

KEEP_EXT = (".tex", ".bib", ".png", ".pdf_tex", ".cls", ".sty")
SKIP = {"README.md", "summary.json", "summary.md"}


def resolve():
    """Walk \\input from main.tex and collect every file the build touches."""
    needed = set()
    missing = []
    seen = set()
    stack = ["main.tex"]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        path = os.path.join(PAPER, name)
        if not os.path.exists(path):
            missing.append(name)
            continue
        needed.add(name)
        txt = io.open(path, encoding="utf8", errors="replace").read()
        txt = re.sub(r"(?m)(?<!\\)%.*$", "", txt)       # drop comments
        for m in re.finditer(re.escape(B) + r"(?:input|include)\{([^}]+)\}", txt):
            t = m.group(1).strip()
            stack.append(t if t.endswith(".tex") else t + ".tex")
        for m in re.finditer(re.escape(B) + r"includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt):
            g = m.group(1).strip()
            cands = [g] if os.path.splitext(g)[1] else [g + e for e in (".png", ".pdf", ".jpg")]
            hit = next((c for c in cands if os.path.exists(os.path.join(PAPER, c))), None)
            if hit:
                needed.add(hit)
            else:
                missing.append(g)
        for m in re.finditer(re.escape(B) + r"bibliography\{([^}]+)\}", txt):
            for b in m.group(1).split(","):
                b = b.strip()
                b = b if b.endswith(".bib") else b + ".bib"
                if os.path.exists(os.path.join(PAPER, b)):
                    needed.add(b)
                else:
                    missing.append(b)
    return needed, missing


def main():
    needed, missing = resolve()
    if missing:
        sys.stderr.write("MISSING, refusing to build:\n")
        for m in sorted(set(missing)):
            sys.stderr.write("  " + m + "\n")
        return 1

    # Ship the .bbl too, so the project still typesets if bibtex is not run.
    if os.path.exists(os.path.join(PAPER, "main.bbl")):
        needed.add("main.bbl")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(needed):
            z.write(os.path.join(PAPER, name), name)

    size = os.path.getsize(OUT)
    tex = sum(1 for n in needed if n.endswith(".tex"))
    png = sum(1 for n in needed if n.endswith(".png"))
    print("wrote %s" % OUT)
    print("  files : %d  (%d tex, %d png, bib, bbl)" % (len(needed), tex, png))
    print("  size  : %.0f KB" % (size / 1024.0))
    print("  all \\input and \\includegraphics targets resolved")
    for n in sorted(needed):
        print("    " + n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
