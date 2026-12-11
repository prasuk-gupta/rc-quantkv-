"""Make make_mail_draft.py refuse to emit a draft with any slot unfilled.

The existing guard only matched {lowercase:label} patterns, so the round-3
slots {R3_PROBE_RESULT}, {R3_PROSE_RESULT} and {R3_MAINPAGES} passed straight
through into a draft addressed to a reviewer. This adds:

  * {R3_MAINPAGES} resolved from the PDF itself (the page before the
    Supplementary Material heading), so it cannot drift from the artifact.
  * The two result paragraphs read from docs/_mail_r3_slots.json, which is
    written only after the runs finish.
  * A final catch-all: any remaining {...} aborts.

Idempotent.  python scripts/_patch_mail_guard.py
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(HERE, "scripts", "make_mail_draft.py")

HELPERS = '''
R3_SLOTS = os.path.join(HERE, "docs", "_mail_r3_slots.json")
PDF = os.path.join(HERE, "paper", "main.pdf")


def main_manuscript_pages():
    """Pages before the Supplementary Material heading, read from the PDF."""
    import subprocess
    for page in range(1, 60):
        r = subprocess.run(["pdftotext", "-f", str(page), "-l", str(page),
                            PDF, "-"], capture_output=True, text=True,
                           errors="replace")
        if "Supplementary Material" in (r.stdout or ""):
            return page - 1
    return None


def r3_slots():
    """The round-3 result paragraphs, written only after the runs finish."""
    if not os.path.exists(R3_SLOTS):
        return {}
    return json.load(io.open(R3_SLOTS, encoding="utf8"))

'''

OLD = '''    L = labels()
    missing = sorted({k for k in re.findall(r"\\{([a-z]+:[^}]*)\\}", body) if k not in L})
    if missing:
        sys.stderr.write("UNRESOLVED LABELS (recompile the paper?): %s\\n" % missing)
        return 1
    body = re.sub(r"\\{([a-z]+:[^}]*)\\}", lambda m: L[m.group(1)], body)
'''

NEW = '''    L = labels()
    missing = sorted({k for k in re.findall(r"\\{([a-z]+:[^}]*)\\}", body) if k not in L})
    if missing:
        sys.stderr.write("UNRESOLVED LABELS (recompile the paper?): %s\\n" % missing)
        return 1
    body = re.sub(r"\\{([a-z]+:[^}]*)\\}", lambda m: L[m.group(1)], body)

    # Round-3 slots. The page count comes from the PDF so it cannot drift;
    # the two result paragraphs come from a file written after the runs.
    pages = main_manuscript_pages()
    if pages:
        body = body.replace("{R3_MAINPAGES}", "%d pages" % pages)
    for k, v in r3_slots().items():
        if v and str(v).strip():
            body = body.replace("{" + k + "}", str(v).strip())

    # Catch-all: nothing with braces may reach a draft meant for a reviewer.
    left = sorted(set(re.findall(r"\\{[A-Za-z0-9_:][^}]*\\}", body)))
    if left:
        sys.stderr.write("UNFILLED SLOTS, refusing to write the draft: %s\\n"
                         % ", ".join(left))
        sys.stderr.write("Fill them in docs/_mail_r3_slots.json "
                         "(or recompile the paper for page counts).\\n")
        return 1
'''


def main():
    s = io.open(P, encoding="utf8").read()
    if "r3_slots()" in s:
        print("already patched; nothing to do")
        return 0
    if OLD not in s:
        sys.stderr.write("substitution block not found; not patching\n")
        return 1
    s = s.replace(OLD, NEW, 1)

    # insert the helpers just above def main()
    anchor = "def main():"
    s = s.replace(anchor, HELPERS.lstrip("\n") + "\n" + anchor, 1)

    if "import json" not in s:
        s = s.replace("import io", "import io\nimport json", 1)

    io.open(P, "w", encoding="utf8").write(s)
    print("patched: the mail generator now refuses any unfilled slot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
