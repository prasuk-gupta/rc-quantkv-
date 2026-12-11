"""Render docs/mail_draft_to_professor.md from docs/_mail_template.md.

Every {label} placeholder is resolved from paper/main.aux, so no section or
table number in the mail is ever typed by hand. {WORDS} comes from the actual
Turnitin docx and {NSPANS} from the span-metrics artifact.

Run with system python (the venv has no python-docx):
    python scripts/make_mail_draft.py
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUX = os.path.join(HERE, "paper", "main.aux")
TPL = os.path.join(HERE, "docs", "_mail_template.md")
OUT = os.path.join(HERE, "docs", "mail_draft_to_professor.md")
DOCX = os.path.join(HERE, "build", "RC-QuantKV_turnitin.docx")
SPANS = os.path.join(HERE, "artifacts", "r2_probe_spans.json")


def labels():
    txt = io.open(AUX, encoding="utf8", errors="replace").read()
    out = {}
    for m in re.finditer(r"newlabel\{([^}]*)\}\{\{([^}]*)\}", txt):
        v = m.group(2).replace(chr(92) + "mbox", "").replace("{", "").replace("}", "")
        out[m.group(1)] = v.replace(chr(92), "").strip()
    return out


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


def main():
    from docx import Document

    d = Document(DOCX)
    words = sum(len(p.text.split()) for p in d.paragraphs) + sum(
        len(c.text.split()) for t in d.tables for r in t.rows for c in r.cells
    )
    n_spans = json.load(io.open(SPANS, encoding="utf8"))["n_samples"]

    body = io.open(TPL, encoding="utf8").read()
    body = body.replace("{WORDS}", "{:,}".format(words))
    body = body.replace("{NSPANS}", str(n_spans))

    L = labels()
    missing = sorted({k for k in re.findall(r"\{([a-z]+:[^}]*)\}", body) if k not in L})
    if missing:
        sys.stderr.write("UNRESOLVED LABELS (recompile the paper?): %s\n" % missing)
        return 1
    body = re.sub(r"\{([a-z]+:[^}]*)\}", lambda m: L[m.group(1)], body)

    # Round-3 slots. The page count comes from the PDF so it cannot drift;
    # the two result paragraphs come from a file written after the runs.
    pages = main_manuscript_pages()
    if pages:
        body = body.replace("{R3_MAINPAGES}", "%d pages" % pages)
    for k, v in r3_slots().items():
        if v and str(v).strip():
            body = body.replace("{" + k + "}", str(v).strip())

    # Catch-all: nothing with braces may reach a draft meant for a reviewer.
    left = sorted(set(re.findall(r"\{[A-Za-z0-9_:][^}]*\}", body)))
    if left:
        sys.stderr.write("UNFILLED SLOTS, refusing to write the draft: %s\n"
                         % ", ".join(left))
        sys.stderr.write("Fill them in docs/_mail_r3_slots.json "
                         "(or recompile the paper for page counts).\n")
        return 1

    io.open(OUT, "w", encoding="utf8").write(body)
    print("wrote %s | %s words | spans n=%d" % (OUT, "{:,}".format(words), n_spans))
    return 0


if __name__ == "__main__":
    sys.exit(main())
