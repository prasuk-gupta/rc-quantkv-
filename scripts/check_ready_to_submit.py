"""Final pre-submission gate. Exits non-zero if the paper is not ready.

Checks, in order of how badly each would embarrass us:
  1. No PLACEHOLDER-PENDING marker survives in any .tex. A failed or
     unfinished run must not leave a table that merely looks plausible.
  2. The compiled PDF has no undefined references, no errors, no overfull
     boxes, and no stray control-word text such as "oindent".
  3. Appendix cross-references read "Appendix X", never "Section X".
  4. Every generated table still matches its artifacts (--check scripts).

    python scripts/check_ready_to_submit.py
"""
import glob
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(HERE, "paper")

CHECKERS = [
    "scripts/analyse_probe_margin.py",
    "scripts/analyse_prose_control.py",
    "scripts/analyse_matched_contrast.py",
    "scripts/make_item11_table.py",
]

# Control words that, if they appear bare in the PDF text, mean a backslash
# was lost somewhere in an edit.
#
# "ef{" is here because "ref{" was not enough: a lost backslash in \ref leaves
# the literal text "ef{sec:results:cost}" in the PDF, which contains "ef{" but
# not "ref{". That escaped this gate once and a reviewer caught it instead.
# Only brace-anchored or unambiguous fragments belong here: bare "imes" and
# "pprox" would match the ordinary words "times" and "approximately".
STRAY = ("oindent", "extsc{", "medskip", "textbf{", "emph{", "ref{", "ef{",
         "egin{", "rac{", "ootnote{")

# A shell heredoc silently turns \r \t \b \f \a \v \n inside a LaTeX command
# into the corresponding control byte, which produces exactly the class of bug
# above. Any of these bytes in a source file means an edit corrupted it.
CORRUPT_BYTES = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def fail(msg, problems):
    problems.append(msg)
    print("  FAIL  " + msg)


def main():
    problems = []

    print("1. placeholder markers")
    hits = []
    for f in glob.glob(os.path.join(PAPER, "*.tex")):
        s = io.open(f, encoding="utf8", errors="replace").read()
        if "PLACEHOLDER-PENDING" in s:
            hits.append(os.path.basename(f))
    if hits:
        fail("placeholder still present in: " + ", ".join(hits), problems)
    else:
        print("  ok    no placeholder tables remain")

    print("1b. source integrity")
    hurt = []
    for f in sorted(glob.glob(os.path.join(PAPER, "*.tex"))):
        raw = io.open(f, "rb").read()
        for m in CORRUPT_BYTES.finditer(raw):
            hurt.append("%s byte 0x%02x at offset %d"
                        % (os.path.basename(f), raw[m.start()], m.start()))
        txt = raw.decode("utf8", "replace")
        for i, line in enumerate(txt.splitlines(), 1):
            stripped = line.lstrip()
            for w in ("ef{", "egin{", "extsc{", "rac{", "ootnote{"):
                if stripped.startswith(w):
                    hurt.append("%s:%d starts with %r (lost backslash)"
                                % (os.path.basename(f), i, w))
    if hurt:
        for h in hurt[:10]:
            fail("corrupted source: " + h, problems)
    else:
        print("  ok    no control bytes or orphaned control words in sources")

    print("2. compile health")
    log = os.path.join(PAPER, "main.log")
    if not os.path.exists(log):
        fail("paper/main.log missing -- has it been compiled?", problems)
    else:
        t = io.open(log, encoding="utf8", errors="replace").read()
        pages = re.search(r"main\.pdf \((\d+) pages", t)
        for name, pat in (("undefined references",
                           r"Warning: Reference .* undefined"),
                          ("errors", r"(?m)^! "),
                          ("overfull boxes", r"Overfull .hbox")):
            n = len(re.findall(pat, t))
            if n:
                fail("%d %s" % (n, name), problems)
            else:
                print("  ok    no %s" % name)
        print("  ..    %s pages" % (pages.group(1) if pages else "unknown"))

    print("3. PDF text")
    pdf = os.path.join(PAPER, "main.pdf")
    txt = ""
    if os.path.exists(pdf):
        try:
            txt = subprocess.run(["pdftotext", pdf, "-"], capture_output=True,
                                 text=True, errors="replace").stdout
        except Exception as exc:
            print("  ..    pdftotext unavailable (%s)" % type(exc).__name__)
    if txt:
        for w in STRAY:
            if w in txt:
                fail("stray control-word text %r in the PDF" % w, problems)
        # Appendix refs are checked against main.aux rather than by scanning the
        # PDF for "Section A-F": that pattern was written when there were six
        # appendices, silently stops covering any added later, and "Section I"
        # collides with the roman-numbered Section I of the body.
        # The appendix labels are exactly the \label{}s defined in appendix.tex,
        # which is where \appendices puts them. Reading them from main.aux by
        # looking for a single-capital number does not work: IEEEtran numbers
        # body sections with roman numerals, so Section V matches [A-Z] too.
        appx = os.path.join(PAPER, "appendix.tex")
        appendix_labels = set()
        if os.path.exists(appx):
            atxt = io.open(appx, encoding="utf8", errors="replace").read()
            appendix_labels = {m for m in re.findall(r"\\label\{(sec:[^}]+)\}", atxt)}
        if not appendix_labels:
            print("  ..    no appendix labels found in appendix.tex")
        else:
            wrong = []
            for f in sorted(glob.glob(os.path.join(PAPER, "*.tex"))):
                body = io.open(f, encoding="utf8", errors="replace").read()
                for lab in appendix_labels:
                    for m in re.finditer(
                            r"Sections?~\\ref\{" + re.escape(lab) + r"\}", body):
                        wrong.append("%s -> %s" % (os.path.basename(f), lab))
            if wrong:
                for w in wrong[:8]:
                    fail("appendix ref reads 'Section': " + w, problems)
            else:
                print("  ok    all %d appendix refs read 'Appendix X'"
                      % len(appendix_labels))
        if not any(fail_ for fail_ in () ):
            pass
        if all(w not in txt for w in STRAY):
            print("  ok    no stray control words")

    print("3b. the reviewer-facing .docx")
    docx = os.path.join(HERE, "build", "RC-QuantKV_turnitin.docx")
    if not os.path.exists(docx):
        print("  ..    build/RC-QuantKV_turnitin.docx not built yet")
    else:
        import zipfile
        xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf8")
        plain = re.sub(r"<[^>]+>", "", xml)
        broken = sorted(set(re.findall(r"\[(?:sec|tab|fig|eq|alg):[^\]]*\]",
                                       plain)))
        if broken:
            fail("broken refs in the .docx: %s" % ", ".join(broken[:5]),
                 problems)
        else:
            print("  ok    no broken [tab:...] style refs")
        # Numbers must survive an extractor that drops Office math: that is
        # how "where $12$ to $48\%$ of tokens" became "where to of tokens".
        nm = re.sub(r"<m:oMath[ >].*?</m:oMath>", "", xml, flags=re.S)
        nm = re.sub(r"<m:oMathPara[ >].*?</m:oMathPara>", "", nm, flags=re.S)
        flat = re.sub(r"[ \t]+", " ", re.sub(r"<[^>]+>", "", nm))
        holes = re.findall(
            r"[a-z,] {2,}(?:of|to|at|budget|more|than|and)\b", flat)
        if holes:
            fail("%d dropped-math hole(s) in the .docx text" % len(holes),
                 problems)
        else:
            print("  ok    numbers survive an Office-math-dropping extractor")

    print("4. the mail draft")
    md = os.path.join(HERE, "docs", "mail_draft_to_professor.md")
    if not os.path.exists(md):
        fail("docs/mail_draft_to_professor.md missing -- run make_mail_draft.py",
             problems)
    else:
        body = io.open(md, encoding="utf8", errors="replace").read()
        left = re.findall(r"\{[A-Za-z0-9_:][^}]*\}", body)
        if left:
            fail("mail draft has %d unfilled slot(s): %s"
                 % (len(left), ", ".join(sorted(set(left)))), problems)
        else:
            print("  ok    no unfilled slots")

    print("5. generated tables match their artifacts")
    for c in CHECKERS:
        p = os.path.join(HERE, c)
        if not os.path.exists(p):
            print("  ..    %s absent, skipped" % c)
            continue
        r = subprocess.run([sys.executable, p, "--check"], cwd=HERE,
                           capture_output=True, text=True, errors="replace")
        if r.returncode:
            fail("%s --check failed: %s" % (c, (r.stderr or "").strip()[:120]),
                 problems)
        else:
            print("  ok    %s" % c)

    print("")
    if problems:
        print("NOT READY: %d problem(s)" % len(problems))
        for p in problems:
            print("  - " + p)
        return 1
    print("READY TO SUBMIT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
