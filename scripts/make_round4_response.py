"""Build the point-by-point response to the reviewer's round-4 comments.

    python scripts/make_round4_response.py

One row per comment: what was asked, what changed, where it is, how it was
verified. His list numbers "1." twice, so there are ten items; they are
numbered here in the order he wrote them.
"""
from __future__ import annotations

import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "docs", "RC-QuantKV_response_to_round4.docx")

ITEMS = [
    ("1. Abstract formatting: numbers and symbols missing",
     "Fixed, and it was never wrong in the manuscript.",
     "The PDF always carried every figure. The loss happened in the .docx: "
     "pandoc wrapped each inline number as Office Math (OMML), and most text "
     "extractors drop OMML silently, which is exactly how “where $12$ to "
     "$48\\%$ of tokens” became “where to of tokens”. "
     "scripts/flatten_paper.py now renders simple inline math as literal text "
     "before pandoc sees it (1,352 spans converted; 63 genuinely structural "
     "ones stay as equations) and re-escapes LaTeX specials, so a converted "
     "“30%” cannot comment out the rest of a line.",
     "Verified two ways: pdftotext on page 1 of the PDF shows every number; "
     "and re-running the reviewer's failure mode, stripping all OMML from the "
     ".docx, now leaves zero gaps. The submission gate checks both on every "
     "run."),

    ("2. Shorten the paper; move detail to Supplementary Material",
     "Done, with honest numbers.",
     "The main manuscript went from 27 to 25 pages and from 20,937 to 18,960 "
     "words. Moved into the Supplementary Material, which grew from 5,889 to "
     "8,039 words: the random-baseline control, the low-density control, the "
     "span-level decision-margin diagnostic, and the probing / long-context "
     "background survey. The supplement sits after the references in the same "
     "compile, so every cross-reference still resolves.",
     "The 82 pages you measured is the single-column .docx; the typeset PDF "
     "is 35 pages, of which 25 are the manuscript and 10 the supplement. "
     "Further cutting would have to remove the prose control, the probe "
     "end-to-end result, the InfiniteBench run or the Mandal subsection, "
     "which are the parts you asked us to keep. If the target venue has a "
     "firm page limit, tell us the number and we will cut to it."),

    ("3. Do not repeat the novelty defence",
     "Done.",
     "It now appears in three places, each doing a different job: the novelty "
     "subsection in Section I-C, the attribution and comparison in "
     "Sections II-E and II-F, and a four-line reminder at the head of the "
     "Conclusion that points back to both. Deleted the duplicated "
     "“five moves” paragraph from "
     "the Methodology and retitled that subsection from “Novelty and "
     "system overview” to “System overview”; compressed the "
     "prior-art comparison in the Introduction to a pointer.",
     "Attribution at the point of use was deliberately kept everywhere: only "
     "the re-argument was removed, never a citation. The Methodology and "
     "Results now cite Mandal only where a specific setting or number comes "
     "from that work, never to re-argue the contribution. The Conclusion "
     "had no such reminder before; it was added because your note asks for "
     "one concise discussion reminder."),

    ("4. Keep the Mandal relationship transparent",
     "Kept, and strengthened in the abstract.",
     "“We take the allocator and the probing idea from that work, and "
     "neither is ours” survives verbatim in Section II-E. The abstract "
     "previously opened on “We make eviction role-conditional”, "
     "which could be read as claiming the idea; it now says the "
     "role-conditional allocator and the probing idea are not ours and names "
     "Mandal in the second sentence. The title was already neutral and is "
     "unchanged.",
     "No numbered citation was added to the abstract because IEEE style keeps "
     "abstracts citation-free; Section II carries the reference."),

    ("5. Be more conservative around “deployable”",
     "Done.",
     "Every use that described our own pipeline is now “learned-probe” "
     "or “deployment-oriented”, including the subsection title, which "
     "is now “The learned probe, end to end”. Four uses remain and "
     "are deliberate: two report Mandal's own claim, one is a source comment, "
     "and one is the caution that a good classifier is not by itself evidence "
     "of a deployable policy.",
     "Also rescoped the claim it supports: we now write that token-level "
     "classifier accuracy alone does not predict which probe survives the "
     "substitution, rather than that accuracy does not govern deployability. "
     "Two probes on two models cannot support the stronger statement."),

    ("6. Do not describe the system as production-ready",
     "Already held, and made prominent.",
     "The Conclusion states the work is “an algorithmic study of how role "
     "information should control cache allocation rather than as a "
     "deployment-ready system”, and the abstract now closes on the same "
     "point. The eager-attention and materialised-score overheads keep their "
     "own appendix.",
     "The sentence carrying this claim contained one of the two broken "
     "references listed at the end of this document; it now renders."),

    ("7. Keep the synthetic-data limitation prominent",
     "Done, and named as future work.",
     "The abstract now says the role labels come from a controlled synthetic "
     "generator. The Conclusion states that InfiniteBench removes part of the "
     "exposure but sits at a delimiter density of 0.060, below anything the "
     "method targets, and that what it cannot supply is a public task at high "
     "density — “Constructing one, or finding one, is the most direct "
     "way to close the remaining gap.”",
     "No new dataset was run, in line with your instruction not to require "
     "one."),

    ("8. Avoid causal wording for the budget-share mechanism",
     "Done.",
     "“The cause is measurable rather than inferred” became “the "
     "account we give of it rests on measurement rather than inference”; "
     "“what explains the result” became “the account the evidence "
     "favours”; “this account also explains” became “is also "
     "consistent with”; the abstract says “the budget-share account "
     "the evidence favours”; and the Introduction contribution is now "
     "“a revised account of the mechanism” rather than “a "
     "corrected mechanism”.",
     "The underlying measurements are unchanged; only the strength of the "
     "claim moved."),

    ("9. Retain the eager-attention caveat without overgeneralising",
     "Done.",
     "Added an explicit sentence to the backend appendix: because one of our "
     "two models shows the deficit and the other does not, this is a finding "
     "about Qwen2.5-7B under this backend and not a general property of eager "
     "attention, and it should not be read as a correction to apply to every "
     "eager-measured baseline. The abstract now attributes the 0.28 exact-match "
     "cost to Qwen2.5-7B by name.",
     "The Conclusion already framed the general question as an experiment "
     "worth running rather than a result; that framing is unchanged."),

    ("10. Final professional formatting pass",
     "Done, and the two broken references you predicted were real.",
     "The PDF compiles with zero undefined references, zero errors, zero "
     "overfull boxes and no missing characters; equation numbering is "
     "consistent (no starred or unnumbered displays); ± and × extract "
     "correctly as UTF-8. In the .docx, page margins were widened and the "
     "table font reduced so narrow columns stop splitting words, 15 broken "
     "“[eq:probe]”-style references were resolved to their real "
     "numbers, and one table that pandoc had silently dropped (taking its "
     "caption and leaving “[tab:memory]” at every reference) now "
     "renders: all 28 tables and 7 figures are present.",
     "“Section efsec:...” was a genuine defect, not an extraction "
     "artefact: an earlier edit had eaten the backslash of two \\ref commands, "
     "so they printed as literal text. Both are repaired. They had passed our "
     "checks because the stray-word list looked for “ref{” and the "
     "damage reads “ef{”; the gate now also scans sources for control "
     "bytes and orphaned control words, and we re-injected the bug to confirm "
     "it is caught."),
]

CLOSING = (
    "Verification run after every change: 656 tests pass; the submission gate "
    "reports READY TO SUBMIT; all four table generators still reproduce their "
    "tables from the stored artifacts, so no number in the paper was retyped "
    "or adjusted by hand. No previously reported result changed."
)


def main() -> None:
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)

    h = doc.add_paragraph()
    r = h.add_run("RC-QuantKV — response to the final review comments")
    r.bold = True
    r.font.size = Pt(15)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT

    sub = doc.add_paragraph()
    sr = sub.add_run(
        "Ten comments, answered in the order received. Each entry gives the "
        "change, where it is, and how it was checked.")
    sr.italic = True
    sr.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    for title, verdict, change, check in ITEMS:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        tr = p.add_run(title)
        tr.bold = True
        tr.font.size = Pt(11.5)

        v = doc.add_paragraph()
        vr = v.add_run(verdict)
        vr.bold = True
        vr.font.color.rgb = RGBColor(0x1F, 0x5C, 0x2E)

        c = doc.add_paragraph(change)
        c.paragraph_format.space_after = Pt(4)

        k = doc.add_paragraph()
        kr = k.add_run("Checked: ")
        kr.bold = True
        k.add_run(check)
        k.paragraph_format.space_after = Pt(2)

    doc.add_paragraph()
    f = doc.add_paragraph()
    fr = f.add_run(CLOSING)
    fr.italic = True

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print("wrote %s (%d items)" % (OUT, len(ITEMS)))


if __name__ == "__main__":
    main()
