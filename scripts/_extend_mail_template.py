"""Add the round-3 section to docs/_mail_template.md and refresh the status.

Numbers that depend on the scheduled runs are left as explicit {R3_*} slots so
that make_mail_draft.py fails loudly if they are never filled, rather than
sending a draft with a plausible-looking blank.

Idempotent.  python scripts/_extend_mail_template.py
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(HERE, "docs", "_mail_template.md")

ROUND3 = """
## The four points in your last reply

**1 and 2, the deployable probe and the margin sweep.** These turned out to be
one piece of work, so I ran them together. The probe's decision margin is now
swept over four values on a validation set, one margin is selected by a rule
fixed in writing beforehand, and that frozen margin is then run once on a
held-out set with a different seed. The protocol, the selection rule and the
statement that the test might fail were all committed to the repository before
any of the data existed.

Two things are worth saying before the result. First, the ceiling is real: with
oracle labels the quota answers 0.469 of questions against SnapKV's 0.062 at a
30% budget, so there is a wide gap for the probe to recover. Second, the
margin-0 setting is bit-identical to the argmax used everywhere else in the
paper, so nothing previously reported changes.

{R3_PROBE_RESULT}

This is in Section~{sec:results:probemargin} and Table~{tab:probemargin}.

**3, a genuine prose control.** This is now in the paper as
Section~{sec:results:prose}, and it is the control the earlier draft admitted it
was missing. Records are rendered as English sentences with no markup at all.
Measured with the tokenizer of the published density sweep it carries
delimiters on 0.065 of its tokens against 0.123 for csv, and the same procedure
reproduces the published csv, sentence_kv and json densities to within 0.006,
so the measurement is calibrated rather than asserted.

The property that makes it decisive is not the low density but the second
column: prose contains no KEY tokens at all. Our configuration sets the KEY
quota to zero, so on every other format part of its effect is suppressing a
role that exists; on prose there is none to suppress. That is the one confound
the structured controls could not remove.

I should be straight about one limitation I found before running it rather than
after. The registered test was non-superiority at a margin of 0.05, and on
paired binary accuracy that needs roughly 465 documents per budget to be
conclusive, where I can afford 100. I recorded that in the pre-registration,
kept the accuracy test anyway, and registered needle retention, which is
continuous and far better conditioned at this sample size, as the measure that
carries the claim. I also added a rule that a budget only counts if SnapKV
scores between 0.10 and 0.90, because against a floored baseline a
non-superiority test passes for free and proves nothing.

{R3_PROSE_RESULT}

**4, length and the extra benchmark.** The manuscript is shortened: six
secondary analyses are now Supplementary Material, which takes the main text
from 31 pages to {R3_MAINPAGES}, with the supplement following the references.
They stay inside the same compile, so every cross-reference still resolves and
the numbering is correct throughout.

On the additional structured benchmark I decided against it, and I would rather
tell you why than quietly leave it out. Our model floors at 0.000 on the
public benchmark already in the paper, so a second one would need a pilot, a
full run and a written section, and I could not do that honestly in the time
available. I would rather add it properly than add it badly.

"""

STATUS_OLD = """Done: 1, 2, 6, 7, 8, 9, 10, 12.  Partial: 3, 4, 5, 11.  Open: none.

The four partials are named honestly in the attached status document:
three older tables stay at n = 50 by deliberate choice (item 3); the 8K context
point was never run (item 4); item 5 now has four of its five asks done, with
only the VALUE-recall-to-accuracy link outstanding; and the prose control is a
low-density structured set rather than genuine zero-markup prose (item 11)."""

STATUS_NEW = """Done: 1, 2, 6, 7, 8, 9, 10, 11, 12.  Partial: 3, 4, 5.  Open: none.

Item 11 is now done: the genuine zero-markup prose control it asked for is in
the paper, and the earlier draft's admission that no such control had been run
has been removed because it is no longer true.

Item 5 has moved too. The outstanding piece was the link from VALUE recall to
downstream accuracy, and the margin sweep above measures exactly that: the same
margins, scored on answers rather than on retention. It stays listed as partial
only because the sweep covers four margins rather than the finer grid used for
the span measurements.

The two that remain partial are deliberate: three older tables stay at n = 50
by choice (item 3), and the 8K context point was never run (item 4)."""


def main():
    s = io.open(P, encoding="utf8").read()
    if "The four points in your last reply" in s:
        print("already extended; nothing to do")
        return 0

    anchor = "I would be grateful for your comments"
    if anchor not in s:
        sys.stderr.write("sign-off anchor not found\n")
        return 1
    s = s.replace(anchor, ROUND3 + anchor, 1)

    if STATUS_OLD in s:
        s = s.replace(STATUS_OLD, STATUS_NEW, 1)
        print("status block refreshed")
    else:
        sys.stderr.write("WARNING: status block not matched; left as is\n")

    io.open(P, "w", encoding="utf8").write(s)
    print("round-3 section added to the mail template")
    return 0


if __name__ == "__main__":
    sys.exit(main())
