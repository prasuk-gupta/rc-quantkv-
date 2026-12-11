"""Insert the round-3 deployable-probe section into paper/results.tex.

Run once. Idempotent: refuses if the label is already present.
Design and protocol text only -- the result sentences are added by hand from
the analyser output, and the table is generated.
"""
import io
import os
import sys

B = chr(92)
NL = chr(10)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(HERE, "paper", "results.tex")

SECTION = r"""
\subsection{The deployable probe, end to end}
\label{sec:results:probemargin}

Everything reported for the probe so far is a retention result. The probe
recovers most of the oracle's needle retention, and that is a weaker claim
than the one the method needs: retention is a property of the kept set, and a
policy can retain the right tokens and still answer no better. What was
missing is an end-to-end comparison against SnapKV, on answers, with the
probe in the loop and nothing oracular anywhere.

The first question is whether there is anything to recover. On this model
and configuration the oracle labelling answers $0.469$ of questions against
SnapKV's $0.062$ at a $30\%$ budget, a paired difference of $+0.406$ with a
$95\%$ interval of $[+0.233, +0.579]$ and thirteen wins to no losses over
$32$ documents on seed $20261211$. So the ceiling is real and wide, and a
probe that recovers even part of it has something to show. We state the seed
because the held-out test below uses a different one, and we therefore do not
quote any fraction of the ceiling as recovered: that would divide one sample's
result by another's.

The decision margin is the knob. Our classifier assigns the
\textsc{value} label whenever its score exceeds the alternatives, which is an
argmax and treats a hesitant \textsc{value} prediction as a confident one. A
margin $m$ instead requires the \textsc{value} score to exceed the best
competing score by $m$ before a token is protected, so raising $m$ protects
fewer tokens but protects them on stronger evidence. At $m = 0$ the rule is
exactly the argmax used in all earlier sections, bit for bit, so no number
reported elsewhere in this paper changes.

The protocol was fixed in writing before any of these runs, and the record
is in the repository with its commit date. Four margins,
$m \in \{0, 1, 2, 3\}$, are evaluated on a validation set of $16$ documents
per format on seed $20261211$. One margin is then selected by a stated rule
and frozen: the largest quota-minus-SnapKV gap, ties broken first by the
lower teacher-forced loss on the gold answer and then by the smaller margin.
The frozen margin is then run once on a held-out set of $50$ documents per
format on seed $20261212$, disjoint from validation and from the probe's own
training seed. The single pre-registered test is that held-out comparison at
a $30\%$ budget on answer accuracy, by an exact two-sided paired sign test
over the discordant pairs at $\alpha = 0.05$. The $20\%$ budget and the
teacher-forced loss are secondary and labelled as such, and the registration
says plainly that the test may fail: our Phi-3 probe scored $0.947$ macro
F$_1$ and still fell below SnapKV once it replaced the oracle, so a good
classifier is not by itself evidence of a deployable policy.

Table~\ref{tab:probemargin} reports the sweep, the frozen margin and the
held-out test.
"""


def main():
    s = io.open(P, encoding="utf8").read()
    if "sec:results:probemargin" in s:
        print("already inserted; nothing to do")
        return 0
    anchor = B + "subsection{Cross-model replication and seed robustness}"
    if anchor not in s:
        sys.stderr.write("anchor not found in results.tex" + NL)
        return 1
    body = SECTION + NL + B + "input{tab_probemargin}" + NL + NL
    s = s.replace(anchor, body + anchor, 1)
    io.open(P, "w", encoding="utf8").write(s)
    print("inserted the deployable-probe section before cross-model replication")
    return 0


if __name__ == "__main__":
    sys.exit(main())
