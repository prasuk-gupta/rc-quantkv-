"""Review 1, item 22: organise Results around RQ1 to RQ5.

Two changes to paper/results.tex, both structural, neither touching prose:

  1. Each subsection title is tagged with the research question it answers,
     so a reader can navigate from the RQ list in the Introduction straight
     to its answer.
  2. The density subsection moves ahead of the quantization subsection, so
     the sections run RQ1, RQ2, mechanism, RQ3, RQ4, RQ5 rather than
     RQ1, RQ2, mechanism, RQ4, RQ3, RQ5.

The reorder is safe here because results.tex contains no cross-references
between its own subsections and no order-dependent prose ("as we saw above"
and the like); both were checked before this script was written. The script
re-checks the second one and refuses to run if that stops being true.
"""

import re

PATH = r"C:\Sem7\NLP\Project\rc_quantkv\paper\results.tex"
BS = chr(92)

# subsection label -> the RQ tag to append to its title
TAGS = {
    "sec:results:main":      "RQ1",
    "sec:results:paired":    "RQ2",
    "sec:results:density":   "RQ3",
    "sec:results:quant":     "RQ4",
    "sec:results:probe":     "RQ5",
}

ORDER_DEPENDENT = re.compile(
    r"previous (sub)?section|section above|the last (sub)?section"
    r"|earlier in this section|as (we saw|shown) above", re.I)

s = open(PATH, encoding="utf-8").read()

if ORDER_DEPENDENT.search(s):
    raise SystemExit("results.tex now contains order-dependent prose; "
                     "reorder by hand instead. Nothing written.")

# ---- 1. tag the titles -------------------------------------------------
n_tagged = 0
for label, rq in TAGS.items():
    pat = re.compile(
        r"(" + BS + BS + r"subsection\{)([^}]*)(\}\s*\n" + BS + BS
        + r"label\{" + re.escape(label) + r"\})")
    m = pat.search(s)
    if not m:
        raise SystemExit(f"subsection for {label} not found; nothing written")
    title = m.group(2)
    if title.startswith(rq):
        continue                       # already tagged, re-run is harmless
    s = s[:m.start()] + m.group(1) + f"{rq}: {title}" + m.group(3) + s[m.end():]
    n_tagged += 1
    print(f"  tagged {label:<22} -> {rq}: {title}")

# ---- 2. move density ahead of quantization -----------------------------
# Split on subsection boundaries, keeping each block whole.
parts = re.split(r"(?=" + BS + BS + r"subsection\{)", s)
head, blocks = parts[0], parts[1:]


def label_of(block: str) -> str | None:
    m = re.search(BS + BS + r"label\{(sec:results:[a-z]+)\}", block)
    return m.group(1) if m else None


labels = [label_of(b) for b in blocks]
print("\n  order before:", [l.split(":")[-1] for l in labels if l])

if "sec:results:density" in labels and "sec:results:quant" in labels:
    di, qi = labels.index("sec:results:density"), labels.index("sec:results:quant")
    if di > qi:                         # density currently after quant
        blk = blocks.pop(di)
        blocks.insert(qi, blk)
        labels = [label_of(b) for b in blocks]
        print("  moved density ahead of quantization")
    else:
        print("  density already precedes quantization")

print("  order after :", [l.split(":")[-1] for l in labels if l])

out = head + "".join(blocks)

# Nothing may be lost: the reorder is a permutation, not an edit.
if sorted(out.split()) != sorted(s.split()):
    raise SystemExit("word multiset changed during reorder; nothing written")

open(PATH, "w", encoding="utf-8").write(out)
print(f"\n  wrote {PATH} ({n_tagged} titles tagged)")
