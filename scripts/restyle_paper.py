"""Apply the reviewer's formatting rules to the paper's prose sources.

    python scripts/restyle_paper.py paper/sections

Rules, each from a specific comment on the compiled draft:
  1. No dashes used as punctuation. An em dash (---) is replaced by a colon
     when it introduces an explanation at the end of a clause, and by commas
     when a matching pair interrupts a clause. Numeric ranges written with
     -- become "to". Hyphenated compound words (role-conditional,
     schema-dense) are ordinary English and are left alone.
  2. No bold inside running text. \\textbf{...} in prose is unwrapped. Bold
     stays in table headers, which the table generator builds.
  3. One font throughout. \\texttt{...} is unwrapped, so identifiers and file
     names set in the body font like everything else.
  4. \\emph is kept: italic emphasis was not objected to, and removing it
     would flatten the defined terms in the methodology.

Comment lines are left untouched: the "% ------" separators are source
formatting, not prose. The transform maps results back line for line, and
asserts the line count is unchanged.

Idempotent; re-running finds nothing left to change.
"""

from __future__ import annotations

import os
import re
import sys

BS = chr(92)
DASH = re.compile(r"([ \t]*)---([ \t]*)")


def unwrap(text: str, macro: str) -> tuple[str, int]:
    """Remove \\macro{...} but keep its argument, honouring nested braces."""
    marker = BS + macro + "{"
    out: list[str] = []
    i = 0
    n = 0
    while True:
        j = text.find(marker, i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        k = j + len(marker) - 1
        depth = 0
        end = None
        for t in range(k, len(text)):
            if text[t] == "{":
                depth += 1
            elif text[t] == "}":
                depth -= 1
                if depth == 0:
                    end = t
                    break
        if end is None:
            out.append(text[j:])
            break
        out.append(text[k + 1 : end])
        i = end + 1
        n += 1
    return "".join(out), n


def _sentence_bounds(text: str, pos: int) -> tuple[int, int]:
    """Rough sentence span containing `pos`, for deciding dash pairing."""
    start = 0
    for m in re.finditer(r"(?<![A-Z])\.[\s]", text[:pos]):
        start = m.end()
    m = re.search(r"(?<![A-Z])\.[\s]", text[pos:])
    end = pos + (m.end() if m else len(text) - pos)
    return start, end


def kill_emdashes(text: str) -> tuple[int, str]:
    """Replace every --- with a colon or a comma, preserving line structure.

    Pairing is decided per sentence BEFORE any replacement. Deciding it one
    dash at a time is wrong: replacing the opening dash of a pair leaves the
    closing one looking unpaired, so it would become a colon and produce
    "wide, n = 50 permits no better: but they are far from zero".
    """
    n = 0
    out: list[str] = []
    pos = 0

    # Walk sentence by sentence so both halves of a pair are seen together.
    for sm in re.finditer(r".*?(?:(?<![A-Z])\.(?=[\s])|$)", text, re.S):
        chunk = sm.group(0)
        if not chunk:
            continue
        count = chunk.count("---")
        if count:
            # Two or more dashes interrupt a clause -> commas.
            # A lone dash introduces an explanation -> colon.
            mark = "," if count >= 2 else ":"

            def repl(m: re.Match) -> str:
                pre, post = m.group(1), m.group(2)
                before = chunk[: m.start()].rstrip()
                sep = "" if before.endswith((",", ":", ";")) else mark
                keep_pre = pre if "\n" in pre else ""
                keep_post = post if "\n" in post else " "
                return sep + keep_pre + keep_post

            chunk = DASH.sub(repl, chunk)
            n += count
        out.append(chunk)
        pos = sm.end()
        if pos >= len(text):
            break

    return n, "".join(out)


def kill_ranges(text: str) -> tuple[str, int]:
    """Numeric ranges written with -- become "to"."""
    n = 0
    for pat, rep in (
        (r"\$([^$\n]+)\$--\$([^$\n]+)\$", r"$\1$ to $\2$"),
        (r"(?<=[0-9])--(?=[0-9])", " to "),
    ):
        text, k = re.subn(pat, rep, text)
        n += k
    return text, n


def tidy(text: str) -> str:
    """Clean artefacts, using [ \\t] so no line is joined or dropped."""
    text = re.sub(r",[ \t]*,", ",", text)
    text = re.sub(r":[ \t]*,", ":", text)
    text = re.sub(r"[ \t]+,", ",", text)
    text = re.sub(r"[ \t]+:", ":", text)
    text = re.sub(r",[ \t]*\.", ".", text)
    text = re.sub(r":[ \t]*\.", ".", text)
    text = re.sub(r"\([ \t]*[,:][ \t]*", "(", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "paper/sections"
    totals = {"emdash": 0, "range": 0, "bold": 0, "mono": 0}

    files = [
        f for f in sorted(os.listdir(root))
        if f.endswith(".tex") and not f.startswith("tab_")
    ]
    for name in files:
        path = os.path.join(root, name)
        src = open(path, encoding="utf-8").read()
        lines = src.split("\n")
        idx = [i for i, l in enumerate(lines) if not l.lstrip().startswith("%")]
        body = "\n".join(lines[i] for i in idx)

        n_em, body = kill_emdashes(body)
        body, n_rg = kill_ranges(body)
        body, n_bf = unwrap(body, "textbf")
        body, n_tt = unwrap(body, "texttt")
        body = tidy(body)

        new_lines = body.split("\n")
        assert len(new_lines) == len(idx), (
            f"{name}: line count changed {len(idx)} -> {len(new_lines)}"
        )
        for i, l in zip(idx, new_lines):
            lines[i] = l
        out = "\n".join(lines)
        if out != src:
            open(path, "w", encoding="utf-8").write(out)

        totals["emdash"] += n_em
        totals["range"] += n_rg
        totals["bold"] += n_bf
        totals["mono"] += n_tt
        print(f"  {name:<22} dash {n_em:>4}  range {n_rg:>3}  bold {n_bf:>3}  mono {n_tt:>3}")

    print()
    for k, v in totals.items():
        print(f"  total {k:<7} {v}")

    leftovers = []
    for name in files:
        body = open(os.path.join(root, name), encoding="utf-8").read()
        for pat, label in (("---", "em-dash"), (BS + "textbf{", "bold"),
                           (BS + "texttt{", "mono")):
            # separators in comments are fine
            hits = sum(
                1 for l in body.split("\n")
                if pat in l and not l.lstrip().startswith("%")
            )
            if hits:
                leftovers.append(f"{name}:{label} x{hits}")
    print("\n  leftovers in prose:", leftovers or "none")


if __name__ == "__main__":
    main()
