"""Flatten the IEEEtran paper into a single pandoc-friendly .tex file.

    python scripts/flatten_paper.py paper build/paper_flat.tex

Pandoc's LaTeX reader does not follow \\input, does not know IEEEtran's
author/keyword macros, and renders tabularx and the algorithm float poorly.
This script resolves all of that from the real sources, so the .docx and the
PDF stay derived from exactly the same text -- nothing is retyped.

What it changes, and why each change is safe:
  * \\input{...}            -> inlined recursively (pandoc ignores it)
  * IEEEtran preamble      -> article class (pandoc only needs the body)
  * \\IEEEauthorblock*      -> plain paragraphs
  * \\IEEEkeywords          -> a bold "Index terms" paragraph
  * \\TODO{x}               -> a visible [TODO: x] so nothing hides in the draft
  * \\yes / \\no             -> literal check / dash glyphs
  * tabularx -> tabular    -> pandoc's tabularx support drops cells
  * Y column -> l
  * algorithm float        -> heading + numbered list (math preserved, so Word
                              renders it as real equations)
  * table*/figure* -> table/figure  (pandoc has no two-column float)
  * \\includegraphics{f}    -> \\includegraphics{<figdir>/f}, since pandoc does
                              not read \\graphicspath

It deliberately does NOT touch \\cite: those are resolved by pandoc --citeproc
against references.bib.
"""

from __future__ import annotations

import os
import re
import sys

BS = chr(92)


def read(p: str) -> str:
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def inline_inputs(text: str, root: str, depth: int = 0) -> str:
    """Recursively replace \\input{f} with the contents of f."""
    if depth > 10:
        raise RuntimeError("\\input nesting too deep -- cycle?")

    def sub(m: re.Match) -> str:
        name = m.group(1)
        path = name if name.endswith(".tex") else name + ".tex"
        full = os.path.join(root, path)
        if not os.path.exists(full):
            raise FileNotFoundError(f"\\input{{{name}}} -> {full} not found")
        return "\n" + inline_inputs(read(full), root, depth + 1) + "\n"

    return re.sub(BS + BS + r"input\{([^}]+)\}", sub, text)


def strip_comments(text: str) -> str:
    """Drop whole-line comments; keep escaped \\% intact."""
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("%"):
            continue
        # trailing comment, but not \%
        line = re.sub(r"(?<!" + BS + BS + r")%.*$", "", line)
        out.append(line)
    return "\n".join(out)


def convert_algorithms(text: str) -> str:
    """algorithm float -> a heading plus a numbered list.

    Math is left untouched so pandoc emits native Word equations.
    """
    counter = [0]

    def one(m: re.Match) -> str:
        body = m.group(1)
        counter[0] += 1
        cap = ""
        cm = re.search(BS + BS + r"caption\{", body)
        if cm:  # brace-match the caption, which contains nested braces
            i = cm.end() - 1
            d = 0
            for j in range(i, len(body)):
                if body[j] == "{":
                    d += 1
                elif body[j] == "}":
                    d -= 1
                    if d == 0:
                        cap = body[i + 1 : j]
                        break
        inner = re.search(
            BS + BS + r"begin\{algorithmic\}(?:\[\d*\])?(.*?)" + BS + BS + r"end\{algorithmic\}",
            body,
            re.S,
        )
        lines: list[str] = []
        if inner:
            raw = inner.group(1)
            raw = re.sub(BS + BS + r"WHILE\{(.*?)\}\s*$", r"while \1 do", raw, flags=re.M | re.S)
            raw = re.sub(BS + BS + r"IF\{(.*?)\}\s*$", r"if \1 then", raw, flags=re.M | re.S)
            raw = raw.replace(BS + "ELSE", "else")
            raw = raw.replace(BS + "ENDWHILE", "end while")
            raw = raw.replace(BS + "ENDIF", "end if")
            raw = raw.replace(BS + "ENDFOR", "end for")
            raw = raw.replace(BS + "textit{// ", "(")
            for chunk in raw.split(BS + "STATE"):
                t = chunk.strip()
                if not t:
                    continue
                t = re.sub(r"\s*\n\s*", " ", t)
                lines.append(t)
        head = f"{BS}paragraph{{Algorithm {counter[0]}: {cap.strip()}}}"
        if not lines:
            return head
        items = "\n".join(BS + "item " + l for l in lines)
        return head + "\n" + BS + "begin{enumerate}\n" + items + "\n" + BS + "end{enumerate}\n"

    return re.sub(
        BS + BS + r"begin\{algorithm\}(?:\[[^\]]*\])?(.*?)" + BS + BS + r"end\{algorithm\}",
        one,
        text,
        flags=re.S,
    )


def _brace_group(text: str, start: int) -> tuple[str, int]:
    """Return the contents of the {...} group beginning at `start`, and the
    index just past its closing brace. Handles nested braces, which a
    [^}]* regex cannot -- a tabularx column spec such as @{}l l Y Y c@{}
    contains braces of its own."""
    assert text[start] == "{", f"expected a brace at {start}"
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    raise ValueError("unbalanced brace group")


def _replace_author_block(text: str) -> str:
    """Flatten IEEEtran's \\author{...} into one placeholder paragraph per line.

    The block nests \\IEEEauthorblockN / \\IEEEauthorblockA and separates lines
    with \\\\, which cannot survive being mapped onto \\textbf/\\textit: every
    line after the first is silently dropped. So the block is rebuilt as a
    sequence of short paragraphs, which is what a draft reader needs anyway.
    """
    marker = BS + "author{"
    j = text.find(marker)
    if j < 0:
        return text
    inner, end = _brace_group(text, j + len(marker) - 1)

    # Keep the leaf content of each author block, in order.
    items: list[str] = []
    for blk in re.finditer(BS + BS + r"IEEEauthorblock[NA]\{", inner):
        body, _ = _brace_group(inner, blk.end() - 1)
        for line in body.split(BS * 2):
            line = line.strip()
            line = re.sub(BS + BS + r"(textit|textbf|emph)\{([^}]*)\}", r"\2", line)
            if line:
                items.append(line)

    rebuilt = "\n\n".join(BS + "noindent " + it + BS * 2 for it in items)
    text = text[:j] + text[end:]
    mt = text.find(BS + "maketitle")
    if mt < 0:
        return text + "\n\n" + rebuilt
    mt += len(BS + "maketitle")
    return text[:mt] + "\n\n" + rebuilt + "\n" + text[mt:]


def _convert_tabularx(text: str) -> str:
    """\\begin{tabularx}{<width>}{<colspec>} -> \\begin{tabular}{<colspec>},
    rewriting the X-style Y column (defined via \\newcolumntype in the real
    preamble) to l, since plain tabular has no such column type."""
    marker = BS + "begin{tabularx}"
    out = []
    i = 0
    while True:
        j = text.find(marker, i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        k = j + len(marker)
        _width, k = _brace_group(text, k)   # discard \textwidth
        spec, k = _brace_group(text, k)
        spec = spec.replace("Y", "l").replace("X", "l")
        out.append(BS + "begin{tabular}{" + spec + "}")
        i = k
    return "".join(out)


# Inline math that pandoc would wrap in OMML (Office Math). Word renders OMML
# correctly, but most text extractors -- including Turnitin's and the one our
# reviewer used -- drop it silently, which turned "where $12$ to $48\%$ of
# tokens" into "where to of tokens". Every figure in this paper is a plain
# number, so for the .docx path we render simple math as literal text and keep
# only genuinely structural math (fractions, sums, matrices) as equations.
_MATH_SYMBOL = {
    BS + "pm": "±",
    BS + "times": "×",
    BS + "approx": "≈",
    BS + "leq": "≤",
    BS + "geq": "≥",
    BS + "le": "≤",
    BS + "ge": "≥",
    BS + "cdot": "·",
    BS + "ldots": "...",
    BS + "alpha": "α",
    BS + "beta": "β",
    BS + "rho": "ρ",
    BS + "sigma": "σ",
    BS + "delta": "δ",
    BS + "Delta": "Δ",
    BS + "mu": "μ",
    BS + "lambda": "λ",
    BS + "theta": "θ",
    BS + "epsilon": "ε",
    BS + "chi": "χ",
    BS + "pi": "π",
    BS + "infty": "∞",
    BS + "%": "%",
    BS + ",": " ",
    BS + ";": " ",
    BS + "!": "",
    BS + " ": " ",
}


_SUPERSCRIPT = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "-": "⁻", "+": "⁺", "n": "ⁿ",
}


def _plainify_one(inner: str) -> str | None:
    """Render one inline-math body as text, or None if it must stay math."""
    # A blank line can never occur inside inline math: if we see one, the two
    # dollars we matched belong to different spans, so refuse the match.
    if "\n\n" in inner:
        return None
    s = inner.replace("\n", " ")                   # math may wrap a line
    # Brace-wrapped operators are a TeX spacing idiom, not structure: without
    # these, reported p-values like $1.5\mathrm{e}{-}19$ stay as Office math
    # and vanish from an extractor exactly as the plain numbers did.
    s = s.replace("{,}", ",")                      # $3{,}630$   -> 3,630
    s = s.replace("{-}", "-")                      # $1.5e{-}19$ -> 1.5e-19
    s = s.replace("{=}", "=")                      # $\alpha{=}0.02$ -> α=0.02
    # Alphabetic commands need a trailing word boundary: a plain replace of
    # "\le" also eats "\leftarrow" and "\leqslant", and "\cdot" eats "\cdots",
    # and because nothing is left to flag it the garbage would be published.
    for frm in sorted(_MATH_SYMBOL, key=len, reverse=True):
        if frm[1:].isalpha():
            s = re.sub(re.escape(frm) + r"(?![A-Za-z])", _MATH_SYMBOL[frm], s)
        else:
            s = s.replace(frm, _MATH_SYMBOL[frm])
    # \mathrm{VALUE} / \text{x} / \mathit{x} -> their contents
    s = re.sub(BS + BS + r"(?:mathrm|mathit|mathbf|text|textsc)\{([^{}]*)\}", r"\1", s)
    # Exponents become Unicode superscripts; anything else stays real math,
    # because a bare ^ is illegal outside math mode in the LaTeX we emit.
    def _sup(m: re.Match) -> str:
        body = m.group(1)
        try:
            return "".join(_SUPERSCRIPT[c] for c in body)
        except KeyError:
            return "\x00"                           # marker: refuse this span
    s = re.sub(r"\^\{([^{}]*)\}", _sup, s)          # 10^{-5} -> 10<sup>-5</sup>
    s = re.sub(r"\^(.)", lambda m: _sup(m), s)
    s = re.sub(r"_\{([^{}]*)\}", r"\1", s)          # F_{1}   -> F1
    s = re.sub(r"_([A-Za-z0-9])", r"\1", s)         # F_1     -> F1
    s = s.replace("~", " ")
    # Anything still carrying TeX syntax is real math: leave the span alone.
    if any(c in s for c in (BS, "{", "}", "_", "^", "\x00")):
        return None
    # The result is spliced back into LaTeX source, so re-escape the characters
    # that are special there. Missing this turns "30%" into a comment and eats
    # the rest of the line, including a closing brace.
    for ch in ("%", "&", "#"):
        s = s.replace(ch, BS + ch)
    return s


def plainify_inline_math(text: str) -> tuple[str, int, int]:
    """Convert simple $...$ spans to text. Returns (text, converted, kept).

    Dollars are paired by scanning left to right rather than by regex, so the
    opening/closing parity cannot drift: a regex that is allowed to span a line
    break will happily pair the close of one span with the open of the next.
    """
    out: list[str] = []
    conv = kept = 0
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "$":
            out.append(ch)
            i += 1
            continue
        if i and text[i - 1] == BS:                 # an escaped \$ is a literal
            out.append(ch)
            i += 1
            continue
        if text.startswith("$$", i):                # display math: copy intact
            j = text.find("$$", i + 2)
            if j == -1:
                out.append(text[i:])
                break
            out.append(text[i:j + 2])
            i = j + 2
            continue
        # find the matching close, skipping escaped dollars
        j = i + 1
        while j < n and not (text[j] == "$" and text[j - 1] != BS):
            j += 1
        if j >= n:                                  # unterminated: copy intact
            out.append(text[i:])
            break
        body = text[i + 1:j]
        plain = _plainify_one(body)
        if plain is None:
            out.append("$" + body + "$")
            kept += 1
        else:
            out.append(plain)
            conv += 1
        i = j + 1
    return "".join(out), conv, kept


def resolve_equation_refs(text: str, src_dir: str) -> tuple[str, int, int]:
    """Replace \\ref{eq:..}/\\ref{alg:..} with the number LaTeX assigned.

    Pandoc resolves section, table and figure references but not equation or
    algorithm ones, so it emits the literal "[eq:probe]" into the .docx -- the
    same class of broken reference the reviewer flagged. We substitute the real
    numbers from main.aux, so the .docx agrees with the PDF.
    """
    aux = os.path.join(src_dir, "main.aux")
    if not os.path.exists(aux):
        return text, 0, len(re.findall(BS + BS + r"ref\{(?:eq|alg):", text))
    numbers: dict[str, str] = {}
    with open(aux, encoding="utf8", errors="replace") as fh:
        for lab, num in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}",
                                   fh.read()):
            numbers[lab] = num
    done = {"n": 0}
    missing = {"n": 0}

    def sub(m: re.Match) -> str:
        lab = m.group(1)
        if lab in numbers:
            done["n"] += 1
            return numbers[lab]
        missing["n"] += 1
        return m.group(0)

    text = re.sub(BS + BS + r"ref\{((?:eq|alg):[^}]+)\}", sub, text)
    return text, done["n"], missing["n"]


def main() -> None:
    src_dir = sys.argv[1] if len(sys.argv) > 1 else "paper"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "build/paper_flat.tex"
    figdir = sys.argv[3] if len(sys.argv) > 3 else "figures"

    text = inline_inputs(read(os.path.join(src_dir, "main.tex")), src_dir)
    text = strip_comments(text)

    # --- title / author block, which pandoc's IEEEtran support cannot read
    title = re.search(BS + BS + r"title\{(.*?)\}\s*\n", text, re.S)
    title_txt = title.group(1).replace(BS + BS, " ").strip() if title else "Untitled"
    title_txt = re.sub(r"\s+", " ", title_txt)

    text = _replace_author_block(text)
    text = text.replace(BS + "IEEEoverridecommandlockouts", "")
    text = re.sub(
        BS + BS + r"begin\{IEEEkeywords\}(.*?)" + BS + BS + r"end\{IEEEkeywords\}",
        r"\\par\\noindent\\textbf{Index terms: }\1\\par",
        text,
        flags=re.S,
    )

    # --- macros pandoc will not expand for us
    text = re.sub(BS + BS + r"TODO\{([^}]*)\}", r"[TODO: \1]", text)
    # Word-boundary match: a plain replace of "\no" would also corrupt
    # \noindent, \nonumber and \normalsize.
    text = re.sub(BS + BS + r"yes(?![A-Za-z])", "Yes", text)
    text = re.sub(BS + BS + r"no(?![A-Za-z])", "--", text)
    text = re.sub(BS + BS + r"newcommand\{[^}]*\}(\[\d\])?\{[^}]*\}", "", text)
    text = re.sub(BS + BS + r"newcolumntype\{[^}]*\}\{[^}]*\}", "", text)
    text = text.replace(BS + "graphicspath{{" + figdir + "/}}", "")
    text = re.sub(BS + BS + r"graphicspath\{[^\n]*\}", "", text)

    # --- floats and tables
    text = convert_algorithms(text)
    text = text.replace(BS + "begin{table*}", BS + "begin{table}")
    text = text.replace(BS + "end{table*}", BS + "end{table}")
    text = text.replace(BS + "begin{figure*}", BS + "begin{figure}")
    text = text.replace(BS + "end{figure*}", BS + "end{figure}")
    text = _convert_tabularx(text)
    text = text.replace(BS + "end{tabularx}", BS + "end{tabular}")
    # A bare size command sitting between \label and \begin{tabular} makes
    # pandoc drop that table's caption, which then leaves a literal
    # "[tab:memory]" wherever the text references it. Font size in the .docx
    # comes from the reference document, so these are safe to delete.
    text = re.sub(
        r"(?m)^[ \t]*" + BS + BS
        + r"(?:small|footnotesize|scriptsize|tiny|normalsize|large)[ \t]*\n",
        "", text)
    # A table row beginning on an empty cell (" & & \multicolumn...") makes
    # pandoc drop that table's caption, so give the leading cell an explicit
    # empty group. LaTeX renders {} as nothing, so the PDF is unaffected.
    text = re.sub(r"(?m)^[ \t]*&", "{} &", text)
    # \multicolumn{6}{@{}l}{...}: the @{} padding spec in a span defeats
    # pandoc's table reader, which then drops the whole table's caption and
    # leaves a literal "[tab:memory]" at every reference to it.
    text = re.sub(
        BS + BS + r"multicolumn\{(\d+)\}\{@\{\}([^}]*)\}",
        lambda m: BS + "multicolumn{" + m.group(1) + "}{" + m.group(2) + "}",
        text)

    # --- figures: pandoc does not honour \graphicspath
    text = re.sub(
        BS + BS + r"includegraphics(\[[^\]]*\])?\{([^}]+)\}",
        lambda m: BS + "includegraphics{" + figdir + "/" + m.group(2) + "}",
        text,
    )

    # --- equation/algorithm refs pandoc cannot resolve -> real numbers
    text, ref_done, ref_missing = resolve_equation_refs(text, src_dir)

    # --- simple inline math -> literal text, so extractors keep the numbers
    text, math_conv, math_kept = plainify_inline_math(text)

    # --- a class pandoc is happy with; keep the body verbatim
    body = text[text.index(BS + "begin{document}") :]
    preamble = (
        BS + "documentclass[11pt]{article}\n"
        + BS + "usepackage{amsmath,amssymb}\n"
        + BS + "usepackage{graphicx}\n"
        + BS + "usepackage{booktabs}\n"
        + BS + "title{" + title_txt + "}\n"
    )
    out = preamble + body

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(out)

    left = out.count(BS + "input{")
    print(f"wrote {out_path}  ({len(out):,} chars)")
    print(f"  unresolved \\input : {left}")
    print(f"  title             : {title_txt[:70]}...")
    print(f"  \\cite commands    : {len(re.findall(BS + BS + 'cite', out))}")
    print(f"  tables            : {out.count(BS + 'begin{tabular}')}")
    print(f"  figures           : {out.count(BS + 'includegraphics')}")
    print(f"  TODO markers      : {out.count('[TODO:')}")
    print(f"  inline math -> text: {math_conv} converted, {math_kept} kept as math")
    print(f"  eq/alg refs resolved: {ref_done} ({ref_missing} unresolved)")
    assert ref_missing == 0, (
        "an equation/algorithm \\ref has no number in main.aux -- rebuild the "
        "PDF first, or the .docx will show a broken [eq:...] reference")
    assert left == 0, "an \\input survived -- pandoc would silently drop it"


if __name__ == "__main__":
    main()
