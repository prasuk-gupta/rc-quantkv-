"""One-off: promote the eight over-wide single-column tables to table*.

A table wider than the 252pt text column does not raise a LaTeX error; it
simply prints over the facing column. Eight tables were doing this, which is
what made text and numbers overlap on pages 16, 19, 22 and 26.

Generated tables are fixed in their generator, never in the .tex, so the next
regeneration cannot undo the fix. Hand-written ones are edited in place.

Run once:  python scripts/fix_wide_tables.py
Verify:    python scripts/check_table_widths.py
"""
import io
import os
import sys

B = chr(92)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (file, anchor that identifies the right table, how many edits expected)
HAND = ["paper/tab_throughput.tex", "paper/tab_longctx.tex", "paper/tab_memory.tex"]

# generator, label anchoring the table, so sibling tables are left alone
GEN = [
    ("scripts/make_item8_10_tables.py", "tab:int4formats"),
    ("scripts/make_item11_table.py", "tab:lowdensity"),
    ("scripts/make_item2_table.py", "tab:retrievekv"),
    ("scripts/make_random_table.py", "tab:random"),
]
JS = ("scripts/make_paper_tables.js", "tab_main.tex")


def promote_plain(text):
    """Rewrite one begin/end table pair to table*."""
    out = text.replace(B + "begin{table}[t]", B + "begin{table*}[t]")
    out = out.replace(B + "end{table}", B + "end{table*}")
    return out


def do_hand():
    for rel in HAND:
        p = os.path.join(HERE, rel)
        s = io.open(p, encoding="utf8").read()
        if B + "begin{table}[t]" not in s:
            print("  SKIP (already table*): %s" % rel)
            continue
        io.open(p, "w", encoding="utf8").write(promote_plain(s))
        print("  fixed %s" % rel)


def do_gen():
    """Edit only the emit block whose label matches, leaving siblings alone."""
    for rel, label in GEN:
        p = os.path.join(HERE, rel)
        s = io.open(p, encoding="utf8").read()
        i = s.find(label)
        if i < 0:
            raise SystemExit("label %s not found in %s" % (label, rel))
        # These generators build LaTeX as B + "begin{table}[t]", so the source
        # holds the bare quoted token, not a literal backslash sequence.
        btok = '"begin{table}[t]'
        j = s.rfind(btok, 0, i)
        if j < 0:
            print("  SKIP (already table*): %s [%s]" % (rel, label))
            continue
        etok = '"end{table}'
        k = s.find(etok, i)
        if k < 0:
            raise SystemExit("no end{table} after %s in %s" % (label, rel))
        s = (s[:j] + '"begin{table*}[t]' + s[j + len(btok):k]
             + '"end{table*}' + s[k + len(etok):])
        io.open(p, "w", encoding="utf8").write(s)
        print("  fixed %s [%s]" % (rel, label))


def do_js():
    rel, marker = JS
    p = os.path.join(HERE, rel)
    s = io.open(p, encoding="utf8").read()
    i = s.find(marker)
    if i < 0:
        raise SystemExit("%s not found in %s" % (marker, rel))
    # Idempotence guard: if THIS table is already table*, stop. Without it a
    # second run walks forward and promotes the NEXT table in the file, which
    # is how tab_precision was wrongly widened once.
    nxt = s.find('write("tab_', i + 1)
    scope = s[i:nxt if nxt > 0 else len(s)]
    if B + B + "begin{table*}[t]" in scope:
        print("  SKIP (already table*): %s [%s]" % (rel, marker))
        return
    btok = B + B + "begin{table}[t]"
    j = s.find(btok, i)
    etok = B + B + "end{table}"
    k = s.find(etok, j)
    if j < 0 or k < 0 or (nxt > 0 and j > nxt):
        print("  SKIP (nothing to do): %s" % rel)
        return
    s = (s[:j] + B + B + "begin{table*}[t]" + s[j + len(btok):k]
         + B + B + "end{table*}" + s[k + len(etok):])
    io.open(p, "w", encoding="utf8").write(s)
    print("  fixed %s [%s]" % (rel, marker))


if __name__ == "__main__":
    print("hand-written:")
    do_hand()
    print("generators:")
    do_gen()
    do_js()
    print("\nNow regenerate the tables and recompile.")
