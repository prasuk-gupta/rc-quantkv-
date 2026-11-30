"""Keep the two tables the longer arm names pushed over the column width.

Renaming "Role quotas" to "RC-Quota-Oracle" (Review 1, item 21) widened the
first column of tab_main and tab_precision past the IEEE column, by 32.6pt
and 18.5pt. Two minimal changes, neither of which touches a number:

  tab_main      the alpha variant's label carries the full
                \\alpha_{\\mathrm{KEY}} subscript; the short form is enough
                once the caption has introduced it
  tab_precision \\small -> \\footnotesize, which this table can take because
                it is only five columns of short cells
"""

PATH = r"C:\Sem7\NLP\Project\rc_quantkv\scripts\make_paper_tables.js"
BS = chr(92)

EDITS = [
    # tab_main: shorter subscript
    ('["RC-Quota-Oracle ($' + BS * 2 + 'alpha_{' + BS * 2 + 'mathrm{KEY}}{=}0.02$)", "rc_quota:paper_alpha_key_002"]',
     '["RC-Quota-Oracle ($' + BS * 2 + 'alpha{=}0.02$)", "rc_quota:paper_alpha_key_002"]'),
    # tab_precision: one size down
    ('write("tab_precision.tex", `' + BS * 2 + 'begin{table}[t]\n' + BS * 2 + 'centering',
     'write("tab_precision.tex", `' + BS * 2 + 'begin{table}[t]\n' + BS * 2 + 'centering'),
]

s = open(PATH, encoding="utf-8").read()

old, new = EDITS[0]
if s.count(old) != 1:
    raise SystemExit(f"tab_main label not found exactly once (found {s.count(old)})")
s = s.replace(old, new)
print("  ok  tab_main alpha label shortened")

# tab_precision is the only table whose block contains tab_precision.tex;
# swap the \small that follows its \label.
# A real newline separates them in the generator source, not a literal \n.
marker = BS * 2 + "label{tab:precision}\n" + BS * 2 + "small"
if marker not in s:
    raise SystemExit("tab_precision \\small not found; check the generator by hand")
s = s.replace(marker, BS * 2 + "label{tab:precision}\n" + BS * 2 + "footnotesize", 1)
print("  ok  tab_precision set to \\footnotesize")

open(PATH, "w", encoding="utf-8").write(s)
print(f"\n  wrote {PATH}")
