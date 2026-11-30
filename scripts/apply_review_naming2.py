"""Review item 21, part two: the paired comparison table.

Every row of tab_paired is an oracle-label comparison, so each one says so.
Written as a file rather than a shell heredoc because the heredoc eats the
backslashes these LaTeX strings are made of.
"""

PATH = r"C:\Sem7\NLP\Project\rc_quantkv\scripts\make_paper_tables.js"
BS = chr(92)

PAIRS = [
    ('["Quotas vs.' + BS * 2 + ' SnapKV", "quotas vs SnapKV"]',
     '["RC-Quota-Oracle vs.' + BS * 2 + ' SnapKV", "quotas vs SnapKV"]'),
    ('["Quotas vs.' + BS * 2 + ' VATP", "quotas vs VATP"]',
     '["RC-Quota-Oracle vs.' + BS * 2 + ' VATP", "quotas vs VATP"]'),
    ('["Quotas vs.' + BS * 2 + ' H2O", "quotas vs H2O"]',
     '["RC-Quota-Oracle vs.' + BS * 2 + ' H2O", "quotas vs H2O"]'),
    ('["' + BS * 2 + 'textbf{Quotas vs.' + BS * 2 + ' multipliers}", "quotas vs multipliers"]',
     '["' + BS * 2 + 'textbf{RC-Quota-Oracle vs.' + BS * 2 + ' RC-Mult-Oracle}", "quotas vs multipliers"]'),
    ('["' + BS * 2 + 'textbf{Multipliers vs.' + BS * 2 + ' SnapKV}", "multipliers vs SnapKV"]',
     '["' + BS * 2 + 'textbf{RC-Mult-Oracle vs.' + BS * 2 + ' SnapKV}", "multipliers vs SnapKV"]'),
]

s = open(PATH, encoding="utf-8").read()
for old, new in PAIRS:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"expected 1 occurrence, found {n}:\n  {old}\nnothing written")
    s = s.replace(old, new)
    print("  ok  " + new.split('"')[1][:58])

open(PATH, "w", encoding="utf-8").write(s)
print("\n  paired-table labels updated; comparison keys unchanged")
