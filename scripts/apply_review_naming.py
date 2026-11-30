"""Review item 21: name the oracle and probe arms distinctly, everywhere.

The reviewer's concern is specific and fair: a reader remembers the 0.760
oracle result and misses the 0.100 probe result at the same budget, because
both are labelled "Role quotas". Making the label carry the label source
removes that confusion without changing a single number.

    Role quotas       -> RC-Quota-Oracle   (ground-truth roles)
                      -> RC-Quota-Probe    (learned 9,219-parameter probe)
    Role multipliers  -> RC-Mult-Oracle

Only the display strings in the table generator change. Arm keys in the
results file (rc_quota:paper_no_key and the rest) are untouched, so nothing
about which rows are selected moves.
"""

import re

PATH = r"C:\Sem7\NLP\Project\rc_quantkv\scripts\make_paper_tables.js"

# (old, new, how many occurrences are expected)
EDITS = [
    ('["Role multipliers", "rc_snapkv:suppress_key"]',
     '["RC-Mult-Oracle", "rc_snapkv:suppress_key"]', 1),
    ('["Role quotas", "rc_quota:paper_no_key"]',
     '["RC-Quota-Oracle", "rc_quota:paper_no_key"]', 1),
    ('["Role quotas ($\\\\alpha_{\\\\mathrm{KEY}}{=}0.02$)", "rc_quota:paper_alpha_key_002"]',
     '["RC-Quota-Oracle ($\\\\alpha_{\\\\mathrm{KEY}}{=}0.02$)", "rc_quota:paper_alpha_key_002"]', 1),
    # precision table: oracle labels throughout
    ('const arm = r.arm === "full" ? "Full cache" : "Role quotas";',
     'const arm = r.arm === "full" ? "Full cache" : "RC-Quota-Oracle";', 1),
    # probe table: the row names the mechanism, the columns name the label source
    ('const arm = r.arm.startsWith("rc_quota") ? "Role quotas" : "Role multipliers";',
     'const arm = r.arm.startsWith("rc_quota") ? "RC-Quota" : "RC-Mult";', 1),
    # quantization cost table: oracle labels
    ('["Role quotas @20\\\\%", "rc_quota:paper_no_key", "0.2"]',
     '["RC-Quota-Oracle @20\\\\%", "rc_quota:paper_no_key", "0.2"]', 1),
    ('["Role quotas @30\\\\%", "rc_quota:paper_no_key", "0.3"]',
     '["RC-Quota-Oracle @30\\\\%", "rc_quota:paper_no_key", "0.3"]', 1),
]

src = open(PATH, encoding="utf-8").read()
for old, new, want in EDITS:
    got = src.count(old)
    if got != want:
        raise SystemExit(f"expected {want} of:\n  {old}\nfound {got}. Stopping, nothing written.")
    src = src.replace(old, new)
    print(f"  ok  {new[:60]}")

open(PATH, "w", encoding="utf-8").write(src)
print(f"\n  wrote {PATH}")
print("  arm KEYS untouched; only display labels changed")
