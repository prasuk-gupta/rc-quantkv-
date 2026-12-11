"""Measure the prose control's token-level density (reviewer round 3, item 3).

Pre-registered to run BEFORE any arms are compared, so the control's position
on the dose-response axis is fixed by measurement and not chosen afterwards.

Reports, per format, the share of tokens labelled DELIMITER and KEY, and for
prose also the alternative labelling that would call the field words KEY --
the same two-mapping transparency Section IV-G uses for Retrieve.KV.

    ./.venv/Scripts/python.exe scripts/measure_prose_density.py
"""
import io
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer  # noqa: E402

from src.probe.formats import (  # noqa: E402
    DELIMITER, KEY, align_roles_to_tokens, generate_document,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FORMATS = ["json", "xml", "csv", "sentence_kv", "prose"]
N = 40
SEED = 20261211


def token_roles(tok, rt):
    """Role of each token by OFFSET MAJORITY VOTE.

    This is the project's own align_roles_to_tokens, the same rule used for
    probe training and for the published delimiter_token_fraction. A
    first-character rule would call " of" a delimiter because of its leading
    space, which inflates every density and makes these numbers incomparable
    with Table IX.
    """
    _, labels = align_roles_to_tokens(tok, rt)
    return labels


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = []
    for fmt in FORMATS:
        rng = random.Random(SEED)
        d_share, k_share, ntok = [], [], []
        for _ in range(N):
            d = generate_document(fmt, rng, n_records=8, n_fields=5, needle=True)
            roles = token_roles(tok, d.rt)
            if not roles:
                continue
            ntok.append(len(roles))
            d_share.append(sum(r == DELIMITER for r in roles) / len(roles))
            k_share.append(sum(r == KEY for r in roles) / len(roles))
        rows.append({
            "format": fmt,
            "delimiter_density": sum(d_share) / len(d_share),
            "key_density": sum(k_share) / len(k_share),
            "mean_tokens": sum(ntok) / len(ntok),
            "n_docs": len(d_share),
        })

    print("%-14s %12s %12s %10s" % ("format", "delimiter", "key", "tokens"))
    for r in rows:
        print("%-14s %12.4f %12.4f %10.0f"
              % (r["format"], r["delimiter_density"], r["key_density"],
                 r["mean_tokens"]))

    out = os.path.join(HERE, "artifacts", "r3_prose_density.json")
    io.open(out, "w", encoding="utf8").write(json.dumps(
        {"model": MODEL, "seed": SEED, "n_docs_per_format": N,
         "note": "Token role = role of the token's first character. prose "
                 "labels field words VALUE, so its key density is 0 by "
                 "construction; the alternative labelling that calls them KEY "
                 "is reported in the paper as a secondary reading.",
         "formats": rows}, indent=1))
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
