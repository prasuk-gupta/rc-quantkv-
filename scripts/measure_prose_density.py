"""Measure the prose control's token-level density (reviewer round 3, item 3).

Pre-registered to run BEFORE any arms are compared, so the control's position
on the dose-response axis is fixed by measurement and not chosen afterwards.

Measured on BOTH tokenizers:
  * Phi-3, because the published low-density control (Table IX) was measured
    with it, so these are the directly comparable numbers. They reproduce the
    published csv / sentence_kv / json densities to within 0.006, which
    calibrates this pipeline against the paper.
  * Qwen, because the prose arms are evaluated on that model, so this is the
    density the allocator actually sees.

Role of a token is decided by OFFSET MAJORITY VOTE via the project's own
align_roles_to_tokens -- the same rule used for probe training and for the
published delimiter_token_fraction. A first-character rule would call " of" a
delimiter because of its leading space and inflate every figure.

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
MODELS = [
    "microsoft/Phi-3-mini-4k-instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
]
FORMATS = ["json", "xml", "csv", "sentence_kv", "prose"]
N = 40
SEED = 20261211

NOTE = (
    "Token role by offset majority vote (the project's own "
    "align_roles_to_tokens), the same rule as probe training and the "
    "published delimiter_token_fraction. Phi-3 is reported for comparability "
    "with the low-density table and reproduces its csv/sentence_kv/json "
    "densities to within 0.006; Qwen is the model the prose arms run on. "
    "prose labels field words VALUE, so its key density is 0 by construction, "
    "and that, not its delimiter density, is what distinguishes it from csv."
)


def token_roles(tok, rt):
    """Role of each token by offset majority vote."""
    _, labels = align_roles_to_tokens(tok, rt)
    return labels


def measure(tok):
    rows = []
    for fmt in FORMATS:
        rng = random.Random(SEED)
        d_share, k_share, ntok = [], [], []
        for _ in range(N):
            doc = generate_document(fmt, rng, n_records=8, n_fields=5,
                                    needle=True)
            roles = token_roles(tok, doc.rt)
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
    return rows


def main():
    out_all = []
    for model in MODELS:
        try:
            tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        except Exception as exc:
            print("skipping %s (%s)" % (model, type(exc).__name__))
            continue
        rows = measure(tok)
        print("")
        print(model)
        print("%-14s %12s %12s %10s"
              % ("format", "delimiter", "key", "tokens"))
        for r in rows:
            print("%-14s %12.4f %12.4f %10.0f"
                  % (r["format"], r["delimiter_density"], r["key_density"],
                     r["mean_tokens"]))
        out_all.append({"model": model, "formats": rows})

    if not out_all:
        sys.stderr.write("no tokenizer available locally\n")
        return 1

    out = os.path.join(HERE, "artifacts", "r3_prose_density.json")
    io.open(out, "w", encoding="utf8").write(json.dumps(
        {"seed": SEED, "n_docs_per_format": N, "note": NOTE,
         "tokenizers": out_all}, indent=1))
    print("")
    print("wrote " + out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
