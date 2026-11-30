"""Validate a trained role probe on freshly generated, never-seen documents.

The report printed by `train_probe.py` comes from the split that *drove early
stopping*, so it is mildly optimistic -- the checkpoint was chosen because it
scored well there. This script regenerates documents under a different seed and
scores the frozen probe once, which is the number to quote.

It also reports three things the training report does not:

* **The binary collapse.** Merging KEY and VALUE into "content" gives the
  delimiter-vs-content decision, which is what the eviction policy actually
  needs: the bias measurement found keys to be attention-neutral (1.05x), so the
  hard half of the 3-way problem barely affects the policy.
* **The confusion matrix**, which says *where* errors go. A value predicted as a
  delimiter is the costly error; a value predicted as a key is nearly harmless,
  since both are content.
* **A value-margin sweep**, tracing the recall/precision trade the runtime
  ``classify_protected`` lever exposes.

``--formats csv,xml,...`` validates on each document format separately (see
``src/probe/formats.py``), printing one block per format. Each block's lexical
baseline uses *that format's* syntax characters, so the probe is compared with
the strongest free lookup for the format rather than JSON's punctuation set.

    python scripts/validate_probe.py checkpoints/probe_qwen_hard_macroF1.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.probe.dataset_generator import (  # noqa: E402
    DELIMITER,
    KEY,
    LABEL_NAMES,
    NUM_ROLES,
    VALUE,
    build_dataset,
)
from src.probe.formats import (  # noqa: E402
    STRUCTURAL_CHARS,
    build_multiformat_dataset,
    list_formats,
)
from src.probe.role_classifier import RoleClassifier  # noqa: E402
from src.probe.train_probe import format_report, per_class_prf  # noqa: E402


def confusion(preds: torch.Tensor, targets: torch.Tensor) -> list[list[int]]:
    m = [[0] * NUM_ROLES for _ in range(NUM_ROLES)]
    for t, p in zip(targets.tolist(), preds.tolist()):
        m[t][p] += 1
    return m


_PUNCT = set('{}[],:"') | set(" \t\n\r")


def lexical_baseline(
    tokenizer, input_ids: torch.Tensor, punct: set[str] | None = None
) -> torch.Tensor:
    """Zero-cost baseline: a token is a delimiter iff it is pure punctuation.

    This is the honest competitor to the probe. If a tokenizer lookup table
    matches the probe on the delimiter-vs-content decision, then the probe --
    and the layer-1 forward pass it needs -- is unjustified overhead, and the
    right implementation is a precomputed set of token ids.

    The generator deliberately embeds ``:``, ``/`` and ``{}`` inside values
    (timestamps, URLs, ratios) precisely so this baseline can be beaten on the
    cases where punctuation is payload rather than syntax.

    ``punct`` swaps in another format's syntax characters (``formats.
    STRUCTURAL_CHARS``); judging CSV or XML by JSON's punctuation set would make
    the baseline artificially weak and flatter the probe.
    """
    chars = _PUNCT if punct is None else punct
    cache: dict[int, int] = {}
    out = []
    for tid in input_ids.tolist():
        role = cache.get(tid)
        if role is None:
            piece = tokenizer.decode([tid])
            role = (
                DELIMITER
                if piece and all(c in chars for c in piece)
                else VALUE  # "content"; lexically it cannot separate key/value
            )
            cache[tid] = role
        out.append(role)
    return torch.tensor(out, dtype=torch.long)


def binary_report(preds: torch.Tensor, targets: torch.Tensor) -> dict:
    """Delimiter vs content (key+value merged) -- the decision the policy needs."""
    p = (preds != DELIMITER).long()  # 1 = content
    t = (targets != DELIMITER).long()
    tp = ((p == 1) & (t == 1)).sum().item()
    fp = ((p == 1) & (t == 0)).sum().item()
    fn = ((p == 0) & (t == 1)).sum().item()
    tn = ((p == 0) & (t == 0)).sum().item()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "content_precision": prec,
        "content_recall": rec,
        "content_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "content_lost_to_delimiter": fn,
        "n": tp + tn + fp + fn,
    }


def print_three_way(report: dict, m: list[list[int]], tag: str = "") -> None:
    print("=" * 70)
    print(f"HELD-OUT 3-WAY REPORT{tag} (unseen documents)")
    print("=" * 70)
    print(format_report(report))

    print("\n--- confusion (rows = true, cols = predicted) ---")
    print(f"{'':<11}" + "".join(f"{n:>11}" for n in LABEL_NAMES))
    for r, name in enumerate(LABEL_NAMES):
        print(f"{name:<11}" + "".join(f"{m[r][c]:>11}" for c in range(NUM_ROLES)))

    costly = m[VALUE][DELIMITER]
    total_values = sum(m[VALUE])
    print(
        f"\nvalue -> delimiter (the costly error): {costly} / {total_values} "
        f"= {100 * costly / max(total_values, 1):.2f}% of value tokens"
    )
    print(
        f"value -> key (nearly harmless, both are content): {m[VALUE][KEY]} "
        f"/ {total_values} = {100 * m[VALUE][KEY] / max(total_values, 1):.2f}%"
    )


def print_binary(b: dict, tag: str = "") -> None:
    print("\n" + "=" * 70)
    print(f"BINARY COLLAPSE{tag}: delimiter vs content")
    print("=" * 70)
    print(
        f"content precision={b['content_precision']:.4f}  "
        f"recall={b['content_recall']:.4f}  f1={b['content_f1']:.4f}  "
        f"acc={b['accuracy']:.4f}"
    )
    print(
        f"content tokens misread as delimiters: {b['content_lost_to_delimiter']} "
        f"of {b['n']}"
    )
    if not tag:
        print(
            "\nThis is the decision the eviction policy actually depends on. Keys were\n"
            "measured at 1.05x attention vs values, so key/value confusion barely moves\n"
            "the policy -- the 3-way score understates how useful the probe is in situ."
        )


def print_lexical(lb: dict, b: dict, tag: str = "") -> None:
    print("\n" + "=" * 70)
    print(f"ABLATION{tag}: does the probe beat a tokenizer lookup table?")
    print("=" * 70)
    print(
        f"{'method':<26}{'content_prec':>14}{'content_rec':>13}{'acc':>9}"
        f"{'content lost':>14}"
    )
    print(
        f"{'lexical lookup (free)':<26}{lb['content_precision']:>14.4f}"
        f"{lb['content_recall']:>13.4f}{lb['accuracy']:>9.4f}"
        f"{lb['content_lost_to_delimiter']:>14}"
    )
    print(
        f"{'linear probe (layer 1)':<26}{b['content_precision']:>14.4f}"
        f"{b['content_recall']:>13.4f}{b['accuracy']:>9.4f}"
        f"{b['content_lost_to_delimiter']:>14}"
    )
    delta = b["accuracy"] - lb["accuracy"]
    saved = lb["content_lost_to_delimiter"] - b["content_lost_to_delimiter"]
    print(
        f"\ndelta accuracy: {delta:+.4f}   content tokens rescued from eviction: "
        f"{saved:+d}"
    )
    if delta <= 0.001:
        print(
            "  The probe does NOT beat free lookup on this data. Here a precomputed\n"
            "  delimiter token-id set is the correct implementation, and the layer-1\n"
            "  forward pass is unjustified overhead."
        )
    else:
        print(
            "  The probe beats lookup, and on exactly the cases lookup cannot see:\n"
            "  punctuation that appears inside a payload."
        )


def margin_sweep(logits_t: torch.Tensor, targets_t: torch.Tensor, tag: str = "") -> list:
    print("\n" + "=" * 70)
    print(f"VALUE-MARGIN SWEEP{tag} (runtime recall/precision lever)")
    print("=" * 70)
    print(f"{'margin':>8}{'value_prec':>12}{'value_rec':>11}{'value_f1':>10}"
          f"{'macro_f1':>10}{'val->delim':>12}")
    sweep = []
    for margin in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        adj = logits_t.clone()
        adj[:, VALUE] += margin
        p = adj.argmax(-1)
        rep = per_class_prf(p, targets_t)
        lost = ((targets_t == VALUE) & (p == DELIMITER)).sum().item()
        row = {
            "margin": margin,
            "value_precision": rep["value"]["precision"],
            "value_recall": rep["value"]["recall"],
            "value_f1": rep["value"]["f1"],
            "macro_f1": rep["macro_f1"],
            "value_to_delimiter": lost,
        }
        sweep.append(row)
        print(
            f"{margin:>8.1f}{rep['value']['precision']:>12.4f}"
            f"{rep['value']['recall']:>11.4f}{rep['value']['f1']:>10.4f}"
            f"{rep['macro_f1']:>10.4f}{lost:>12}"
        )
    print(
        "\nThe rightmost column is what matters operationally: value tokens the\n"
        "policy would score at w_delimiter and evict. Raising the margin trades\n"
        "value precision for recall at inference, with no retraining."
    )
    return sweep


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint")
    ap.add_argument("--n-samples", type=int, default=40,
                    help="documents in total, or per format with --formats")
    ap.add_argument("--seed", type=int, default=99991, help="must differ from training")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument(
        "--formats",
        default=None,
        help="comma list of document formats; validates on each separately and "
             "prints one report block (with its own lexical baseline) per format. "
             "Default: the original nested-JSON generator.",
    )
    ap.add_argument("--n-records", type=int, default=8, help="record formats only")
    ap.add_argument("--n-fields", type=int, default=5, help="record formats only")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N | mps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    formats = None
    if args.formats:
        formats = [f.strip() for f in args.formats.split(",") if f.strip()]
        unknown = [f for f in formats if f not in list_formats()]
        if unknown:
            ap.error(f"unknown formats {unknown}; choose from {list_formats()}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.utils.device import pick_device_and_dtype

    device, dtype = pick_device_and_dtype(args.device)
    args.device = device
    clf = RoleClassifier(args.checkpoint, device=device)
    print(clf.describe())
    print(f"\nregenerating {args.n_samples} documents"
          f"{' per format' if formats else ''} with seed={args.seed} "
          f"(training used a different seed)\n")

    tokenizer = AutoTokenizer.from_pretrained(clf.model_name, use_fast=True)
    if formats is None:
        dataset = build_dataset(
            tokenizer,
            n_samples=args.n_samples,
            seed=args.seed,
            n_pairs=args.n_pairs,
            max_length=args.max_length,
        )
        sample_formats = None
    else:
        dataset = build_multiformat_dataset(
            tokenizer,
            formats,
            n_per_format=args.n_samples,
            seed=args.seed,
            n_records=args.n_records,
            n_fields=args.n_fields,
            max_length=args.max_length,
        )
        sample_formats = dataset.formats

    model = AutoModelForCausalLM.from_pretrained(
        clf.model_name, torch_dtype=dtype, attn_implementation="eager", low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    logits, targets, lex = [], [], []
    for i in range(len(dataset)):
        ids = dataset.input_ids[i : i + 1].to(args.device)
        mask = dataset.attention_mask[i : i + 1].to(args.device)
        labels = dataset.labels[i : i + 1].to(args.device)
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        h = out.hidden_states[clf.layer_idx]
        keep = labels != -100
        # Keep logits, not argmax: the margin sweep below re-decides from these
        # rather than paying for a second pass over the corpus.
        logits.append(clf.classify_logits(h[keep]).cpu())
        targets.append(labels[keep].cpu())
        punct = (
            None if sample_formats is None
            else set(STRUCTURAL_CHARS[sample_formats[i]])
        )
        lex.append(
            lexical_baseline(tokenizer, dataset.input_ids[i][keep[0].cpu()], punct)
        )
        del out, h

    if formats is None:
        _report_single(args, clf, logits, targets, lex)
    else:
        _report_per_format(args, clf, formats, sample_formats, logits, targets, lex)


def _report_single(args, clf, logits, targets, lex) -> None:
    """The original single-corpus report; output unchanged."""
    logits_t = torch.cat(logits)
    targets_t = torch.cat(targets)
    preds_t = logits_t.argmax(-1)
    lex_t = torch.cat(lex)

    report = per_class_prf(preds_t, targets_t)
    m = confusion(preds_t, targets_t)
    print_three_way(report, m)
    b = binary_report(preds_t, targets_t)
    print_binary(b)
    lb = binary_report(lex_t, targets_t)
    print_lexical(lb, b)
    sweep = margin_sweep(logits_t, targets_t)

    payload = {
        "checkpoint": args.checkpoint,
        "model": clf.model_name,
        "seed": args.seed,
        "n_samples": args.n_samples,
        "three_way": report,
        "confusion": m,
        "binary_delimiter_vs_content": b,
        "lexical_baseline": lb,
        "value_margin_sweep": sweep,
    }
    _write(args, payload)


def _report_per_format(args, clf, formats, sample_formats, logits, targets, lex) -> None:
    """One report block per format, a cross-format table, and a pooled sweep."""
    per_format: dict[str, dict] = {}
    for fmt in formats:
        idx = [i for i, f in enumerate(sample_formats) if f == fmt]
        logits_t = torch.cat([logits[i] for i in idx])
        targets_t = torch.cat([targets[i] for i in idx])
        preds_t = logits_t.argmax(-1)
        lex_t = torch.cat([lex[i] for i in idx])

        tag = f" [{fmt}]"
        print("\n\n" + "#" * 70)
        print(f"# FORMAT: {fmt}   ({len(idx)} documents, {targets_t.numel()} tokens)")
        print("#" * 70)
        report = per_class_prf(preds_t, targets_t)
        m = confusion(preds_t, targets_t)
        print_three_way(report, m, tag)
        b = binary_report(preds_t, targets_t)
        print_binary(b, tag)
        lb = binary_report(lex_t, targets_t)
        print_lexical(lb, b, tag)
        per_format[fmt] = {
            "n_documents": len(idx),
            "delimiter_token_fraction": (targets_t == DELIMITER).float().mean().item(),
            "three_way": report,
            "confusion": m,
            "binary_delimiter_vs_content": b,
            "lexical_baseline": lb,
            "lexical_punct": "".join(sorted(STRUCTURAL_CHARS[fmt])),
        }

    print("\n\n" + "=" * 92)
    print("CROSS-FORMAT SUMMARY (held-out)")
    print("=" * 92)
    print(f"{'format':<16}{'delim_frac':>11}{'macro_f1':>10}{'value_rec':>11}"
          f"{'probe acc':>11}{'lexical acc':>13}{'delta':>9}{'rescued':>10}")
    for fmt in formats:
        r = per_format[fmt]
        b, lb = r["binary_delimiter_vs_content"], r["lexical_baseline"]
        print(
            f"{fmt:<16}{r['delimiter_token_fraction']:>11.3f}"
            f"{r['three_way']['macro_f1']:>10.4f}"
            f"{r['three_way']['value']['recall']:>11.4f}"
            f"{b['accuracy']:>11.4f}{lb['accuracy']:>13.4f}"
            f"{b['accuracy'] - lb['accuracy']:>+9.4f}"
            f"{lb['content_lost_to_delimiter'] - b['content_lost_to_delimiter']:>+10d}"
        )
    print(
        "\nLexical accuracy uses each format's own syntax characters. Formats whose\n"
        "structure is spelled with letters (html tag names, xml container tags) are\n"
        "where a punctuation lookup must fail and a contextual probe can win."
    )

    sweep = margin_sweep(torch.cat(logits), torch.cat(targets), " [all formats pooled]")
    payload = {
        "checkpoint": args.checkpoint,
        "model": clf.model_name,
        "seed": args.seed,
        "n_samples_per_format": args.n_samples,
        "formats": formats,
        "per_format": per_format,
        "value_margin_sweep_pooled": sweep,
    }
    _write(args, payload)


def _write(args, payload: dict) -> None:
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
