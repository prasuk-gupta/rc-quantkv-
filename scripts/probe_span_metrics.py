"""Item 5: span-level evaluation of the role probe, and the margin that matters.

`validate_probe.py` reports per-token quality. The professor asked for
something stricter and more relevant to the task: a value is only useful if
its WHOLE span survives labelling, and an answer is only recoverable if every
token of the answer span is labelled content. A probe can post an excellent
token recall while still clipping one token off most spans.

Three metrics, all over document-span tokens only, since that is where the
policy acts:

  value-span recall       fraction of oracle VALUE spans whose every token is
                          predicted VALUE
  value-span F1           exact-match F1 between predicted and oracle VALUE
                          spans, so over-segmentation is penalised too
  answer-span recall      fraction of SAMPLES whose entire needle answer span
                          is predicted VALUE -- the quantity the eviction
                          policy's usefulness actually rests on

Each is traced across the decision margin added to the VALUE logit, which is
the runtime lever, so the sweep answers "which margin should ship" rather
than reporting one arbitrary operating point.

    python scripts/probe_span_metrics.py checkpoints/probe_Qwen2.5-0.5B-Instruct.pt \
        --formats json,csv,xml,yaml --n-per-format 10 --target-tokens 1024
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from src.eval.needle import make_samples  # noqa: E402
from src.probe.dataset_generator import VALUE  # noqa: E402

MARGINS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def spans(mask: torch.Tensor) -> list[tuple[int, int]]:
    """Contiguous [start, end) runs of True."""
    out, start = [], None
    for i, v in enumerate(mask.tolist()):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--formats", default="json,csv,xml,yaml")
    ap.add_argument("--n-per-format", type=int, default=10)
    ap.add_argument("--target-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--out", default="artifacts/r2_probe_spans.json")
    args = ap.parse_args()

    from src.probe.role_classifier import RoleClassifier
    from src.utils.device import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(args.model, device="cpu", dtype="float32")
    clf = RoleClassifier(args.checkpoint, device="cpu")

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    samples = make_samples(tokenizer, formats, args.n_per_format,
                           args.target_tokens, args.seed)
    print("%d samples over %s" % (len(samples), formats))

    # One forward pass per sample; the margin sweep re-decides from stored logits.
    per_sample = []
    for i, b in enumerate(samples):
        with torch.no_grad():
            out = model(input_ids=b.input_ids, output_hidden_states=True)
        h = out.hidden_states[clf.layer_idx][0]
        lo, hi = b.doc_token_span
        logits = clf.classify_logits(h[lo:hi]).float()
        gold = b.role_ids[lo:hi]
        ans = torch.zeros(hi - lo, dtype=torch.bool)
        pos = b.answer_token_positions
        sel = pos[(pos >= lo) & (pos < hi)] - lo
        ans[sel] = True
        per_sample.append({"logits": logits, "gold": gold, "ans": ans,
                           "format": b.format})
        if (i + 1) % 10 == 0:
            print("  %d/%d" % (i + 1, len(samples)))

    rows = []
    print("\n%8s %12s %12s %12s %14s" % ("margin", "tok_recall", "span_recall",
                                         "span_F1", "answer_span"))
    for m in MARGINS:
        tok_tp = tok_fn = 0
        sp_hit = sp_tot = sp_pred = 0
        ans_ok = 0
        for s in per_sample:
            adj = s["logits"].clone()
            adj[:, VALUE] += m
            pred = adj.argmax(-1)
            gold_v = s["gold"] == VALUE
            pred_v = pred == VALUE

            tok_tp += int((gold_v & pred_v).sum())
            tok_fn += int((gold_v & ~pred_v).sum())

            g_spans = spans(gold_v)
            p_spans = set(spans(pred_v))
            sp_tot += len(g_spans)
            sp_pred += len(p_spans)
            sp_hit += sum(1 for sp in g_spans if sp in p_spans)

            if s["ans"].any() and bool(pred_v[s["ans"]].all()):
                ans_ok += 1

        rec = tok_tp / max(tok_tp + tok_fn, 1)
        sr = sp_hit / max(sp_tot, 1)
        prec = sp_hit / max(sp_pred, 1)
        f1 = 2 * prec * sr / (prec + sr) if (prec + sr) else 0.0
        ar = ans_ok / len(per_sample)
        rows.append({"margin": m, "token_value_recall": rec,
                     "value_span_recall": sr, "value_span_precision": prec,
                     "value_span_f1": f1, "answer_span_recall": ar})
        print("%8.1f %12.4f %12.4f %12.4f %14.4f" % (m, rec, sr, f1, ar))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf8") as fh:
        json.dump({"model": args.model, "checkpoint": args.checkpoint,
                   "formats": formats, "n_per_format": args.n_per_format,
                   "target_tokens": args.target_tokens, "seed": args.seed,
                   "n_samples": len(per_sample), "sweep": rows}, fh, indent=2)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
