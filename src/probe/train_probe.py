"""Train the token-role linear probe on frozen base-model hidden states.

The base LLM is never updated -- RC-QuantKV is retraining-free by construction.
We run a no-grad forward pass over the synthetic corpus, harvest hidden states
from one early layer, and fit a single ``nn.Linear(hidden_dim, 3)`` on top.

Why layer 1 rather than the embedding table: keys and values in schema-dense
text are lexically indistinguishable (``"attr_9f3a": "val_7b21"`` -- both are
prefix + hex). Static embeddings therefore cannot separate KEY from VALUE at all;
the distinction is positional/contextual and only appears once self-attention has
run at least once. Layer 1 is the cheapest place where it exists.

Usage
-----
    python -m src.probe.train_probe --config configs/default_phi3.yaml
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from .dataset_generator import (
    LABEL_NAMES,
    NUM_ROLES,
    VALUE,
    ProbeDataset,
    build_dataset,
)


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
@dataclass
class Features:
    """Flat token-level features. ``x`` is fp16 on CPU to keep memory sane.

    ``doc`` records which source document each token came from. It exists so the
    train/val split can be made at the document level: tokens inside one JSON
    object are heavily correlated (same keys, same nesting, same value formats),
    so a random token-level split puts near-duplicates on both sides and reports
    an F1 that will not survive contact with an unseen document.
    """

    x: torch.Tensor  # (n_tokens, hidden_dim) fp16
    y: torch.Tensor  # (n_tokens,) int64
    doc: torch.Tensor  # (n_tokens,) int64 -- source document index

    def __len__(self) -> int:
        return self.x.shape[0]


@torch.no_grad()
def extract_hidden_states(
    model,
    dataset: ProbeDataset,
    layer_idx: int,
    batch_size: int = 2,
    device: str = "cuda",
) -> Features:
    """Run the frozen model and collect hidden states for every non-pad token.

    ``hidden_states[0]`` is the embedding output, so ``hidden_states[k]`` is the
    output of transformer block ``k``. ``layer_idx=1`` means "after one block".
    """
    model.eval()
    feats: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    docs: list[torch.Tensor] = []

    n = len(dataset)
    for start in tqdm(range(0, n, batch_size), desc="extract", unit="batch"):
        ids = dataset.input_ids[start : start + batch_size].to(device)
        mask = dataset.attention_mask[start : start + batch_size].to(device)
        labels = dataset.labels[start : start + batch_size].to(device)

        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        if layer_idx >= len(out.hidden_states):
            raise IndexError(
                f"layer_idx={layer_idx} out of range; model exposes "
                f"{len(out.hidden_states)} hidden-state tensors (0 = embeddings)."
            )
        h = out.hidden_states[layer_idx]  # (B, T, H)

        keep = labels != -100
        feats.append(h[keep].to(torch.float16).cpu())
        labs.append(labels[keep].cpu())
        # keep.sum(dim=1) gives the token count contributed by each document
        for offset, count in enumerate(keep.sum(dim=1).cpu().tolist()):
            docs.append(torch.full((count,), start + offset, dtype=torch.long))
        del out, h

    return Features(torch.cat(feats), torch.cat(labs), torch.cat(docs))


# --------------------------------------------------------------------------- #
# Metrics (kept dependency-light; sklearn is only used for the printed report)
# --------------------------------------------------------------------------- #
def per_class_prf(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, dict]:
    """Precision / recall / F1 per role, plus macro F1."""
    report: dict[str, dict] = {}
    f1s = []
    for r in range(NUM_ROLES):
        tp = ((preds == r) & (targets == r)).sum().item()
        fp = ((preds == r) & (targets != r)).sum().item()
        fn = ((preds != r) & (targets == r)).sum().item()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        report[LABEL_NAMES[r]] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": tp + fn,
        }
    report["macro_f1"] = sum(f1s) / NUM_ROLES
    report["accuracy"] = (preds == targets).float().mean().item()
    return report


def format_report(report: dict) -> str:
    lines = [f"{'role':<11}{'prec':>8}{'recall':>8}{'f1':>8}{'support':>9}"]
    for name in LABEL_NAMES:
        m = report[name]
        lines.append(
            f"{name:<11}{m['precision']:>8.4f}{m['recall']:>8.4f}"
            f"{m['f1']:>8.4f}{m['support']:>9d}"
        )
    lines.append(f"macro_f1={report['macro_f1']:.4f}  acc={report['accuracy']:.4f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Probe training
# --------------------------------------------------------------------------- #
def selection_score(report: dict, metric: str) -> float:
    """The scalar early stopping maximises.

    ``macro_f1`` is the balanced default. ``value_recall`` targets the error that
    actually costs accuracy downstream -- a value token misclassified as a
    delimiter gets weight 0.2 and is evicted, losing the answer. Optimising pure
    recall alone is degenerate (predict VALUE everywhere scores 1.0), so
    ``value_recall`` here is guarded: recall is maximised subject to value
    precision not collapsing, via a recall-weighted F-beta with beta=3.
    """
    if metric == "macro_f1":
        return report["macro_f1"]
    if metric == "value_f1":
        return report["value"]["f1"]
    if metric == "value_recall":
        p, r = report["value"]["precision"], report["value"]["recall"]
        beta2 = 9.0  # beta=3: recall weighted 9x precision
        return (1 + beta2) * p * r / (beta2 * p + r) if (p + r) else 0.0
    raise ValueError(f"unknown selection metric: {metric}")


def train_probe(
    feats: Features,
    hidden_dim: int,
    class_weights: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 4096,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_frac: float = 0.15,
    patience: int = 4,
    seed: int = 0,
    device: str = "cuda",
    select_metric: str = "macro_f1",
    value_weight_boost: float = 1.0,
) -> tuple[nn.Linear, dict]:
    """Fit the linear probe, early-stopping on ``select_metric``.

    ``value_weight_boost`` scales the VALUE class weight above its
    inverse-frequency value, trading delimiter precision for value recall. The
    asymmetry is deliberate: keeping a delimiter that should have been evicted
    costs one cache slot, while evicting a value costs the answer.
    """
    g = torch.Generator().manual_seed(seed)

    # Split by document, not by token -- see Features docstring.
    doc_ids = torch.unique(feats.doc)
    shuffled = doc_ids[torch.randperm(len(doc_ids), generator=g)]
    n_val_docs = max(1, int(round(len(shuffled) * val_frac)))
    val_docs = set(shuffled[:n_val_docs].tolist())
    is_val = torch.tensor([d in val_docs for d in feats.doc.tolist()])
    val_idx = is_val.nonzero(as_tuple=True)[0]
    train_idx = (~is_val).nonzero(as_tuple=True)[0]
    print(
        f"[probe] split by document: {len(shuffled) - n_val_docs} train / "
        f"{n_val_docs} val docs  ({len(train_idx)} / {len(val_idx)} tokens)"
    )

    probe = nn.Linear(hidden_dim, NUM_ROLES).to(device).float()
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    weights = class_weights.clone().float()
    if value_weight_boost != 1.0:
        weights[VALUE] *= value_weight_boost
        print(
            f"[probe] value class weight boosted x{value_weight_boost} "
            f"-> {weights.tolist()}"
        )
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))

    xv = feats.x[val_idx].to(device).float()
    yv = feats.y[val_idx].to(device)

    best_f1, best_state, stale = -1.0, None, 0
    best_report: dict = {}

    for epoch in range(epochs):
        probe.train()
        epoch_perm = train_idx[torch.randperm(len(train_idx), generator=g)]
        total, seen = 0.0, 0
        for i in range(0, len(epoch_perm), batch_size):
            idx = epoch_perm[i : i + batch_size]
            xb = feats.x[idx].to(device).float()
            yb = feats.y[idx].to(device)
            loss = loss_fn(probe(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            seen += len(idx)

        probe.eval()
        with torch.no_grad():
            report = per_class_prf(probe(xv).argmax(-1), yv)
        score = selection_score(report, select_metric)
        print(
            f"epoch {epoch:>3}  loss={total / max(seen, 1):.4f}  "
            f"macro_f1={report['macro_f1']:.4f}  acc={report['accuracy']:.4f}  "
            f"value_recall={report['value']['recall']:.4f}  "
            f"value_prec={report['value']['precision']:.4f}  "
            f"[{select_metric}={score:.4f}]"
        )

        if score > best_f1 + 1e-5:
            best_f1, best_report, stale = score, report, 0
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                print(f"early stop at epoch {epoch} (no gain for {patience} epochs)")
                break

    if best_state is not None:
        probe.load_state_dict(best_state)
    return probe, best_report


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Train the RC-QuantKV token-role probe.")
    ap.add_argument("--config", default="configs/default_phi3.yaml")
    ap.add_argument("--model", default=None, help="override config model id")
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--layer-idx", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="override checkpoint path")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--cache-features",
        default=None,
        help="path to cache extracted hidden states; reused if it already exists "
             "(extraction dominates runtime on CPU, training is seconds)",
    )
    ap.add_argument("--dump-alignment", default=None, help="write a .jsonl for review")
    ap.add_argument(
        "--select-metric",
        default=None,
        choices=["macro_f1", "value_f1", "value_recall"],
        help="metric early stopping maximises (default from config)",
    )
    ap.add_argument(
        "--value-weight-boost",
        type=float,
        default=None,
        help="scale the VALUE class weight above inverse-frequency",
    )
    ap.add_argument(
        "--formats",
        default=None,
        help="comma list of document formats (see src/probe/formats.py) to train "
             "on; --n-samples is split evenly across them. Default: the original "
             "nested-JSON generator.",
    )
    args = ap.parse_args()
    args.formats = (
        [f.strip() for f in args.formats.split(",") if f.strip()]
        if args.formats
        else None
    )

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_id = args.model or cfg["model"]["name"]
    probe_cfg = cfg["probe"]
    layer_idx = args.layer_idx if args.layer_idx is not None else probe_cfg["layer_idx"]
    n_samples = args.n_samples or probe_cfg["n_samples"]
    epochs = args.epochs or probe_cfg["epochs"]

    # Imported here so `--help` works without transformers installed.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[probe] model={model_id} layer_idx={layer_idx} device={args.device}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    if args.formats:
        from .formats import build_multiformat_dataset

        # ceil, so every format gets the same count and the total is >= n_samples
        n_per_format = -(-n_samples // len(args.formats))
        print(
            f"[probe] generating {n_per_format} synthetic samples per format "
            f"for {args.formats} ..."
        )
        dataset = build_multiformat_dataset(
            tokenizer,
            args.formats,
            n_per_format=n_per_format,
            seed=args.seed,
            n_records=probe_cfg.get("n_records", 8),
            n_fields=probe_cfg.get("n_fields", 5),
            max_length=probe_cfg.get("max_length", 1024),
        )
    else:
        print(f"[probe] generating {n_samples} synthetic samples ...")
        dataset = build_dataset(
            tokenizer,
            n_samples=n_samples,
            seed=args.seed,
            n_pairs=probe_cfg.get("n_pairs", 12),
            max_depth=probe_cfg.get("max_depth", 3),
            max_length=probe_cfg.get("max_length", 1024),
        )
    hist = dataset.label_histogram()
    print("[probe] label histogram:", {k: f"{v:.3f}" for k, v in hist.items()})
    if min(hist.values()) < 0.05:
        print(
            "[probe] WARNING: a role holds <5% of tokens; raise n_pairs or "
            "adjust the generator before trusting the macro F1."
        )
    if args.dump_alignment:
        from .dataset_generator import save_jsonl

        save_jsonl(dataset, tokenizer, args.dump_alignment)
        print(f"[probe] alignment dump -> {args.dump_alignment}")

    cache_path = args.cache_features
    if cache_path and os.path.exists(cache_path):
        blob = torch.load(cache_path, weights_only=True)
        if blob["signature"] != _feature_signature(args, model_id, layer_idx, n_samples):
            raise ValueError(
                f"{cache_path} was built with different settings "
                f"({blob['signature']}); delete it or pass a new --cache-features path."
            )
        feats = Features(blob["x"], blob["y"], blob["doc"])
        hidden_dim = blob["hidden_dim"]
        print(f"[probe] reusing cached features from {cache_path}: {len(feats)} tokens")
        probe, report = _fit(args, probe_cfg, feats, hidden_dim, dataset)
        _save(args, probe_cfg, probe, report, hidden_dim, layer_idx, model_id)
        return

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        # eager: the eviction policy later needs real attention probabilities,
        # and keeping one implementation everywhere avoids surprises.
        attn_implementation="eager",
        trust_remote_code=True,
    ).to(args.device)
    for p in model.parameters():
        p.requires_grad_(False)

    hidden_dim = model.config.hidden_size
    t0 = time.time()
    feats = extract_hidden_states(
        model,
        dataset,
        layer_idx=layer_idx,
        batch_size=probe_cfg.get("extract_batch_size", 2),
        device=args.device,
    )
    print(
        f"[probe] extracted {len(feats)} token features "
        f"(dim={hidden_dim}) in {time.time() - t0:.1f}s"
    )

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(
            {
                "x": feats.x,
                "y": feats.y,
                "doc": feats.doc,
                "hidden_dim": hidden_dim,
                "signature": _feature_signature(
                    args, model_id, layer_idx, n_samples
                ),
            },
            cache_path,
        )
        print(f"[probe] cached features -> {cache_path}")

    # The base model is no longer needed; free it before probe training.
    del model
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    probe, report = _fit(args, probe_cfg, feats, hidden_dim, dataset)
    _save(args, probe_cfg, probe, report, hidden_dim, layer_idx, model_id)


def _feature_signature(args, model_id, layer_idx, n_samples) -> str:
    sig = f"{model_id}|layer={layer_idx}|n={n_samples}|seed={args.seed}"
    # Only appended when set, so feature caches built before --formats existed
    # stay valid; without it a multi-format run would silently reuse JSON features.
    if getattr(args, "formats", None):
        sig += f"|formats={','.join(args.formats)}"
    return sig


def _resolve(args, probe_cfg, name, default):
    """CLI flag wins, then config, then default."""
    val = getattr(args, name, None)
    return val if val is not None else probe_cfg.get(name, default)


def _fit(args, probe_cfg, feats, hidden_dim, dataset):
    return train_probe(
        feats,
        hidden_dim=hidden_dim,
        class_weights=dataset.class_weights(),
        epochs=_resolve(args, probe_cfg, "epochs", 20),
        batch_size=probe_cfg.get("train_batch_size", 4096),
        lr=probe_cfg.get("lr", 1e-3),
        weight_decay=probe_cfg.get("weight_decay", 1e-4),
        val_frac=probe_cfg.get("val_frac", 0.15),
        patience=probe_cfg.get("patience", 4),
        seed=args.seed,
        device=args.device,
        select_metric=_resolve(args, probe_cfg, "select_metric", "macro_f1"),
        value_weight_boost=_resolve(args, probe_cfg, "value_weight_boost", 1.0),
    )


def _save(args, probe_cfg, probe, report, hidden_dim, layer_idx, model_id):
    print("\n[probe] best validation report")
    print(format_report(report))
    print(
        "\nNote: `value` recall is the number that matters -- a value token "
        "misclassified as a delimiter is exactly the eviction failure "
        "RC-QuantKV exists to prevent."
    )

    out_path = args.out or probe_cfg.get(
        "checkpoint", f"checkpoints/probe_{model_id.split('/')[-1]}.pt"
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in probe.state_dict().items()},
            "hidden_dim": hidden_dim,
            "layer_idx": layer_idx,
            "model_name": model_id,
            "label_names": list(LABEL_NAMES),
            "val_report": report,
            "select_metric": _resolve(args, probe_cfg, "select_metric", "macro_f1"),
            "value_weight_boost": _resolve(
                args, probe_cfg, "value_weight_boost", 1.0
            ),
            # training document formats; the default path is the legacy generator
            "formats": list(getattr(args, "formats", None) or ["json_nested"]),
        },
        out_path,
    )
    size_kb = os.path.getsize(out_path) / 1024
    print(f"\n[probe] saved -> {out_path}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
