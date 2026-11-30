"""Measure structural-role attention bias -- the premise RC-QuantKV rests on.

The claim under test: in schema-dense prompts, delimiter and key tokens absorb
disproportionate attention relative to value tokens, so an attention-only
eviction policy preferentially discards payload.

Two confounds have to be controlled or the result is meaningless.

**Causal-mask exposure.** Under a causal mask, key position j can only be
attended by the T-j queries at or after it. Summing raw attention columns
therefore rewards *being early*, not being important. Since ``{`` is always at
position 0, a naive column sum would "prove" delimiter dominance from position
alone. We divide each column by its exposure count (T-j), yielding mean
attention received per attending query, which is comparable across positions.
The unnormalised sum is also reported, because that is literally what H2O ranks
by -- the gap between the two columns is itself a finding.

**BOS attention sinks.** The first few positions are known to absorb enormous
attention regardless of content (Xiao et al., StreamingLLM). That is a
positional artifact, not a *structural-role* effect, and it is already handled
by every baseline via a keep-first-k rule. Reporting it as evidence for
role bias would be double-counting a known phenomenon. Every statistic is
therefore reported twice: over all positions, and excluding the first
``--skip-first`` positions. The second number is the one that supports or
refutes the hypothesis.

We additionally record the L1 norm of each token's value vector per role, since
VATP (Guo et al., EMNLP 2024) observes that sink tokens carry near-zero value
norms -- if that holds by role here, part of the correction is already available
without a probe, which is exactly what the `vatp` ablation arm tests.

**Format.** ``--format`` picks the document syntax (default ``json_nested``, the
original generator, so old results reproduce exactly). ``--formats`` runs the
same measurement once per format and prints a cross-format table keyed by
delimiter token fraction -- the test of whether bias scales with delimiter
density rather than being a JSON quirk. Record formats (everything except
``json_nested``) are grown to at least ``--seq-len`` tokens before truncation,
so every format is measured at the same sequence length and length cannot
masquerade as a format effect.

Usage
-----
    python scripts/measure_attention_bias.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --n-samples 16 --seq-len 512
    python scripts/measure_attention_bias.py --formats json,csv,xml,html_table
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.probe.dataset_generator import (  # noqa: E402
    DELIMITER,
    KEY,
    LABEL_NAMES,
    NUM_ROLES,
    VALUE,
    align_roles_to_tokens,
    generate_json_sample,
)
from src.probe.formats import grow_to_token_length, list_formats  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

LOG = get_logger("measure_attention_bias")


# --------------------------------------------------------------------------- #
# Value-vector capture
# --------------------------------------------------------------------------- #
class ValueNormCollector:
    """Records per-position value-vector L1 norms, one hook per layer.

    Models differ in how they project V. Llama and Qwen expose a separate
    ``v_proj``; Phi-3 fuses Q, K and V into a single ``qkv_proj`` whose output
    is ordered [Q | K | V], so there the V block has to be sliced back out.
    """

    def __init__(self, model):
        self.norms: list[torch.Tensor] = []  # one (T,) tensor per layer
        self.handles = []
        cfg = model.config
        n_heads = cfg.num_attention_heads
        self._n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)
        # Where V starts inside a fused [Q | K | V] projection.
        self._v_start = (n_heads + self._n_kv_heads) * head_dim

        for layer in model.model.layers:
            attn = layer.self_attn
            if hasattr(attn, "v_proj"):
                proj, fused = attn.v_proj, False
            elif hasattr(attn, "qkv_proj"):
                proj, fused = attn.qkv_proj, True
            else:
                raise AttributeError(
                    f"{type(attn).__name__} exposes neither v_proj nor qkv_proj; "
                    "add its projection name here"
                )
            self.handles.append(proj.register_forward_hook(self._make_hook(fused)))

    def _make_hook(self, fused: bool):
        def hook(module, inputs, output):
            v = output.detach()[0].float()  # (T, D)
            if fused:
                v = v[:, self._v_start:]
            T, D = v.shape
            head_dim = D // self._n_kv_heads
            v = v.view(T, self._n_kv_heads, head_dim)
            self.norms.append(v.abs().sum(-1).mean(-1).cpu())  # (T,)

        return hook

    def reset(self):
        self.norms = []

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# --------------------------------------------------------------------------- #
# Core measurement
# --------------------------------------------------------------------------- #
@torch.no_grad()
def measure_sample(
    model, input_ids: torch.Tensor, collector: ValueNormCollector
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-layer (raw_attention, exposure_normalised_attention, value_norms).

    Shapes: (n_layers, T), (n_layers, T), (n_layers, T).
    """
    collector.reset()
    out = model(input_ids=input_ids, output_attentions=True, use_cache=False)

    T = input_ids.shape[1]
    # Exposure: key position j is visible to queries j..T-1 -> (T-j) of them.
    exposure = torch.arange(T, 0, -1, dtype=torch.float32)  # [T, T-1, ..., 1]

    raw_layers, norm_layers = [], []
    for attn in out.attentions:
        # attn: (B=1, H, T_q, T_k); sum over queries and average over heads.
        col = attn[0].float().sum(dim=1).mean(dim=0)  # (T_k,)
        raw_layers.append(col.cpu())
        norm_layers.append((col.cpu() / exposure))

    value_norms = torch.stack(collector.norms)  # (n_layers, T)
    del out
    return torch.stack(raw_layers), torch.stack(norm_layers), value_norms


def accumulate(
    stats: dict, labels: torch.Tensor, raw, normed, vnorms, skip_first: int
) -> None:
    """Bucket per-layer statistics by token role, with and without the first-k."""
    n_layers, T = raw.shape
    labels = labels[:T]

    for tag, lo in (("all", 0), (f"skip{skip_first}", skip_first)):
        lab = labels[lo:]
        for role in range(NUM_ROLES):
            sel = (lab == role).nonzero(as_tuple=True)[0] + lo
            if sel.numel() == 0:
                continue
            for layer in range(n_layers):
                key = (tag, role, layer)
                s = stats[key]
                s["raw"] += raw[layer, sel].sum().item()
                s["normed"] += normed[layer, sel].sum().item()
                s["vnorm"] += vnorms[layer, sel].sum().item()
                s["n"] += sel.numel()


def summarize(stats: dict, n_layers: int, skip_first: int) -> dict:
    """Collapse per-layer buckets into per-role means and role ratios."""
    out: dict = {}
    for tag in ("all", f"skip{skip_first}"):
        per_role = {}
        for role in range(NUM_ROLES):
            tot = defaultdict(float)
            for layer in range(n_layers):
                s = stats.get((tag, role, layer))
                if not s or s["n"] == 0:
                    continue
                tot["raw"] += s["raw"]
                tot["normed"] += s["normed"]
                tot["vnorm"] += s["vnorm"]
                tot["n"] += s["n"]
            if tot["n"] == 0:
                continue
            per_role[LABEL_NAMES[role]] = {
                "mean_raw_attention": tot["raw"] / tot["n"],
                "mean_normed_attention": tot["normed"] / tot["n"],
                "mean_value_l1": tot["vnorm"] / tot["n"],
                "n_token_layer_pairs": int(tot["n"]),
            }
        block = {"per_role": per_role}
        if "value" in per_role and per_role["value"]["mean_normed_attention"] > 0:
            v = per_role["value"]
            block["ratios_vs_value"] = {
                r: {
                    "raw": per_role[r]["mean_raw_attention"]
                    / v["mean_raw_attention"],
                    "normed": per_role[r]["mean_normed_attention"]
                    / v["mean_normed_attention"],
                    "value_l1": per_role[r]["mean_value_l1"] / v["mean_value_l1"],
                }
                for r in per_role
            }
        out[tag] = block
    return out


def sample_ratio(labels, raw, normed, vnorms, skip_first: int) -> dict:
    """Delimiter/value ratios for ONE document.

    Collected per sample so the summary can carry a standard deviation. A single
    pooled ratio hides whether the effect is consistent or driven by a couple of
    outlier documents, and that distinction decides whether the premise is
    dependable enough to build a policy on.
    """
    T = raw.shape[1]
    lab = labels[:T]
    idx = {r: (lab == r).nonzero(as_tuple=True)[0] for r in range(NUM_ROLES)}
    idx = {r: i[i >= skip_first] for r, i in idx.items()}
    if any(i.numel() == 0 for i in idx.values()):
        return {}

    def mean_over(t, r):
        return t[:, idx[r]].mean().item()

    v_raw, v_norm, v_vn = (
        mean_over(raw, VALUE),
        mean_over(normed, VALUE),
        mean_over(vnorms, VALUE),
    )
    if not (v_raw and v_norm and v_vn):
        return {}
    return {
        "delim_raw": mean_over(raw, DELIMITER) / v_raw,
        "delim_normed": mean_over(normed, DELIMITER) / v_norm,
        "delim_vnorm": mean_over(vnorms, DELIMITER) / v_vn,
        "key_raw": mean_over(raw, KEY) / v_raw,
        "key_normed": mean_over(normed, KEY) / v_norm,
    }


def spread(rows: list[dict]) -> dict:
    """mean / std / min / max for each per-sample ratio."""
    out = {}
    if not rows:
        return out
    for k in rows[0]:
        vals = torch.tensor([r[k] for r in rows if k in r])
        out[k] = {
            "mean": vals.mean().item(),
            "std": vals.std(unbiased=True).item() if vals.numel() > 1 else 0.0,
            "min": vals.min().item(),
            "max": vals.max().item(),
            "n": vals.numel(),
        }
    return out


def per_layer_table(stats: dict, n_layers: int, tag: str) -> list[dict]:
    """Delimiter/value normalised-attention ratio for each layer."""
    rows = []
    for layer in range(n_layers):
        cell = {}
        for role in range(NUM_ROLES):
            s = stats.get((tag, role, layer))
            cell[LABEL_NAMES[role]] = (
                s["normed"] / s["n"] if s and s["n"] else float("nan")
            )
        val = cell.get("value", float("nan"))
        rows.append(
            {
                "layer": layer,
                **cell,
                "delim_over_value": (cell["delimiter"] / val) if val else float("nan"),
                "key_over_value": (cell["key"] / val) if val else float("nan"),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
def _model_tag(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", model_name.split("/")[-1])


def run_format(fmt: str, args, model, tokenizer, n_layers: int) -> dict:
    """Measure one document format; returns the JSON payload written to disk."""
    import random

    collector = ValueNormCollector(model)
    device = next(model.parameters()).device
    stats: dict = defaultdict(lambda: defaultdict(float))
    # Fresh RNG per format: a format's documents do not depend on which other
    # formats ran before it in a --formats sweep.
    rng = random.Random(args.seed)
    role_counts = torch.zeros(NUM_ROLES)
    per_sample: list[dict] = []

    for i in range(args.n_samples):
        if fmt == "json_nested":
            rt = generate_json_sample(rng, n_pairs=args.n_pairs, max_depth=args.max_depth)
        else:
            rt = grow_to_token_length(
                fmt, rng, tokenizer, args.seq_len, n_fields=args.n_fields, needle=False
            ).rt
        ids, labels = align_roles_to_tokens(tokenizer, rt)
        ids, labels = ids[: args.seq_len], labels[: args.seq_len]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        lab_t = torch.tensor(labels, dtype=torch.long)
        role_counts += torch.bincount(lab_t, minlength=NUM_ROLES).float()

        raw, normed, vnorms = measure_sample(model, input_ids, collector)
        accumulate(stats, lab_t, raw, normed, vnorms, args.skip_first)
        row = sample_ratio(lab_t, raw, normed, vnorms, args.skip_first)
        if row:
            per_sample.append(row)
        LOG.info("[%s] sample %d/%d  T=%d", fmt, i + 1, args.n_samples, len(ids))

    collector.remove()

    summary = summarize(stats, n_layers, args.skip_first)
    skip_tag = f"skip{args.skip_first}"
    layers = per_layer_table(stats, n_layers, skip_tag)

    return {
        "config": vars(args),
        "format": fmt,
        "model": {
            "name": args.model,
            "n_layers": n_layers,
            "n_heads": model.config.num_attention_heads,
            "hidden_size": model.config.hidden_size,
        },
        "token_role_counts": {
            LABEL_NAMES[r]: int(role_counts[r]) for r in range(NUM_ROLES)
        },
        # Over the tokens actually measured (after truncation), token-weighted.
        "delimiter_token_fraction": (
            role_counts[DELIMITER] / role_counts.sum().clamp(min=1)
        ).item(),
        "summary": summary,
        "per_sample_spread": spread(per_sample),
        "per_layer": layers,
    }


def print_report(payload: dict, args, out_path: str) -> None:
    summary = payload["summary"]
    layers = payload["per_layer"]
    counts = payload["token_role_counts"]
    skip_tag = f"skip{args.skip_first}"

    print("\n" + "=" * 74)
    print("ATTENTION BIAS BY STRUCTURAL ROLE")
    print("=" * 74)
    print(f"model      : {args.model}")
    print(f"format     : {payload['format']}")
    print(f"samples    : {args.n_samples} x up to {args.seq_len} tokens")
    print(
        "tokens     : "
        + "  ".join(f"{name}={counts[name]}" for name in LABEL_NAMES)
        + f"  (delimiter fraction {payload['delimiter_token_fraction']:.3f})"
    )

    for tag, note in (
        ("all", "all positions"),
        (skip_tag, f"excluding first {args.skip_first} (BOS sinks removed)"),
    ):
        block = summary[tag]
        print(f"\n--- {note} ---")
        print(
            f"{'role':<11}{'raw attn':>13}{'exposure-norm':>16}{'value L1':>12}"
        )
        for name in LABEL_NAMES:
            m = block["per_role"].get(name)
            if not m:
                continue
            print(
                f"{name:<11}{m['mean_raw_attention']:>13.4f}"
                f"{m['mean_normed_attention']:>16.6f}{m['mean_value_l1']:>12.3f}"
            )
        ratios = block.get("ratios_vs_value", {})
        if ratios:
            print("\n  ratio vs value      raw      exposure-norm      value-L1")
            for name in ("delimiter", "key"):
                if name in ratios:
                    r = ratios[name]
                    print(
                        f"  {name:<16}{r['raw']:>7.2f}x{r['normed']:>17.2f}x"
                        f"{r['value_l1']:>14.2f}x"
                    )

    print("\n--- per-layer delimiter/value (exposure-normalised) ---")
    print(f"{'layer':>6}{'delim/value':>14}{'key/value':>12}")
    for row in layers:
        print(
            f"{row['layer']:>6}{row['delim_over_value']:>14.2f}"
            f"{row['key_over_value']:>12.2f}"
        )

    print("\n" + "=" * 74)
    print("READING THIS RESULT")
    print("=" * 74)
    print(
        "The exposure-normalised column excluding BOS sinks is the number that\n"
        "tests the hypothesis. A ratio near 1.0 means structural role does NOT\n"
        "predict attention once position is controlled for, and the premise of\n"
        "role-conditional eviction does not hold on this model/prompt family.\n"
        "The raw column is what H2O actually ranks by, so a large raw ratio with\n"
        "a small normalised ratio means the bias is real in practice but caused\n"
        "by position rather than role."
    )
    print(f"\nwrote {out_path}")


def print_cross_format_table(payloads: list[dict], args) -> None:
    """One row per format, sorted by delimiter density."""
    skip_tag = f"skip{args.skip_first}"
    print("\n" + "=" * 96)
    print(f"CROSS-FORMAT SUMMARY ({skip_tag}, exposure-normalised unless marked raw)")
    print("=" * 96)
    print(
        f"{'format':<16}{'delim_tok_frac':>15}{'delim/val':>11}{'key/val':>9}"
        f"{'delim/val raw':>15}{'delim/val vL1':>15}{'per-doc delim/val':>21}"
    )
    for p in sorted(payloads, key=lambda q: q["delimiter_token_fraction"]):
        ratios = p["summary"][skip_tag].get("ratios_vs_value", {})
        d = ratios.get("delimiter", {})
        k = ratios.get("key", {})
        sp = p["per_sample_spread"].get("delim_normed")
        per_doc = f"{sp['mean']:.2f} +/- {sp['std']:.2f}" if sp else "n/a"
        nan = float("nan")
        print(
            f"{p['format']:<16}{p['delimiter_token_fraction']:>15.3f}"
            f"{d.get('normed', nan):>10.2f}x{k.get('normed', nan):>8.2f}x"
            f"{d.get('raw', nan):>14.2f}x{d.get('value_l1', nan):>14.2f}x"
            f"{per_doc:>21}"
        )
    print(
        "\nIf role bias is a property of schema density rather than of JSON, the\n"
        "delim/val column should rise with delim_tok_frac across formats."
    )


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--n-pairs", type=int, default=24, help="json_nested only")
    ap.add_argument("--max-depth", type=int, default=3, help="json_nested only")
    ap.add_argument(
        "--n-fields", type=int, default=5, help="fields per record (record formats)"
    )
    ap.add_argument(
        "--format",
        default="json_nested",
        choices=list_formats(),
        help="document format for a single run (default: original JSON generator)",
    )
    ap.add_argument(
        "--formats",
        default=None,
        help="comma list of formats; runs once per format, writes "
             "<out dir>/attention_bias_<modeltag>_<format>.json and a summary table",
    )
    ap.add_argument(
        "--skip-first",
        type=int,
        default=4,
        help="positions excluded in the second statistic (BOS attention sinks)",
    )
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="results/attention_bias.json")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N | mps")
    ap.add_argument("--dtype", default=None, help="auto | float32 | float16 | bfloat16")
    args = ap.parse_args()

    formats = None
    if args.formats:
        formats = [f.strip() for f in args.formats.split(",") if f.strip()]
        unknown = [f for f in formats if f not in list_formats()]
        if unknown:
            ap.error(f"unknown formats {unknown}; choose from {list_formats()}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.utils.device import pick_device_and_dtype, resolve_dtype

    device, default_dtype = pick_device_and_dtype(args.device)
    dtype = default_dtype if args.dtype is None else resolve_dtype(args.dtype, device)
    LOG.info("loading %s (%s, %s, eager attention)", args.model, device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        attn_implementation="eager",  # SDPA/flash return no attention probabilities
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()

    n_layers = model.config.num_hidden_layers
    LOG.info(
        "layers=%d heads=%d hidden=%d",
        n_layers,
        model.config.num_attention_heads,
        model.config.hidden_size,
    )

    runs = [(args.format, args.out)] if formats is None else [
        (
            fmt,
            os.path.join(
                os.path.dirname(args.out) or "results",
                f"attention_bias_{_model_tag(args.model)}_{fmt}.json",
            ),
        )
        for fmt in formats
    ]

    payloads = []
    for fmt, out_path in runs:
        payload = run_format(fmt, args, model, tokenizer, n_layers)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print_report(payload, args, out_path)
        payloads.append(payload)

    if formats is not None:
        print_cross_format_table(payloads, args)


if __name__ == "__main__":
    main()
