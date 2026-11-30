"""Turn raw bias measurements into policy-effective over-ranking factors.

`measure_attention_bias.py` reports two attention statistics per role. This
script answers the question the measurement exists to settle: **by how much does
each eviction policy over-rank structural tokens relative to payload, among the
tokens it is actually free to evict?**

Three distinctions drive the arithmetic.

1. *Policies rank by raw accumulated attention*, not by the exposure-normalised
   figure. The normalised column is an analytical control that separates role
   from position; the raw column is what H2O literally sorts on. Both are
   reported, because they answer different questions -- "is the effect real?"
   versus "how badly does the deployed policy misrank?".

2. *The first k positions are never evicted* by any baseline (the keep-sinks
   rule). Including them inflates the apparent bias with an effect that is
   already handled. All policy figures below therefore use the skip-k slice.

3. *VATP already applies a partial correction.* Its score multiplies attention
   by the value-vector L1 norm, and sink tokens carry smaller value norms. So
   VATP's effective over-ranking is the product of the two ratios, and the role
   weight only has to close whatever VATP leaves open.

The calibrated weight reported at the end is simply the reciprocal of VATP's
residual over-ranking -- the multiplier that would put a delimiter and a value
token of otherwise equal salience on equal footing.

    python scripts/analyze_bias.py results/attention_bias_qwen05b.json
"""

from __future__ import annotations

import argparse
import json


def analyze(payload: dict) -> dict:
    skip = payload["config"]["skip_first"]
    skip_tag = f"skip{skip}"

    all_r = payload["summary"]["all"]["ratios_vs_value"]
    ev_r = payload["summary"][skip_tag]["ratios_vs_value"]

    out = {"skip_first": skip, "roles": {}}
    for role in ("delimiter", "key"):
        if role not in ev_r:
            continue
        raw = ev_r[role]["raw"]
        normed = ev_r[role]["normed"]
        vnorm = ev_r[role]["value_l1"]

        h2o = raw
        vatp = raw * vnorm
        out["roles"][role] = {
            "attention_ratio_raw": raw,
            "attention_ratio_exposure_normalised": normed,
            "value_l1_ratio": vnorm,
            "h2o_overranking": h2o,
            "vatp_overranking": vatp,
            "vatp_correction_pct": (1 - vatp / h2o) * 100,
            "calibrated_role_weight": 1.0 / vatp if vatp else float("nan"),
            "with_bos_h2o_overranking": all_r[role]["raw"],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="results/attention_bias_qwen05b.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    payload = json.load(open(args.path, encoding="utf-8"))
    res = analyze(payload)
    model = payload["model"]["name"]
    counts = payload["token_role_counts"]
    n_tok = sum(counts.values())

    print("=" * 76)
    print("POLICY-EFFECTIVE STRUCTURAL OVER-RANKING")
    print("=" * 76)
    print(f"model   : {model}")
    print(f"tokens  : {n_tok} ({', '.join(f'{k}={v}' for k, v in counts.items())})")
    print(f"scope   : evictable tokens only (first {res['skip_first']} excluded)")
    print()
    print(f"{'':<12}{'attn(raw)':>11}{'attn(norm)':>12}{'||v||':>9}"
          f"{'H2O':>9}{'VATP':>9}{'w*':>8}")
    for role, m in res["roles"].items():
        print(
            f"{role:<12}{m['attention_ratio_raw']:>10.2f}x"
            f"{m['attention_ratio_exposure_normalised']:>11.2f}x"
            f"{m['value_l1_ratio']:>8.2f}x"
            f"{m['h2o_overranking']:>8.2f}x"
            f"{m['vatp_overranking']:>8.2f}x"
            f"{m['calibrated_role_weight']:>8.2f}"
        )
    print()
    print("  attn(raw)  ratio of accumulated attention vs value tokens")
    print("  attn(norm) same, divided by causal-mask exposure (isolates role)")
    print("  ||v||      ratio of value-vector L1 norm vs value tokens")
    print("  H2O        over-ranking under attention-only scoring")
    print("  VATP       over-ranking under attention x ||v||")
    print("  w*         role weight that would neutralise VATP's residual bias")

    d = res["roles"].get("delimiter")
    if d:
        print("\n" + "-" * 76)
        print("INTERPRETATION")
        print("-" * 76)
        print(
            f"Including the BOS sinks, delimiters out-rank values by "
            f"{d['with_bos_h2o_overranking']:.2f}x under H2O. Most of that is "
            f"positional:\namong evictable tokens the factor falls to "
            f"{d['h2o_overranking']:.2f}x."
        )
        print(
            f"\nVATP's value-norm term removes {d['vatp_correction_pct']:.0f}% of "
            f"the remaining gap on its own\n(delimiters carry "
            f"{d['value_l1_ratio']:.2f}x the value norm), leaving "
            f"{d['vatp_overranking']:.2f}x for role weighting to close."
        )
        k = res["roles"].get("key")
        if k:
            print(
                f"\nKeys are near-neutral ({k['attention_ratio_exposure_normalised']:.2f}x "
                f"normalised attention, {k['vatp_overranking']:.2f}x under VATP), so a "
                f"graded\nthree-way weighting may be unnecessary -- the effect is "
                f"delimiter-vs-content."
            )
        print(
            f"\nCalibrated w_delimiter = {d['calibrated_role_weight']:.2f}. A weight far "
            f"below this over-corrects,\npushing delimiters below values of equal "
            f"salience rather than to parity."
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
