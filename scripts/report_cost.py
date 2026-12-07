"""Reproduce every number in tab_cost, tab_throughput and tab_memory.

Review 2, item 7 asks for prefill latency, probe latency, quota-allocation
time, quantization time, decoding throughput and peak GPU memory. All six are
recorded on every result row already (see src/eval/needle.py, where the row is
assembled), so this script is pure analysis: it reads the banked JSONL and
prints the figures the three tables report.

One rule is enforced rather than documented: telemetry is never pooled across
accelerators. paper/tab_seeds.tex records that seed 1234 ran on an L4 and
seeds 777 and 999 on an A100, so a pooled median would describe no machine
that exists. Every figure below is reported per configuration.

Usage:
    python scripts/report_cost.py
    python scripts/report_cost.py --check   # non-zero exit if a value drifted
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUOTA = "rc_quota:paper_no_key"

# (label, model, gpu, context, backend, path)
CONFIGS = [
    ("Phi-3-mini", "T4", 1800, "eager", "results/ablation_Phi-3-mini-4k-instruct.jsonl"),
    ("Qwen2.5-7B", "L4", 4096, "eager", "artifacts/r2_qwen7b_main.jsonl"),
    ("Qwen2.5-7B", "A100", 4096, "eager", "artifacts/r2_qwen7b_seeds.jsonl"),
    ("Qwen2.5-7B", "L4", 4096, "SDPA", "artifacts/anchor_sdpa_4k.jsonl"),
    ("Qwen2.5-7B", "L4", 16384, "SDPA", "artifacts/longctx_sdpa_16k.jsonl"),
]

PROBE_FILES = [
    "artifacts/r2_id_phi3.jsonl",
    "artifacts/r2_probe_wide.jsonl",
    "artifacts/r2_probe_keyquota.jsonl",
]

# Files holding both precisions on the same prompts, for the quantization cost.
QUANT_FILES = [
    ("Qwen2.5-7B, L4, 4096, SDPA", "artifacts/int4_sdpa_4k.jsonl"),
    ("Phi-3-mini, T4, 1800, eager", "results/ablation_Phi-3-mini-4k-instruct.jsonl"),
]

# Same prompts, same context, same GPU, backend varied.
BACKEND_PAIRS = [
    ("Phi-3, T4, 1800", "artifacts/phi3_eager_none.jsonl", "artifacts/phi3_sdpa_none.jsonl"),
    ("Qwen-7B, L4, 4096", "artifacts/r2_qwen7b_main.jsonl", "artifacts/anchor_sdpa_4k.jsonl"),
]

# What the tables print. --check compares against these.
EXPECTED = {
    "cost": {
        # label -> (prefill s, bookkeeping ms, snapkv ms, quota ms)
        "Phi-3-mini/T4/1800/eager": (1.678, 17.9, 36.0, 56.3),
        "Qwen2.5-7B/L4/4096/eager": (3.728, 7.8, 26.4, 43.3),
        "Qwen2.5-7B/A100/4096/eager": (0.898, 8.3, 23.2, 42.8),
        "Qwen2.5-7B/L4/4096/SDPA": (1.270, 6.9, 22.9, 42.2),
        "Qwen2.5-7B/L4/16384/SDPA": (5.751, 13.1, 32.1, 51.9),
    },
    "memory_saved_mb": {
        "Qwen2.5-7B/L4/4096/SDPA": 435.0,
        "Qwen2.5-7B/L4/16384/SDPA": 1721.0,
    },
    "eager_premium_mb": {"Phi-3, T4, 1800": 713.4, "Qwen-7B, L4, 4096": 4213.0},
}


def load(rel: str) -> list[dict]:
    path = ROOT / rel
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def med(values):
    return st.median(values) if values else float("nan")


def key(row: dict):
    return (row["sample_id"], row["arm"], row["budget"], row["role_source"])


def steps(row: dict) -> int:
    """Generated token count, recovered from the two timing fields."""
    return round(row["decode_tokens_per_second"] * row["decode_seconds"])


def arm_median(rows, arm, field, scale=1.0):
    return med([r[field] * scale for r in rows if r["arm"] == arm])


def report(check: bool) -> int:
    failures: list[str] = []

    def expect(group: str, name: str, got: float, tol: float):
        want = EXPECTED.get(group, {}).get(name)
        if want is None:
            return
        if abs(got - want) > tol:
            failures.append(f"{group}/{name}: got {got:.3f}, tables say {want:.3f}")

    print("=" * 72)
    print("tab_cost -- per-prompt median time")
    print(f"{'configuration':30s} {'prefill':>9s} {'bookkeep':>9s} {'snapkv':>8s} {'quotas':>8s}")
    for model, gpu, ctx, backend, path in CONFIGS:
        rows = [r for r in load(path) if r["quant"] == "fp"]
        if not rows:
            print(f"  missing: {path}")
            continue
        label = f"{model}/{gpu}/{ctx}/{backend}"
        prefill = med([r["prefill_seconds"] for r in rows])
        floor = arm_median(rows, "full", "compress_seconds", 1000)
        snap = arm_median(rows, "snapkv", "compress_seconds", 1000)
        quota = arm_median(rows, QUOTA, "compress_seconds", 1000)
        print(f"{label:30s} {prefill:8.3f}s {floor:8.1f}ms {snap:7.1f}ms {quota:7.1f}ms"
              f"   (quota premium over snapkv {quota - snap:+.1f}ms)")
        want = EXPECTED["cost"].get(label)
        if want:
            for got, idx, tol, unit in ((prefill, 0, 0.002, "s"), (floor, 1, 0.1, "ms"),
                                        (snap, 2, 0.1, "ms"), (quota, 3, 0.1, "ms")):
                if abs(got - want[idx]) > tol:
                    failures.append(f"cost/{label} col{idx}: got {got:.3f}{unit}, "
                                    f"tables say {want[idx]:.3f}{unit}")

    print("=" * 72)
    print("probe latency -- measured directly, not inferred from a difference")
    for path in PROBE_FILES:
        rows = [r for r in load(path) if r.get("probe_seconds") is not None]
        if not rows:
            print(f"  missing or no probe rows: {path}")
            continue
        gpu = (rows[0].get("run") or {}).get("gpu")
        pms = med([r["probe_seconds"] * 1000 for r in rows])
        pre = med([r["prefill_seconds"] for r in rows])
        print(f"  {path:40s} n={len(rows):5d} gpu={str(gpu):12s} "
              f"probe={pms:5.2f}ms = {100 * pms / 1000 / pre:.2f}% of prefill")

    print("=" * 72)
    print("quantization time -- matched on (sample_id, arm, budget, role_source)")
    for label, path in QUANT_FILES:
        rows = load(path)
        fp = {key(r): r for r in rows if r["quant"] == "fp"}
        for quant in ("int4", "int2"):
            other = {key(r): r for r in rows if r["quant"] == quant}
            shared = sorted(set(fp) & set(other))
            if not shared:
                continue
            delta = med([(other[k]["compress_seconds"] - fp[k]["compress_seconds"]) * 1000
                         for k in shared])
            print(f"  {label:32s} {quant}: pairs={len(shared):4d} premium={delta:+7.2f}ms")

    print("=" * 72)
    print("tab_throughput -- quota arm vs uncompressed, paired on sample_id")
    for model, gpu, ctx, backend, path in CONFIGS:
        rows = [r for r in load(path) if r["quant"] == "fp"]
        if not rows:
            continue
        full = {r["sample_id"]: r for r in rows if r["arm"] == "full"}
        cells = []
        for budget in sorted({r["budget"] for r in rows if r["arm"] == QUOTA}):
            sub = [r for r in rows if r["arm"] == QUOTA and r["budget"] == budget
                   and r["sample_id"] in full]
            if not sub:
                continue
            ratio = med([r["decode_tokens_per_second"]
                         / full[r["sample_id"]]["decode_tokens_per_second"] for r in sub])
            cells.append(f"B={budget}:{(ratio - 1) * 100:+.1f}% (n={len(sub)})")
        print(f"  {model}/{gpu}/{ctx}/{backend}: " + "  ".join(cells))

    print("  -- output-length control: pairs that generated an identical token count")
    for model, gpu, ctx, backend, path in CONFIGS:
        rows = [r for r in load(path) if r["quant"] == "fp"]
        if not rows:
            continue
        full = {r["sample_id"]: r for r in rows if r["arm"] == "full"}
        pairs = [(r, full[r["sample_id"]]) for r in rows
                 if r["arm"] == QUOTA and r["sample_id"] in full
                 and steps(r) == steps(full[r["sample_id"]])]
        if not pairs:
            continue
        ratio = med([c["decode_tokens_per_second"] / f["decode_tokens_per_second"]
                     for c, f in pairs])
        spt = med([(c["decode_seconds"] / steps(c)) / (f["decode_seconds"] / steps(f))
                   for c, f in pairs])
        print(f"     {model}/{gpu}/{ctx}/{backend}: n={len(pairs):4d} "
              f"tps ratio={ratio:.3f} ({(ratio - 1) * 100:+.1f}%)  sec/token ratio={spt:.3f}")

    print("=" * 72)
    print("tab_memory -- peak GPU memory, MB")
    for model, gpu, ctx, backend, path in CONFIGS:
        rows = [r for r in load(path) if r["quant"] == "fp"]
        if not rows or rows[0].get("prefill_peak_memory_mb") is None:
            continue
        label = f"{model}/{gpu}/{ctx}/{backend}"
        pre = med([r["prefill_peak_memory_mb"] for r in rows])
        full_peak = arm_median(rows, "full", "peak_memory_mb")
        quota_peak = arm_median(rows, QUOTA, "peak_memory_mb")
        snap_peak = arm_median(rows, "snapkv", "peak_memory_mb")
        saved = full_peak - quota_peak
        print(f"  {label:30s} prefill_peak={pre:9.1f} full={full_peak:9.1f} "
              f"compressed={quota_peak:9.1f} saved={saved:7.1f} "
              f"({100 * saved / full_peak:.1f}%)")
        if snap_peak == snap_peak and abs(snap_peak - quota_peak) > 0.5:
            failures.append(f"memory/{label}: matched-cache arms disagree on peak "
                            f"({snap_peak:.1f} vs {quota_peak:.1f})")
        expect("memory_saved_mb", label, saved, 1.0)

    print("  -- cost of eager attention, same prompts and GPU")
    for label, eager_path, sdpa_path in BACKEND_PAIRS:
        eager = [r for r in load(eager_path) if r["quant"] == "fp"]
        sdpa = [r for r in load(sdpa_path) if r["quant"] == "fp"]
        if not eager or not sdpa:
            continue
        a = med([r["prefill_peak_memory_mb"] for r in eager])
        b = med([r["prefill_peak_memory_mb"] for r in sdpa])
        print(f"     {label:22s} eager={a:9.1f} sdpa={b:9.1f} premium={a - b:+8.1f}MB "
              f"({100 * (a - b) / b:+.1f}%)")
        expect("eager_premium_mb", label, a - b, 2.0)

    print("=" * 72)
    print("prefill is copied, not re-measured, per arm")
    for model, gpu, ctx, backend, path in CONFIGS:
        rows = load(path)
        if not rows:
            continue
        by_prompt: dict[str, set] = {}
        for r in rows:
            by_prompt.setdefault(r["sample_id"], set()).add(r["prefill_seconds"])
        identical = sum(1 for v in by_prompt.values() if len(v) == 1)
        spreads = [max(v) - min(v) for v in by_prompt.values() if len(v) > 1]
        print(f"  {model}/{gpu}/{ctx}/{backend}: prompts={len(by_prompt):4d} "
              f"identical across arms={identical:4d} "
              f"max spread={max(spreads) if spreads else 0.0:.4f}s")

    if check:
        print("=" * 72)
        if failures:
            print(f"DRIFT: {len(failures)} value(s) no longer match the tables")
            for f in failures:
                print(f"  {f}")
            return 1
        print("OK: every checked value matches the tables")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if a reported value drifted from the tables")
    args = ap.parse_args()
    raise SystemExit(report(args.check))
