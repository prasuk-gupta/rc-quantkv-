"""Aggregate needle-eval rows into tables with confidence intervals.

Every headline comparison in the report comes from here, so two rules are
enforced rather than left to the reader:

* A mean is never reported without its sample size and a 95% confidence
  interval. The CPU pilot has a handful of prompts per cell; an interval that
  spans zero is the honest answer.
* The quantization question -- do role-conditional gains survive low-bit KV --
  is a difference-in-differences, not two separate numbers: the arm's advantage
  over VATP under INT4 minus the same advantage in fp. Positive means role
  conditioning helps *more* once the cache is quantized; negative means the two
  compressions compound each other's error.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Iterable, Sequence

# Two-sided 95% Student-t critical values for df = 1..30; normal beyond.
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t_critical(df: int) -> float:
    if df < 1:
        return float("nan")
    return _T95[df - 1] if df <= len(_T95) else 1.96


def mean_ci(values: Iterable[float | None]) -> dict:
    """``{"mean", "lo", "hi", "half", "n"}``; ``None``/NaN values are dropped."""
    xs = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(xs)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "half": None, "n": 0}
    m = sum(xs) / n
    if n == 1:
        return {"mean": m, "lo": None, "hi": None, "half": None, "n": 1}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    half = t_critical(n - 1) * sd / math.sqrt(n)
    return {"mean": m, "lo": m - half, "hi": m + half, "half": half, "n": n}


def load_rows(paths: str | Sequence[str]) -> list[dict]:
    paths = [paths] if isinstance(paths, str) else list(paths)
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def _flat(row: dict, metric: str):
    """Allow dotted access into nested fields, e.g. ``role_retention.key``."""
    cur = row
    for part in metric.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def to_table(rows: Sequence[dict], group_by: Sequence[str], metrics: Sequence[str]) -> list[dict]:
    """One entry per group with ``mean_ci`` per metric, in first-seen group order."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    order: list[tuple] = []
    for r in rows:
        key = tuple(r.get(g) for g in group_by)
        if key not in groups:
            order.append(key)
        groups[key].append(r)
    out = []
    for key in order:
        entry = dict(zip(group_by, key))
        entry["n"] = len(groups[key])
        for m in metrics:
            entry[m] = mean_ci(_flat(r, m) for r in groups[key])
        out.append(entry)
    return out


def paired_difference(rows: Sequence[dict], arm_a: str, arm_b: str, metric: str,
                      where: dict | None = None) -> dict:
    """Mean of per-sample (a - b) with a CI -- paired, so prompt difficulty cancels."""
    where = where or {}
    by: dict[tuple, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if any(r.get(k) != v for k, v in where.items()):
            continue
        if r["arm"] in (arm_a, arm_b):
            v = _flat(r, metric)
            if v is not None:
                by[(r["sample_id"], r.get("budget"), r.get("quant"), r.get("role_source"))][r["arm"]] = v
    diffs = [d[arm_a] - d[arm_b] for d in by.values() if arm_a in d and arm_b in d]
    return mean_ci(diffs)


def interaction_effect(rows: Sequence[dict], arm: str, quant: str, metric: str, budget,
                       baseline_arm: str = "vatp", baseline_quant: str = "fp") -> dict:
    """Difference-in-differences: (arm - baseline)_quant - (arm - baseline)_fp, paired per sample."""
    def gap(q):
        out = {}
        for r in rows:
            if r.get("budget") != budget or r.get("quant") != q or r["arm"] not in (arm, baseline_arm):
                continue
            v = _flat(r, metric)
            if v is not None:
                # Key on role_source too, as paired_difference does: oracle and probe
                # rows share (sample_id, arm, budget, quant), so without it the later
                # row in the file silently overwrites the earlier one and the
                # difference-in-differences is computed across mismatched baselines.
                out.setdefault((r["sample_id"], r.get("role_source")), {})[r["arm"]] = v
        return {s: d[arm] - d[baseline_arm] for s, d in out.items() if arm in d and baseline_arm in d}

    g_q, g_fp = gap(quant), gap(baseline_quant)
    return mean_ci(g_q[s] - g_fp[s] for s in g_q if s in g_fp)


def fmt_ci(c: dict, digits: int = 3) -> str:
    if c["mean"] is None:
        return "-"
    if c["half"] is None:
        return f"{c['mean']:.{digits}f}"
    return f"{c['mean']:.{digits}f} ± {c['half']:.{digits}f}"


def markdown_table(table: Sequence[dict], columns: Sequence[str], metrics: Sequence[str]) -> str:
    head = "| " + " | ".join(list(columns) + ["n"] + list(metrics)) + " |"
    sep = "|" + "---|" * (len(columns) + 1 + len(metrics))
    lines = [head, sep]
    for e in table:
        cells = [str(e.get(c)) for c in columns] + [str(e["n"])] + [fmt_ci(e[m]) for m in metrics]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
