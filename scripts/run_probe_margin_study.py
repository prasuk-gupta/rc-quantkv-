"""Reviewer round 3, items 1 and 2: the deployable probe, end to end.

Runs unattended, in the order fixed by the 2026-12-11 pre-registration in
docs/review2_tracking.md:

  1. oracle reference at this exact config, so the probe's ceiling is known
  2. validation margin sweep, seed 20261211, n=16/format
  3. freeze the margin by the PRE-REGISTERED rule (highest contains gap at
     budget 0.3; ties -> lower answer_nll; ties -> smaller margin)
  4. held-out test at the frozen margin only, seed 20261212, n=50/format

Each stage writes its own artifact and is resumable, so a crash costs one
stage and not the study. Nothing here chooses anything after seeing the
held-out data: step 3 runs before step 4 exists.

    ./.venv/Scripts/python.exe scripts/run_probe_margin_study.py
"""
import io
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(HERE, ".venv", "Scripts", "python.exe")
RUN = os.path.join(HERE, "scripts", "run_eval_synthetic.py")
ART = os.path.join(HERE, "artifacts")
PROBE = os.path.join(HERE, "checkpoints", "probe_Qwen2.5-0.5B-Instruct.pt")

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FORMATS = "json,xml"
ARMS = "full,snapkv,rc_quota:paper_no_key"
BUDGETS = "0.2,0.3"
TOKENS = "1024"
MARGINS = [0.0, 1.0, 2.0, 3.0]
VAL_SEED, VAL_N = 20261211, 16
TEST_SEED, TEST_N = 20261212, 50
PRIMARY_BUDGET = 0.3
QUOTA = "rc_quota:paper_no_key"


def sh(out, seed, n, role_source, margin=None, extra=None):
    cmd = [PY, RUN, "--model", MODEL, "--device", "cpu", "--formats", FORMATS,
           "--n-per-format", str(n), "--target-tokens", TOKENS, "--arms", ARMS,
           "--budgets", BUDGETS, "--quants", "fp", "--role-source", role_source,
           "--seed", str(seed), "--out", out]
    if role_source == "probe":
        cmd += ["--probe", PROBE]
        if margin is not None:
            cmd += ["--value-margin", str(margin)]
    if extra:
        cmd += extra
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE)
    print("    -> exit %d in %.1f min" % (r.returncode, (time.time() - t0) / 60.0),
          flush=True)
    if r.returncode != 0:
        raise SystemExit("stage failed: %s" % out)


def rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in io.open(path, encoding="utf8") if l.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def gap(rs, budget, metric="contains"):
    """mean(quota) - mean(snapkv) on paired samples at one budget."""
    q = {r["sample_id"]: r.get(metric) for r in rs
         if r["arm"] == QUOTA and abs(r["budget"] - budget) < 1e-9}
    s = {r["sample_id"]: r.get(metric) for r in rs
         if r["arm"] == "snapkv" and abs(r["budget"] - budget) < 1e-9}
    both = sorted(set(q) & set(s))
    if not both:
        return float("nan"), float("nan"), 0
    return (mean([q[k] for k in both]), mean([s[k] for k in both]), len(both))


def main():
    print("=" * 64, flush=True)
    print("STAGE 1/4  oracle reference (the probe's ceiling at this config)",
          flush=True)
    orc = os.path.join(ART, "r3_oracle_ref.jsonl")
    sh(orc, VAL_SEED, VAL_N, "oracle")
    o_q, o_s, o_n = gap(rows(orc), PRIMARY_BUDGET)
    print("    oracle  quota %.3f  snapkv %.3f  gap %+.3f  (n=%d)"
          % (o_q, o_s, o_q - o_s, o_n), flush=True)

    print("=" * 64, flush=True)
    print("STAGE 2/4  validation margin sweep, seed %d, n=%d/format"
          % (VAL_SEED, VAL_N), flush=True)
    val = {}
    for m in MARGINS:
        p = os.path.join(ART, "r3_val_margin%s.jsonl" % str(m).replace(".", "p"))
        print("  margin %.1f" % m, flush=True)
        sh(p, VAL_SEED, VAL_N, "probe", margin=m)
        val[m] = rows(p)

    print("=" * 64, flush=True)
    print("STAGE 3/4  freeze the margin by the pre-registered rule", flush=True)
    table = []
    for m in MARGINS:
        q, s, n = gap(val[m], PRIMARY_BUDGET)
        nll = mean([r.get("answer_nll") for r in val[m]
                    if r["arm"] == QUOTA and abs(r["budget"] - PRIMARY_BUDGET) < 1e-9])
        table.append({"margin": m, "quota": q, "snapkv": s, "gap": q - s,
                      "quota_nll": nll, "n": n})
        print("    margin %.1f  quota %.3f  snapkv %.3f  gap %+.3f  nll %.3f"
              % (m, q, s, q - s, nll), flush=True)
    # PRE-REGISTERED: max gap; tie -> lower nll; tie -> smaller margin.
    best = sorted(table, key=lambda r: (-r["gap"], r["quota_nll"], r["margin"]))[0]
    frozen = best["margin"]
    print("    FROZEN MARGIN = %.1f  (gap %+.3f)" % (frozen, best["gap"]), flush=True)
    io.open(os.path.join(ART, "r3_margin_selection.json"), "w", encoding="utf8").write(
        json.dumps({"rule": "max contains gap at budget 0.3; tie -> lower quota "
                            "answer_nll; tie -> smaller margin",
                    "primary_budget": PRIMARY_BUDGET, "margins": MARGINS,
                    "validation_seed": VAL_SEED, "validation_n_per_format": VAL_N,
                    "oracle_gap": o_q - o_s, "validation": table,
                    "frozen_margin": frozen}, indent=1))

    print("=" * 64, flush=True)
    print("STAGE 4/4  held-out test at margin %.1f, seed %d, n=%d/format"
          % (frozen, TEST_SEED, TEST_N), flush=True)
    test = os.path.join(ART, "r3_heldout.jsonl")
    sh(test, TEST_SEED, TEST_N, "probe", margin=frozen)
    q, s, n = gap(rows(test), PRIMARY_BUDGET)
    print("    held-out  quota %.3f  snapkv %.3f  gap %+.3f  (n=%d)"
          % (q, s, q - s, n), flush=True)
    print("done. analyse with scripts/analyse_probe_margin.py", flush=True)


if __name__ == "__main__":
    sys.exit(main())
