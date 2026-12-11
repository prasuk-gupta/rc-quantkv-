"""Reviewer round 3, item 3: the near-zero-structure prose control.

Waits for the margin study to exit first (one model process at a time on this
machine), then evaluates the `prose` format.

Design points, all fixed in the 2026-12-11 pre-registration:

  * ORACLE roles, because the dose-response claim of Section IV-E/IV-F is
    measured with oracle roles; using the probe here would confound the
    mechanism with probe error.
  * n=100 per cell, matching Table IX, so the prose row is directly
    comparable with csv / sentence_kv / json.
  * The prediction is NOT exactly zero. The allocator spills a quota a role
    cannot fill into the other positive-quota roles, and prose has almost no
    delimiters to reserve, so the quota arm should degenerate toward SnapKV
    rather than fall below it as on Retrieve.KV.
  * Budgets 0.5 and 0.7, chosen by the amendment-1 headroom rule: the
    selection pilot put SnapKV at 0.000 for budget 0.3, where a
    non-superiority test is vacuous because there is no room for a gain.
  * The registered claim is NON-SUPERIORITY at delta = +0.05. Amendment 2
    records that the accuracy form of it is underpowered at this n, so
    needle retention is the pre-registered secondary that carries it.

    ./.venv/Scripts/python.exe scripts/run_prose_control.py [--wait-pid N]
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(HERE, ".venv", "Scripts", "python.exe")
RUN = os.path.join(HERE, "scripts", "run_eval_synthetic.py")
OUT = os.path.join(HERE, "artifacts", "r3_prose.jsonl")

SEED = 20261213   # disjoint from probe training (0), item 5 (4321),
                  # validation (20261211) and held-out (20261212)
N = 100


def alive(pid):
    try:
        subprocess.check_output(["tasklist", "/FI", "PID eq %d" % pid],
                                stderr=subprocess.DEVNULL, text=True)
    except Exception:
        return False
    try:
        o = subprocess.check_output(["tasklist", "/FI", "PID eq %d" % pid], text=True)
        return str(pid) in o
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, default=None)
    a = ap.parse_args()

    if a.wait_pid:
        print("waiting for PID %d to finish..." % a.wait_pid, flush=True)
        while alive(a.wait_pid):
            time.sleep(60)
        print("PID %d gone; starting prose control" % a.wait_pid, flush=True)

    cmd = [PY, RUN,
           "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--device", "cpu",
           "--formats", "prose", "--n-per-format", str(N),
           "--target-tokens", "1024",
           "--arms", "full,snapkv,rc_quota:paper_no_key",
           "--budgets", "0.5,0.7", "--quants", "fp",
           "--role-source", "oracle", "--seed", str(SEED), "--out", OUT]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE)
    print("prose control exit %d in %.1f min"
          % (r.returncode, (time.time() - t0) / 60.0), flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
