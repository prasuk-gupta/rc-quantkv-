"""Matched-budget structured contrast for the prose control.

Why this exists. The prose control runs at budgets 0.5/0.7 on
Qwen2.5-0.5B-Instruct. The only other Qwen-0.5B structured numbers we have
(the margin study's oracle reference) are at budgets 0.2/0.3. Comparing
"gain on json/xml" against "no gain on prose" across that budget gap
confounds density with budget: gains shrink at higher budgets regardless of
density. This run supplies json and xml at the SAME budgets, the SAME model
and the SAME oracle role source as the prose control, so the contrast is
density-only.

NOT pre-registered. The prose non-superiority test in
docs/review2_tracking.md stands as registered and is unaffected by this run;
this is an exploratory contrast and must be labelled as such wherever it is
reported.

n is 16 per format (32 documents) rather than the prose control's 100, to fit
the remaining compute. Report that asymmetry; do not hide it.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(HERE, ".venv", "Scripts", "python.exe")
RUN = os.path.join(HERE, "scripts", "run_eval_synthetic.py")
OUT = os.path.join(HERE, "artifacts", "r3_matched_structured.jsonl")

# Same seed as the prose control, so the two differ in format alone.
SEED = 20261213
N = 16


def main():
    cmd = [PY, RUN,
           "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--device", "cpu",
           "--formats", "json,xml", "--n-per-format", str(N),
           "--target-tokens", "1024",
           "--arms", "full,snapkv,rc_quota:paper_no_key",
           "--budgets", "0.5,0.7", "--quants", "fp",
           "--role-source", "oracle", "--seed", str(SEED), "--out", OUT]
    print("matched structured contrast: json,xml @ 0.5,0.7 (oracle, Qwen-0.5B)",
          flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE)
    print("matched contrast exit %d in %.1f min"
          % (r.returncode, (time.time() - t0) / 60.0), flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
