"""Generate notebooks/RC_QuantKV_finish.ipynb -- the run that completes the project.

State this assumes (verified 11 Oct): Drive holds ONLY the 'mixed' sweep's 500 rows
plus results/feats_gpu.pt. The core/quant/formats/probe/exposure rows were lost, so
they are re-run here. The probe checkpoint was lost too, but feats_gpu.pt caches the
expensive feature extraction, so retraining it costs about a minute and no model load.

Every long cell saves to Drive immediately afterwards -- the rows were lost the first
time because a whole session's results only ever existed on the runtime disk.

    python scripts/make_finish_notebook.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "RC_QuantKV_finish.ipynb"

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# RC-QuantKV — finishing run

| Sweep | State | Action here |
|---|---|---|
| `mixed` | **done** — 500 rows on Drive | restored, not re-run |
| `core` | lost | re-run (step 5) |
| `quant` | lost | re-run (step 5) |
| `formats` | lost | re-run (step 6) |
| `exposure` | lost | re-run (step 6) |
| `probe` | lost | re-run (step 7) |
| attention bias | never succeeded | run (step 8) |

**About 75 minutes**, nearly all of it unattended. Run every cell in order.

**Why this happened:** a whole session's rows only ever existed on the Colab runtime disk
and went away with it. So every long cell below is followed by a save-to-Drive cell. Do
not skip those — they are the reason this cannot happen twice.

Set **Runtime → Change runtime type → T4 GPU** before you start.
""")

md("## 1. Check the GPU")
code("""
!nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
""")

md("""
## 2. Upload the code

Pick `rc_quantkv_code.zip`. The `%cd /content` first is deliberate: without it a second
upload nests the project inside itself and later cells cannot find `results/`.
""")
code("""
%cd /content
from google.colab import files
up = files.upload()            # choose rc_quantkv_code.zip
!unzip -oq rc_quantkv_code.zip
%cd /content/rc_quantkv
!ls
""")

md("""
## 3. Pin transformers, then restart

The eviction code is written against the 4.46.3 cache API. On a newer version
`DynamicCache` is not subscriptable and the sweeps die partway through.

**After this cell finishes: Runtime → Restart session.** Then carry on at step 4.
""")
code("""
!pip -q install "transformers==4.46.3" "tokenizers>=0.20,<0.21" accelerate pyyaml matplotlib
print("\\n*** NOW DO: Runtime -> Restart session, then run the NEXT cell. ***")
""")

md("""
## 4. After the restart — settings, then restore what survived

A restart empties the kernel: the working directory and every variable are gone, although
files on disk survive. This puts both back.
""")
code("""
%cd /content/rc_quantkv
import transformers, torch
print("transformers", transformers.__version__, "| CUDA:", torch.cuda.is_available())
assert transformers.__version__ == "4.46.3", "re-run the install cell, then Restart session"

MODEL   = "microsoft/Phi-3-mini-4k-instruct"
PROFILE = "t4_phi3"
TAG     = MODEL.split("/")[-1]
RESULTS = f"results/ablation_{TAG}.jsonl"
DRIVE   = "/content/drive/MyDrive/rc_quantkv/out"
print("results file:", RESULTS)
""")
code("""
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p results checkpoints figures {DRIVE}/results

# The mixed sweep's 500 rows are real results -- keep them, they will be skipped on re-run.
!cp {DRIVE}/results/ablation_{TAG}.jsonl results/ 2>/dev/null || echo "(no file on Drive -- starting from scratch is fine)"

import os
n = sum(1 for _ in open(RESULTS, encoding="utf-8")) if os.path.exists(RESULTS) else 0
print(f"starting from {n} rows")
""")

md("""
### A save helper

Run this once. Every checkpoint below calls `save()`.

It copies the **file**, not the directory: `cp -r results <dir>/` nests into
`<dir>/results/results/` when the target already exists, which is how a save can appear
to succeed while writing nowhere useful.
""")
code("""
import shutil, os

def save(note=""):
    dst = f"{DRIVE}/results/ablation_{TAG}.jsonl"
    shutil.copyfile(RESULTS, dst)
    n = sum(1 for _ in open(RESULTS, encoding="utf-8"))
    print(f"saved {n} rows -> {dst}  {note}")
    assert os.path.getsize(dst) == os.path.getsize(RESULTS), "copy size mismatch!"

print("save() ready")
""")

md("""
## 5. `core` + `quant` — the headline results

The two sweeps every claim in the report rests on: which eviction rule keeps the answer
across budgets, and whether the role-aware gain survives INT4/INT2 storage.

This is the long one. Rows already present (from `mixed`) are skipped automatically, and
if the session drops, re-running this same cell resumes where it stopped.
""")
code("""
!python scripts/run_ablation.py --profile {PROFILE} --sweep core,quant
""")
code("""
save("after core,quant")
""")

md("""
## 6. `formats` + `exposure`

Does the gain track delimiter density across all eight formats, and does exposure
normalisation help as a policy rather than just as a measurement control?

No `--probe` flag: both use oracle roles. Passing a probe path that does not exist would
only fail *after* the model loads, wasting the load.
""")
code("""
!python scripts/run_ablation.py --profile {PROFILE} --sweep formats,exposure
""")
code("""
save("after formats,exposure")
""")

md("""
## 7. The probe — retrain, then its sweep

The checkpoint was lost, but `results/feats_gpu.pt` caches the expensive part (the
first-layer hidden states for 240 documents). With that file present, training loads the
cache and fits the linear layer **without loading the model at all** — about a minute.

The command must match the original exactly, or the cached signature is rejected.
""")
code("""
# ~537 MB from Drive; takes a couple of minutes.
!cp {DRIVE}/results/feats_gpu.pt results/ 2>/dev/null || echo "NOT on Drive -- see the note below"
import os
print("feats cache present:", os.path.exists("results/feats_gpu.pt"))
""")
code("""
!python -m src.probe.train_probe --config configs/default_phi3.yaml --model {MODEL} \\
    --formats json,json_compact,xml,yaml,csv,markdown_table,html_table,logfmt \\
    --n-samples 240 --epochs 400 \\
    --cache-features results/feats_gpu.pt \\
    --out checkpoints/probe_gpu_multiformat.pt
""")
code("""
import os
assert os.path.exists("checkpoints/probe_gpu_multiformat.pt"), "probe not written -- read the cell above"
!python scripts/run_ablation.py --profile {PROFILE} --sweep probe \\
    --probe checkpoints/probe_gpu_multiformat.pt
""")
code("""
save("after probe")
!cp checkpoints/probe_gpu_multiformat.pt {DRIVE}/
!ls -la {DRIVE}/probe_gpu_multiformat.pt
""")

md("""
## 8. Attention-bias measurement

The Week-3 measurement on a real model: how much more attention delimiters get than
values across six formats, with BOS sinks excluded and attention divided by how long each
token has been visible.

**seq-len is 1024, not 2048.** `output_attentions=True` keeps every layer's attention
matrix: on Phi-3 that is `32 layers x 32 heads x T^2 x 2 bytes` — 8.0 GB at T=2048, which
does not fit a 15 GB T4 alongside 7.6 GB of weights. At T=1024 it is 2.0 GB. The
Qwen-0.5B baseline this is compared against used seq-len 512.
""")
code("""
!python scripts/measure_attention_bias.py --model {MODEL} \\
    --formats json,json_compact,xml,yaml,csv,html_table \\
    --n-samples 8 --seq-len 1024 --out results/attention_bias_gpu.json
""")
code("""
# With --formats the script names each file after the MODEL, not after --out (only --out's
# directory is used): results/attention_bias_<modeltag>_<format>.json.
import glob
files = sorted(glob.glob("results/attention_bias_*_*.json"))
assert files, "no attention-bias files -- the cell above failed, read its output"
for f in files:
    print("=" * 70); print(f)
    !python scripts/analyze_bias.py {f}
""")
code("""
!cp results/attention_bias_*_*.json {DRIVE}/results/
!ls {DRIVE}/results/
""")

md("""
## 9. Figures

Read the intervals, not the means. With 50 prompts a few points of difference is noise.
""")
code("""
!python scripts/plot_results.py {RESULTS} --out figures/eval_{TAG} --role-budget 0.2
""")
code("""
from IPython.display import Image, display
import glob
for f in sorted(glob.glob(f"figures/eval_{TAG}/*.png")):
    print(f); display(Image(f))
""")

md("""
## 10. Final save, and download to your laptop

Put the downloaded `.jsonl` in `rc_quantkv/results/` on your machine.
""")
code("""
save("final")
!mkdir -p {DRIVE}/figures
!cp -r figures/eval_{TAG} {DRIVE}/figures/
!ls -la {DRIVE}/results/
""")
code("""
from google.colab import files
files.download(RESULTS)
""")

md("""
## If something goes wrong

| Symptom | What it means |
|---|---|
| the model re-downloads 7.6 GB | the runtime reset — re-run step 3 and restart |
| `DynamicCache object is not subscriptable` | transformers is not 4.46.3 — step 3, then restart |
| a sweep cell disconnects midway | re-run that same cell; finished rows are skipped, then `save()` |
| `feats_gpu.pt` NOT on Drive | drop `--cache-features` from step 7; it then takes ~15 min instead of ~1 |
| cached signature rejected | the training command was changed — use it exactly as written |
| `CUDA out of memory` in step 8 | lower `--seq-len` to 768 |

**The rule that matters:** never close the tab without running a `save()` cell.
""")

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

os.makedirs(OUT.parent, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"wrote {OUT}  ({len(cells)} cells: "
      f"{sum(c['cell_type'] == 'code' for c in cells)} code, "
      f"{sum(c['cell_type'] == 'markdown' for c in cells)} markdown)")
