"""Generate notebooks/RC_QuantKV_GPU.ipynb (Colab T4 / Kaggle 2xT4).

Written as a generator rather than hand-edited JSON so the notebook can be
regenerated whenever a CLI flag changes, and so every cell is valid nbformat 4.

    python scripts/make_colab_notebook.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "RC_QuantKV_GPU.ipynb"

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


# --------------------------------------------------------------------------- #
md("""
# RC-QuantKV — GPU runs

Role-conditional KV cache eviction under low-bit quantization, on a real model.

**Run the cells in order.** Everything writes to `results/` and every long step is
resumable: if Colab disconnects, re-run the same cell and it continues from where it
stopped.

| Step | What it does | T4 time |
|---|---|---|
| 1–4 | Setup, code upload, install, self-test | ~5 min |
| 5 | Sanity check: can the model do the task at all? | ~3 min |
| 6 | Attention-bias measurement across 6 formats | ~15 min |
| 7 | Train + validate the role probe (multi-format) | ~20 min |
| 8 | Ablation sweeps (the results for the report) | ~60–120 min |
| 9–10 | Figures, tables, save to Drive | ~2 min |

**Which model.** `t4_phi3` (Phi-3-mini) fits one T4 and needs no access request — start
here. `kaggle_llama8b` is the model where the base paper reports the largest effect, but
Llama is gated and 16 GB in fp16, so it needs Kaggle's 2×T4 and `--device-map balanced`.
""")

md("""
## 1. Check the GPU

A T4 has no bfloat16 support, so the code picks float16 there automatically. If this
says "no GPU", set **Runtime → Change runtime type → T4 GPU** and re-run.
""")
code("""
!nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| GPUs:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("bf16 supported (False on T4 -> we use fp16):", torch.cuda.is_bf16_supported())
""")

md("""
## 2. Get the code

Run `python scripts/pack_for_colab.py` on your laptop first — it makes
`rc_quantkv_code.zip` (a few hundred KB).

**Option A — upload now** (simplest; re-upload after a disconnect).
""")
code("""
from google.colab import files
up = files.upload()            # choose rc_quantkv_code.zip
!unzip -oq rc_quantkv_code.zip
%cd rc_quantkv
!ls
""")

md("""
**Option B — keep it in Google Drive** (survives disconnects; upload the zip to
`MyDrive/rc_quantkv/` once). Use this if you plan several sessions.
""")
code("""
# from google.colab import drive
# drive.mount('/content/drive')
# !cp /content/drive/MyDrive/rc_quantkv/rc_quantkv_code.zip .
# !unzip -oq rc_quantkv_code.zip
# %cd rc_quantkv
""")

md("""
## 3. Install dependencies

**The transformers version matters.** This code is written against the 4.46.3 cache and
attention API; newer versions changed both, and the eviction code would break in ways
that are hard to spot (wrong shapes, or silently wrong positions). torch stays as Colab
ships it.
""")
code("""
!pip -q install "transformers==4.46.3" "tokenizers>=0.20,<0.21" accelerate pyyaml matplotlib
import transformers, torch
print("transformers", transformers.__version__, "| torch", torch.__version__)
assert transformers.__version__ == "4.46.3", "pin transformers==4.46.3 and restart the runtime"
""")

md("""
## 4. Self-test

This is the important gate: it proves the eviction code behaves correctly on **this**
machine's torch/transformers, not just on the laptop. The key test decodes through an
evicted cache and checks it matches the full cache with the same tokens masked out.
""")
code("""
!python -m pytest tests/test_cache_eviction.py tests/test_quantization.py tests/test_llama_hook.py -q
""")

md("""
## 5. Sanity check — can the model answer at all?

Before any sweep: if the model can't answer with a **full** cache, no compression result
means anything. Look at the `full` row's `contains` column; it should be well above 0.
The generated text is printed so you can see what it actually said.
""")
code("""
PROFILE = "t4_phi3"     # or "kaggle_llama8b" / "kaggle_qwen7b" (both need 2 GPUs)
DEVICE_MAP = ""         # set to "--device-map balanced" for the 2-GPU profiles

!python scripts/run_eval_synthetic.py --profile {PROFILE} --sanity \\
    --formats json --n-per-format 3 --target-tokens 1500 \\
    --arms full,h2o,snapkv,rc_quota:paper_no_key --budgets 0.1 --quants fp {DEVICE_MAP}
""")

md("""
### If the model is gated (Llama only)

Accept the licence on the model's Hugging Face page first, then log in.
""")
code("""
# from huggingface_hub import notebook_login
# notebook_login()
""")

md("""
## 6. Attention-bias measurement (Week 3, on a real model)

Measures how much more attention delimiters get than values, on six formats. Two
controls matter: the first 4 tokens are excluded (they are known attention sinks) and
attention is divided by how many tokens could have attended to it (early tokens have
been visible longer).

Expect a **larger** delimiter ratio here than the 1.86× measured on Qwen-0.5B — the base
paper reports the effect is strongest on Llama and weak on Qwen.
""")
code("""
MODEL = "microsoft/Phi-3-mini-4k-instruct"   # match PROFILE above

# seq-len 1024, not 2048. output_attentions=True RETAINS every layer's (H, T, T)
# probabilities: on Phi-3 that is 32 * 32 * T^2 * 2 bytes = 8.0 GB at T=2048, which
# with 7.6 GB of fp16 weights does not fit a 15 GB T4. At T=1024 it is 2.0 GB.
# The Qwen-0.5B baseline this is compared against used seq-len 512.
!python scripts/measure_attention_bias.py --model {MODEL} \\
    --formats json,json_compact,xml,yaml,csv,html_table \\
    --n-samples 8 --seq-len 1024 --out results/attention_bias_gpu.json
""")
code("""
# With --formats the script names each file after the MODEL, not after --out
# (only --out's directory is used): results/attention_bias_<modeltag>_<format>.json.
import glob
files = sorted(glob.glob("results/attention_bias_*_*.json"))
assert files, "no attention-bias files found -- did the measurement cell above fail?"
for f in files:
    print("="*70); print(f)
    !python scripts/analyze_bias.py {f}
""")

md("""
## 7. Train and validate the role probe

One linear layer on the model's first-layer hidden states, trained on all eight formats.
The number to watch in the validation output is **value recall** and the
**delimiter-vs-content** accuracy, plus how it compares with the free lexical lookup
baseline — if the probe does not beat lookup, say so in the report.
""")
code("""
!python -m src.probe.train_probe --config configs/default_phi3.yaml --model {MODEL} \\
    --formats json,json_compact,xml,yaml,csv,markdown_table,html_table,logfmt \\
    --n-samples 240 --epochs 400 \\
    --cache-features results/feats_gpu.pt \\
    --out checkpoints/probe_gpu_multiformat.pt
""")
code("""
!python scripts/validate_probe.py checkpoints/probe_gpu_multiformat.pt \\
    --formats json,xml,csv,html_table --n-samples 10 \\
    --out results/validate_gpu.json
""")

md("""
### Sliding-window models: read this before running sweeps

Phi-3-mini-4k attends to at most **2047 tokens**. Past that window, Hugging Face masks
*every* column of a compressed cache, so the model attends to nothing and the numbers are
noise — silently, with no error. The harness now refuses to run in that regime.

* The `t4_phi3` profile uses 1800-token prompts, which stays under the window.
* For longer prompts pass `--disable-sliding-window` (full attention, every arm affected
  equally) and say so in the write-up — it is a deviation from the deployed model.
* Llama-3.1 and Qwen2.5 have no sliding window, so this does not apply to them.

**If you already have results from a run at 3000 tokens, delete that file first.** Sweeps
resume by skipping rows that exist, so the bad rows would survive the rerun.
""")
code("""
# Remove results produced before the sliding-window fix (rename instead of delete if unsure).
!rm -f results/ablation_Phi-3-mini-4k-instruct.jsonl results/eval_Phi-3-mini-4k-instruct_t4_phi3.jsonl
!ls results/ 2>/dev/null || echo "no results yet"
""")

md("""
## 8. The ablation sweeps — these produce the report's results

Five focused sweeps instead of one huge grid. Check the plan first (`--dry-run` loads no
model), then run. Every sweep appends to the same file and skips finished cells, so
**re-running this cell after a disconnect resumes**.
""")
code("""
!python scripts/run_ablation.py --profile {PROFILE} --sweep all --dry-run \\
    --probe checkpoints/probe_gpu_multiformat.pt {DEVICE_MAP}
""")
code("""
!python scripts/run_ablation.py --profile {PROFILE} --sweep core,quant \\
    --probe checkpoints/probe_gpu_multiformat.pt {DEVICE_MAP}
""")
code("""
!python scripts/run_ablation.py --profile {PROFILE} --sweep formats,probe,exposure \\
    --probe checkpoints/probe_gpu_multiformat.pt {DEVICE_MAP}
""")

md("""
## 9. Figures and tables

`plot_results.py` writes the figures and a summary with 95% confidence intervals;
`pilot_findings.py` computes the paired comparisons each claim rests on.

**Read the intervals, not just the means.** With 25 prompts a difference of a few points
is usually noise.
""")
code("""
TAG = MODEL.split("/")[-1]
RESULTS = f"results/ablation_{TAG}.jsonl"

!python scripts/plot_results.py {RESULTS} --out figures/eval_{TAG} --role-budget 0.2
!python scripts/pilot_findings.py {RESULTS} --out figures/week4/findings_{TAG}.json
""")
code("""
from IPython.display import Image, display
import glob
for f in sorted(glob.glob(f"figures/eval_{TAG}/*.png")):
    print(f); display(Image(f))
""")

md("""
## 10. Save everything back to Drive

Colab deletes the runtime's disk when it disconnects. Do this before you close the tab.
""")
code("""
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
!mkdir -p /content/drive/MyDrive/rc_quantkv/out
!cp -r results figures checkpoints /content/drive/MyDrive/rc_quantkv/out/
!ls -la /content/drive/MyDrive/rc_quantkv/out/results | head
""")
code("""
# Or download a single archive to your laptop:
# !zip -qr rc_quantkv_results.zip results figures checkpoints
# from google.colab import files; files.download("rc_quantkv_results.zip")
""")

md("""
## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` during prefill | lower `--target-tokens` (eager attention needs `heads × T² × 4` bytes per layer) |
| Llama: `401` / `gated repo` | accept the licence on the model page, then run the `notebook_login()` cell |
| Llama on one T4: OOM at load | it needs ~16 GB in fp16 — use Kaggle's 2×T4 with `--device-map balanced` |
| Session disconnected mid-sweep | re-run the same sweep cell; finished rows are skipped |
| `assert transformers.__version__` fails | re-run the install cell, then **Runtime → Restart session** |
| Probe rejected: "trained on X, not Y" | the probe is model-specific; retrain it in step 7 for the model you are evaluating |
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
