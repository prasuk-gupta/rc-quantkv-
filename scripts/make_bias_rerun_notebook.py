"""Generate notebooks/RC_QuantKV_Bias_Rerun.ipynb.

Review 1, item 7. The Phi-3 attention-bias and probe-quality numbers in
figures/week4/bias_phi3.json and probe_phi3.json were transcribed from a
Colab run whose artefacts were lost with the runtime. They feed Tables XII
and XIII, and one of them carries the paper's most interesting negative
result: that the antecedent work's per-token attention bias does not
reproduce on Phi-3.

The reviewer's objection is correct, and this notebook is the answer. It
re-runs both measurements on a free T4 and saves everything the original run
failed to keep: raw JSON, the probe checkpoint, seeds, the configuration and
the package versions.

    python scripts/make_bias_rerun_notebook.py

Written as a generator, not hand-edited JSON, so it stays valid nbformat and
tracks the scripts' flags.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "RC_QuantKV_Bias_Rerun.ipynb"

MODEL = "microsoft/Phi-3-mini-4k-instruct"
BIAS_FORMATS = "csv,json_compact,yaml,xml,json,html_table"
PROBE_FORMATS = "csv,xml,json,html_table"
SEED_BIAS = 1234
SEED_PROBE = 99991

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})


md(f"""
# RC-QuantKV: re-running the attention-bias and probe-quality measurements

Closes the reproducibility gap raised in Review 1, item 7.

The values currently in `figures/week4/bias_phi3.json` and `probe_phi3.json`
were transcribed from a Colab run whose artefacts were lost. This notebook
recomputes them and **saves every artefact**, so Tables XII and XIII become
generated rather than transcribed.

**Runtime:** set Runtime, Change runtime type, **T4 GPU** before running.
Expect roughly 40 to 70 minutes end to end, most of it the probe training.

**Model:** `{MODEL}`
**Seeds:** bias `{SEED_BIAS}`, probe validation `{SEED_PROBE}`

Run the cells in order. The last cell zips everything for download.
""")

code("""
import torch
if not torch.cuda.is_available():
    raise SystemExit(
        "No GPU. Runtime > Change runtime type > T4 GPU, then run this cell again.")
free, total = torch.cuda.mem_get_info()
print(f"{torch.cuda.get_device_name(0)}  {total / 1e9:.1f} GB total, "
      f"{free / 1e9:.1f} GB free")
if total < 14e9:
    print("WARNING: Phi-3 with eager attention needs roughly 14 GB. "
          "A smaller card will run out of memory part way through.")
""")

md("""
## 1. Code

Upload `rc_quantkv_code.zip`, produced locally by:

```bash
python scripts/pack_for_colab.py
```

The file picker appears when you run the next cell.
""")

code("""
from google.colab import files
import zipfile, os

up = files.upload()                      # choose rc_quantkv_code.zip
name = next(iter(up))
with zipfile.ZipFile(name) as z:
    z.extractall("/content/rc_quantkv")
os.chdir("/content/rc_quantkv")
print("working directory:", os.getcwd())
print(sorted(os.listdir())[:20])
""")

code("""
!pip -q install -U transformers accelerate sentencepiece

# Record exactly what we ran against. The previous run did not, which is part
# of why its numbers could not be checked afterwards.
import json, platform, subprocess, sys, torch, transformers
env = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
os.makedirs("results", exist_ok=True)
json.dump(env, open("results/environment_phi3.json", "w"), indent=2)
print(json.dumps(env, indent=2))
""")

md(f"""
## 2. Attention bias

This is the measurement that does not need a probe, so it runs first and is
the one that matters most: it carries the negative replication.

Exposure normalisation (dividing by `T - j`) and skipping the first 4 sink
positions are both on, for the reasons set out in Section III-C of the paper.
Formats match the six in the current table.
""")

code(f"""
!python scripts/measure_attention_bias.py \\
  --model {MODEL} \\
  --formats {BIAS_FORMATS} \\
  --seq-len 1024 \\
  --skip-first 4 \\
  --seed {SEED_BIAS} \\
  --device cuda --dtype float16 \\
  --out results/attention_bias_phi3.json
""")

code("""
import json, glob
for p in sorted(glob.glob("results/attention_bias_phi3*.json")):
    print("==", p)
    print(json.dumps(json.load(open(p)), indent=1)[:1200])
""")

md(f"""
## 3. Probe

The Phi-3 probe checkpoint was lost with the original runtime, so it has to
be retrained before its quality can be measured. Training is the slow part.

The checkpoint is saved to `checkpoints/`, and the zip at the end includes
it, so this never has to be repeated.
""")

code(f"""
!python -m src.probe.train_probe \\
  --config configs/default_phi3.yaml \\
  --model {MODEL} \\
  --seed 0 \\
  --device cuda \\
  --out checkpoints/probe_Phi-3-mini-4k-instruct.pt
""")

code(f"""
!python scripts/validate_probe.py \\
  checkpoints/probe_Phi-3-mini-4k-instruct.pt \\
  --formats {PROBE_FORMATS} \\
  --seed {SEED_PROBE} \\
  --device cuda \\
  --out results/probe_quality_phi3.json
""")

code("""
import json, os
p = "results/probe_quality_phi3.json"
print(json.dumps(json.load(open(p)), indent=1)[:1500])

ck = "checkpoints/probe_Phi-3-mini-4k-instruct.pt"
print()
print("checkpoint bytes:", os.path.getsize(ck))
print("  the paper quotes 38.5 KB for this file; confirm it matches")
""")

md("""
## 4. Compare against the transcribed values

This is the point of the exercise. If the re-run agrees with what is in the
paper, the tables can simply be regenerated. If it does not, the paper must
be corrected, and the correction is the finding.

Do not skip this cell, and do not edit the paper's JSON by hand to match.
""")

code("""
import json, os

old_bias = json.load(open("figures/week4/bias_phi3.json"))
rows_old = {r["format"]: r for r in old_bias["by_format"]}

import glob
new_files = sorted(glob.glob("results/attention_bias_phi3*.json"))
print(f"{'format':<14}{'old d/v':>9}{'new d/v':>9}{'diff':>9}")
for f in new_files:
    d = json.load(open(f))
    fmt = d.get("format") or os.path.basename(f).split("_")[-1].replace(".json", "")
    o = rows_old.get(fmt)
    new = (d.get("normalised", {}) or d).get("delim_over_value")
    if o is None or new is None:
        print(f"{fmt:<14}{'-':>9}{'-':>9}{'(check by hand)':>9}")
        continue
    print(f"{fmt:<14}{o['delim_over_value']:>9.2f}{new:>9.2f}{new - o['delim_over_value']:>+9.2f}")

print()
print("A difference beyond the reported confidence interval means the paper's")
print("Table XIII is wrong and must be regenerated from these new values.")
""")

md("""
## 5. Save everything

The failure last time was not the computation, it was keeping nothing. This
cell packages the raw JSON, the checkpoint, the environment record and the
notebook itself.
""")

code("""
import shutil, os, json, glob
os.makedirs("artifacts_phi3_rerun", exist_ok=True)
for p in (glob.glob("results/attention_bias_phi3*.json")
          + ["results/probe_quality_phi3.json",
             "results/environment_phi3.json",
             "checkpoints/probe_Phi-3-mini-4k-instruct.pt"]):
    if os.path.exists(p):
        shutil.copy2(p, "artifacts_phi3_rerun/")
        print("saved", p)

json.dump({
    "seed_bias": %d,
    "seed_probe": %d,
    "model": "%s",
    "bias_formats": "%s".split(","),
    "probe_formats": "%s".split(","),
    "seq_len": 1024,
    "skip_first": 4,
    "note": "Regenerated for Review 1 item 7. These values supersede the "
            "transcribed figures/week4/bias_phi3.json and probe_phi3.json.",
}, open("artifacts_phi3_rerun/run_config.json", "w"), indent=2)

shutil.make_archive("phi3_rerun_artifacts", "zip", "artifacts_phi3_rerun")
from google.colab import files
files.download("phi3_rerun_artifacts.zip")
""" % (SEED_BIAS, SEED_PROBE, MODEL, BIAS_FORMATS, PROBE_FORMATS))

md("""
## 6. Back on your machine

```bash
# unzip phi3_rerun_artifacts.zip into the repo, then
python scripts/reproduce.py --check
```

Once `bias_phi3.json` and `probe_phi3.json` are rebuilt from these files,
delete their `_verified: "transcribed"` fields, update `REPRODUCE.md` to drop
the "Known gap" section, and say in the paper's Reproducibility paragraph
that every table is generated.
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {OUT}")
print(f"  {len(cells)} cells ({sum(1 for c in cells if c['cell_type'] == 'code')} code)")
