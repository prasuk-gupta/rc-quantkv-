#!/usr/bin/env bash
# Week 3: quantify the attention-bias premise, then train and validate the probe.
#
#   ./scripts/run_week3.sh [config] [model]
#
# Defaults to the CPU pilot (Qwen2.5-0.5B). On a GPU box, pass the real target:
#   ./scripts/run_week3.sh configs/default_phi3.yaml microsoft/Phi-3-mini-4k-instruct
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/pilot_qwen05b.yaml}"
MODEL="${2:-Qwen/Qwen2.5-0.5B-Instruct}"
PY="${PY:-.venv/Scripts/python.exe}"
TAG="$(basename "${MODEL}")"

mkdir -p results checkpoints

echo "=== [1/3] measuring structural attention bias: ${MODEL} ==="
"${PY}" scripts/measure_attention_bias.py \
  --model "${MODEL}" \
  --n-samples 16 --seq-len 512 --n-pairs 24 \
  --out "results/attention_bias_${TAG}.json"

echo
echo "=== [2/3] policy-effective over-ranking ==="
"${PY}" scripts/analyze_bias.py "results/attention_bias_${TAG}.json" \
  --out "results/bias_analysis_${TAG}.json"

echo
echo "=== [3/3] training the token-role probe ==="
"${PY}" -m src.probe.train_probe \
  --config "${CONFIG}" \
  --cache-features "results/feats_${TAG}.pt" \
  --dump-alignment "results/alignment_${TAG}.jsonl" \
  --out "checkpoints/probe_${TAG}.pt"

echo
echo "Done. Before trusting the probe's F1, eyeball results/alignment_${TAG}.jsonl:"
echo "a low score is far more often broken token/role alignment than probe capacity."

# Regenerate the Week 3 report (figures then the .docx):
#   .venv/Scripts/python.exe scripts/make_report_figures.py --out figures
#   node scripts/make_week3_report.js
