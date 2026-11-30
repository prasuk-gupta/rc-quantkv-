#!/usr/bin/env bash
# Train the RC-QuantKV token-role probe.
#   ./scripts/run_probe_training.sh [config] [extra args...]
set -euo pipefail

CONFIG="${1:-configs/default_phi3.yaml}"
shift || true

cd "$(dirname "$0")/.."

echo "[run_probe_training] config=${CONFIG}"
python -m src.probe.train_probe \
  --config "${CONFIG}" \
  --dump-alignment checkpoints/alignment_sample.jsonl \
  "$@"

echo "[run_probe_training] done. Inspect checkpoints/alignment_sample.jsonl to"
echo "confirm token/role alignment before trusting the reported macro F1."
