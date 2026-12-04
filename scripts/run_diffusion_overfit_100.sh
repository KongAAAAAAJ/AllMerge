#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-configs/train/diffusion.yaml}"
DATASET_ROOT="${DATASET_ROOT:-G:/all_merge/outputs/expert_dataset/expert_trucksim_k2_raw_100k}"
OUTPUT_DIR="${OUTPUT_DIR:-G:/all_merge/outputs/diffusion_pretrain_overfit100}"
"${PYTHON_BIN}" scripts/training/run_diffusion.py \
  --config "${CONFIG}" \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --limit-samples 100 \
  --max-epochs "${MAX_EPOCHS:-200}" \
  "$@"
