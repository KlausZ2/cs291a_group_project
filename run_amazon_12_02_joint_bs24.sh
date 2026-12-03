#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 1 && $1 == --help ]]; then
  cat <<'HELP'
Usage: bash run_amazon_12_02_joint_bs24.sh
Train the Amazon LoRA recommender from epoch 5 of the 12.2 joint alignment,
then evaluate its best checkpoint on the Beauty, Sports, and Toys test sets.
Training batch: 24 per GPU, 192 per optimizer update. Validation batch: 4 per GPU.
CUDA_VISIBLE_DEVICES selects the available GPUs. NPROC_PER_NODE can be 1, 2, 4, or 8.
Set RUN_SUFFIX to give a repeat run a separate output directory.
HELP
  exit 0
fi
if (( $# )); then
  printf 'Unexpected arguments. Use --help for usage.\n' >&2
  exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHON_BIN="${PYTHON_BIN:-python}"
export REC_ALIGNMENT_CHECKPOINT="weights/12_02_5epoch_align_joint"
export REC_LORA_ONLY=1
export REC_BATCH_SIZE=24 REC_GLOBAL_BATCH_SIZE=192 REC_EVAL_BATCH_SIZE=4
suffix="${RUN_SUFFIX:-}"
if [[ ! "$suffix" =~ ^[a-zA-Z0-9_-]*$ ]]; then
  printf 'RUN_SUFFIX may contain letters, digits, underscores and hyphens.\n' >&2
  exit 2
fi
export REC_OUTPUT_ROOT="outputs/12_02_amazon_joint_bs24${suffix:+_$suffix}"

for input in "$REC_ALIGNMENT_CHECKPOINT"/{adapter_config.json,trainable.safetensors} \
             artifacts/onerec/catalog.json data/splits/{Beauty,Sports_and_Outdoors,Toys_and_Games}/{train,valid,test}.txt; do
  if [[ ! -s "$input" ]]; then
    printf 'Required input is missing or empty (%s)\n' "$input" >&2
    exit 1
  fi
done

visible_gpus="$("$PYTHON_BIN" - "$REC_ALIGNMENT_CHECKPOINT/adapter_config.json" <<'PY'
import json
import sys
from pathlib import Path

import torch

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if config.get("stage") != "itemic_text_alignment" or config.get("alignment_mode") != "joint":
    sys.exit("Expected a joint itemic/text alignment checkpoint")
last_epoch = (config.get("training_history") or [{}])[-1].get("epoch")
if last_epoch != 5:
    sys.exit(f"The joint alignment has published epoch {last_epoch}. This experiment uses epoch 5.")
if Path(config["catalog"]).resolve() != Path("artifacts/onerec/catalog.json").resolve():
    sys.exit("The alignment checkpoint and Amazon training must use the same SID catalog")
lora = config["lora"]
if (lora["rank"], lora["alpha"]) != (8, 16):
    sys.exit("The Amazon LoRA branch expects the alignment adapters to have rank 8 and alpha 16")
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)"
if (( visible_gpus < 1 )); then
  printf 'PyTorch did not detect a usable CUDA GPU.\n' >&2
  exit 1
fi
# Whole accumulation steps require a GPU count that divides 192 / 24.
if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  for ranks in 8 4 2 1; do
    if (( ranks <= visible_gpus )); then
      NPROC_PER_NODE=$ranks
      break
    fi
  done
fi
if [[ ! "$NPROC_PER_NODE" =~ ^(1|2|4|8)$ ]] || (( NPROC_PER_NODE > visible_gpus )); then
  printf 'Choose 1, 2, 4, or 8 visible GPUs for a global batch of 192 (%s available).\n' "$visible_gpus" >&2
  exit 2
fi
export NPROC_PER_NODE
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1

mkdir -p outputs
if ! mkdir -- "$REC_OUTPUT_ROOT"; then
  printf 'Could not create a new run directory (%s). Use RUN_SUFFIX for a repeat run.\n' "$REC_OUTPUT_ROOT" >&2
  exit 1
fi
exec > >(tee "$REC_OUTPUT_ROOT/run.log") 2>&1
printf 'Amazon SFT: GPUs=%s per_gpu_batch=%s accumulation=%s global_batch=%s validation_batch=%s\n' \
  "$NPROC_PER_NODE" "$REC_BATCH_SIZE" "$((REC_GLOBAL_BATCH_SIZE / (REC_BATCH_SIZE * NPROC_PER_NODE)))" \
  "$REC_GLOBAL_BATCH_SIZE" "$REC_EVAL_BATCH_SIZE"
exec bash run_onerec_experiments.sh
