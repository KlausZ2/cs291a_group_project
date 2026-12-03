#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ALIGNMENT_CHECKPOINT="${REC_ALIGNMENT_CHECKPOINT:-outputs/alignment/best}"
output_root="${REC_OUTPUT_ROOT:-outputs}"
train_batch="${REC_BATCH_SIZE:-4}"
CATALOG="artifacts/onerec/catalog.json"

for path in "${ALIGNMENT_CHECKPOINT}"/{adapter_config.json,trainable.safetensors} "${CATALOG}"; do
  if [[ ! -s "${path}" ]]; then
    printf 'Required input is missing or empty (%s)\n' "${path}" >&2
    exit 1
  fi
done

"${PYTHON_BIN}" - "${ALIGNMENT_CHECKPOINT}" <<'PY'
import json
import math
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1])
config_path = checkpoint / "adapter_config.json"
try:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    last_epoch = config["training_history"][-1]
    epoch = last_epoch["epoch"]
    loss = float(last_epoch["valid_loss"])
    if not math.isfinite(loss):
        raise ValueError("validation loss is not finite")
except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
    sys.exit(f"Cannot read alignment validation loss from {config_path} ({error})")

print(f"alignment_checkpoint={checkpoint} epoch={epoch} validation_loss={loss:.6f}")
PY

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  NPROC_PER_NODE="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
fi
if [[ "${NPROC_PER_NODE}" -lt 1 ]]; then
  NPROC_PER_NODE=1
fi

run_parallel() {
  if [[ "${NPROC_PER_NODE}" -gt 1 ]]; then
    "${PYTHON_BIN}" -m torch.distributed.run \
      --standalone \
      --nproc_per_node="${NPROC_PER_NODE}" \
      "$@"
  else
    "${PYTHON_BIN}" -u "$@"
  fi
}

training_args=(
  --alignment-checkpoint "${ALIGNMENT_CHECKPOINT}"
  --catalog "${CATALOG}"
  --epochs 3
  --batch-size "${train_batch}"
  --global-batch-size "${REC_GLOBAL_BATCH_SIZE:-32}"
  --eval-batch-size "${REC_EVAL_BATCH_SIZE:-$train_batch}"
)

checkpoints=()
if [[ "${REC_LORA_ONLY:-0}" != 1 ]]; then
  printf '%s\n' 'Starting rec_no_lora training'
  run_parallel train_recommender.py \
    "${training_args[@]}" \
    --output-dir "${output_root}/rec_no_lora" \
    --lora-rank 0
  checkpoints+=("no_lora=${output_root}/rec_no_lora/best")
fi

printf '%s\n' 'Starting rec_lora training'
run_parallel train_recommender.py \
  "${training_args[@]}" \
  --output-dir "${output_root}/rec_lora" \
  --lora-rank 8 \
  --lora-alpha 16
checkpoints+=("lora=${output_root}/rec_lora/best")

printf '%s\n' 'Evaluating trained checkpoints on the test split'
run_parallel evaluate_recommender.py \
  --checkpoints "${checkpoints[@]}" \
  --catalog "${CATALOG}" \
  --split test \
  --output-dir "${output_root}/evaluation"
