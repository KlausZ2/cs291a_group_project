#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == --help ]]; then
  cat <<'HELP'
Usage: bash run_alignment_12_02.sh [--joint]

--joint warm-starts the SID rows from the last complete 12.2 epoch and trains
Gemma LoRA and SID embeddings together. It writes a separate rolling checkpoint.

Optional environment variables:
  BATCH_SIZE=4               Samples per GPU per forward/backward pass
  EPOCHS=5                   Number of complete epochs to train
  NPROC_PER_NODE=<auto>       Number of visible GPUs to use
  NUM_WORKERS=2              DataLoader workers per GPU
  LEARNING_RATE=<auto>       SID learning rate (1e-3 fresh, 1e-4 joint)
  LORA_RANK=8                Joint adapter rank, use 0 for the SID-only control
  LORA_LEARNING_RATE=2e-4    Joint mode adapter learning rate
  CODE_LOSS_WEIGHT=0.1       Joint mode semantic-code loss coefficient
  JOINT_FROM=<12.2 weights>  Initialization checkpoint for joint mode
  GRADIENT_CHECKPOINTING=0   Set to 1 to reduce VRAM usage
  RUN_SUFFIX=<empty>         Use a new suffix for a separate run
  PYTHON_BIN=python          Python executable in the training environment
HELP
  exit 0
fi
mode=align_only
default_lr=1e-3
if [[ "${1:-}" == --joint ]]; then
  mode=align_joint
  default_lr=1e-4
  shift
fi
if (( $# != 0 )); then
  printf 'Use environment variables to configure this script. See --help.\n' >&2
  exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-5}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LEARNING_RATE="${LEARNING_RATE:-$default_lr}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"
RUN_SUFFIX="${RUN_SUFFIX:-}"

if [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ || ! "$EPOCHS" =~ ^[1-9][0-9]*$ ||
      ! "$NUM_WORKERS" =~ ^(0|[1-9][0-9]*)$ || ! "$GRADIENT_CHECKPOINTING" =~ ^[01]$ ||
      ! "$RUN_SUFFIX" =~ ^[a-zA-Z0-9_-]*$ ]]; then
  printf 'Invalid batch size, epoch count, worker count, checkpointing flag, or run suffix. See --help.\n' >&2
  exit 2
fi

model="gemma-3-270m-it"
catalog="artifacts/onerec/catalog.json"
inputs=("$catalog" "$model"/{config.json,model.safetensors,tokenizer.json})
if [[ "$mode" == align_joint ]]; then
  joint_from="${JOINT_FROM:-weights/12_02_5epoch_align_only}"
  inputs+=("$joint_from"/{adapter_config.json,trainable.safetensors})
fi
for path in "${inputs[@]}"; do
  if [[ ! -s "$path" ]]; then
    printf 'Required input is missing or empty (%s)\n' "$path" >&2
    exit 1
  fi
done

visible_gpus="$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
if (( visible_gpus == 0 )); then
  printf 'PyTorch did not detect a usable CUDA GPU. Check the training environment and CUDA_VISIBLE_DEVICES.\n' >&2
  exit 1
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-$visible_gpus}"
if [[ ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || (( NPROC_PER_NODE > visible_gpus )); then
  printf 'NPROC_PER_NODE must be between 1 and %s.\n' "$visible_gpus" >&2
  exit 2
fi

parallel_batch=$((BATCH_SIZE * NPROC_PER_NODE))
# Accumulate only if the per-step batch would fall below the original global batch of 16.
accumulation=$(((16 + parallel_batch - 1) / parallel_batch))
global_batch=$((parallel_batch * accumulation))
run_name="12_02_${EPOCHS}epoch_${mode}${RUN_SUFFIX:+_$RUN_SUFFIX}"
output_dir="outputs/$run_name"
checkpoint="weights/$run_name"

mkdir -p outputs weights
if [[ -e "$checkpoint" || -L "$checkpoint" ]] || ! mkdir -- "$output_dir"; then
  printf 'Run already exists (%s). Set RUN_SUFFIX to start a separate run.\n' "$run_name" >&2
  exit 1
fi

training_args=(
  --model "$model"
  --catalog "$catalog"
  --device cuda
  --output-dir "$output_dir"
  --rolling-checkpoint "$checkpoint"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --gradient-accumulation "$accumulation"
  --global-batch-size "$global_batch"
  --learning-rate "$LEARNING_RATE"
  --warmup-ratio 0.03
  --eval-max-batches 0
  --num-workers "$NUM_WORKERS"
)
if [[ "$GRADIENT_CHECKPOINTING" == 0 ]]; then
  training_args+=(--no-gradient-checkpointing)
fi
if [[ "$mode" == align_joint ]]; then
  training_args+=(
    --joint-from "$joint_from"
    --lora-rank "${LORA_RANK:-8}"
    --lora-learning-rate "${LORA_LEARNING_RATE:-2e-4}"
    --code-loss-weight "${CODE_LOSS_WEIGHT:-0.1}"
  )
fi

launcher=("$PYTHON_BIN")
if (( NPROC_PER_NODE > 1 )); then
  launcher+=(-m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE")
fi

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1
exec > >(tee "$output_dir/train.log") 2>&1
printf 'GPUs=%s epochs=%s per_gpu_batch=%s accumulation=%s effective_global_batch=%s learning_rate=%s\n' \
  "$NPROC_PER_NODE" "$EPOCHS" "$BATCH_SIZE" "$accumulation" "$global_batch" "$LEARNING_RATE"
printf 'Checkpoint path %s\n' "$checkpoint"
if [[ "$mode" == align_joint ]]; then
  printf 'Joint initialization=%s lora_learning_rate=%s code_loss_weight=%s\n' \
    "$joint_from" "${LORA_LEARNING_RATE:-2e-4}" "${CODE_LOSS_WEIGHT:-0.1}"
fi
exec "${launcher[@]}" train_alignment.py "${training_args[@]}"
