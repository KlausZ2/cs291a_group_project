#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
Usage: bash resluts_12_3/run_full_sft.sh [--print-checkpoint]
Train Gemma and its itemic embeddings on SID + keywords from the latest completed alignment run's last checkpoint.
Use ALIGNMENT_CHECKPOINT to select a specific checkpoint, including a best checkpoint.
Defaults: 3 epochs, learning rate 1.2e-4, global batch 192, 24 examples/GPU for training and 4 for evaluation.
Save recovery weights every 200 optimizer steps. Create STOP in the printed run directory to save and stop.
Overrides: CUDA_VISIBLE_DEVICES, NPROC_PER_NODE, BATCH_SIZE, GLOBAL_BATCH_SIZE,
           EVAL_BATCH_SIZE, EPOCHS, LEARNING_RATE, KEYWORDS_DIR, CHECKPOINT_EVERY, PYTHON_BIN.
HELP
  exit 0
fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --print-checkpoint ]]; then
  echo 'Unexpected argument. Use --help for options.' >&2
  exit 2
fi

results_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$results_root/.."
python_bin="$(command -v "${PYTHON_BIN:-python}")"

selection="$("$python_bin" - "$results_root" "${ALIGNMENT_CHECKPOINT:-}" <<'PY'
import json
import math
import sys
from pathlib import Path

root, override = sys.argv[1:]
if override:
    checkpoint = Path(override).resolve()
else:
    completed = [
        result for result in Path(root).glob("alignment_*/training_results.json") if result.is_file()
    ]
    if not completed:
        sys.exit(f"No completed alignment run in {root}. Set ALIGNMENT_CHECKPOINT to select one.")
    latest = max(completed, key=lambda result: (result.stat().st_mtime_ns, result.parent.name))
    checkpoint = latest.parent / "last"

try:
    config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    if config["stage"] != "itemic_text_alignment":
        raise ValueError("expected an itemic-text alignment checkpoint")
    if not (checkpoint / "trainable.safetensors").stat().st_size:
        raise ValueError("the weight file is empty")
    catalog = Path(config["catalog"]).resolve(strict=True)
    epoch = config["training_history"][-1]
    loss = float(epoch["valid_loss"])
    if not math.isfinite(loss):
        raise ValueError("validation loss is not finite")
except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
    sys.exit(f"Cannot use alignment checkpoint {checkpoint}: {error}")

details = [
    f"epoch={epoch['epoch']}",
    f"step={epoch['step']}",
    f"validation_loss={loss:.6f}",
    f"mode={config.get('alignment_mode', 'embedding_only')}",
    f"lora_rank={config.get('lora', {}).get('rank', 0)}",
    f"itemic_tokens={config['num_itemic_tokens']}",
]
for metric in ("sid_to_text_nll", "text_to_sid_nll", "sid_exact_match"):
    if metric in epoch:
        details.append(f"{metric}={epoch[metric]:.6f}")
print(checkpoint)
print(catalog)
print(f"alignment_checkpoint={checkpoint}\n" + " ".join(details))
print(f"base_model={config['base_model']} catalog={catalog}")
PY
)"
mapfile -t selected <<< "$selection"
checkpoint="${selected[0]}"
catalog="${selected[1]}"
checkpoint_summary="$(printf '%s\n' "${selected[@]:2}")"
printf '%s\n' "$checkpoint_summary"
if [[ ${1:-} == --print-checkpoint ]]; then
  exit 0
fi

visible="$("$python_bin" -c 'import torch; print(torch.cuda.device_count())')"
if (( visible == 0 )); then
  echo 'No CUDA GPUs are visible to PyTorch.' >&2
  exit 1
fi
micro_batch="${BATCH_SIZE:-24}"
global_batch="${GLOBAL_BATCH_SIZE:-192}"
eval_batch="${EVAL_BATCH_SIZE:-4}"
epochs="${EPOCHS:-3}"
learning_rate="${LEARNING_RATE:-1.2e-4}"
keywords_dir="${KEYWORDS_DIR:-data/grlm_keywords}"
checkpoint_every="${CHECKPOINT_EVERY:-200}"
for value in "$micro_batch" "$global_batch" "$eval_batch" "$epochs"; do
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo 'BATCH_SIZE, GLOBAL_BATCH_SIZE, EVAL_BATCH_SIZE, and EPOCHS must be positive integers.' >&2
    exit 2
  fi
done
if [[ ! "$checkpoint_every" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo 'CHECKPOINT_EVERY must be a nonnegative integer.' >&2
  exit 2
fi
gpus="${NPROC_PER_NODE:-$visible}"
if [[ -z ${NPROC_PER_NODE:-} ]]; then
  while (( gpus > 1 && global_batch % (gpus * micro_batch) != 0 )); do
    gpus=$((gpus - 1))
  done
fi
if [[ ! "$gpus" =~ ^[1-9][0-9]*$ ]] ||
   (( gpus > visible || global_batch % (gpus * micro_batch) != 0 )); then
  echo "The global batch must be divisible by GPUs × per-GPU batch ($visible GPUs visible)." >&2
  exit 2
fi

"$python_bin" -c 'import matplotlib'
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="$(mktemp -d "$results_root/full_sft_${stamp}_XXXXXX")"
cp -- "$checkpoint/adapter_config.json" "$run_dir/alignment_config.json"
printf '%s\n' "$checkpoint_summary" > "$run_dir/run.log"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
launcher=("$python_bin")
if (( gpus > 1 )); then
  launcher+=(-m torch.distributed.run --standalone --nproc_per_node="$gpus")
fi

{
  printf 'run_dir=%s gpus=%s batch_per_gpu=%s global_batch=%s eval_batch_per_gpu=%s epochs=%s learning_rate=%s keywords_dir=%s checkpoint_every=%s\n' \
    "$run_dir" "$gpus" "$micro_batch" "$global_batch" "$eval_batch" "$epochs" "$learning_rate" "$keywords_dir" "$checkpoint_every"
  "${launcher[@]}" train_recommender.py --full-finetune --device cuda \
    --alignment-checkpoint "$checkpoint" --catalog "$catalog" --output-dir "$run_dir" \
    --keywords-dir "$keywords_dir" \
    --dtype float32 --epochs "$epochs" --learning-rate "$learning_rate" \
    --batch-size "$micro_batch" --global-batch-size "$global_batch" --eval-batch-size "$eval_batch" \
    --checkpoint-every "$checkpoint_every"

  if grep -q '"interrupted": true' "$run_dir/training_results.json"; then
    printf 'Training stopped. Recovery weights: %s/recovery\n' "$run_dir"
    exit 0
  fi

  "${launcher[@]}" evaluate_recommender.py --device cuda --split test --catalog "$catalog" \
    --checkpoints "full_sft=$run_dir/best" --output-dir "$run_dir/evaluation" \
    --user-batch-size "$eval_batch"
  "$python_bin" "$results_root/full_sft_report.py" "$run_dir"
} 2>&1 | tee -a "$run_dir/run.log"
