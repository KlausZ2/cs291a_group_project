#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  echo 'Usage: bash resluts_12_3/run_alignment.sh'
  echo 'Defaults: 5 epochs, global batch 192, 4 examples/GPU, peak SID LR 0.00245.'
  echo 'Overrides: CUDA_VISIBLE_DEVICES, NPROC_PER_NODE, BATCH_SIZE, LEARNING_RATE, EPOCHS, PYTHON_BIN.'
  exit 0
fi
if (( $# )); then
  echo 'Unexpected argument. Use --help for options.' >&2
  exit 2
fi

report_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$report_root/.."
python_bin="$(command -v "${PYTHON_BIN:-python}")"
visible="$("$python_bin" -c 'import torch; print(torch.cuda.device_count())')"
gpus="${NPROC_PER_NODE:-$visible}"
micro="${BATCH_SIZE:-4}"
if [[ ! "$gpus" =~ ^[1-9][0-9]*$ || ! "$micro" =~ ^[1-9][0-9]*$ ]] ||
   (( gpus > visible || 192 % (gpus * micro) != 0 )); then
  echo "Select visible GPUs and a per-device batch whose product divides 192 (visible GPUs: $visible)." >&2
  exit 2
fi

# Check the reporting dependencies before occupying any GPUs.
"$python_bin" -c 'import ipykernel, matplotlib, nbconvert, nbformat'
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="$(mktemp -d "$report_root/alignment_${stamp}_XXXXXX")"
cp "$report_root/alignment_report.ipynb" "$run_dir/alignment_report.ipynb"
epochs="${EPOCHS:-5}"
peak_lr="${LEARNING_RATE:-0.00245}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
launcher=("$python_bin")
if (( gpus > 1 )); then
  launcher+=(-m torch.distributed.run --standalone --nproc_per_node="$gpus")
fi

echo "Run directory: $run_dir"
# Fresh Gemma with rank 0 is train_alignment.py's embedding-only branch.
"${launcher[@]}" train_alignment.py --device cuda --epochs "$epochs" \
  --global-batch-size 192 --batch-size "$micro" --learning-rate "$peak_lr" \
  --warmup-ratio 0.03 --eval-max-batches 0 --output-dir "$run_dir" \
  2>&1 | tee "$run_dir/train.log"

# Keep each standard checkpoint loadable and give its weights a dated filename.
"$python_bin" - "$run_dir" "$stamp" <<'PY'
import json
import os
import sys
from pathlib import Path

run = Path(sys.argv[1])
for kind in ("best", "last"):
    checkpoint = run / kind
    config = json.loads((checkpoint / "adapter_config.json").read_text())
    history = config["training_history"]
    seconds = round(sum(row["train_seconds"] for row in history))
    name = f"itemic_embedding_{kind}_{sys.argv[2]}_epoch{history[-1]['epoch']}_train{seconds}s.safetensors"
    os.link(checkpoint / "trainable.safetensors", checkpoint / name)
    print(checkpoint / name)
PY

cd -- "$run_dir"
MPLBACKEND=Agg "$python_bin" -m nbconvert --execute --to notebook --inplace \
  --ExecutePreprocessor.timeout=180 alignment_report.ipynb
echo "Training report: $run_dir/alignment_report.ipynb"
