#!/usr/bin/env bash
set -euo pipefail

WHAM_ROOT="${1:?usage: run_wham_cuda.sh /abs/path/to/WHAM /abs/path/to/ai4snow}"
AI4SNOW_ROOT="${2:?usage: run_wham_cuda.sh /abs/path/to/WHAM /abs/path/to/ai4snow}"
OUT_ROOT="$AI4SNOW_ROOT/worker/ai4snow/experiments/human_reconstruction_diagnostic"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: NVIDIA CUDA host required; no nvidia-smi found." >&2
  exit 2
fi
if ! python -c 'import torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  echo "ERROR: active Python cannot access CUDA." >&2
  exit 2
fi
if [[ ! -f "$WHAM_ROOT/checkpoints/wham_vit_w_3dpw.pth.tar" ]]; then
  echo "ERROR: official WHAM checkpoint missing; do not substitute another model." >&2
  exit 3
fi

declare -A CASE_VIDEO=(
  [test2]="$AI4SNOW_ROOT/worker/ai4snow/input/test2.MP4"
  [test3]="$AI4SNOW_ROOT/worker/ai4snow/input/test3.mov"
  [test5]="$AI4SNOW_ROOT/worker/ai4snow/input/test5.mov"
)

cd "$WHAM_ROOT"
for case in test2 test3 test5; do
  video="${CASE_VIDEO[$case]}"
  out="$OUT_ROOT/$case/wham"
  mkdir -p "$out"
  [[ -f "$video" ]] || { echo "ERROR: missing $video" >&2; exit 4; }
  start=$(python -c "print({'test2':17.100,'test3':15.992,'test5':3.232}['$case'])")
  echo "[$case] official WHAM RGB inference; full video, evaluate locked window $start s"
  /usr/bin/time -p python demo.py --video "$video" --output_pth "$out" \
    --estimate_local_only --save_pkl --visualize 2>&1 | tee "$out/runtime.log"
done
